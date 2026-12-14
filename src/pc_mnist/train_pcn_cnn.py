from __future__ import annotations

import copy
import csv
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .checkpoint import (
    STATUS_COMPLETED,
    STATUS_RUNNING,
    load_checkpoint,
    save_checkpoint,
    write_status,
)
from .logging_utils import setup_run_logger
from .metrics import summarize_run
from .models_pcn import EnergyProbeCallback, make_train_config, resolve_lr_learn
from .models_pcn_cnn import (
    EncoderProbe,
    build_cnn_encoder,
    build_pcn_on_features,
    count_parameters,
)
from .utils import save_json


@torch.no_grad()
def extract_features(
    encoder: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoder.eval()
    feats: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    non_blocking = device.type == "cuda"
    for x, y in loader:
        x = x.to(device, non_blocking=non_blocking)
        feats.append(encoder(x).cpu())
        labels.append(y.cpu())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def make_feature_loaders(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    batch_size: int,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    train_ds = TensorDataset(train_x, train_y)
    test_ds = TensorDataset(test_x, test_y)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader


def warmup_encoder_bp(
    probe: EncoderProbe,
    train_loader: DataLoader,
    test_loader: DataLoader,
    cfg: dict[str, Any],
    device: torch.device,
    logger,
) -> dict[str, Any]:
    """BP warmup so CNN features are discriminative before PCN training."""
    epochs = int(cfg.get("cnn_warmup_epochs", 3))
    lr = float(cfg.get("cnn_warmup_lr", 1e-3))
    if epochs <= 0:
        logger.info("Skip CNN warmup (cnn_warmup_epochs=%s)", epochs)
        return {"warmup_epochs": 0, "best_test_acc": None}

    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    best_acc = -1.0
    best_state = None
    history: list[dict[str, Any]] = []
    non_blocking = device.type == "cuda"
    probe.to(device)

    logger.info("CNN BP warmup epochs=%s lr=%s", epochs, lr)
    for epoch in range(1, epochs + 1):
        probe.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking)
            opt.zero_grad(set_to_none=True)
            logits = probe(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.numel()
        train_acc = correct / max(total, 1)
        train_loss = total_loss / max(total, 1)

        probe.eval()
        t_correct = 0
        t_total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device, non_blocking=non_blocking)
                y = y.to(device, non_blocking=non_blocking)
                pred = probe(x).argmax(dim=1)
                t_correct += (pred == y).sum().item()
                t_total += y.numel()
        test_acc = t_correct / max(t_total, 1)
        history.append(
            {
                "epoch": epoch,
                "train_acc": train_acc,
                "test_acc": test_acc,
                "train_loss": train_loss,
            }
        )
        logger.info(
            "[CNN warmup] epoch=%s/%s train_acc=%.4f test_acc=%.4f",
            epoch,
            epochs,
            train_acc,
            test_acc,
        )
        if test_acc > best_acc:
            best_acc = test_acc
            best_state = copy.deepcopy(probe.state_dict())

    if best_state is not None:
        probe.load_state_dict(best_state)
    return {
        "warmup_epochs": epochs,
        "best_test_acc": best_acc,
        "history": history,
    }


def train_pcn_cnn_experiment(
    image_train_loader: DataLoader,
    image_test_loader: DataLoader,
    cfg: dict[str, Any],
    device: torch.device,
    run_dir: Path,
    run_id: str,
    resume: bool = False,
) -> dict[str, Any]:
    """Train small-CNN front-end + PCN classifier on MNIST."""
    from pcn_torch import test_pcn, train_pcn

    logger = setup_run_logger(run_dir, name=f"pcn_cnn:{run_id}")
    encoder = build_cnn_encoder(cfg)
    probe = EncoderProbe(encoder, num_classes=int(cfg.get("num_classes", 10)))
    feature_dim = encoder.feature_dim
    hidden = list(cfg.get("hidden", [128]))
    pcn = build_pcn_on_features(
        feature_dim=feature_dim,
        hidden=hidden,
        num_classes=int(cfg.get("num_classes", 10)),
        activation=str(cfg.get("activation", "tanh")),
    ).to(device)

    epochs = int(cfg.get("epochs", 12))
    patience = cfg.get("early_stop_patience")
    patience = int(patience) if patience is not None else None
    batch_size = int(cfg.get("batch_size", 128))
    freeze_encoder = bool(cfg.get("freeze_encoder_after_warmup", True))

    history_rows: list[dict[str, Any]] = []
    energy_steps: list[float] = []
    start_epoch = 1
    elapsed_before = 0.0
    best_test_acc = -1.0
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    epochs_without_improve = 0
    warmup_info: dict[str, Any] = {}
    probe_state = None

    if resume:
        ckpt = load_checkpoint(run_dir, map_location=device)
        pcn.load_state_dict(ckpt["model"])
        if ckpt.get("encoder") is not None:
            encoder.load_state_dict(ckpt["encoder"])
        history_rows = list(ckpt.get("history") or [])
        energy_steps = list(ckpt.get("energy_steps") or [])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        elapsed_before = float(ckpt.get("elapsed_sec", 0.0))
        best_test_acc = float(ckpt.get("best_test_acc", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_state = ckpt.get("best_state")
        epochs_without_improve = int(ckpt.get("epochs_without_improve", 0))
        warmup_info = dict(ckpt.get("warmup_info") or {})
        probe_state = ckpt.get("probe")
        if probe_state is not None:
            probe.load_state_dict(probe_state)
        logger.info(
            "Resuming PCN-CNN from checkpoint: next_epoch=%s/%s",
            start_epoch,
            epochs,
        )
    else:
        warmup_info = warmup_encoder_bp(
            probe, image_train_loader, image_test_loader, cfg, device, logger
        )
        save_json(warmup_info, run_dir / "cnn_warmup.json")
        torch.save(encoder.state_dict(), run_dir / "encoder_after_warmup.pt")

    if freeze_encoder:
        for p in encoder.parameters():
            p.requires_grad_(False)
        encoder.eval()
        logger.info("Encoder frozen after warmup; training PCN on CNN features.")

    write_status(
        run_dir,
        status=STATUS_RUNNING,
        last_epoch=start_epoch - 1,
        target_epochs=epochs,
        extra={
            "method": "pcn_cnn",
            "run_id": run_id,
            "T_infer": cfg.get("T_infer"),
            "lr_learn": cfg.get("lr_learn"),
            "T_learn": cfg.get("T_learn"),
        },
    )

    # Extract features once if encoder is frozen; else refresh each epoch.
    feat_train_x = feat_train_y = feat_test_x = feat_test_y = None
    if freeze_encoder:
        logger.info("Extracting frozen CNN features for full MNIST...")
        feat_train_x, feat_train_y = extract_features(encoder, image_train_loader, device)
        feat_test_x, feat_test_y = extract_features(encoder, image_test_loader, device)
        torch.save(
            {"train_x": feat_train_x, "train_y": feat_train_y, "test_x": feat_test_x, "test_y": feat_test_y},
            run_dir / "cnn_features.pt",
        )

    probe_cb = EnergyProbeCallback()
    total_start = time.perf_counter()
    logger.info(
        "Start PCN-CNN training epochs=%s T_infer=%s lr_learn=%s T_learn=%s device=%s",
        epochs,
        cfg.get("T_infer"),
        cfg.get("lr_learn"),
        cfg.get("T_learn"),
        device,
    )

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        if not freeze_encoder:
            feat_train_x, feat_train_y = extract_features(
                encoder, image_train_loader, device
            )
            feat_test_x, feat_test_y = extract_features(
                encoder, image_test_loader, device
            )

        assert feat_train_x is not None and feat_test_x is not None
        feat_train_loader, feat_test_loader = make_feature_loaders(
            feat_train_x,
            feat_train_y,
            feat_test_x,
            feat_test_y,
            batch_size=batch_size,
            num_workers=0,
        )

        lr_learn = resolve_lr_learn(cfg, epoch)
        callback = probe_cb if (epoch == 1 and not energy_steps) else None
        epoch_cfg = {**cfg, "epochs": 1, "lr_learn": lr_learn}
        train_config = make_train_config(epoch_cfg, callback=callback, epoch=epoch)
        logger.info(
            "[PCN-CNN] epoch=%s/%s lr_learn=%s T_learn=%s",
            epoch,
            epochs,
            lr_learn,
            cfg.get("T_learn"),
        )

        train_hist = train_pcn(pcn, feat_train_loader, train_config)
        test_res = test_pcn(pcn, feat_test_loader, train_config)

        train_acc = train_hist.train_accuracy[-1] if train_hist.train_accuracy else 0.0
        train_loss = train_hist.train_loss[-1] if train_hist.train_loss else 0.0
        test_acc = float(test_res["accuracy"])
        epoch_time = time.perf_counter() - epoch_start

        if callback is not None and probe_cb.steps:
            energy_steps = list(probe_cb.steps)
            _write_energy_csv(run_dir / "energy.csv", energy_steps)

        row = {
            "epoch": epoch,
            "train_acc": float(train_acc),
            "test_acc": test_acc,
            "train_loss": float(train_loss) if train_loss == train_loss else float("nan"),
            "epoch_time_sec": epoch_time,
            "lr_learn": lr_learn,
        }
        history_rows.append(row)
        logger.info(
            "[PCN-CNN] epoch=%s train_acc=%.4f test_acc=%.4f energy=%s time=%.1fs",
            epoch,
            train_acc,
            test_acc,
            train_loss,
            epoch_time,
        )

        if train_loss != train_loss or any(
            (not torch.isfinite(p).all()) for p in pcn.parameters()
        ):
            logger.error("NaN/Inf at epoch=%s; aborting.", epoch)
            write_status(
                run_dir,
                status="failed",
                last_epoch=epoch,
                target_epochs=epochs,
                extra={"method": "pcn_cnn", "run_id": run_id, "error": "nan"},
            )
            raise RuntimeError(f"PCN-CNN diverged at epoch {epoch}: energy={train_loss}")

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_epoch = epoch
            best_state = {
                "pcn": copy.deepcopy(pcn.state_dict()),
                "encoder": copy.deepcopy(encoder.state_dict()),
            }
            epochs_without_improve = 0
            torch.save(best_state, run_dir / "model_best.pt")
        else:
            epochs_without_improve += 1

        elapsed = elapsed_before + (time.perf_counter() - total_start)
        save_checkpoint(
            run_dir,
            {
                "epoch": epoch,
                "model": pcn.state_dict(),
                "encoder": encoder.state_dict(),
                "probe": probe.state_dict(),
                "history": history_rows,
                "energy_steps": energy_steps,
                "best_test_acc": best_test_acc,
                "best_epoch": best_epoch,
                "best_state": best_state,
                "epochs_without_improve": epochs_without_improve,
                "elapsed_sec": elapsed,
                "warmup_info": warmup_info,
            },
        )
        _write_history_csv(run_dir / "history.csv", history_rows)
        write_status(
            run_dir,
            status=STATUS_RUNNING,
            last_epoch=epoch,
            target_epochs=epochs,
            extra={
                "method": "pcn_cnn",
                "run_id": run_id,
                "best_test_acc": best_test_acc,
                "best_epoch": best_epoch,
                "lr_learn": cfg.get("lr_learn"),
                "T_learn": cfg.get("T_learn"),
            },
        )

        if patience is not None and epochs_without_improve >= patience:
            logger.info(
                "[PCN-CNN] early stop at epoch=%s (best_epoch=%s best_test=%.4f)",
                epoch,
                best_epoch,
                best_test_acc,
            )
            break

    total_time = elapsed_before + (time.perf_counter() - total_start)

    # Final eval with best weights
    from pcn_torch import test_pcn as _test_pcn

    if best_state is not None:
        pcn.load_state_dict(best_state["pcn"])
        encoder.load_state_dict(best_state["encoder"])
    if freeze_encoder and feat_test_x is not None:
        _, feat_test_loader = make_feature_loaders(
            feat_train_x,
            feat_train_y,
            feat_test_x,
            feat_test_y,
            batch_size=batch_size,
        )
    else:
        feat_test_x, feat_test_y = extract_features(encoder, image_test_loader, device)
        feat_train_x, feat_train_y = extract_features(encoder, image_train_loader, device)
        _, feat_test_loader = make_feature_loaders(
            feat_train_x,
            feat_train_y,
            feat_test_x,
            feat_test_y,
            batch_size=batch_size,
        )
    final_cfg = make_train_config({**cfg, "epochs": 1}, callback=None)
    test_res = _test_pcn(pcn, feat_test_loader, final_cfg)

    metrics = summarize_run(
        run_id=run_id,
        method="pcn_cnn",
        history=history_rows,
        cfg=cfg,
        device=str(device),
        param_count=count_parameters(pcn) + count_parameters(encoder),
        total_train_time_sec=total_time,
        extra={
            "architecture": "cnn_encoder + pcn",
            "feature_dim": feature_dim,
            "cnn_warmup_best_test_acc": warmup_info.get("best_test_acc"),
            "freeze_encoder_after_warmup": freeze_encoder,
            "best_epoch": best_epoch,
            "evaluated_test_acc_best_weights": float(test_res.get("accuracy", best_test_acc)),
            "lr_learn": cfg.get("lr_learn"),
            "T_learn": cfg.get("T_learn"),
            "T_infer": cfg.get("T_infer"),
        },
    )
    save_json(metrics, run_dir / "metrics.json")
    torch.save(
        {"pcn": pcn.state_dict(), "encoder": encoder.state_dict()},
        run_dir / "model.pt",
    )
    write_status(
        run_dir,
        status=STATUS_COMPLETED,
        last_epoch=history_rows[-1]["epoch"] if history_rows else 0,
        target_epochs=epochs,
        extra={
            "method": "pcn_cnn",
            "run_id": run_id,
            "best_test_acc": metrics["best_test_acc"],
            "best_epoch": best_epoch,
            "lr_learn": cfg.get("lr_learn"),
            "T_learn": cfg.get("T_learn"),
        },
    )
    ckpt_path = run_dir / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt_path.unlink()
    logger.info(
        "PCN-CNN done. best_test_acc=%.4f best_epoch=%s lr_learn=%s T_learn=%s",
        metrics["best_test_acc"],
        best_epoch,
        cfg.get("lr_learn"),
        cfg.get("T_learn"),
    )
    return {
        "history": history_rows,
        "energy": energy_steps,
        "metrics": metrics,
        "pcn": pcn,
        "encoder": encoder,
        "warmup": warmup_info,
    }


def _write_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    fieldnames = ["epoch", "train_acc", "test_acc", "train_loss", "epoch_time_sec", "lr_learn"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def _write_energy_csv(path: Path, steps: list[float]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "energy"])
        writer.writeheader()
        for i, energy in enumerate(steps):
            writer.writerow({"step": i, "energy": energy})
