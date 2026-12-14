#!/usr/bin/env python
"""Grid search lr_learn x T_learn for small-CNN + PCN on MNIST.

Shares one BP-warmed CNN encoder across trials when share_warmup_encoder=true.
Writes a search summary under runs/<search_id>/.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pc_mnist.data import build_mnist_loaders
from pc_mnist.models_pcn_cnn import EncoderProbe, build_cnn_encoder
from pc_mnist.train_pcn_cnn import (
    extract_features,
    make_feature_loaders,
    train_pcn_cnn_experiment,
    warmup_encoder_bp,
)
from pc_mnist.utils import (
    describe_device,
    load_config,
    make_run_id,
    prepare_run_dir,
    project_root,
    resolve_device,
    save_config,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Search lr_learn / T_learn for CNN+PCN")
    p.add_argument("--config", default="configs/pcn_cnn_search.yaml")
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=None, help="Override epochs per trial")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--train-subset", type=int, default=None)
    p.add_argument("--test-subset", type=int, default=None)
    p.add_argument("--max-trials", type=int, default=None, help="Optional cap for smoke")
    p.add_argument(
        "--search-dir",
        default=None,
        help="Reuse an existing search root (shared_encoder.pt / shared_features.pt)",
    )
    p.add_argument(
        "--skip-complete",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip trials that already have metrics.json (default: on)",
    )
    return p.parse_args()


def _trial_tag(lr_learn: float, t_learn: int) -> str:
    lr_s = str(lr_learn).replace(".", "p")
    return f"lr{lr_s}_tl{t_learn}"


def _stable_trial_run_id(tag: str, t_infer: Any, train_subset: Any = None) -> str:
    """Deterministic trial id so --skip-complete / resume can find prior runs."""
    parts = ["pcn_cnn", tag, f"t{t_infer}"]
    if train_subset is not None:
        parts.append(f"n{train_subset}")
    return "_".join(str(p) for p in parts)


def main() -> None:
    args = parse_args()
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_subset": args.train_subset,
        "test_subset": args.test_subset,
    }
    cfg = load_config(args.config, overrides)
    search = cfg.get("search") or {}
    lr_list = list(search.get("lr_learn", [cfg.get("lr_learn", 0.003)]))
    tl_list = list(search.get("T_learn", [cfg.get("T_learn", 32)]))
    trials = list(itertools.product(lr_list, tl_list))
    if args.max_trials is not None:
        trials = trials[: max(0, int(args.max_trials))]

    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(args.device)
    print(describe_device(device))
    print(f"Search grid: lr_learn={lr_list} T_learn={tl_list} -> {len(trials)} trials")

    data_dir = cfg.get("data_dir", "data")
    if not Path(data_dir).is_absolute():
        data_dir = project_root() / data_dir

    image_train, image_test = build_mnist_loaders(
        data_dir=data_dir,
        batch_size=int(cfg.get("batch_size", 128)),
        num_workers=int(cfg.get("num_workers", 0)),
        train_subset=cfg.get("train_subset"),
        test_subset=cfg.get("test_subset"),
        input_scale=str(cfg.get("input_scale", "bipolar")),
        layout="image",
    )

    runs_root = cfg.get("runs_dir", "runs")
    if args.search_dir:
        search_dir = Path(args.search_dir)
        if not search_dir.is_absolute():
            search_dir = project_root() / search_dir
        search_dir.mkdir(parents=True, exist_ok=True)
        search_id = search_dir.name
        print(f"Resuming search root: {search_dir}")
    else:
        search_id = make_run_id(str(cfg.get("run_prefix", "pcn_cnn_search")))
        search_dir = prepare_run_dir(runs_root, search_id)
    save_config(cfg, search_dir)
    print(f"Search root: {search_dir}")

    shared_encoder_state = None
    shared_features = None
    warmup_info: dict[str, Any] = {}
    share = bool(cfg.get("share_warmup_encoder", True))

    if share:
        from pc_mnist.logging_utils import setup_run_logger

        logger = setup_run_logger(search_dir, name=f"search:{search_id}")
        enc_path = search_dir / "shared_encoder.pt"
        feat_path = search_dir / "shared_features.pt"
        warm_path = search_dir / "cnn_warmup.json"

        if enc_path.exists() and feat_path.exists():
            logger.info("Loading cached shared encoder + features from %s", search_dir)
            shared_encoder_state = torch.load(enc_path, map_location="cpu")
            shared_features = torch.load(feat_path, map_location="cpu")
            if warm_path.exists():
                with warm_path.open("r", encoding="utf-8") as f:
                    warmup_info = json.load(f)
            logger.info(
                "Cache hit. probe_best_test=%s",
                warmup_info.get("best_test_acc"),
            )
        else:
            encoder = build_cnn_encoder(cfg)
            probe = EncoderProbe(encoder, num_classes=int(cfg.get("num_classes", 10)))
            warmup_info = warmup_encoder_bp(
                probe, image_train, image_test, cfg, device, logger
            )
            save_json(warmup_info, warm_path)
            shared_encoder_state = encoder.state_dict()
            torch.save(shared_encoder_state, enc_path)
            feat_train_x, feat_train_y = extract_features(encoder, image_train, device)
            feat_test_x, feat_test_y = extract_features(encoder, image_test, device)
            shared_features = {
                "train_x": feat_train_x,
                "train_y": feat_train_y,
                "test_x": feat_test_x,
                "test_y": feat_test_y,
            }
            torch.save(shared_features, feat_path)
            logger.info(
                "Shared CNN warmup done. probe_best_test=%.4f; features cached.",
                float(warmup_info.get("best_test_acc") or 0.0),
            )

    results: list[dict[str, Any]] = []
    for i, (lr_learn, t_learn) in enumerate(trials, start=1):
        tag = _trial_tag(float(lr_learn), int(t_learn))
        trial_cfg = dict(cfg)
        trial_cfg["method"] = "pcn_cnn"
        trial_cfg["lr_learn"] = float(lr_learn)
        trial_cfg["T_learn"] = int(t_learn)
        # Disable per-trial schedule so search lr is respected
        trial_cfg.pop("lr_learn_schedule", None)
        trial_cfg["run_prefix"] = f"pcn_cnn_{tag}"

        if share:
            # Skip re-warmup inside trial; inject frozen encoder via features path
            trial_cfg["cnn_warmup_epochs"] = 0
            trial_cfg["freeze_encoder_after_warmup"] = True

        run_id = _stable_trial_run_id(
            tag, trial_cfg.get("T_infer"), trial_cfg.get("train_subset")
        )
        run_dir = prepare_run_dir(runs_root, run_id)
        metrics_path = run_dir / "metrics.json"

        print(f"\n=== Trial {i}/{len(trials)}: lr_learn={lr_learn} T_learn={t_learn} ===")
        print(f"Run dir: {run_dir}")

        if args.skip_complete and metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as f:
                metrics = json.load(f)
            row = {
                "trial": i,
                "lr_learn": float(lr_learn),
                "T_learn": int(t_learn),
                "best_test_acc": metrics.get("best_test_acc"),
                "best_epoch": metrics.get("best_epoch"),
                "mean_epoch_time_sec": metrics.get("mean_epoch_time_sec"),
                "run_id": run_id,
                "run_dir": str(run_dir),
                "skipped": True,
            }
            results.append(row)
            print(f"Skip complete trial: best_test_acc={row['best_test_acc']}")
            continue

        save_config(trial_cfg, run_dir)

        if share and shared_features is not None and shared_encoder_state is not None:
            # Fast path: train PCN only on cached features (no image reload / warmup)
            result = _train_pcn_on_cached_features(
                shared_features=shared_features,
                encoder_state=shared_encoder_state,
                cfg=trial_cfg,
                device=device,
                run_dir=run_dir,
                run_id=run_id,
                resume=True,
            )
        else:
            from pc_mnist.checkpoint import is_run_resumable

            result = train_pcn_cnn_experiment(
                image_train,
                image_test,
                trial_cfg,
                device,
                run_dir,
                run_id,
                resume=is_run_resumable(run_dir),
            )

        metrics = result["metrics"]
        row = {
            "trial": i,
            "lr_learn": float(lr_learn),
            "T_learn": int(t_learn),
            "best_test_acc": metrics.get("best_test_acc"),
            "best_epoch": metrics.get("best_epoch"),
            "mean_epoch_time_sec": metrics.get("mean_epoch_time_sec"),
            "run_id": run_id,
            "run_dir": str(run_dir),
            "skipped": False,
        }
        results.append(row)
        print(f"Trial done. best_test_acc={row['best_test_acc']:.4f}")
        _write_search_outputs(search_dir, results, cfg, warmup_info)

    results_sorted = sorted(
        results,
        key=lambda r: float(r["best_test_acc"] or -1.0),
        reverse=True,
    )
    _write_search_outputs(search_dir, results_sorted, cfg, warmup_info)
    best = results_sorted[0] if results_sorted else None
    if best:
        print("\n===== Search complete =====")
        print(
            f"Best: lr_learn={best['lr_learn']} T_learn={best['T_learn']} "
            f"best_test_acc={best['best_test_acc']:.4f}"
        )
        print(f"Summary: {search_dir / 'search_summary.md'}")
        print(
            "Optional longer retrain with best knobs:\n"
            f"  python scripts/run_pcn_cnn.py --config configs/pcn_cnn.yaml "
            f"--lr-learn {best['lr_learn']} --T-learn {best['T_learn']} --epochs 16"
        )


def _train_pcn_on_cached_features(
    *,
    shared_features: dict[str, torch.Tensor],
    encoder_state: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device,
    run_dir: Path,
    run_id: str,
    resume: bool = False,
) -> dict[str, Any]:
    """Train PCN using precomputed CNN features (shared across search trials)."""
    import copy
    import time

    from pcn_torch import test_pcn, train_pcn

    from pc_mnist.checkpoint import (
        STATUS_COMPLETED,
        STATUS_RUNNING,
        is_run_complete,
        is_run_resumable,
        load_checkpoint,
        save_checkpoint,
        write_status,
    )
    from pc_mnist.logging_utils import setup_run_logger
    from pc_mnist.metrics import summarize_run
    from pc_mnist.models_pcn import EnergyProbeCallback, make_train_config, resolve_lr_learn
    from pc_mnist.models_pcn_cnn import (
        build_cnn_encoder,
        build_pcn_on_features,
        count_parameters,
    )
    from pc_mnist.train_pcn_cnn import _write_energy_csv, _write_history_csv

    logger = setup_run_logger(run_dir, name=f"pcn_cnn:{run_id}")
    if is_run_complete(run_dir) and (run_dir / "metrics.json").exists():
        with (run_dir / "metrics.json").open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        logger.info("Trial already complete; returning cached metrics.")
        return {"metrics": metrics, "history": []}

    encoder = build_cnn_encoder(cfg)
    encoder.load_state_dict(encoder_state)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    feature_dim = encoder.feature_dim
    pcn = build_pcn_on_features(
        feature_dim=feature_dim,
        hidden=list(cfg.get("hidden", [128])),
        num_classes=int(cfg.get("num_classes", 10)),
        activation=str(cfg.get("activation", "tanh")),
    ).to(device)

    feat_train_loader, feat_test_loader = make_feature_loaders(
        shared_features["train_x"],
        shared_features["train_y"],
        shared_features["test_x"],
        shared_features["test_y"],
        batch_size=int(cfg.get("batch_size", 128)),
    )

    epochs = int(cfg.get("epochs", 8))
    patience = cfg.get("early_stop_patience")
    patience = int(patience) if patience is not None else None
    history_rows: list[dict[str, Any]] = []
    energy_steps: list[float] = []
    best_test_acc = -1.0
    best_epoch = 0
    best_state = None
    epochs_without_improve = 0
    start_epoch = 1
    elapsed_before = 0.0
    probe_cb = EnergyProbeCallback()

    if resume and is_run_resumable(run_dir):
        ckpt = load_checkpoint(run_dir, map_location=device)
        pcn.load_state_dict(ckpt["model"])
        history_rows = list(ckpt.get("history") or [])
        energy_steps = list(ckpt.get("energy_steps") or [])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        elapsed_before = float(ckpt.get("elapsed_sec", 0.0))
        best_test_acc = float(ckpt.get("best_test_acc", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_state = ckpt.get("best_state")
        epochs_without_improve = int(ckpt.get("epochs_without_improve", 0))
        logger.info(
            "Resuming trial from checkpoint: next_epoch=%s/%s",
            start_epoch,
            epochs,
        )
        if start_epoch > epochs:
            with (run_dir / "metrics.json").open("r", encoding="utf-8") as f:
                return {"metrics": json.load(f), "history": history_rows}

    write_status(
        run_dir,
        status=STATUS_RUNNING,
        last_epoch=start_epoch - 1,
        target_epochs=epochs,
        extra={
            "method": "pcn_cnn",
            "run_id": run_id,
            "lr_learn": cfg.get("lr_learn"),
            "T_learn": cfg.get("T_learn"),
            "shared_features": True,
        },
    )

    total_start = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        lr_learn = resolve_lr_learn(cfg, epoch)
        callback = probe_cb if (epoch == 1 and not energy_steps) else None
        train_config = make_train_config(
            {**cfg, "epochs": 1, "lr_learn": lr_learn},
            callback=callback,
            epoch=epoch,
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

        history_rows.append(
            {
                "epoch": epoch,
                "train_acc": float(train_acc),
                "test_acc": test_acc,
                "train_loss": float(train_loss) if train_loss == train_loss else float("nan"),
                "epoch_time_sec": epoch_time,
                "lr_learn": lr_learn,
            }
        )
        logger.info(
            "[search] epoch=%s train=%.4f test=%.4f energy=%s time=%.1fs",
            epoch,
            train_acc,
            test_acc,
            train_loss,
            epoch_time,
        )

        if train_loss != train_loss:
            raise RuntimeError(f"NaN energy at epoch {epoch}")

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
                "history": history_rows,
                "energy_steps": energy_steps,
                "best_test_acc": best_test_acc,
                "best_epoch": best_epoch,
                "best_state": best_state,
                "epochs_without_improve": epochs_without_improve,
                "elapsed_sec": elapsed,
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
                "lr_learn": cfg.get("lr_learn"),
                "T_learn": cfg.get("T_learn"),
            },
        )
        if patience is not None and epochs_without_improve >= patience:
            logger.info("Early stop at epoch=%s", epoch)
            break

    total_time = elapsed_before + (time.perf_counter() - total_start)
    if best_state is not None:
        pcn.load_state_dict(best_state["pcn"])
    final_cfg = make_train_config({**cfg, "epochs": 1}, callback=None)
    test_res = test_pcn(pcn, feat_test_loader, final_cfg)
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
            "shared_search_features": True,
            "best_epoch": best_epoch,
            "evaluated_test_acc_best_weights": float(test_res.get("accuracy", best_test_acc)),
            "lr_learn": cfg.get("lr_learn"),
            "T_learn": cfg.get("T_learn"),
        },
    )
    save_json(metrics, run_dir / "metrics.json")
    torch.save({"pcn": pcn.state_dict(), "encoder": encoder.state_dict()}, run_dir / "model.pt")
    write_status(
        run_dir,
        status=STATUS_COMPLETED,
        last_epoch=history_rows[-1]["epoch"] if history_rows else 0,
        target_epochs=epochs,
        extra={
            "method": "pcn_cnn",
            "run_id": run_id,
            "best_test_acc": metrics["best_test_acc"],
            "lr_learn": cfg.get("lr_learn"),
            "T_learn": cfg.get("T_learn"),
        },
    )
    ckpt_path = run_dir / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt_path.unlink()
    return {"metrics": metrics, "history": history_rows}


def _write_search_outputs(
    search_dir: Path,
    results: list[dict[str, Any]],
    cfg: dict[str, Any],
    warmup_info: dict[str, Any],
) -> None:
    save_json(
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "config": {
                "epochs": cfg.get("epochs"),
                "T_infer": cfg.get("T_infer"),
                "search": cfg.get("search"),
            },
            "cnn_warmup": warmup_info,
            "results": results,
            "best": results[0] if results else None,
        },
        search_dir / "search_summary.json",
    )

    csv_path = search_dir / "search_results.csv"
    fields = [
        "trial",
        "lr_learn",
        "T_learn",
        "best_test_acc",
        "best_epoch",
        "mean_epoch_time_sec",
        "run_id",
        "skipped",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    lines = [
        "# PCN-CNN hyperparameter search summary",
        "",
        f"- T_infer: `{cfg.get('T_infer')}`",
        f"- epochs / trial: `{cfg.get('epochs')}`",
        f"- grid: `lr_learn={cfg.get('search', {}).get('lr_learn')}`, "
        f"`T_learn={cfg.get('search', {}).get('T_learn')}`",
        f"- CNN warmup best test: `{warmup_info.get('best_test_acc')}`",
        "",
        "| rank | lr_learn | T_learn | best_test_acc | best_epoch | run_id |",
        "|------|----------|---------|---------------|------------|--------|",
    ]
    for i, row in enumerate(results, start=1):
        lines.append(
            f"| {i} | {row.get('lr_learn')} | {row.get('T_learn')} | "
            f"{row.get('best_test_acc')} | {row.get('best_epoch')} | `{row.get('run_id')}` |"
        )
    if results:
        best = results[0]
        lines.extend(
            [
                "",
                "## Best trial",
                "",
                f"- lr_learn = **{best.get('lr_learn')}**",
                f"- T_learn = **{best.get('T_learn')}**",
                f"- best_test_acc = **{best.get('best_test_acc')}**",
                "",
                "Longer retrain example:",
                "",
                "```bash",
                "python scripts/run_pcn_cnn.py --config configs/cloud_pcn_cnn.yaml "
                f"--device cuda --lr-learn {best.get('lr_learn')} "
                f"--T-learn {best.get('T_learn')} --epochs 16",
                "```",
                "",
            ]
        )
    (search_dir / "search_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
