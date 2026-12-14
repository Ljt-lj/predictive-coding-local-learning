#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pc_mnist.checkpoint import is_run_complete
from pc_mnist.data import build_mnist_loaders
from pc_mnist.train_pcn_cnn import train_pcn_cnn_experiment
from pc_mnist.utils import (
    describe_device,
    load_config,
    make_run_id,
    prepare_run_dir,
    project_root,
    resolve_device,
    save_config,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train small-CNN + PCN on MNIST")
    p.add_argument("--config", default="configs/pcn_cnn.yaml")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--T-infer", type=int, default=None)
    p.add_argument("--T-infer-test", type=int, default=None)
    p.add_argument("--T-learn", type=int, default=None)
    p.add_argument("--lr-learn", type=float, default=None)
    p.add_argument("--lr-infer", type=float, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--train-subset", type=int, default=None)
    p.add_argument("--test-subset", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--run-dir", default=None, help="Resume from this run directory")
    p.add_argument("--resume", action="store_true", help="Resume if --run-dir set")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "T_infer": args.T_infer,
        "T_infer_test": args.T_infer_test,
        "T_learn": args.T_learn,
        "lr_learn": args.lr_learn,
        "lr_infer": args.lr_infer,
        "train_subset": args.train_subset,
        "test_subset": args.test_subset,
        "seed": args.seed,
    }
    cfg = load_config(args.config, overrides)
    cfg["method"] = "pcn_cnn"
    cfg.setdefault("activation", "tanh")
    cfg.setdefault("input_scale", "bipolar")
    cfg.setdefault("layout", "image")

    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(args.device)

    data_dir = cfg.get("data_dir", "data")
    if not Path(data_dir).is_absolute():
        data_dir = project_root() / data_dir

    train_loader, test_loader = build_mnist_loaders(
        data_dir=data_dir,
        batch_size=int(cfg.get("batch_size", 128)),
        num_workers=int(cfg.get("num_workers", 0)),
        train_subset=cfg.get("train_subset"),
        test_subset=cfg.get("test_subset"),
        input_scale=str(cfg.get("input_scale", "bipolar")),
        layout="image",
    )

    resume = False
    if args.run_dir:
        run_dir = Path(args.run_dir)
        if not run_dir.is_absolute():
            run_dir = project_root() / run_dir
        run_id = run_dir.name
        resume = True
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        tag = f"lr{cfg.get('lr_learn')}_tl{cfg.get('T_learn')}"
        run_id = make_run_id(
            str(cfg.get("run_prefix", "pcn_cnn")),
            {"tag": tag, "T_infer": cfg.get("T_infer")},
        )
        run_dir = prepare_run_dir(cfg.get("runs_dir", "runs"), run_id)

    save_config(cfg, run_dir)
    if resume and is_run_complete(run_dir):
        print(f"Run already complete: {run_dir}")
        return

    print(describe_device(device))
    print(
        f"PCN-CNN T_infer={cfg.get('T_infer')} lr_learn={cfg.get('lr_learn')} "
        f"T_learn={cfg.get('T_learn')}"
    )
    print(f"Run dir: {run_dir} (resume={resume})")
    result = train_pcn_cnn_experiment(
        train_loader,
        test_loader,
        cfg,
        device,
        run_dir,
        run_id,
        resume=resume,
    )
    print(f"Done. best_test_acc={result['metrics']['best_test_acc']:.4f}")


if __name__ == "__main__":
    main()
