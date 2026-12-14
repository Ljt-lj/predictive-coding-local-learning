#!/usr/bin/env python
"""Small lr_learn x lr_infer search for deeper end-to-end MLP-PCN (no CNN/BP front-end)."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pc_mnist.checkpoint import is_run_complete, is_run_resumable
from pc_mnist.data import build_mnist_loaders
from pc_mnist.train_pcn import train_pcn_experiment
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
    p = argparse.ArgumentParser(description="Search deeper pure MLP-PCN hyperparams")
    p.add_argument("--config", default="configs/pcn_deep_search.yaml")
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--train-subset", type=int, default=None)
    p.add_argument("--test-subset", type=int, default=None)
    p.add_argument("--max-trials", type=int, default=None)
    p.add_argument(
        "--skip-complete",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip trials that already have metrics.json (default: on)",
    )
    return p.parse_args()


def _tag(lr_learn: float, lr_infer: float) -> str:
    def fmt(x: float) -> str:
        return str(x).replace(".", "p")

    return f"ll{fmt(lr_learn)}_li{fmt(lr_infer)}"


def _stable_run_id(tag: str, t_infer: Any, train_subset: Any = None) -> str:
    parts = ["pcn_deep", tag, f"t{t_infer}"]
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
    ll_list = list(search.get("lr_learn", [0.003]))
    li_list = list(search.get("lr_infer", [0.02]))
    trials = list(itertools.product(ll_list, li_list))
    if args.max_trials is not None:
        trials = trials[: max(0, int(args.max_trials))]

    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(args.device)
    print(describe_device(device))
    print(
        f"Deep PCN search: hidden={cfg.get('hidden')} "
        f"lr_learn={ll_list} lr_infer={li_list} -> {len(trials)} trials"
    )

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
        layout="flat",
    )

    search_id = make_run_id(str(cfg.get("run_prefix", "pcn_deep_search")))
    search_dir = prepare_run_dir(cfg.get("runs_dir", "runs"), search_id)
    save_config(cfg, search_dir)
    print(f"Search root: {search_dir}")

    results: list[dict[str, Any]] = []
    for i, (lr_learn, lr_infer) in enumerate(trials, start=1):
        tag = _tag(float(lr_learn), float(lr_infer))
        trial_cfg = dict(cfg)
        trial_cfg["method"] = "pcn"
        trial_cfg["lr_learn"] = float(lr_learn)
        trial_cfg["lr_infer"] = float(lr_infer)
        trial_cfg.pop("lr_learn_schedule", None)
        trial_cfg.pop("search", None)
        trial_cfg["run_prefix"] = f"pcn_deep_{tag}"

        run_id = _stable_run_id(tag, trial_cfg.get("T_infer"), trial_cfg.get("train_subset"))
        run_dir = prepare_run_dir(cfg.get("runs_dir", "runs"), run_id)
        metrics_path = run_dir / "metrics.json"

        print(
            f"\n=== Trial {i}/{len(trials)}: lr_learn={lr_learn} lr_infer={lr_infer} ==="
        )
        print(f"Run dir: {run_dir}")

        if args.skip_complete and metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as f:
                metrics = json.load(f)
            row = {
                "trial": i,
                "lr_learn": float(lr_learn),
                "lr_infer": float(lr_infer),
                "best_test_acc": metrics.get("best_test_acc"),
                "best_epoch": metrics.get("best_epoch"),
                "mean_epoch_time_sec": metrics.get("mean_epoch_time_sec"),
                "run_id": run_id,
                "skipped": True,
            }
            results.append(row)
            print(f"Skip complete: best_test_acc={row['best_test_acc']}")
            _write_outputs(search_dir, results, cfg)
            continue

        save_config(trial_cfg, run_dir)
        resume = is_run_resumable(run_dir)
        result = train_pcn_experiment(
            train_loader,
            test_loader,
            trial_cfg,
            device,
            run_dir,
            run_id,
            resume=resume,
        )
        metrics = result["metrics"]
        row = {
            "trial": i,
            "lr_learn": float(lr_learn),
            "lr_infer": float(lr_infer),
            "best_test_acc": metrics.get("best_test_acc"),
            "best_epoch": metrics.get("best_epoch"),
            "mean_epoch_time_sec": metrics.get("mean_epoch_time_sec"),
            "run_id": run_id,
            "skipped": False,
        }
        results.append(row)
        print(f"Trial done. best_test_acc={row['best_test_acc']:.4f}")
        _write_outputs(search_dir, results, cfg)

    results_sorted = sorted(
        results, key=lambda r: float(r["best_test_acc"] or -1.0), reverse=True
    )
    _write_outputs(search_dir, results_sorted, cfg)
    best = results_sorted[0] if results_sorted else None
    if best:
        print("\n===== Deep PCN search complete =====")
        print(
            f"Best: lr_learn={best['lr_learn']} lr_infer={best['lr_infer']} "
            f"best_test_acc={best['best_test_acc']:.4f}"
        )
        print(f"Summary: {search_dir / 'search_summary.md'}")
        print(
            "Longer retrain:\n"
            f"  python scripts/run_pcn.py --config configs/pcn_deep.yaml "
            f"--lr-learn {best['lr_learn']} --lr-infer {best['lr_infer']} --epochs 20"
        )


def _write_outputs(
    search_dir: Path, results: list[dict[str, Any]], cfg: dict[str, Any]
) -> None:
    save_json(
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "hidden": cfg.get("hidden"),
            "T_infer": cfg.get("T_infer"),
            "epochs": cfg.get("epochs"),
            "search": cfg.get("search"),
            "results": results,
            "best": results[0] if results else None,
        },
        search_dir / "search_summary.json",
    )
    fields = [
        "trial",
        "lr_learn",
        "lr_infer",
        "best_test_acc",
        "best_epoch",
        "mean_epoch_time_sec",
        "run_id",
        "skipped",
    ]
    with (search_dir / "search_results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    lines = [
        "# Deeper pure MLP-PCN search summary",
        "",
        f"- hidden: `{cfg.get('hidden')}`",
        f"- T_infer: `{cfg.get('T_infer')}`",
        f"- epochs / trial: `{cfg.get('epochs')}`",
        f"- grid: `{cfg.get('search')}`",
        "",
        "| rank | lr_learn | lr_infer | best_test_acc | best_epoch | run_id |",
        "|------|----------|----------|---------------|------------|--------|",
    ]
    for i, row in enumerate(results, start=1):
        lines.append(
            f"| {i} | {row.get('lr_learn')} | {row.get('lr_infer')} | "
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
                f"- lr_infer = **{best.get('lr_infer')}**",
                f"- best_test_acc = **{best.get('best_test_acc')}**",
                "",
                "```bash",
                "python scripts/run_pcn.py --config configs/pcn_deep.yaml "
                f"--lr-learn {best.get('lr_learn')} --lr-infer {best.get('lr_infer')} --epochs 20",
                "```",
                "",
            ]
        )
    (search_dir / "search_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
