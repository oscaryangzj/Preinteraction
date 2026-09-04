#!/usr/bin/env python3
"""加载数据，训练单模态消融与双路 CRNN 后融合模型。"""
import argparse
import os
import random
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/preinteraction-matplotlib")

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")

from src.config import load_config
from src.data_loader import load_subjects
from src.dataset import (
    build_touch_anchors,
    make_horizon_data,
    save_touch_split,
    split_touch_anchors,
)
from src.evaluation import save_metrics
from src.models import NAMES
from src.train import run_experiment
from viz_data.viz import plot_result
from viz_data.viz_compare import plot_comparison
from viz_data.viz_touch_predictions import plot_touch_predictions


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--models", nargs="+", choices=NAMES)
    parser.add_argument("--horizons", nargs="+", type=int)
    parser.add_argument("--tasks", nargs="+", choices=("horizontal", "vertical"))
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    models = args.models or cfg.models.names
    horizons = args.horizons or cfg.data.horizons_ms
    tasks = args.tasks or cfg.data.tasks
    unknown = set(horizons) - set(cfg.data.horizons_ms)
    if unknown:
        raise ValueError(f"config 中没有 horizon: {sorted(unknown)}")

    sessions = load_subjects(cfg.data_dir, cfg.data.subjects, cfg.sensor, cfg.data.csv_name)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    cfg.output_dir = Path("runs") / "E001" / run_id
    cfg.output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(cfg.path, cfg.output_dir / "config.yaml")
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    (cfg.output_dir / "git.txt").write_text(commit + "\n", encoding="utf-8")
    anchors = build_touch_anchors(sessions, cfg)
    touch_splits = split_touch_anchors(anchors, cfg)
    save_touch_split(touch_splits, cfg.output_dir / "split.csv")
    split_counts = " ".join(f"{name}={len(items)}" for name, items in touch_splits.items())
    print(f"valid touch-downs={len(anchors)}: {split_counts}")

    rows = []
    for task_index, task in enumerate(tasks):
        for horizon in horizons:
            data = make_horizon_data(touch_splits, horizon, cfg, task)
            counts = " ".join(f"{k}={len(v)}" for k, v in data.items())
            print(f"task={task} h={horizon}: {counts}")
            for name in models:
                seed = cfg.project.seed + int(horizon) + 100 * task_index + 1000 * NAMES.index(name)
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                print(f"  {name}")
                row, probabilities = run_experiment(name, horizon, data, cfg)
                rows.append(row)
                print(
                    f"    Acc={row['accuracy']:.3f} BalAcc={row['balanced_accuracy']:.3f} "
                    f"P={row['precision']:.3f} R={row['recall']:.3f} "
                    f"F1={row['f1']:.3f} PR-AUC={row['pr_auc']:.3f} "
                    f"p95={row['latency_p95_ms']:.3f}ms"
                )
                plot_result(
                    data["test"].y, probabilities, row["threshold"],
                    cfg.output_dir / "figures" / f"{task}_{name}_h{horizon}.png",
                    f"{task}, {name}, h={horizon} ms",
                )
                plot_touch_predictions(
                    touch_splits["test"], data["test"].y, probabilities,
                    row["threshold"], cfg.sensor,
                    cfg.output_dir / "figures" / f"{task}_{name}_h{horizon}_touch_predictions.png",
                    f"{task}, {name}, h={horizon} ms: touch classification",
                )

    save_metrics(rows, cfg.output_dir / "metrics.csv")
    plot_comparison(rows, cfg.output_dir / "figures" / "comparison.png")


if __name__ == "__main__":
    main()
