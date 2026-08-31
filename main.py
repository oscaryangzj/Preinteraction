#!/usr/bin/env python3
"""加载数据，训练单模态、边缘拼接、后融合与 time-surface 残差模型。"""
import argparse
import os
import random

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
from src.models import NAMES, TIME_SURFACE_NAME
from src.train import run_experiment
from viz_data.viz import plot_result
from viz_data.viz_compare import plot_comparison
from viz_data.viz_touch_predictions import plot_touch_predictions


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--models", nargs="+", choices=NAMES)
    parser.add_argument("--horizons", nargs="+", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    models = list(args.models or cfg.models.names)
    if TIME_SURFACE_NAME in models:
        if "b1_imu" in models:
            models.remove("b1_imu")
        models.insert(0, "b1_imu")
    horizons = args.horizons or cfg.data.horizons_ms
    unknown = set(horizons) - set(cfg.data.horizons_ms)
    if unknown:
        raise ValueError(f"config 中没有 horizon: {sorted(unknown)}")

    sessions = load_subjects(cfg.data_dir, cfg.data.subjects, cfg.sensor, cfg.data.csv_name)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    anchors = build_touch_anchors(sessions, cfg)
    touch_splits = split_touch_anchors(anchors, cfg)
    save_touch_split(touch_splits, cfg.output_dir / "touch_split.csv")
    split_counts = " ".join(f"{name}={len(items)}" for name, items in touch_splits.items())
    print(f"valid touch-downs={len(anchors)}: {split_counts}")

    rows = []
    for horizon in horizons:
        data = make_horizon_data(touch_splits, horizon, cfg)
        counts = " ".join(f"{k}={len(v)}" for k, v in data.items())
        print(f"h={horizon}: {counts}")
        for name in models:
            # last 与 last+tail 使用相同初始化，尽量只比较 readout 的差异。
            seed_name = "b3_edge_concat_last" if name == "b3_edge_concat_last_tail" else name
            seed = cfg.project.seed + int(horizon) + 1000 * NAMES.index(seed_name)
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            print(f"  {name}")
            row, probabilities = run_experiment(name, horizon, data, cfg)
            rows.append(row)
            print(
                f"    P={row['precision']:.3f} R={row['recall']:.3f} "
                f"F1={row['f1']:.3f} PR-AUC={row['pr_auc']:.3f} "
                f"p95={row['latency_p95_ms']:.3f}ms"
            )
            plot_result(
                data["test"].y, probabilities, row["threshold"],
                cfg.output_dir / "figures" / f"{name}_h{horizon}.png",
                f"{name}, h={horizon} ms",
            )
            plot_touch_predictions(
                touch_splits["test"], data["test"].y, probabilities,
                row["threshold"], cfg.sensor,
                cfg.output_dir / "figures" / f"{name}_h{horizon}_touch_predictions.png",
                f"{name}, h={horizon} ms: touch classification",
            )

    save_metrics(rows, cfg.output_dir / "metrics.csv")
    plot_comparison(rows, cfg.output_dir / "figures" / "comparison.png")


if __name__ == "__main__":
    main()
