#!/usr/bin/env python3
"""加载数据，训练单模态消融与双路 CRNN 后融合模型。"""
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
from src.dataset import make_horizon_data
from src.evaluation import save_metrics
from src.models import NAMES
from src.train import run_experiment
from viz_data.viz import plot_result
from viz_data.viz_compare import plot_comparison


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--models", nargs="+", choices=NAMES)
    parser.add_argument("--horizons", nargs="+", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    models = args.models or cfg.models.names
    horizons = args.horizons or cfg.data.horizons_ms
    unknown = set(horizons) - set(cfg.data.horizons_ms)
    if unknown:
        raise ValueError(f"config 中没有 horizon: {sorted(unknown)}")

    subjects = tuple(dict.fromkeys((*cfg.data.split.train, *cfg.data.split.val, *cfg.data.split.test)))
    sessions = load_subjects(cfg.data_dir, subjects, cfg.sensor, cfg.data.csv_name)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for horizon in horizons:
        data = make_horizon_data(sessions, horizon, cfg)
        counts = " ".join(f"{k}={len(v)}" for k, v in data.items())
        print(f"h={horizon}: {counts}")
        for name in models:
            seed = cfg.project.seed + int(horizon) + 1000 * NAMES.index(name)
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

    save_metrics(rows, cfg.output_dir / "metrics.csv")
    plot_comparison(rows, cfg.output_dir / "figures" / "comparison.png")


if __name__ == "__main__":
    main()
