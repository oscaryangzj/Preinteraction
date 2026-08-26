"""按 sensor 配置查看连续多帧 TPD；应用配置噪声阈值，不计算质心。"""
import argparse
import math
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/preinteraction-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.data_loader import tpd_columns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--output", default="tpd_sequence.png")
    args = parser.parse_args()
    sensor = load_config(args.config).sensor

    df = pd.read_csv(args.csv, low_memory=False)
    df = df[df.event_type == "tpd"].iloc[args.start:args.start + args.frames]
    if df.empty:
        raise ValueError("所选范围没有 TPD 帧")
    grids = df[tpd_columns(sensor)].to_numpy(float)
    grids = grids.reshape(-1, sensor.tpd_rows, sensor.tpd_cols)
    grids = np.where(grids > sensor.tpd_noise, grids, 0)
    vmax = max(float(grids.max()), 1.0)

    cols, rows = min(3, len(grids)), math.ceil(len(grids) / 3)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 4.5 * rows), squeeze=False)
    for ax, grid, timestamp in zip(axes.flat, grids, df.source_timestamp_ms):
        image = ax.imshow(grid, cmap="magma", origin="upper", vmin=0, vmax=vmax)
        ax.set_title(f"t={timestamp:.1f} ms"); fig.colorbar(image, ax=ax, shrink=.7)
    for ax in axes.flat[len(grids):]: ax.axis("off")
    fig.tight_layout(); fig.savefig(args.output, dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
