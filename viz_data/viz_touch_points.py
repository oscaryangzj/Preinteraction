"""绘制 CSV 中所有真实 touch-down 落点及右下目标区域统计。"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/preinteraction-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

from src.config import load_config


REQUIRED_COLUMNS = {"event_type", "touch_phase", "touch_x", "touch_y"}


def load_touch_downs(csv_path, sensor):
    """读取并校验全部真实 touch-down 坐标，不执行时间间隔过滤。"""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path, low_memory=False)
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"{path} 缺少 touch 列: {missing}")

    event_type = frame["event_type"].astype(str).str.lower().str.strip()
    phase = frame["touch_phase"].astype(str).str.lower().str.strip()
    touches = frame.loc[(event_type == "touch") & (phase == "down"), ["touch_x", "touch_y"]].copy()
    if touches.empty:
        raise ValueError(f"{path} 中没有 touch/down 事件")

    touches["touch_x"] = pd.to_numeric(touches["touch_x"], errors="coerce")
    touches["touch_y"] = pd.to_numeric(touches["touch_y"], errors="coerce")
    valid = (
        touches[["touch_x", "touch_y"]].notna().all(axis=1)
        & touches["touch_x"].between(0, sensor.screen_width)
        & touches["touch_y"].between(0, sensor.screen_height)
    )
    if not valid.all():
        raise ValueError(f"{path} 有 {int((~valid).sum())} 个 touch/down 坐标缺失或超出屏幕范围")
    return touches.reset_index(drop=True)


def classify_touch_downs(touches, sensor):
    """按配置中的右侧、底部比例给每个落点分类。"""
    left = sensor.screen_width * (1 - sensor.target_col)
    top = sensor.screen_height * (1 - sensor.target_row)
    return (touches["touch_x"] >= left) & (touches["touch_y"] >= top)


def plot_touch_downs(touches, sensor, output, title=None):
    """把真实落点绘制到与屏幕同坐标系的平面并保存。"""
    output = Path(output)
    is_target = classify_touch_downs(touches, sensor)
    target_count = int(is_target.sum())
    other_count = int((~is_target).sum())

    fig, ax = plt.subplots(figsize=(6.5, 9))
    ax.add_patch(Rectangle(
        (sensor.screen_width * (1 - sensor.target_col),
         sensor.screen_height * (1 - sensor.target_row)),
        sensor.screen_width * sensor.target_col,
        sensor.screen_height * sensor.target_row,
        facecolor="tab:green",
        edgecolor="tab:green",
        alpha=.12,
        linewidth=2,
        zorder=0,
    ))
    ax.scatter(
        touches.loc[~is_target, "touch_x"],
        touches.loc[~is_target, "touch_y"],
        s=24,
        alpha=.65,
        color="tab:blue",
        label=f"Other: {other_count}",
    )
    ax.scatter(
        touches.loc[is_target, "touch_x"],
        touches.loc[is_target, "touch_y"],
        s=30,
        alpha=.8,
        color="tab:red",
        label=f"Right-bottom: {target_count}",
    )
    ax.set(
        xlim=(0, sensor.screen_width),
        ylim=(sensor.screen_height, 0),
        xlabel="touch_x (px)",
        ylabel="touch_y (px)",
        title=title or f"Touch-down points (total: {len(touches)})",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.2)
    ax.legend(loc="upper right")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return target_count, other_count


def main():
    parser = argparse.ArgumentParser(description="绘制 CSV 中所有真实 touch-down 落点")
    parser.add_argument("csv", help="fused_native_events.csv 路径")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    parser.add_argument("--output", default="touch_down_points.png", help="输出图片路径")
    args = parser.parse_args()

    sensor = load_config(args.config).sensor
    touches = load_touch_downs(args.csv, sensor)
    target_count, other_count = plot_touch_downs(
        touches,
        sensor,
        args.output,
        title=f"Touch-down points: {Path(args.csv).parent.name} (total: {len(touches)})",
    )
    print(f"touch_down total={len(touches)}, right_bottom={target_count}, other={other_count}")
    print(f"saved: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
