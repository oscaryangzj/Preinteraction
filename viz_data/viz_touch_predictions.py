"""在屏幕坐标系中绘制模型分类正确与错误的真实触点。"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


CORRECT_COLOR = "#006400"
INCORRECT_COLOR = "#d62728"


def plot_touch_predictions(
    anchors, y_true, probabilities, threshold, sensor, path, title
):
    """按测试结果着色真实 touch-down 坐标并保存图片。"""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(anchors) != len(y_true) or len(y_true) != len(probabilities):
        raise ValueError("touch anchors、真实标签和预测概率数量必须一致")

    predicted = probabilities >= threshold
    correct = predicted == y_true
    x = np.asarray([anchor.touch_x for anchor in anchors], dtype=float)
    y = np.asarray([anchor.touch_y for anchor in anchors], dtype=float)
    correct_count = int(correct.sum())
    incorrect_count = int((~correct).sum())

    fig, ax = plt.subplots(figsize=(6.5, 9))
    left = sensor.screen_width * (1 - sensor.target_col)
    top = sensor.screen_height * (1 - sensor.target_row)
    ax.add_patch(Rectangle(
        (left, top),
        sensor.screen_width * sensor.target_col,
        sensor.screen_height * sensor.target_row,
        facecolor="none",
        edgecolor="cyan",
        linewidth=2,
        zorder=0,
    ))
    ax.scatter(
        x[correct], y[correct], s=34, alpha=.75, color=CORRECT_COLOR,
        label=f"Correct: {correct_count}", zorder=2,
    )
    ax.scatter(
        x[~correct], y[~correct], s=42, alpha=.9, color=INCORRECT_COLOR,
        label=f"Incorrect: {incorrect_count}", zorder=3,
    )
    ax.set(
        xlim=(0, sensor.screen_width),
        ylim=(sensor.screen_height, 0),
        xlabel="touch_x (px)",
        ylabel="touch_y (px)",
        title=f"{title}\nthreshold={threshold:.4f}, total={len(y_true)}",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.2)
    ax.legend(loc="upper right")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return correct_count, incorrect_count
