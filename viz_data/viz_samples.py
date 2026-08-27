"""交互查看模型裁剪出的每个 IMU+TPD 样本及其中每一帧。"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/preinteraction-matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button

from src.config import load_config
from src.data_loader import load_subject
from src.dataset import build_samples, build_touch_anchors


class SampleBrowser:
    """用方向键或按钮逐样本、逐帧浏览未归一化的模型输入。"""

    def __init__(self, samples, cfg, horizon_ms, sample_index=0, frame_index=0):
        if len(samples) == 0:
            raise ValueError("没有可视化样本，请检查 touch/down、500ms 间隔和数据范围")
        self.samples = samples
        self.cfg = cfg
        self.horizon_ms = horizon_ms
        self.sample_index = int(np.clip(sample_index, 0, len(samples) - 1))
        self.frame_index = int(np.clip(frame_index, 0, cfg.data.window_frames - 1))

        self.fig = plt.figure(figsize=(12, 8))
        grid = self.fig.add_gridspec(2, 2, left=.07, right=.97, bottom=.15, top=.91, hspace=.34)
        self.tpd_ax = self.fig.add_subplot(grid[:, 0])
        self.acc_ax = self.fig.add_subplot(grid[0, 1])
        self.gyro_ax = self.fig.add_subplot(grid[1, 1])
        self._add_buttons()
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.draw()

    def _add_buttons(self):
        specs = (
            ("Prev sample", .24, lambda _: self.move_sample(-1)),
            ("Prev frame", .38, lambda _: self.move_frame(-1)),
            ("Next frame", .52, lambda _: self.move_frame(1)),
            ("Next sample", .66, lambda _: self.move_sample(1)),
        )
        self.buttons = []
        for label, left, callback in specs:
            button = Button(self.fig.add_axes([left, .045, .12, .055]), label)
            button.on_clicked(callback)
            self.buttons.append(button)

    def _on_key(self, event):
        if event.key in ("left", "a"):
            self.move_frame(-1)
        elif event.key in ("right", "d"):
            self.move_frame(1)
        elif event.key in ("up", "p"):
            self.move_sample(-1)
        elif event.key in ("down", "n"):
            self.move_sample(1)

    def move_frame(self, step):
        frames = self.cfg.data.window_frames
        target = self.frame_index + step
        if target < 0 and self.sample_index > 0:
            self.sample_index -= 1; target = frames - 1
        elif target >= frames and self.sample_index < len(self.samples) - 1:
            self.sample_index += 1; target = 0
        self.frame_index = int(np.clip(target, 0, frames - 1))
        self.draw()

    def move_sample(self, step):
        self.sample_index = int(np.clip(self.sample_index + step, 0, len(self.samples) - 1))
        self.frame_index = 0
        self.draw()

    def draw(self):
        sensor, data = self.cfg.sensor, self.cfg.data
        imu = self.samples.imu[self.sample_index]
        tpd = self.samples.tpd[self.sample_index]
        label = int(self.samples.y[self.sample_index])
        relative_ms = (np.arange(data.window_frames) - data.window_frames + 1) * 1000 / data.sample_rate_hz

        self.tpd_ax.clear()
        frame = tpd[self.frame_index].reshape(sensor.tpd_rows, sensor.tpd_cols)
        vmax = max(float(tpd.max()), 1.0)
        self.tpd_ax.imshow(frame, cmap="magma", origin="upper", vmin=0, vmax=vmax, aspect="auto")
        left = sensor.tpd_cols * (1 - sensor.target_col) - .5
        top = sensor.tpd_rows * (1 - sensor.target_row) - .5
        self.tpd_ax.add_patch(Rectangle(
            (left, top), sensor.tpd_cols * sensor.target_col, sensor.tpd_rows * sensor.target_row,
            fill=False, edgecolor="cyan", linewidth=2,
        ))
        self.tpd_ax.set(
            title=f"TPD frame {self.frame_index + 1}/{data.window_frames}\n"
                  f"relative time = {relative_ms[self.frame_index]:.1f} ms",
            xlabel="TPD column", ylabel="TPD row",
        )

        self._draw_imu(self.acc_ax, relative_ms, imu[:, :3], "Accelerometer", "acc")
        self._draw_imu(self.gyro_ax, relative_ms, imu[:, 3:], "Gyroscope", "gyro")
        target = "right-bottom" if label else "other"
        self.fig.suptitle(
            f"Sample {self.sample_index + 1}/{len(self.samples)} | label={label} ({target}) | "
            f"horizon={self.horizon_ms} ms"
        )
        self.fig.canvas.draw_idle()

    def _draw_imu(self, ax, time_ms, values, title, ylabel):
        ax.clear()
        for axis, color in zip(range(3), ("tab:red", "tab:green", "tab:blue")):
            ax.plot(time_ms, values[:, axis], marker=".", color=color, label="xyz"[axis])
        ax.axvline(time_ms[self.frame_index], color="black", linestyle="--", linewidth=1)
        ax.set(title=title, xlabel="Time relative to endpoint (ms)", ylabel=ylabel)
        ax.grid(alpha=.25); ax.legend(loc="best")

    def show(self):
        plt.show()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, dpi=140)


def main():
    parser = argparse.ArgumentParser(description="逐样本、逐帧查看裁剪后的 TPD 与 IMU")
    parser.add_argument("csv", help="某个被试的 fused_native_events.csv")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--subject", help="被试编号；默认使用 CSV 父目录名")
    parser.add_argument("--session", help="只查看指定 session；可用 collection_run_id::session_id")
    parser.add_argument("--horizon", type=int, help="默认使用 config 中第一个 horizon")
    parser.add_argument("--sample", type=int, default=0, help="初始样本下标，从0开始")
    parser.add_argument("--frame", type=int, default=0, help="初始帧下标，从0开始")
    parser.add_argument("--output", help="保存初始画面而不启动交互窗口")
    args = parser.parse_args()

    cfg = load_config(args.config)
    horizon = args.horizon or cfg.data.horizons_ms[0]
    if horizon not in cfg.data.horizons_ms:
        raise ValueError(f"config 中没有 horizon={horizon}")
    subject = args.subject or Path(args.csv).parent.name
    sessions = load_subject(args.csv, subject, cfg.sensor)
    if args.session:
        sessions = [session for session in sessions if session.session == args.session]
    if not sessions:
        raise ValueError("CSV 中没有满足条件且同时包含 acc、gyro、TPD 的 session")

    anchors = build_touch_anchors(sessions, cfg)
    samples = build_samples(anchors, horizon, cfg)
    browser = SampleBrowser(samples, cfg, horizon, args.sample, args.frame)
    if args.output:
        browser.save(args.output)
    else:
        browser.show()


if __name__ == "__main__":
    main()
