"""交互查看模型裁剪出的每个 IMU+TPD 样本及其中每一帧。"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/preinteraction-matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button

from src.config import load_config
from src.data_loader import load_subject
from src.dataset import build_samples, build_touch_anchors
from src.imu_utils import align_times

TPD_CMAP = LinearSegmentedColormap.from_list(
    "tpd-blue-yellow",
    ("#1455a0", "#2d8fc2", "#72c6c6", "#d9df67", "#ffe52b"),
    N=256,
).with_extremes(bad="#1455a0", over="#ffe52b")
TPD_COLOR_MAX = 150.0


def tpd_geometry(sensor):
    """返回以屏幕像素为坐标的 TPD 网格边界和单元中心。"""
    x_edges = np.linspace(0, sensor.screen_width, sensor.tpd_cols + 1)
    y_edges = np.linspace(0, sensor.screen_height, sensor.tpd_rows + 1)
    return (
        x_edges,
        y_edges,
        (x_edges[:-1] + x_edges[1:]) / 2,
        (y_edges[:-1] + y_edges[1:]) / 2,
    )


class SampleBrowser:
    """逐帧浏览模型输入，并继续显示到真实 touch-down。"""

    def __init__(self, samples, anchors, cfg, horizon_ms, sample_index=0, frame_index=0):
        if len(samples) == 0:
            raise ValueError("没有可视化样本，请检查 touch/down、500ms 间隔和数据范围")
        if len(samples) != len(anchors):
            raise ValueError("samples 与 touch anchors 数量不一致")
        self.samples = samples
        self.anchors = anchors
        self.cfg = cfg
        self.horizon_ms = horizon_ms
        self.sample_index = int(np.clip(sample_index, 0, len(samples) - 1))
        self._display_cache = {}
        self.frame_index = int(np.clip(frame_index, 0, self._frame_count() - 1))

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
        target = self.frame_index + step
        if target < 0 and self.sample_index > 0:
            self.sample_index -= 1
            target = self._frame_count() - 1
        elif target >= self._frame_count() and self.sample_index < len(self.samples) - 1:
            self.sample_index += 1; target = 0
        self.frame_index = int(np.clip(target, 0, self._frame_count() - 1))
        self.draw()

    def move_sample(self, step):
        self.sample_index = int(np.clip(self.sample_index + step, 0, len(self.samples) - 1))
        self.frame_index = 0
        self.draw()

    def _display_window(self):
        if self.sample_index in self._display_cache:
            return self._display_cache[self.sample_index]
        data = self.cfg.data
        anchor = self.anchors[self.sample_index]
        step = 1000.0 / data.sample_rate_hz
        endpoint_ms = anchor.down_ms - self.horizon_ms
        input_grid = endpoint_ms - np.arange(data.window_frames - 1, -1, -1) * step
        lookahead = np.arange(endpoint_ms + step, anchor.down_ms, step)
        lookahead = lookahead[lookahead < anchor.down_ms - 1e-6]
        grid = np.r_[input_grid, lookahead, anchor.down_ms]
        window = align_times(anchor.session, grid, self.cfg, apply_tpd_noise=False)
        if window is None:
            raise ValueError(f"无法把可视化序列延伸到 touch-down: {anchor.touch_id}")
        self._display_cache[self.sample_index] = window
        return window

    def _frame_count(self):
        return len(self._display_window().time_ms)

    def draw(self):
        sensor, data = self.cfg.sensor, self.cfg.data
        anchor = self.anchors[self.sample_index]
        display = self._display_window()
        imu, tpd = display.imu, display.tpd
        label = int(self.samples.y[self.sample_index])
        relative_ms = display.time_ms - anchor.down_ms
        is_touch_frame = self.frame_index == len(relative_ms) - 1
        if self.frame_index < data.window_frames:
            frame_role = "MODEL INPUT"
        elif is_touch_frame:
            frame_role = "TOUCH DOWN"
        else:
            frame_role = "LOOKAHEAD (visualization only)"

        self.tpd_ax.clear()
        frame = tpd[self.frame_index].reshape(sensor.tpd_rows, sensor.tpd_cols)
        x_edges, y_edges, x_centers, y_centers = tpd_geometry(sensor)
        self.tpd_ax.imshow(
            frame, cmap=TPD_CMAP, origin="upper",
            vmin=-TPD_COLOR_MAX, vmax=TPD_COLOR_MAX,
            interpolation="nearest", aspect="equal",
            extent=(x_edges[0], x_edges[-1], y_edges[-1], y_edges[0]),
        )
        norm = Normalize(-TPD_COLOR_MAX, TPD_COLOR_MAX)
        for row in range(sensor.tpd_rows):
            for col in range(sensor.tpd_cols):
                value = float(frame[row, col])
                red, green, blue, _ = TPD_CMAP(norm(value))
                luminance = .299 * red + .587 * green + .114 * blue
                self.tpd_ax.text(
                    x_centers[col], y_centers[row], f"{value:.0f}",
                    ha="center", va="center", fontsize=6,
                    color="black" if luminance > .58 else "white",
                )
        self.tpd_ax.set_xticks(x_centers)
        self.tpd_ax.set_xticklabels(np.arange(sensor.tpd_cols))
        self.tpd_ax.set_yticks(y_centers)
        self.tpd_ax.set_yticklabels(np.arange(sensor.tpd_rows))
        self.tpd_ax.set_xticks(x_edges, minor=True)
        self.tpd_ax.set_yticks(y_edges, minor=True)
        self.tpd_ax.grid(which="minor", color="#17345c", linewidth=.35, alpha=.8)
        self.tpd_ax.tick_params(which="minor", bottom=False, left=False)
        left = sensor.screen_width * (1 - sensor.target_col)
        top = sensor.screen_height * (1 - sensor.target_row)
        self.tpd_ax.add_patch(Rectangle(
            (left, top), sensor.screen_width * sensor.target_col,
            sensor.screen_height * sensor.target_row,
            fill=False, edgecolor="cyan", linewidth=2,
        ))
        if is_touch_frame:
            self.tpd_ax.scatter(
                anchor.touch_x, anchor.touch_y, marker="x", s=130, linewidths=4,
                color="tab:blue", label="true touch", zorder=4,
            )
            self.tpd_ax.scatter(
                anchor.touch_x, anchor.touch_y, marker="x", s=90, linewidths=2,
                color="white", zorder=5,
            )
            self.tpd_ax.legend(loc="upper left")
        self.tpd_ax.set(
            title=f"TPD frame {self.frame_index + 1}/{len(relative_ms)} | {frame_role}\n"
                  f"time to touch-down = {relative_ms[self.frame_index]:.1f} ms | signed raw",
            xlabel="TPD column", ylabel="TPD row",
        )

        self._draw_imu(self.acc_ax, relative_ms, imu[:, :3], "Accelerometer", "acc")
        self._draw_imu(self.gyro_ax, relative_ms, imu[:, 3:], "Gyroscope", "gyro")
        target = "right-bottom" if label else "other"
        self.fig.suptitle(
            f"Sample {self.sample_index + 1}/{len(self.samples)} | label={label} ({target}) | "
            f"horizon={self.horizon_ms} ms | touch=({anchor.touch_x:.1f}, {anchor.touch_y:.1f})"
        )
        self.fig.canvas.draw_idle()

    def _draw_imu(self, ax, time_ms, values, title, ylabel):
        ax.clear()
        for axis, color in zip(range(3), ("tab:red", "tab:green", "tab:blue")):
            ax.plot(time_ms, values[:, axis], marker=".", color=color, label="xyz"[axis])
        ax.axvspan(time_ms[0], -self.horizon_ms, color="tab:blue", alpha=.06)
        ax.axvspan(-self.horizon_ms, 0, color="tab:orange", alpha=.08)
        ax.axvline(-self.horizon_ms, color="tab:green", linestyle=":", linewidth=1.5)
        ax.axvline(0, color="tab:purple", linestyle=":", linewidth=1.5)
        ax.axvline(time_ms[self.frame_index], color="black", linestyle="--", linewidth=1)
        ax.set(title=title, xlabel="Time relative to touch-down (ms)", ylabel=ylabel)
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
    parser.add_argument("--session", help="只查看指定 session；优先对应 collection_run_id")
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
    browser = SampleBrowser(samples, anchors, cfg, horizon, args.sample, args.frame)
    if args.output:
        browser.save(args.output)
    else:
        browser.show()


if __name__ == "__main__":
    main()
