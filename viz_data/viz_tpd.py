"""交互查看完整原始 TPD，并在 touch 之间和帧之间导航。"""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/preinteraction-matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button

from src.config import load_config
from src.data_loader import load_subject
from viz_data.viz_samples import TPD_CMAP, TPD_COLOR_MAX, tpd_geometry


@dataclass(frozen=True)
class TouchRef:
    session: object
    touch_index: int
    frame_index: int
    down_ms: float
    touch_x: float
    touch_y: float


def _nearest_frame(times, target):
    index = int(np.searchsorted(times, target, side="left"))
    if index == 0:
        return 0
    if index == len(times):
        return len(times) - 1
    if abs(times[index - 1] - target) <= abs(times[index] - target):
        return index - 1
    return index


class RawTPDBrowser:
    """不裁剪、不重采样地浏览原始 TPD 帧。"""

    def __init__(self, sessions, sensor, touch_index=0, frame_offset=0):
        self.sessions = sessions
        self.sensor = sensor
        self.touches = self._make_touch_refs()
        if self.touches:
            self.touch_index = int(np.clip(touch_index, 0, len(self.touches) - 1))
            self.session = self.touches[self.touch_index].session
            touch_frame = self.touches[self.touch_index].frame_index
            self.frame_index = int(np.clip(
                touch_frame + frame_offset, 0, len(self.session.tpd_t) - 1
            ))
        else:
            if not sessions:
                raise ValueError("没有可用的 TPD session")
            self.touch_index = -1
            self.session = sessions[0]
            self.frame_index = int(np.clip(
                frame_offset, 0, len(self.session.tpd_t) - 1
            ))

        self.fig = plt.figure(figsize=(10, 9))
        self.ax = self.fig.add_axes((.08, .12, .84, .80))
        self._add_buttons()
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.draw()

    def _make_touch_refs(self):
        refs = []
        for session in self.sessions:
            for index, (down_ms, xy) in enumerate(
                zip(session.touch_down_t, session.touch_down_xy)
            ):
                refs.append(TouchRef(
                    session=session,
                    touch_index=index,
                    frame_index=_nearest_frame(session.tpd_t, down_ms),
                    down_ms=float(down_ms),
                    touch_x=float(xy[0]),
                    touch_y=float(xy[1]),
                ))
        return sorted(refs, key=lambda ref: ref.down_ms)

    def _add_buttons(self):
        specs = (
            ("Prev touch", .16, lambda _: self.move_touch(-1)),
            ("Prev frame", .36, lambda _: self.move_frame(-1)),
            ("Next frame", .56, lambda _: self.move_frame(1)),
            ("Next touch", .76, lambda _: self.move_touch(1)),
        )
        self.buttons = []
        for label, left, callback in specs:
            button = Button(self.fig.add_axes([left, .035, .13, .055]), label)
            button.on_clicked(callback)
            self.buttons.append(button)

    def _on_key(self, event):
        if event.key in ("left", "a"):
            self.move_frame(-1)
        elif event.key in ("right", "d"):
            self.move_frame(1)
        elif event.key in ("up", "p"):
            self.move_touch(-1)
        elif event.key in ("down", "n"):
            self.move_touch(1)

    def move_frame(self, step):
        self.frame_index = int(np.clip(
            self.frame_index + step, 0, len(self.session.tpd_t) - 1
        ))
        self.draw()

    def move_touch(self, step):
        if not self.touches:
            return
        target = int(np.clip(self.touch_index + step, 0, len(self.touches) - 1))
        self.touch_index = target
        ref = self.touches[target]
        self.session = ref.session
        self.frame_index = ref.frame_index
        self.draw()

    def _selected_touch(self):
        if self.touch_index < 0:
            return None
        return self.touches[self.touch_index]

    def draw(self):
        sensor = self.sensor
        frame = self.session.tpd[self.frame_index].reshape(
            sensor.tpd_rows, sensor.tpd_cols
        )
        x_edges, y_edges, x_centers, y_centers = tpd_geometry(sensor)
        ref = self._selected_touch()
        self.ax.clear()
        self.ax.imshow(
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
                self.ax.text(
                    x_centers[col], y_centers[row], f"{value:.0f}",
                    ha="center", va="center", fontsize=6,
                    color="black" if luminance > .58 else "white",
                )
        self.ax.set_xticks(x_centers)
        self.ax.set_xticklabels(np.arange(sensor.tpd_cols))
        self.ax.set_yticks(y_centers)
        self.ax.set_yticklabels(np.arange(sensor.tpd_rows))
        self.ax.set_xticks(x_edges, minor=True)
        self.ax.set_yticks(y_edges, minor=True)
        self.ax.grid(which="minor", color="#17345c", linewidth=.35, alpha=.8)
        self.ax.tick_params(which="minor", bottom=False, left=False)

        left = sensor.screen_width * (1 - sensor.target_col)
        top = sensor.screen_height * (1 - sensor.target_row)
        self.ax.add_patch(Rectangle(
            (left, top), sensor.screen_width * sensor.target_col,
            sensor.screen_height * sensor.target_row,
            fill=False, edgecolor="cyan", linewidth=2,
        ))

        if ref is not None and ref.session is self.session:
            self.ax.scatter(
                ref.touch_x, ref.touch_y, marker="x", s=130, linewidths=4,
                color="tab:blue", label="true touch", zorder=4,
            )
            self.ax.scatter(
                ref.touch_x, ref.touch_y, marker="x", s=90, linewidths=2,
                color="white", zorder=5,
            )
            self.ax.legend(loc="upper left")

        source_ms = float(self.session.tpd_t[self.frame_index])
        if ref is None:
            title = (
                f"Raw TPD frame {self.frame_index + 1}/{len(self.session.tpd_t)} | "
                f"source={source_ms:.3f} ms"
            )
        else:
            title = (
                f"Raw TPD frame {self.frame_index + 1}/{len(self.session.tpd_t)} | "
                f"touch {self.touch_index + 1}/{len(self.touches)} | "
                f"Δt to touch={source_ms - ref.down_ms:+.3f} ms\n"
                f"source={source_ms:.3f} ms | touch=({ref.touch_x:.1f}, {ref.touch_y:.1f})"
            )
        self.ax.set(title=title, xlabel="TPD column", ylabel="TPD row")
        self.fig.suptitle(
            f"subject={self.session.subject} | session={self.session.session} | "
            "raw signed TPD (no crop / no resampling / no noise threshold)"
        )
        self.fig.canvas.draw_idle()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, dpi=140)

    def show(self):
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="交互浏览完整原始 TPD")
    parser.add_argument("csv", help="某个被试的 fused_native_events.csv")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--subject", help="被试编号；默认使用 CSV 父目录名")
    parser.add_argument("--session", help="只查看指定 session")
    parser.add_argument("--touch", type=int, default=0, help="初始 touch 下标，从0开始")
    parser.add_argument(
        "--frame", type=int, default=0,
        help="相对初始 touch 对应原始帧的偏移，0表示最近帧",
    )
    parser.add_argument("--output", help="保存初始画面，不启动交互窗口")
    args = parser.parse_args()

    cfg = load_config(args.config)
    subject = args.subject or Path(args.csv).parent.name
    sessions = load_subject(args.csv, subject, cfg.sensor)
    if args.session:
        sessions = [session for session in sessions if session.session == args.session]
    if not sessions:
        raise ValueError("CSV 中没有满足条件且包含 acc、gyro、TPD 的 session")
    browser = RawTPDBrowser(sessions, cfg.sensor, args.touch, args.frame)
    if args.output:
        browser.save(args.output)
    else:
        browser.show()


if __name__ == "__main__":
    main()
