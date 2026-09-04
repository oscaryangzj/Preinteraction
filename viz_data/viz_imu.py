"""交互查看完整原始 IMU，并在 touch 之间和帧之间导航。"""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/preinteraction-matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button

from src.config import load_config
from src.data_loader import load_subject


@dataclass(frozen=True)
class TouchRef:
    session: object
    touch_index: int
    frame_index: int
    down_ms: float
    touch_x: float
    touch_y: float


def _frame_times(session):
    return np.unique(np.r_[session.acc_t, session.gyro_t])


def _nearest_frame(times, target):
    index = int(np.searchsorted(times, target, side="left"))
    if index == 0:
        return 0
    if index == len(times):
        return len(times) - 1
    if abs(times[index - 1] - target) <= abs(times[index] - target):
        return index - 1
    return index


class RawIMUBrowser:
    """不裁剪、不重采样地浏览完整原始 acc 和 gyro。"""

    def __init__(self, sessions, touch_index=0, frame_offset=0, window_ms=500.0):
        self.sessions = sessions
        self.window_ms = float(window_ms)
        if self.window_ms <= 0:
            raise ValueError("window_ms 必须为正数")
        self.touches = self._make_touch_refs()
        if self.touches:
            self.touch_index = int(np.clip(touch_index, 0, len(self.touches) - 1))
            ref = self.touches[self.touch_index]
            self.session = ref.session
            self.frame_times = _frame_times(self.session)
            self.frame_index = int(np.clip(
                ref.frame_index + frame_offset, 0, len(self.frame_times) - 1
            ))
        else:
            if not sessions:
                raise ValueError("没有可用的 IMU session")
            self.touch_index = -1
            self.session = sessions[0]
            self.frame_times = _frame_times(self.session)
            self.frame_index = int(np.clip(
                frame_offset, 0, len(self.frame_times) - 1
            ))

        self.fig, (self.acc_ax, self.gyro_ax) = plt.subplots(
            2, 1, figsize=(12, 8), sharex=True,
            gridspec_kw={"left": .08, "right": .97, "bottom": .16, "top": .87, "hspace": .28},
        )
        self._add_buttons()
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.draw()

    def _make_touch_refs(self):
        refs = []
        for session in self.sessions:
            times = _frame_times(session)
            for index, (down_ms, xy) in enumerate(
                zip(session.touch_down_t, session.touch_down_xy)
            ):
                refs.append(TouchRef(
                    session=session,
                    touch_index=index,
                    frame_index=_nearest_frame(times, down_ms),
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
            button = Button(self.fig.add_axes([left, .045, .13, .055]), label)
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
            self.frame_index + step, 0, len(self.frame_times) - 1
        ))
        self.draw()

    def move_touch(self, step):
        if not self.touches:
            return
        self.touch_index = int(np.clip(
            self.touch_index + step, 0, len(self.touches) - 1
        ))
        ref = self.touches[self.touch_index]
        self.session = ref.session
        self.frame_times = _frame_times(self.session)
        self.frame_index = ref.frame_index
        self.draw()

    def _selected_touch(self):
        return self.touches[self.touch_index] if self.touch_index >= 0 else None

    def _x_origin(self, ref):
        if ref is not None and ref.session is self.session:
            return ref.down_ms
        return float(self.frame_times[0])

    def _draw_stream(self, ax, times, values, title, origin, current_ms):
        ax.clear()
        relative = times - origin
        for axis, color in zip(range(3), ("tab:red", "tab:green", "tab:blue")):
            ax.plot(relative, values[:, axis], marker=".", markersize=2,
                    linewidth=.8, color=color, label="xyz"[axis])
        ax.axvline(current_ms - origin, color="black", linestyle="--", linewidth=1,
                   label="current frame")
        ax.set(title=title, ylabel=title.lower(), xlabel="Time relative to selected touch (ms)")
        current_relative = current_ms - origin
        ax.set_xlim(
            current_relative - self.window_ms,
            current_relative + self.window_ms,
        )
        visible = values[(relative >= ax.get_xlim()[0]) & (relative <= ax.get_xlim()[1])]
        if visible.size:
            low, high = np.nanmin(visible), np.nanmax(visible)
            padding = max((high - low) * .08, 1e-3)
            ax.set_ylim(low - padding, high + padding)
        ax.grid(alpha=.25)
        ax.legend(loc="best")

    def draw(self):
        ref = self._selected_touch()
        current_ms = float(self.frame_times[self.frame_index])
        origin = self._x_origin(ref)
        self._draw_stream(
            self.acc_ax, self.session.acc_t, self.session.acc,
            "Accelerometer", origin, current_ms,
        )
        self._draw_stream(
            self.gyro_ax, self.session.gyro_t, self.session.gyro,
            "Gyroscope", origin, current_ms,
        )

        for ax in (self.acc_ax, self.gyro_ax):
            if ref is not None and ref.session is self.session:
                ax.axvline(0, color="tab:purple", linestyle=":", linewidth=1.5,
                           label="selected touch")
            for touch in self.touches:
                if touch.session is self.session and (ref is None or touch is not ref):
                    ax.axvline(touch.down_ms - origin, color="tab:gray",
                               linestyle=":", linewidth=.7, alpha=.35)

        acc_i = _nearest_frame(self.session.acc_t, current_ms)
        gyro_i = _nearest_frame(self.session.gyro_t, current_ms)
        acc_delta = self.session.acc_t[acc_i] - current_ms
        gyro_delta = self.session.gyro_t[gyro_i] - current_ms
        if ref is None:
            title = f"IMU frame {self.frame_index + 1}/{len(self.frame_times)} | t={current_ms:.3f} ms"
        else:
            title = (
                f"IMU frame {self.frame_index + 1}/{len(self.frame_times)} | "
                f"touch {self.touch_index + 1}/{len(self.touches)} | "
                f"Δt to touch={current_ms - ref.down_ms:+.3f} ms\n"
                f"source={current_ms:.3f} ms | acc Δt={acc_delta:+.3f} ms | "
                f"gyro Δt={gyro_delta:+.3f} ms"
            )
        self.fig.suptitle(
            f"subject={self.session.subject} | session={self.session.session} | "
            f"raw IMU (no resampling) | view ±{self.window_ms:.0f} ms\n{title}"
        )
        self.fig.canvas.draw_idle()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, dpi=140)

    def show(self):
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="交互浏览完整原始 IMU")
    parser.add_argument("csv", help="某个被试的 fused_native_events.csv")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--subject", help="被试编号；默认使用 CSV 父目录名")
    parser.add_argument("--session", help="只查看指定 session")
    parser.add_argument("--touch", type=int, default=0, help="初始 touch 下标，从0开始")
    parser.add_argument(
        "--frame", type=int, default=0,
        help="相对初始 touch 对应 IMU 帧的偏移，0表示最近帧",
    )
    parser.add_argument("--window-ms", type=float, default=500.0,
                        help="当前帧前后显示的时间范围，默认各500ms")
    parser.add_argument("--output", help="保存初始画面，不启动交互窗口")
    args = parser.parse_args()

    cfg = load_config(args.config)
    subject = args.subject or Path(args.csv).parent.name
    sessions = load_subject(args.csv, subject, cfg.sensor)
    if args.session:
        sessions = [session for session in sessions if session.session == args.session]
    if not sessions:
        raise ValueError("CSV 中没有满足条件且包含 acc、gyro、TPD 的 session")
    browser = RawIMUBrowser(sessions, args.touch, args.frame, args.window_ms)
    if args.output:
        browser.save(args.output)
    else:
        browser.show()


if __name__ == "__main__":
    main()
