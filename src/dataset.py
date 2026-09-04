"""以真实 touch-down 为锚点生成样本，并按 touch 分组随机划分。"""
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data_loader import Session
from .imu_utils import align_window


@dataclass(frozen=True)
class TouchAnchor:
    touch_id: str
    session: Session = field(repr=False, compare=False)
    down_ms: float
    touch_x: float
    touch_y: float
    horizontal_label: int
    vertical_label: int
    previous_down_ms: float = np.nan


@dataclass
class Samples:
    imu: np.ndarray
    tpd: np.ndarray
    y: np.ndarray
    touch_id: np.ndarray = None
    down_ms: np.ndarray = None
    endpoint_ms: np.ndarray = None
    task: str = "horizontal"
    touch_x: np.ndarray = None
    touch_y: np.ndarray = None
    grip_style: np.ndarray = None

    def __len__(self):
        return len(self.y)


def _empty_samples(cfg, task="horizontal"):
    data, sensor = cfg.data, cfg.sensor
    return Samples(
        np.empty((0, data.window_frames, 6), np.float32),
        np.empty((0, data.window_frames, 1, sensor.tpd_rows, sensor.tpd_cols), np.float32),
        np.empty(0, np.float32),
        np.empty(0, object),
        np.empty(0, np.float64),
        np.empty(0, np.float64),
        task,
        np.empty(0, np.float32),
        np.empty(0, np.float32),
        np.empty(0, object),
    )


def build_touch_anchors(sessions, cfg):
    """筛出间隔合格且能为所有 horizon 构建完整窗口的真实 touch-down。"""
    anchors = []
    minimum_gap = cfg.data.min_touch_down_interval_ms
    for session in sessions:
        previous_down = np.nan
        for index, (down_ms, xy) in enumerate(
            zip(session.touch_down_t, session.touch_down_xy)
        ):
            gap_ok = np.isnan(previous_down) or down_ms - previous_down >= minimum_gap
            anchor_previous = previous_down
            previous_down = float(down_ms)  # 始终与前一个原始 down 比较，而非前一个保留项。
            if not gap_ok:
                continue
            if any(
                align_window(session, down_ms - horizon_ms, cfg) is None
                for horizon_ms in cfg.data.horizons_ms
            ):
                continue
            x, y = map(float, xy)
            anchors.append(TouchAnchor(
                touch_id=f"{session.subject}/{session.session}/{index}@{down_ms:.3f}",
                session=session,
                down_ms=float(down_ms),
                touch_x=x,
                touch_y=y,
                horizontal_label=int(x >= cfg.sensor.screen_width / 2),
                vertical_label=int(y >= cfg.sensor.screen_height / 2),
                previous_down_ms=float(anchor_previous),
            ))
    return anchors


def _split_counts(size, ratios):
    """按比例取整，同时在样本足够时保证每个 split 至少一个。"""
    if size < len(ratios):
        raise ValueError(f"每个类别至少需要 {len(ratios)} 个 touch，当前只有 {size} 个")
    raw = np.asarray(ratios, dtype=float) * size
    counts = np.floor(raw).astype(int)
    order = np.argsort(-(raw - counts), kind="stable")
    for index in order[:size - int(counts.sum())]:
        counts[index] += 1
    for index in np.flatnonzero(counts == 0):
        donor = int(np.argmax(counts))
        if counts[donor] <= 1:
            raise ValueError("touch 数量不足以让每个 split 都包含该类别")
        counts[donor] -= 1
        counts[index] = 1
    return counts


def split_touch_anchors(anchors, cfg):
    """按 touch ID 分组并按标签分层，确定一次可供所有 horizon 复用的划分。"""
    names = ("train", "val", "test")
    ratios = tuple(float(getattr(cfg.data.split, name)) for name in names)
    rng = np.random.default_rng(cfg.project.seed)
    result = {name: [] for name in names}

    touch_ids = [anchor.touch_id for anchor in anchors]
    if len(touch_ids) != len(set(touch_ids)):
        raise ValueError("touch_id 必须唯一")
    groups = {}
    for anchor in anchors:
        key = (anchor.vertical_label, anchor.horizontal_label)
        groups.setdefault(key, []).append(anchor)
    if len(groups) < 4:
        raise ValueError("左右/上下诊断需要四个象限都存在样本")
    for key in sorted(groups):
        selected = groups[key]
        counts = _split_counts(len(selected), ratios)
        order = rng.permutation(len(selected))
        offset = 0
        for name, count in zip(names, counts):
            result[name].extend(selected[i] for i in order[offset:offset + count])
            offset += int(count)
    for name in names:
        order = rng.permutation(len(result[name]))
        result[name] = [result[name][i] for i in order]
    return result


def build_samples(anchors, horizon_ms, cfg, task="horizontal"):
    """在真实 down 前 horizon_ms 结束窗口，并用真实落点生成类别。"""
    if horizon_ms not in cfg.data.horizons_ms:
        raise ValueError(f"config 中没有 horizon={horizon_ms}")
    if task not in {"horizontal", "vertical"}:
        raise ValueError(f"未知 task={task}")
    if not anchors:
        return _empty_samples(cfg, task)

    imu, tpd = [], []
    for anchor in anchors:
        endpoint_ms = anchor.down_ms - horizon_ms
        window = align_window(anchor.session, endpoint_ms, cfg)
        if window is None:
            raise RuntimeError(f"已验证的 touch 窗口无法再次对齐: {anchor.touch_id}, h={horizon_ms}")
        imu.append(window.imu)
        tpd.append(window.tpd)
    sensor = cfg.sensor
    return Samples(
        np.stack(imu),
        np.stack(tpd).reshape(-1, cfg.data.window_frames, 1, sensor.tpd_rows, sensor.tpd_cols),
        np.asarray([
            anchor.horizontal_label if task == "horizontal" else anchor.vertical_label
            for anchor in anchors
        ], np.float32),
        np.asarray([anchor.touch_id for anchor in anchors], object),
        np.asarray([anchor.down_ms for anchor in anchors], np.float64),
        np.asarray([anchor.down_ms - horizon_ms for anchor in anchors], np.float64),
        task,
        np.asarray([anchor.touch_x for anchor in anchors], np.float32),
        np.asarray([anchor.touch_y for anchor in anchors], np.float32),
        np.asarray([anchor.session.grip_style for anchor in anchors], object),
    )


def normalize(train, val, test):
    """只用 train 拟合尺度；TPD 共用 P99，保留空间幅值和噪声零值。"""
    mean = train.imu.mean(axis=(0, 1), keepdims=True)
    std = train.imu.std(axis=(0, 1), keepdims=True)
    std[std < 1e-6] = 1
    active = np.abs(train.tpd)
    tpd_scale = max(float(np.percentile(active, 99)), 1.0) if active.size else 1.0
    for data in (train, val, test):
        data.imu = ((data.imu - mean) / std).astype(np.float32)
        data.tpd = np.clip(data.tpd / tpd_scale, -3, 3).astype(np.float32)
    return train, val, test


def make_horizon_data(touch_splits, horizon_ms, cfg, task="horizontal"):
    data = {
        name: build_samples(touch_splits[name], horizon_ms, cfg, task)
        for name in ("train", "val", "test")
    }
    for name, samples in data.items():
        positives = int(samples.y.sum())
        if len(samples) == 0 or positives == 0 or positives == len(samples):
            raise ValueError(f"h={horizon_ms} 的 {name} 集需要同时包含正负样本")
    train, val, test = normalize(data["train"], data["val"], data["test"])
    return {"train": train, "val": val, "test": test}


def save_touch_split(touch_splits, path):
    """保存可复现、可审计的 touch 级数据集划分清单。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=(
            "split", "touch_id", "subject", "session", "touch_down_ms",
            "previous_touch_down_ms", "touch_x", "touch_y",
            "horizontal_label", "vertical_label",
            "grip_style",
        ))
        writer.writeheader()
        for name in ("train", "val", "test"):
            for anchor in touch_splits[name]:
                writer.writerow({
                    "split": name,
                    "touch_id": anchor.touch_id,
                    "subject": anchor.session.subject,
                    "session": anchor.session.session,
                    "touch_down_ms": anchor.down_ms,
                    "previous_touch_down_ms": anchor.previous_down_ms,
                    "touch_x": anchor.touch_x,
                    "touch_y": anchor.touch_y,
                    "horizontal_label": anchor.horizontal_label,
                    "vertical_label": anchor.vertical_label,
                    "grip_style": anchor.session.grip_style,
                })
