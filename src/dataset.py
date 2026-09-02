"""以真实 touch-down 为锚点生成样本，并按 touch 分组随机划分。"""
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data_loader import Session, is_right_bottom_xy
from .imu_utils import align_window
from .tpd_trace import build_left_event_trace, fit_magnitude_scales


@dataclass(frozen=True)
class TouchAnchor:
    touch_id: str
    session: Session = field(repr=False, compare=False)
    down_ms: float
    touch_x: float
    touch_y: float
    label: int
    previous_down_ms: float = np.nan


@dataclass
class Samples:
    imu: np.ndarray
    tpd: np.ndarray
    y: np.ndarray
    tpd_traces: dict = field(default_factory=dict)
    touch_id: np.ndarray = None
    down_ms: np.ndarray = None
    endpoint_ms: np.ndarray = None
    trace_scales: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.y)


def _empty_samples(cfg):
    data, sensor = cfg.data, cfg.sensor
    return Samples(
        np.empty((0, data.window_frames, 6), np.float32),
        np.empty((0, data.window_frames, 1, sensor.tpd_rows, sensor.tpd_cols), np.float32),
        np.empty(0, np.float32),
        {},
        np.empty(0, object),
        np.empty(0, np.float64),
        np.empty(0, np.float64),
        {},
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
                label=int(is_right_bottom_xy(x, y, cfg.sensor)),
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
    for label in (0, 1):
        selected = [anchor for anchor in anchors if anchor.label == label]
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


def _b6_trace_specs(cfg):
    """返回需要构建 tpd_traces 的 (model_name, left_cols, col_start, tau_ms) 列表。"""
    result = []
    for name in getattr(cfg.models, "names", ()):
        if not name.startswith("b6_"):
            continue
        model_cfg = getattr(cfg.models, name, None)
        if model_cfg is None or not hasattr(model_cfg, "left_cols"):
            continue
        left_cols = int(model_cfg.left_cols)
        col_start = int(getattr(model_cfg, "col_start", 0))
        tau_ms = float(getattr(model_cfg, "trace_tau_ms", 100.0))
        result.append((name, left_cols, col_start, tau_ms))
    return result


def _build_per_sample_traces(anchors, horizon_ms, cfg, tpd_rows):
    """对每个 anchor 调用 build_left_event_trace，返回 {name: np.ndarray([N, T, 4, H, W])}。"""
    specs = _b6_trace_specs(cfg)
    if not specs:
        return {}
    buckets = {name: [] for name, *_ in specs}
    for anchor in anchors:
        endpoint_ms = anchor.down_ms - horizon_ms
        window = align_window(anchor.session, endpoint_ms, cfg)
        if window is None:
            raise RuntimeError(
                f"已验证的 touch 窗口无法再次对齐: {anchor.touch_id}, h={horizon_ms}"
            )
        for name, left_cols, col_start, tau_ms in specs:
            trace = build_left_event_trace(
                anchor.session, window.time_ms, left_cols, tau_ms, tpd_rows,
                col_start=col_start,
            )
            buckets[name].append(np.stack([
                trace.positive, trace.negative,
                trace.positive_recency, trace.negative_recency,
            ], axis=1))
    return {name: np.stack(arrays) for name, arrays in buckets.items() if arrays}


def build_samples(anchors, horizon_ms, cfg):
    """在真实 down 前 horizon_ms 结束窗口，并用真实落点生成类别。"""
    if horizon_ms not in cfg.data.horizons_ms:
        raise ValueError(f"config 中没有 horizon={horizon_ms}")
    if not anchors:
        return _empty_samples(cfg)

    imu, tpd = [], []
    for anchor in anchors:
        endpoint_ms = anchor.down_ms - horizon_ms
        window = align_window(anchor.session, endpoint_ms, cfg)
        if window is None:
            raise RuntimeError(f"已验证的 touch 窗口无法再次对齐: {anchor.touch_id}, h={horizon_ms}")
        imu.append(window.imu)
        tpd.append(window.tpd)
    sensor = cfg.sensor
    tpd_traces = _build_per_sample_traces(anchors, horizon_ms, cfg, sensor.tpd_rows)
    return Samples(
        np.stack(imu),
        np.stack(tpd).reshape(-1, cfg.data.window_frames, 1, sensor.tpd_rows, sensor.tpd_cols),
        np.asarray([anchor.label for anchor in anchors], np.float32),
        tpd_traces,
        np.asarray([anchor.touch_id for anchor in anchors], object),
        np.asarray([anchor.down_ms for anchor in anchors], np.float64),
        np.asarray([anchor.down_ms - horizon_ms for anchor in anchors], np.float64),
    )


def normalize(train, val, test):
    """只用 train 拟合尺度；TPD 共用 P99，保留空间幅值和噪声零值。
    B6 trace path 仅缩放 magnitude 通道，recency 保留 [0,1]。"""
    mean = train.imu.mean(axis=(0, 1), keepdims=True)
    std = train.imu.std(axis=(0, 1), keepdims=True)
    std[std < 1e-6] = 1
    active = train.tpd[train.tpd > 0]
    tpd_scale = max(float(np.percentile(active, 99)), 1.0) if active.size else 1.0
    train.imu = ((train.imu - mean) / std).astype(np.float32)
    val.imu = ((val.imu - mean) / std).astype(np.float32)
    test.imu = ((test.imu - mean) / std).astype(np.float32)
    train.tpd = np.clip(train.tpd / tpd_scale, 0, 3).astype(np.float32)
    val.tpd = np.clip(val.tpd / tpd_scale, 0, 3).astype(np.float32)
    test.tpd = np.clip(test.tpd / tpd_scale, 0, 3).astype(np.float32)

    train.trace_scales = train.trace_scales or {}
    val.trace_scales = val.trace_scales or {}
    test.trace_scales = test.trace_scales or {}
    train.tpd_traces = train.tpd_traces or {}
    val.tpd_traces = val.tpd_traces or {}
    test.tpd_traces = test.tpd_traces or {}
    for name in train.tpd_traces:
        chan01 = train.tpd_traces[name][:, :, 0:2]
        pos_scale, neg_scale = fit_magnitude_scales(chan01)
        for data in (train, val, test):
            if name not in data.tpd_traces:
                raise ValueError(f"{name} 的 B6 trace 在某个 split 中缺失")
            t = data.tpd_traces[name]
            t = t.copy()
            t[:, :, 0] /= pos_scale
            t[:, :, 1] /= neg_scale
            data.tpd_traces[name] = t.astype(np.float32)
            data.trace_scales[name] = (pos_scale, neg_scale)
    return train, val, test


def make_horizon_data(touch_splits, horizon_ms, cfg):
    data = {
        name: build_samples(touch_splits[name], horizon_ms, cfg)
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
            "previous_touch_down_ms", "touch_x", "touch_y", "label",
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
                    "label": anchor.label,
                })
