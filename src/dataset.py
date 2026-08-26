"""按 horizon 生成二分类样本，并只用训练集拟合归一化。"""
from dataclasses import dataclass

import numpy as np

from .data_loader import is_right_bottom
from .imu_utils import align_window


@dataclass
class Samples:
    imu: np.ndarray
    tpd: np.ndarray
    y: np.ndarray

    def __len__(self):
        return len(self.y)


def _label(session, target_ms, cfg):
    data = cfg.data
    times = session.tpd_t
    right = np.searchsorted(times, target_ms, side="right")
    candidates = [i for i in (right - 1, right) if 0 <= i < len(times)]
    if not candidates:
        return None
    index = min(candidates, key=lambda i: abs(times[i] - target_ms))
    if abs(times[index] - target_ms) > data.label_tolerance_ms:
        return None
    frame = session.tpd[index]
    peak_index = int(np.argmax(frame))
    if frame[peak_index] < data.label_peak_threshold:
        return None
    return float(is_right_bottom(peak_index, cfg.sensor))


def build_samples(sessions, horizon_ms, cfg):
    data, sensor = cfg.data, cfg.sensor
    imu, tpd, labels = [], [], []
    span = (data.window_frames - 1) * 1000.0 / data.sample_rate_hz
    for session in sessions:
        start = max(session.acc_t[0], session.gyro_t[0], session.tpd_t[0]) + span
        stop = min(session.acc_t[-1], session.gyro_t[-1], session.tpd_t[-1]) - max(data.horizons_ms)
        for endpoint in np.arange(start, stop + 1e-6, data.stride_ms):
            label = _label(session, endpoint + horizon_ms, cfg)
            if label is None:
                continue
            window = align_window(session, endpoint, cfg)
            if window is None:
                continue
            imu.append(window.imu)
            tpd.append(window.tpd)
            labels.append(label)
    if not labels:
        return Samples(
            np.empty((0, data.window_frames, 6), np.float32),
            np.empty((0, data.window_frames, 1, sensor.tpd_rows, sensor.tpd_cols), np.float32),
            np.empty(0, np.float32),
        )
    tpd = np.stack(tpd).reshape(
        -1, data.window_frames, 1, sensor.tpd_rows, sensor.tpd_cols
    )
    return Samples(np.stack(imu), tpd, np.asarray(labels, np.float32))


def normalize(train, val, test):
    """只用 train 拟合尺度；TPD 共用 P99，保留空间幅值和噪声零值。"""
    mean = train.imu.mean(axis=(0, 1), keepdims=True)
    std = train.imu.std(axis=(0, 1), keepdims=True); std[std < 1e-6] = 1
    active = train.tpd[train.tpd > 0]
    tpd_scale = max(float(np.percentile(active, 99)), 1.0) if active.size else 1.0
    for data in (train, val, test):
        data.imu = ((data.imu - mean) / std).astype(np.float32)
        data.tpd = np.clip(data.tpd / tpd_scale, 0, 3).astype(np.float32)
    return train, val, test


def make_horizon_data(sessions, horizon_ms, cfg):
    groups = {
        name: [s for s in sessions if s.subject in set(getattr(cfg.data.split, name))]
        for name in ("train", "val", "test")
    }
    data = {name: build_samples(group, horizon_ms, cfg) for name, group in groups.items()}
    for name, samples in data.items():
        positives = int(samples.y.sum())
        if len(samples) == 0 or positives == 0 or positives == len(samples):
            raise ValueError(f"h={horizon_ms} 的 {name} 集需要同时包含正负样本")
    train, val, test = normalize(data["train"], data["val"], data["test"])
    return {"train": train, "val": val, "test": test}
