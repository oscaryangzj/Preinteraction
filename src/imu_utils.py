"""把 acc、gyro、TPD 严格因果地对齐到配置指定的时间轴。"""
from dataclasses import dataclass

import numpy as np


@dataclass
class AlignedWindow:
    time_ms: np.ndarray
    imu: np.ndarray
    tpd: np.ndarray
    acc_source_ms: np.ndarray
    gyro_source_ms: np.ndarray
    tpd_source_ms: np.ndarray


def _asof(times, values, query, max_age_ms):
    index = np.searchsorted(times, query, side="right") - 1
    if np.any(index < 0):
        return None
    source = times[index]
    if max_age_ms is not None and np.any(query - source > max_age_ms):
        return None
    return values[index], source


def align_window(session, endpoint_ms, cfg):
    data, sensor = cfg.data, cfg.sensor
    step = 1000.0 / data.sample_rate_hz
    grid = endpoint_ms - np.arange(data.window_frames - 1, -1, -1) * step
    acc = _asof(session.acc_t, session.acc, grid, data.imu_max_age_ms)
    gyro = _asof(session.gyro_t, session.gyro, grid, data.imu_max_age_ms)
    tpd = _asof(session.tpd_t, session.tpd, grid, data.tpd_max_age_ms)
    if acc is None or gyro is None or tpd is None:
        return None
    tpd_value = np.where(tpd[0] > sensor.tpd_noise, tpd[0], 0).astype(np.float32)
    return AlignedWindow(
        grid,
        np.concatenate([acc[0], gyro[0]], axis=1).astype(np.float32),
        tpd_value,
        acc[1], gyro[1], tpd[1],
    )
