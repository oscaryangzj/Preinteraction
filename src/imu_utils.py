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


def align_times(session, time_ms, cfg, apply_tpd_noise=True):
    """把三路传感器严格因果地对齐到任意一组查询时刻。"""
    data, sensor = cfg.data, cfg.sensor
    time_ms = np.asarray(time_ms, dtype=np.float64)
    acc = _asof(session.acc_t, session.acc, time_ms, data.imu_max_age_ms)
    gyro = _asof(session.gyro_t, session.gyro, time_ms, data.imu_max_age_ms)
    tpd = _asof(session.tpd_t, session.tpd, time_ms, data.tpd_max_age_ms)
    if acc is None or gyro is None or tpd is None:
        return None
    if apply_tpd_noise:
        tpd_value = np.where(tpd[0] > sensor.tpd_noise, tpd[0], 0)
    else:
        tpd_value = tpd[0]
    tpd_value = tpd_value.astype(np.float32)
    return AlignedWindow(
        time_ms,
        np.concatenate([acc[0], gyro[0]], axis=1).astype(np.float32),
        tpd_value,
        acc[1], gyro[1], tpd[1],
    )


def align_window(session, endpoint_ms, cfg, apply_tpd_noise=True):
    data = cfg.data
    step = 1000.0 / data.sample_rate_hz
    grid = endpoint_ms - np.arange(data.window_frames - 1, -1, -1) * step
    return align_times(session, grid, cfg, apply_tpd_noise=apply_tpd_noise)
