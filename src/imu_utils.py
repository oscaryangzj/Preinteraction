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


def prefix_reconstruct_tpd(tpd_t, tpd_delta, query_ms, zero_ms):
    """以 zero_ms 的 TPD level 为零，在原生帧上累计差分后查询相对 level。

    只累计时间戳满足 ``zero_ms < t <= query_ms`` 的原生差分。这样 zero
    时刻及更早的查询严格为零，同一原生差分不会因重采样被重复累计。
    """
    tpd_t = np.asarray(tpd_t, dtype=np.float64)
    tpd_delta = np.asarray(tpd_delta, dtype=np.float32)
    query_ms = np.asarray(query_ms, dtype=np.float64)
    if tpd_delta.ndim != 2 or len(tpd_t) != len(tpd_delta):
        raise ValueError("TPD 时间戳与差分必须是长度一致的 [time] / [time,taxel]")
    if query_ms.ndim != 1:
        raise ValueError("TPD 查询时间必须是一维数组")

    first = int(np.searchsorted(tpd_t, zero_ms, side="right"))
    last = int(np.searchsorted(tpd_t, query_ms.max(), side="right")) if query_ms.size else first
    result = np.zeros((len(query_ms), tpd_delta.shape[1]), dtype=np.float32)
    if first >= last:
        return result

    prefix = np.cumsum(tpd_delta[first:last], axis=0, dtype=np.float64)
    counts = np.searchsorted(tpd_t[first:last], query_ms, side="right")
    valid = counts > 0
    result[valid] = prefix[counts[valid] - 1].astype(np.float32)
    return result


def align_times(session, time_ms, cfg, tpd_zero_ms=None):
    """把三路传感器严格因果地对齐；可按样本零点重建相对 TPD level。"""
    data, sensor = cfg.data, cfg.sensor
    time_ms = np.asarray(time_ms, dtype=np.float64)
    acc = _asof(session.acc_t, session.acc, time_ms, data.imu_max_age_ms)
    gyro = _asof(session.gyro_t, session.gyro, time_ms, data.imu_max_age_ms)
    tpd = _asof(session.tpd_t, session.tpd, time_ms, data.tpd_max_age_ms)
    if acc is None or gyro is None or tpd is None:
        return None
    if tpd_zero_ms is None:
        tpd_value = np.where(tpd[0] > sensor.tpd_noise, tpd[0], 0).astype(np.float32)
    else:
        # 前缀累计必须使用完整 signed delta，不在重建前后做阈值或裁剪。
        tpd_value = prefix_reconstruct_tpd(
            session.tpd_t, session.tpd, time_ms, tpd_zero_ms
        )
    return AlignedWindow(
        time_ms,
        np.concatenate([acc[0], gyro[0]], axis=1).astype(np.float32),
        tpd_value,
        acc[1], gyro[1], tpd[1],
    )


def align_window(session, endpoint_ms, cfg, reconstruct_tpd=False):
    data = cfg.data
    step = 1000.0 / data.sample_rate_hz
    grid = endpoint_ms - np.arange(data.window_frames - 1, -1, -1) * step
    tpd_zero_ms = grid[0] if reconstruct_tpd else None
    return align_times(session, grid, cfg, tpd_zero_ms)


def endpoint_time_surface(tpd_t, tpd, start_ms, endpoint_ms, noise, tau_ms):
    """用观测窗口内的原生 TPD 上升沿生成 endpoint time-surface。"""
    if tau_ms <= 0:
        raise ValueError("time-surface tau 必须为正数")
    begin = int(np.searchsorted(tpd_t, start_ms, side="left"))
    end = int(np.searchsorted(tpd_t, endpoint_ms, side="right"))
    previous = np.zeros(tpd.shape[1], dtype=bool)
    last_onset = np.full(tpd.shape[1], -np.inf, dtype=np.float64)
    for source_ms, frame in zip(tpd_t[begin:end], tpd[begin:end]):
        active = frame > noise
        last_onset[active & ~previous] = source_ms
        previous = active
    age = endpoint_ms - last_onset
    return np.where(np.isfinite(age), np.exp(-age / tau_ms), 0).astype(np.float32)
