"""把 acc、gyro、TPD 对齐到固定的、截止点内的时间轴。"""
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


def _unique_last(times, values):
    """同一时间戳只保留最后一条，返回严格递增的流。"""
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values)
    if len(times) == 0:
        return times, values
    keep = np.r_[times[1:] != times[:-1], True]
    return times[keep], values[keep]


def _interpolate_causal(times, values, query, max_age_ms):
    """在 query 上插值，只使用不晚于 query[-1] 的来源数据。"""
    query = np.asarray(query, dtype=np.float64)
    times, values = _unique_last(times, values)
    if len(times) == 0 or len(query) == 0 or np.any(np.diff(query) < 0):
        return None

    # 预测截止点之后的数据不得参与任何插值。
    valid = times <= query[-1] + 1e-9
    times, values = times[valid], values[valid]
    if len(times) == 0 or query[0] < times[0] - 1e-9:
        return None

    right = np.searchsorted(times, query, side="left")
    left = right - 1
    result = np.empty((len(query), *values.shape[1:]), dtype=np.float64)
    source = np.empty(len(query), dtype=np.float64)

    for i, (q, ri, li) in enumerate(zip(query, right, left)):
        if ri < len(times) and np.isclose(times[ri], q, atol=1e-8):
            result[i] = values[ri]
            source[i] = times[ri]
            continue
        if li < 0:
            return None
        if ri >= len(times):
            age = q - times[-1]
            if max_age_ms is not None and age > max_age_ms + 1e-9:
                return None
            result[i] = values[-1]
            source[i] = times[-1]
            continue
        gap = times[ri] - times[li]
        if max_age_ms is not None and gap > max_age_ms + 1e-9:
            return None
        weight = (q - times[li]) / gap if gap > 0 else 0.0
        result[i] = values[li] + weight * (values[ri] - values[li])
        source[i] = times[li]
    return result.astype(np.float32), source


def align_times(session, time_ms, cfg):
    """把三路传感器插值到查询时刻，且不使用查询序列末端之后的数据。"""
    data = cfg.data
    time_ms = np.asarray(time_ms, dtype=np.float64)
    acc = _interpolate_causal(session.acc_t, session.acc, time_ms, data.imu_max_age_ms)
    gyro = _interpolate_causal(session.gyro_t, session.gyro, time_ms, data.imu_max_age_ms)
    tpd = _interpolate_causal(session.tpd_t, session.tpd, time_ms, data.tpd_max_age_ms)
    if acc is None or gyro is None or tpd is None:
        return None
    return AlignedWindow(
        time_ms,
        np.concatenate([acc[0], gyro[0]], axis=1).astype(np.float32),
        tpd[0].astype(np.float32),
        acc[1], gyro[1], tpd[1],
    )


def align_window(session, endpoint_ms, cfg):
    """在 endpoint_ms 结束，生成固定15ms间隔的窗口。"""
    data = cfg.data
    step = float(data.sample_interval_ms)
    grid = float(endpoint_ms) - np.arange(data.window_frames - 1, -1, -1) * step
    return align_times(session, grid, cfg)
