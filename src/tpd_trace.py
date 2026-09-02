"""按原生 TPD 一阶差分（每个 native 事件消费一次）构造 B6 余迹输入。

四通道定义：
    C0 positive magnitude：当前区间内所有原生正差分之和；
    C1 negative magnitude：当前区间内所有原生负差分绝对值之和；
    C2 positive recency：exp(-(q[t] - last_positive_ms) / tau_ms)；
    C3 negative recency：exp(-(q[t] - last_negative_ms) / tau_ms)。

不做 noise deadband，不读取 sensor.tpd_noise。

每个原生事件在 (q[t-1], q[t]] 内只计入一次；last_* 在 q[t] 处只反映 native_t <= q[t]
的事件，保证 recency ∈ [0, 1]。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LeftTrace:
    query_ms: np.ndarray          # [T]
    positive: np.ndarray          # [T, H, W]，未归一化
    negative: np.ndarray          # [T, H, W]，未归一化
    positive_recency: np.ndarray  # [T, H, W]
    negative_recency: np.ndarray  # [T, H, W]
    available: np.ndarray         # [T]，是否从窗口起点到 t 出现过任意非零差分


def _validate_query(query_ms, tpd_rows, left_cols):
    q = np.asarray(query_ms, dtype=np.float64)
    if q.ndim != 1 or q.size < 2:
        raise ValueError("query_ms 必须是一维且至少 2 个时刻")
    if np.any(np.diff(q) <= 0):
        raise ValueError("query_ms 必须严格递增")
    if tpd_rows <= 0 or left_cols <= 0:
        raise ValueError("tpd_rows / left_cols 必须为正")
    return q


def build_left_event_trace(session, query_ms, left_cols, tau_ms, tpd_rows, col_start=0):
    """从 Session 的原生 TPD 一阶差分构造余迹。

    Parameters
    ----------
    session : Session
        包含 tpd_t [N] 与 tpd [N, tpd_rows*tpd_cols]；每行是一个原生事件的有符号差分。
    query_ms : array-like
        严格递增查询时刻；feature[0] 强制全零。
    left_cols : int
        取 tpd 网格中连续的若干列。
    col_start : int
        列切片起点；右侧对照可设为 tpd_cols - left_cols。
    tau_ms : float
        recency 衰减常数，单位 ms。
    tpd_rows : int
        tpd 行数。
    """
    q = _validate_query(query_ms, tpd_rows, left_cols)
    if tau_ms <= 0:
        raise ValueError("tau_ms 必须为正数")
    t_count = q.size
    positive, negative = (
        np.zeros((t_count, tpd_rows, left_cols), np.float32),
        np.zeros((t_count, tpd_rows, left_cols), np.float32),
    )
    pos_rec, neg_rec = (
        np.zeros((t_count, tpd_rows, left_cols), np.float32),
        np.zeros((t_count, tpd_rows, left_cols), np.float32),
    )

    native_t = np.asarray(session.tpd_t, dtype=np.float64)
    native = np.asarray(session.tpd, dtype=np.float32)
    if native.ndim != 2 or native.shape[1] % tpd_rows != 0:
        raise ValueError("session.tpd 必须是可整形为 [N,tpd_rows,tpd_cols] 的二维数组")
    if native_t.shape != (native.shape[0],):
        raise ValueError("session.tpd_t 与 session.tpd 行数不一致")
    if np.any(np.diff(native_t) < 0):
        raise ValueError("session.tpd_t 必须单调不降")

    tpd_cols = native.shape[1] // tpd_rows
    if col_start < 0 or col_start + left_cols > tpd_cols:
        raise ValueError(f"col_slice=[{col_start},{col_start + left_cols}) 超出 tpd_cols={tpd_cols}")
    native_d = native.reshape(-1, tpd_rows, tpd_cols)[
        :, :, col_start:col_start + left_cols
    ]

    # 用 last_* 在 q[t] 上仅反映 native_t <= q[t] 的事件；保证 recency ∈ [0, 1]。
    last_pos = np.full((tpd_rows, left_cols), -np.inf, np.float64)
    last_neg = np.full((tpd_rows, left_cols), -np.inf, np.float64)
    inv_tau = 1.0 / float(tau_ms)

    # 按 native_t 单调递增扫描事件指针；遇到 native_t > q[t] 时即停。
    # feature[0]=feature[q[0]] 全零；首帧不计入任何事件。
    event_idx = int(np.searchsorted(native_t, q[0], side="right"))
    n_events = native_t.shape[0]
    counts = np.zeros(t_count, dtype=np.int64)
    for t in range(1, t_count):
        while event_idx < n_events and native_t[event_idx] <= q[t]:
            d = native_d[event_idx]
            positive[t] += np.maximum(d, 0.0).astype(np.float32)
            negative[t] += np.maximum(-d, 0.0).astype(np.float32)
            pos_mask = d > 0
            neg_mask = d < 0
            if pos_mask.any() or neg_mask.any():
                counts[t] += 1
                if pos_mask.any():
                    last_pos = np.where(pos_mask, native_t[event_idx], last_pos)
                if neg_mask.any():
                    last_neg = np.where(neg_mask, native_t[event_idx], last_neg)
            event_idx += 1
        seen_pos = np.isfinite(last_pos)
        seen_neg = np.isfinite(last_neg)
        if seen_pos.any():
            pos_rec[t] = np.where(
                seen_pos,
                np.exp(-(q[t] - last_pos) * inv_tau),
                0.0,
            ).astype(np.float32)
        if seen_neg.any():
            neg_rec[t] = np.where(
                seen_neg,
                np.exp(-(q[t] - last_neg) * inv_tau),
                0.0,
            ).astype(np.float32)

    available = np.zeros(t_count, dtype=bool)
    available[1:] = np.cumsum(counts)[1:] > 0

    return LeftTrace(
        query_ms=q,
        positive=positive,
        negative=negative,
        positive_recency=pos_rec,
        negative_recency=neg_rec,
        available=available,
    )


def fit_magnitude_scales(train_channel_01):
    """仅根据正/负 magnitude 通道拟合 P99。输入形状 [N, T, 2, H, W]。"""
    pos = train_channel_01[:, :, 0]
    neg = train_channel_01[:, :, 1]
    pos_active = pos[pos > 0]
    neg_active = neg[neg > 0]
    pos_p99 = float(np.percentile(pos_active, 99)) if pos_active.size else 1.0
    neg_p99 = float(np.percentile(neg_active, 99)) if neg_active.size else 1.0
    return max(pos_p99, 1.0), max(neg_p99, 1.0)
