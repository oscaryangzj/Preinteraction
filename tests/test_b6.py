"""B6 因果余迹残差模型与左/右余迹构造器的测试。"""
from types import SimpleNamespace

import numpy as np
import torch
import pytest

from src.config import load_config
from src.data_loader import Session
from src.dataset import Samples, normalize
from src.models import NAMES, build_model, BinaryModel, ConvGRU, ConvGRUCell
from src.models.models import (
    CausalLeftTraceResidualModel,
    ImuEncoder,
    LeftTraceEncoder,
)
from src.tpd_trace import build_left_event_trace, fit_magnitude_scales
from src.train import _load_b1_into_b6


def _cfg():
    data = SimpleNamespace(
        sample_rate_hz=67, window_frames=15, imu_max_age_ms=40,
        tpd_max_age_ms=40, horizons_ms=(100, 150, 200),
        min_touch_down_interval_ms=500,
        split=SimpleNamespace(train=.7, val=.15, test=.15),
    )
    sensor = load_config().sensor
    b1 = dict(
        channels=(4, 4, 4), dilations=(1, 2, 4), kernel_size=3,
        gru_hidden=8, dropout=0.0,
    )
    b6 = dict(
        left_cols=6, col_start=0, trace_tau_ms=100,
        spatial_channels=4, trace_hidden=8, fusion_hidden=8,
        dropout=0.0,
    )
    b6_right = dict(b6); b6_right["col_start"] = 12
    models_dict = {
        "b1_imu": SimpleNamespace(**b1),
        "b6_causal_left_trace_residual": SimpleNamespace(**b6),
        "b6_causal_right_trace_residual": SimpleNamespace(**b6_right),
    }
    return SimpleNamespace(
        project=SimpleNamespace(seed=42), sensor=sensor,
        data=data, models=SimpleNamespace(**models_dict, names=tuple(models_dict)),
    )


def _session(tpd_rows=40, tpd_cols=18):
    sensor = load_config().sensor
    tpd_t = np.arange(0, 200.01, 5.0, dtype=np.float64)  # 41 个原生事件，~200ms 范围
    tpd_total = tpd_rows * tpd_cols
    zeros_imu = np.zeros((len(tpd_t), 3), np.float32)
    return Session(
        "001", "s",
        tpd_t.copy(), zeros_imu,
        tpd_t.copy(), zeros_imu,
        tpd_t, np.zeros((len(tpd_t), tpd_total), np.float32),
        np.array([], np.float64), np.empty((0, 2), np.float32),
    )


def _query_grid(endpoint_ms, frames=15, hz=67.0):
    step = 1000.0 / hz
    return endpoint_ms - np.arange(frames - 1, -1, -1) * step


# ---------------------------------------------------------------------------
# 8.1: 每个原生事件只消费一次
# ---------------------------------------------------------------------------
def test_native_event_consumed_once_with_irregular_timestamps():
    session = _session()
    session.tpd_t = np.array([0.0, 10.0, 22.5, 31.0, 45.0, 60.0, 80.0, 120.0, 160.0], dtype=np.float64)
    session.tpd = np.zeros((9, session.tpd.shape[1]), np.float32)
    session.tpd[0, 0] = 5     # at 0 ms, row=0 col=0
    session.tpd[3, 1] = -7    # at 31 ms, row=0 col=1
    session.tpd[5, 2] = 12    # at 45 ms, row=0 col=2
    q = _query_grid(endpoint_ms=160.0)
    trace = build_left_event_trace(session, q, left_cols=3, tau_ms=100.0, tpd_rows=40)
    # 每个原生事件只能消费一次，全部输出均按对应 bin 求和。
    pos_total = trace.positive.sum()
    neg_total = trace.negative.sum()
    assert pos_total == 5.0 + 12.0
    assert neg_total == 7.0
    # 同区间内混合正负不能互相抵消。
    session2 = _session()
    session2.tpd_t = np.array([0.0, 5.0, 10.0, 15.0, 20.0], dtype=np.float64)
    session2.tpd = np.zeros((5, session2.tpd.shape[1]), np.float32)
    session2.tpd[1, 0] = 100
    session2.tpd[2, 0] = -50
    session2.tpd[3, 0] = 30
    q_grid = np.array([-5.0, 5.0, 10.0, 15.0, 20.0])
    trace2 = build_left_event_trace(session2, q_grid, left_cols=1, tau_ms=100.0, tpd_rows=40)
    # bin=1 收到 +100；bin=2 收到 -50；bin=3 收到 +30。
    assert trace2.positive[1, 0, 0] == 100.0
    assert trace2.negative[2, 0, 0] == 50.0
    assert trace2.positive[3, 0, 0] == 30.0
    assert trace2.positive[2, 0, 0] == 0.0
    assert trace2.negative[1, 0, 0] == 0.0


def test_window_history_excluded_and_roi_keeps_row_col_layout():
    session = _session()
    session.tpd_t = np.array([50.0, 120.0], dtype=np.float64)
    session.tpd = np.zeros((2, session.tpd.shape[1]), np.float32)
    session.tpd[0, 0] = 5
    session.tpd[1, 10 * 18] = 7  # row=10, col=0
    session.tpd[1, 20 * 18 + 17] = 9  # row=20, col=17
    left = build_left_event_trace(
        session, np.array([100.0, 130.0]), left_cols=6,
        tau_ms=100.0, tpd_rows=40,
    )
    right = build_left_event_trace(
        session, np.array([100.0, 130.0]), left_cols=6,
        tau_ms=100.0, tpd_rows=40, col_start=12,
    )
    assert left.positive.sum() == 7
    assert np.argwhere(left.positive[1] > 0).tolist() == [[10, 0]]
    assert right.positive.sum() == 9
    assert np.argwhere(right.positive[1] > 0).tolist() == [[20, 5]]


# ---------------------------------------------------------------------------
# 8.2: 第一帧四通道全零
# ---------------------------------------------------------------------------
def test_first_frame_all_zero():
    session = _session()
    session.tpd[5, 0] = 200
    session.tpd[6, 1] = -150
    q = _query_grid(endpoint_ms=160.0)
    trace = build_left_event_trace(session, q, left_cols=6, tau_ms=100.0, tpd_rows=40)
    for c in range(4):
        if c == 0:
            channel = trace.positive
        elif c == 1:
            channel = trace.negative
        elif c == 2:
            channel = trace.positive_recency
        else:
            channel = trace.negative_recency
        assert channel[0].sum() == 0


# ---------------------------------------------------------------------------
# 8.3: 任意小的非零 delta 也保留
# ---------------------------------------------------------------------------
def test_small_deltas_kept_sub_noise_floor():
    session = _session()
    session.tpd[2, 0] = 1  # 1 < sensor.tpd_noise=30
    session.tpd[4, 1] = -2
    q = _query_grid(endpoint_ms=160.0)
    trace = build_left_event_trace(session, q, left_cols=2, tau_ms=100.0, tpd_rows=40)
    assert trace.positive.sum() == 1
    assert trace.negative.sum() == 2
    bin_for_pos = int(np.searchsorted(q, 10.0, side="right"))
    bin_for_neg = int(np.searchsorted(q, 20.0, side="right"))
    assert trace.positive[bin_for_pos, 0, 0] == 1.0
    assert trace.negative[bin_for_neg, 0, 1] == 2.0
    # recency 在同 bin 内是 exp(-(q[bin] - native_t) / tau)，小于 1 但接近。
    expected_recency = np.exp(-(q[bin_for_pos] - 10.0) / 100.0)
    assert trace.positive_recency[bin_for_pos, 0, 0] == pytest.approx(expected_recency, abs=1e-5)


def test_zero_delta_does_not_update_recency():
    session = _session()
    session.tpd[2, 0] = 50
    q = _query_grid(endpoint_ms=160.0)
    trace = build_left_event_trace(session, q, left_cols=1, tau_ms=100.0, tpd_rows=40)
    bin_event = int(np.searchsorted(q, 10.0, side="right"))
    later_bin = bin_event + 3
    # recency 只取决于 q[t] 与最近事件 native_t；native_t = 10。
    expected = np.exp(-(q[later_bin] - 10.0) / 100.0)
    assert trace.positive_recency[later_bin, 0, 0] == pytest.approx(expected, abs=1e-5)
    # recency 必须 <= 1。
    assert (trace.positive_recency <= 1.0 + 1e-6).all()
    assert (trace.negative_recency <= 1.0 + 1e-6).all()


# ---------------------------------------------------------------------------
# 8.4: 严格因果
# ---------------------------------------------------------------------------
def test_feature_strictly_causal_after_t():
    session = _session()
    q = _query_grid(endpoint_ms=160.0)
    # 在 q[5] 后插入一个大事件；0..5 不应看到。
    target_ms = q[5] + 1.0
    insert_idx = int(np.searchsorted(session.tpd_t, target_ms))
    before = build_left_event_trace(session, q, left_cols=2, tau_ms=100.0, tpd_rows=40)
    session.tpd_t = np.insert(session.tpd_t, insert_idx, target_ms)
    new_row = np.zeros((1, session.tpd.shape[1]), np.float32)
    new_row[0, 0] = 999
    session.tpd = np.concatenate([session.tpd[:insert_idx], new_row, session.tpd[insert_idx:]])
    after = build_left_event_trace(session, q, left_cols=2, tau_ms=100.0, tpd_rows=40)
    for c in range(4):
        if c == 0: a, b = before.positive, after.positive
        elif c == 1: a, b = before.negative, after.negative
        elif c == 2: a, b = before.positive_recency, after.positive_recency
        else: a, b = before.negative_recency, after.negative_recency
        np.testing.assert_array_equal(a[:6], b[:6])


def test_model_strictly_causal_no_bidirectional():
    cfg = _cfg()
    model = build_model("b6_causal_left_trace_residual", cfg).eval()
    assert not model.imu_encoder.gru.bidirectional
    assert not model.fusion_gru.bidirectional
    imu = torch.randn(1, 15, 6)
    trace = torch.randn(1, 15, 4, 40, 6)
    # 变更未来帧，prefix 不变。
    base = model.forward_with_aux(imu, trace)
    imu_changed = imu.clone(); imu_changed[:, 10:] += 100
    trace_changed = trace.clone(); trace_changed[:, 10:] += 100
    out_imu = model.forward_with_aux(imu_changed, trace)
    out_trace = model.forward_with_aux(imu, trace_changed)
    torch.testing.assert_close(base["prefix_logits"][:, :10], out_imu["prefix_logits"][:, :10])
    torch.testing.assert_close(base["trace_features"][:, :10], out_trace["trace_features"][:, :10])
    assert not torch.allclose(base["trace_features"][:, 10:], out_trace["trace_features"][:, 10:])


# ---------------------------------------------------------------------------
# 8.5: 空 TPD 严格等价 B1
# ---------------------------------------------------------------------------
def test_empty_trace_fallback_equals_b1():
    cfg = _cfg()
    imu = torch.randn(2, 15, 6)
    b1 = build_model("b1_imu", cfg).eval()
    b6 = build_model("b6_causal_left_trace_residual", cfg).eval()
    _load_b1_into_b6(b6, {"model": b1.state_dict()})
    trace_zero = torch.zeros(2, 15, 4, 40, 6)
    with torch.no_grad():
        b1_out = b1(imu, None)
        b6_out = b6(imu, trace_zero)
    torch.testing.assert_close(b1_out, b6_out, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 8.6: B1 在第一版 B6 训练中冻结
# ---------------------------------------------------------------------------
def test_b1_frozen_during_b6_step():
    cfg = _cfg()
    model = build_model("b6_causal_left_trace_residual", cfg)
    frozen_names = []
    trainable = []
    for name, p in model.named_parameters():
        if name.startswith("imu_encoder.") or name.startswith("imu_head."):
            assert not p.requires_grad, name
            frozen_names.append(name)
        else:
            assert p.requires_grad, name
            trainable.append(name)
    assert frozen_names and trainable
    model.train()
    assert not model.imu_encoder.training
    assert not model.imu_head.training
    imu = torch.randn(2, 15, 6)
    trace = torch.randn(2, 15, 4, 40, 6)
    y = torch.tensor([1.0, 0.0])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(imu, trace), y)
    loss.backward()
    # 冻结参数：梯度必须为零或不存在。
    for name in frozen_names:
        p = dict(model.named_parameters())[name]
        assert p.grad is None or p.grad.abs().sum() == 0, name
    # 至少 correction_mlp 最后一层能收到非零梯度（通过 SiLU + 随机第一层权重）。
    last = "correction_mlp.2.weight"
    p = dict(model.named_parameters())[last]
    assert p.grad is not None and p.grad.abs().sum() > 0, last


def test_trace_normalization_uses_train_scale_for_every_split_without_clip():
    def samples(magnitude):
        trace = np.zeros((2, 3, 4, 40, 6), np.float32)
        trace[:, :, :2] = magnitude
        trace[:, :, 2:] = 0.5
        return Samples(
            np.zeros((2, 3, 6), np.float32),
            np.ones((2, 3, 1, 40, 18), np.float32),
            np.array([0, 1], np.float32),
            {"b6": trace},
        )

    train, val, test = samples(100), samples(400), samples(200)
    normalize(train, val, test)
    assert train.trace_scales["b6"] == (100.0, 100.0)
    assert np.all(train.tpd_traces["b6"][:, :, :2] == 1)
    assert np.all(val.tpd_traces["b6"][:, :, :2] == 4)
    assert np.all(test.tpd_traces["b6"][:, :, :2] == 2)
    assert np.all(train.tpd_traces["b6"][:, :, 2:] == 0.5)


# ---------------------------------------------------------------------------
# 8.7: ConvGRU 单调运行 + output shape
# ---------------------------------------------------------------------------
def test_conv_gru_sequence_shape():
    cell = ConvGRU(input_channels=3, hidden_channels=5, kernel_size=3)
    x = torch.randn(2, 7, 3, 10, 4)
    out = cell(x)
    assert out.shape == (2, 7, 5, 10, 4)


def test_left_trace_encoder_shapes_and_gradient():
    enc = LeftTraceEncoder(in_channels=4, spatial_channels=8, trace_hidden=12, dropout=0.0)
    x = torch.randn(2, 15, 4, 40, 6, requires_grad=True)
    out = enc(x)
    assert out.shape == (2, 15, 12)
    out.sum().backward()
    assert x.grad.abs().sum() > 0
