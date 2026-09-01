from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src.config import load_config
from src.data_loader import (
    Session,
    is_right_bottom,
    is_right_bottom_xy,
    load_subject,
    tpd_columns,
)
from src.dataset import (
    Samples,
    TouchAnchor,
    build_samples,
    build_touch_anchors,
    normalize,
    split_touch_anchors,
)
from src.evaluation import best_threshold, binary_metrics
from src.imu_utils import align_window, endpoint_time_surface, prefix_reconstruct_tpd
from src.models import NAMES, TIME_SURFACE_NAME, build_model
from src.models.models import CausalConv, EdgeFeatureExtractor
from src.train import predict, train_model
from viz_data.viz_samples import SampleBrowser


def _cfg():
    data = SimpleNamespace(
        sample_rate_hz=67, window_frames=15, imu_max_age_ms=40,
        tpd_max_age_ms=40, horizons_ms=(100, 150, 200),
        tpd_time_surface_tau_ms=60,
        min_touch_down_interval_ms=500,
        split=SimpleNamespace(train=.7, val=.15, test=.15),
    )
    model = dict(
        channels=(4, 4, 4), dilations=(1, 2, 4), kernel_size=3,
        gru_hidden=4, trace_hidden=4, delta_max=1.0, dropout=0.0,
    )
    models = SimpleNamespace(**{name: SimpleNamespace(**model) for name in NAMES})
    return SimpleNamespace(
        project=SimpleNamespace(seed=42), sensor=load_config().sensor,
        data=data, models=models,
    )


def _session():
    sensor = _cfg().sensor
    imu_t = np.arange(0, 3001, 10, dtype=float)
    tpd_t = np.arange(0, 3001, 15, dtype=float)
    acc = np.stack([imu_t, imu_t + 1, imu_t + 2], axis=1).astype(np.float32)
    gyro = -acc
    tpd = np.zeros((len(tpd_t), sensor.tpd_total), np.float32)
    touch_t = np.array([1000, 1300, 1600, 2200, 2800], dtype=float)
    touch_xy = np.array([
        [100, 100], [1100, 2500], [100, 100], [1100, 2500], [100, 100],
    ], np.float32)
    return Session(
        "001", "s", imu_t, acc, imu_t, gyro, tpd_t, tpd, touch_t, touch_xy
    )


def test_causal_window_and_noise_floor():
    session = _session()
    cfg = _cfg()
    session.tpd[:, 0] = cfg.sensor.tpd_noise
    session.tpd[:, 1] = cfg.sensor.tpd_noise + 0.1
    before = align_window(session, 500, cfg)
    session.acc[session.acc_t > 500] = 1e9
    session.tpd[session.tpd_t > 500] = 1e9
    after = align_window(session, 500, cfg)
    np.testing.assert_array_equal(before.imu, after.imu)
    np.testing.assert_array_equal(before.tpd, after.tpd)
    assert np.all(before.acc_source_ms <= before.time_ms)
    assert np.all(before.gyro_source_ms <= before.time_ms)
    assert np.all(before.tpd_source_ms <= before.time_ms)
    assert before.imu.shape == (cfg.data.window_frames, 6)
    assert before.tpd.shape == (cfg.data.window_frames, cfg.sensor.tpd_total)
    assert np.all(before.tpd[:, 0] == 0)
    assert np.all(before.tpd[:, 1] == np.float32(cfg.sensor.tpd_noise + 0.1))


def test_prefix_reconstruction_anchors_at_first_frame_without_repeating_delta():
    times = np.array([680, 700, 710, 730, 760], dtype=float)
    delta = np.array([
        [999, -999],
        [888, -888],
        [40, -5],
        [-10, 2],
        [1000, 1000],
    ], np.float32)
    query = np.array([690, 700, 705, 710, 720, 730], dtype=float)
    reconstructed = prefix_reconstruct_tpd(times, delta, query, zero_ms=700)
    np.testing.assert_array_equal(reconstructed, [
        [0, 0],
        [0, 0],
        [0, 0],
        [40, -5],
        [40, -5],
        [30, -3],
    ])


def test_endpoint_time_surface_uses_only_window_onsets():
    times = np.array([0, 10, 20, 30, 40], dtype=float)
    tpd = np.zeros((len(times), 3), np.float32)
    tpd[:, 0] = 31  # 窗口外视为零，首个窗口内原生帧形成边界 onset。
    tpd[2:, 1] = 31
    tpd[3, 2] = 31
    surface = endpoint_time_surface(times, tpd, 5, 50, noise=30, tau_ms=10)
    np.testing.assert_allclose(surface, [np.exp(-4), np.exp(-3), np.exp(-2)], rtol=1e-6)
    with np.testing.assert_raises(ValueError):
        endpoint_time_surface(times, tpd, 5, 50, noise=30, tau_ms=0)


def test_real_touch_coordinate_label():
    cfg = _cfg()
    assert is_right_bottom_xy(1100, 2500, cfg.sensor)
    assert not is_right_bottom_xy(100, 100, cfg.sensor)
    assert is_right_bottom(cfg.sensor.tpd_total - 1, cfg.sensor)
    assert not is_right_bottom(0, cfg.sensor)


def test_csv_loader(tmp_path):
    cfg = _cfg(); columns = tpd_columns(cfg.sensor)
    # 真实 CSV 是交错的稀疏宽表：IMU 行使用 x/y/z，TPD 行使用 tpd_*。
    rows = [
        {"event_type": "acc", "source_timestamp_ms": 0, "x": 1, "y": 2, "z": 3},
        {"event_type": "gyro", "source_timestamp_ms": 0, "x": 4, "y": 5, "z": 6},
        {"event_type": "tpd", "source_timestamp_ms": 0, **{name: 0 for name in columns}},
        {"event_type": "touch", "source_timestamp_ms": 500, "touch_phase": "down", "touch_x": 1100, "touch_y": 2500},
    ]
    path = tmp_path / "fused_native_events.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    sessions = load_subject(path, "001", cfg.sensor)
    assert len(sessions) == 1 and sessions[0].tpd.shape == (1, cfg.sensor.tpd_total)
    np.testing.assert_array_equal(sessions[0].acc[0], [1, 2, 3])
    np.testing.assert_array_equal(sessions[0].gyro[0], [4, 5, 6])
    np.testing.assert_array_equal(sessions[0].touch_down_t, [500])
    np.testing.assert_array_equal(sessions[0].touch_down_xy[0], [1100, 2500])


def test_collection_run_groups_sparse_session_ids(tmp_path):
    cfg = _cfg(); columns = tpd_columns(cfg.sensor)
    common = {"collection_run_id": "run-1"}
    rows = [
        {**common, "session_id": "imu-session", "event_type": "acc", "source_timestamp_ms": 0, "x": 1, "y": 2, "z": 3},
        {**common, "session_id": "imu-session", "event_type": "gyro", "source_timestamp_ms": 0, "x": 4, "y": 5, "z": 6},
        {**common, "session_id": np.nan, "event_type": "tpd", "source_timestamp_ms": 0, **{name: 0 for name in columns}},
        {**common, "session_id": "touch-session", "event_type": "touch", "source_timestamp_ms": 500, "touch_phase": "down", "touch_x": 1100, "touch_y": 2500},
    ]
    path = tmp_path / "fused_native_events.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    sessions = load_subject(path, "001", cfg.sensor)
    assert len(sessions) == 1 and sessions[0].session == "run-1"


def test_metrics_and_validation_threshold():
    y = np.array([0, 0, 1, 1]); p = np.array([.1, .2, .8, .9])
    metrics = binary_metrics(y, p, best_threshold(y, p))
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 1
    assert binary_metrics([0, 1], [.5, .5], .5)["roc_auc"] == .5


def test_horizons_share_endpoint_grid_and_train_only_normalization():
    session = _session(); cfg = _cfg()
    # 1300/1600 分别只距前一个原始 down 300ms；不能因 1300 被丢弃而误收 1600。
    anchors = build_touch_anchors([session], cfg)
    assert [anchor.down_ms for anchor in anchors] == [1000, 2200, 2800]
    h100 = build_samples(anchors, 100, cfg)
    h200 = build_samples(anchors, 200, cfg)
    assert len(h100) == len(h200) == 3
    np.testing.assert_array_equal(h100.touch_id, h200.touch_id)
    np.testing.assert_allclose(h100.endpoint_ms, h100.down_ms - 100)
    np.testing.assert_allclose(h200.endpoint_ms, h200.down_ms - 200)
    np.testing.assert_array_equal(h100.y, [0, 1, 0])
    assert h100.tpd.shape[1:] == (
        cfg.data.window_frames, 1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols
    )
    assert np.all(h100.tpd[:, 0] == 0)
    assert np.all(h200.tpd[:, 0] == 0)
    assert h100.time_surface.shape[1:] == (
        1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols
    )

    shape = (2, cfg.data.window_frames); total = cfg.sensor.tpd_total
    train = Samples(np.ones((*shape, 6), np.float32), np.zeros((*shape, total), np.float32), np.array([0, 1], np.float32))
    train.tpd = train.tpd.reshape(2, cfg.data.window_frames, 1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols)
    train.tpd[:, :, 0, 0, 0] = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 31
    val = Samples(np.full((*shape, 6), 1e9, np.float32), np.zeros((*shape, total), np.float32), train.y.copy())
    test = Samples(val.imu.copy(), val.tpd.copy(), train.y.copy())
    val.tpd = val.tpd.reshape(2, cfg.data.window_frames, 1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols)
    test.tpd = test.tpd.reshape(2, cfg.data.window_frames, 1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols)
    normalize(train, val, test)
    assert np.allclose(train.imu, 0) and np.all(val.imu > 1e6)
    assert np.count_nonzero(train.tpd) == np.prod(shape)
    assert 1 < train.tpd.max() < 3


def test_touch_group_split_is_stratified_disjoint_and_deterministic():
    session = _session(); cfg = _cfg()
    anchors = [
        TouchAnchor(f"touch-{i}", session, 1000 + i * 600, 0, 0, i % 2)
        for i in range(20)
    ]
    first = split_touch_anchors(anchors, cfg)
    second = split_touch_anchors(anchors, cfg)
    assert {
        name: [anchor.touch_id for anchor in values] for name, values in first.items()
    } == {
        name: [anchor.touch_id for anchor in values] for name, values in second.items()
    }
    ids = [{anchor.touch_id for anchor in first[name]} for name in ("train", "val", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert set.union(*ids) == {anchor.touch_id for anchor in anchors}
    for values in first.values():
        assert {anchor.label for anchor in values} == {0, 1}


def test_all_models_and_training():
    cfg = _cfg(); frames, total = cfg.data.window_frames, cfg.sensor.tpd_total
    imu = torch.randn(3, frames, 6)
    tpd = torch.randn(3, frames, 1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols)
    for name in NAMES:
        model_tpd = (
            torch.randn(3, 2, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols)
            if name == TIME_SURFACE_NAME else tpd
        )
        assert build_model(name, cfg)(imu, model_tpd).shape == (3,)
    tpd_model = build_model("b2_tpd", cfg)
    assert tpd_model.tpd_encoder.cnn[-1].output_size == (5, 3)
    assert tpd_model.tpd_encoder.frame_projection[1].in_features == 32 * 5 * 3

    rng = np.random.default_rng(0); y = (np.arange(16) % 2).astype(np.float32)
    samples = Samples(
        rng.normal(size=(16, frames, 6)).astype(np.float32),
        np.zeros((16, frames, 1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols), np.float32), y,
    )
    train_cfg = SimpleNamespace(batch_size=8, lr=.01, weight_decay=0, epochs=1, patience=1)
    model = build_model("b1_imu", cfg)
    model = train_model(model, samples, samples, train_cfg, torch.device("cpu"))
    assert predict(model, samples, 8, torch.device("cpu")).shape == (16,)


def test_time_surface_residual_preserves_frozen_imu_for_empty_input():
    cfg = _cfg(); frames = cfg.data.window_frames
    model = build_model(TIME_SURFACE_NAME, cfg).eval()
    imu = torch.randn(3, frames, 6)
    empty = torch.zeros(3, 2, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols)
    with torch.no_grad():
        expected = model.base(imu, None)
        actual = model(imu, empty)
        static_tpd = empty.clone()
        static_tpd[:, 1] = 1
        static_actual = model(imu, static_tpd)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(static_actual, expected)
    assert not any(parameter.requires_grad for parameter in model.base.parameters())
    model.train()
    assert not model.base.training


def test_edge_features_use_only_k2_left_right_bottom():
    extractor = EdgeFeatureExtractor(40, 18)
    tpd = torch.zeros(1, 2, 1, 40, 18)
    with torch.no_grad():
        empty = extractor(tpd)
    assert empty.shape == (1, 2, 9)
    torch.testing.assert_close(empty[..., 0::3], torch.zeros(1, 2, 3))
    torch.testing.assert_close(empty[..., 1::3], torch.full((1, 2, 3), 0.5))
    torch.testing.assert_close(empty[..., 2::3], torch.zeros(1, 2, 3))

    tpd[0, 0, 0, 0, :2] = 1
    with torch.no_grad():
        feature = extractor(tpd)[0, 0]
    torch.testing.assert_close(feature[0], torch.log1p(torch.tensor(2.0)))
    torch.testing.assert_close(feature[1], torch.tensor(0.5 / 40))
    torch.testing.assert_close(feature[2], torch.tensor(0.0))
    torch.testing.assert_close(feature[3:], empty[0, 0, 3:])


def test_edge_concat_readouts_only_differ_after_joint_gru():
    cfg = _cfg(); frames = cfg.data.window_frames
    imu = torch.randn(3, frames, 6)
    tpd = torch.rand(3, frames, 1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols)
    last = build_model("b3_edge_concat_last", cfg)
    last_tail = build_model("b3_edge_concat_last_tail", cfg)
    assert last.fusion[0].in_features == 30
    assert last.head[0].in_features == cfg.models.b3_edge_concat_last.gru_hidden
    assert last_tail.head[0].in_features == 2 * cfg.models.b3_edge_concat_last_tail.gru_hidden
    assert last(imu, tpd).shape == last_tail(imu, tpd).shape == (3,)


def test_causal_convolution_does_not_use_future_steps():
    layer = CausalConv(2, 3, kernel=3, dilation=2, dropout=0).eval()
    x = torch.randn(1, 2, 15); changed = x.clone(); changed[:, :, 10:] += 1000
    with torch.no_grad():
        before, after = layer(x), layer(changed)
    torch.testing.assert_close(before[:, :, :10], after[:, :, :10])


def test_sample_browser(tmp_path):
    session = _session(); cfg = _cfg()
    session.tpd[:, 0] = 35
    session.tpd[:, 1] = 120
    session.tpd[:, -1] = 500
    anchors = build_touch_anchors([session], cfg)
    samples = build_samples(anchors, 100, cfg)
    browser = SampleBrowser(samples, anchors, cfg, 100)
    display = browser._display_window()
    assert display.time_ms[-1] == anchors[0].down_ms
    assert np.all(display.tpd[0] == 0)
    assert np.any(display.tpd[1:] != 0)
    np.testing.assert_array_equal(display.imu[:cfg.data.window_frames], samples.imu[0])
    np.testing.assert_array_equal(
        display.tpd[:cfg.data.window_frames],
        samples.tpd[0].reshape(cfg.data.window_frames, -1),
    )
    browser.move_frame(1); browser.move_sample(1)
    browser.frame_index = browser._frame_count() - 1
    browser.draw()
    output = tmp_path / "sample.png"
    browser.save(output); plt.close(browser.fig)
    assert output.stat().st_size > 0
