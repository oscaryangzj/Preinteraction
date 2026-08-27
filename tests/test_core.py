from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src.config import load_config
from src.data_loader import Session, is_right_bottom, load_subject, tpd_columns
from src.dataset import Samples, _label, build_samples, normalize
from src.evaluation import best_threshold, binary_metrics
from src.imu_utils import align_window
from src.models import NAMES, build_model
from src.models.models import CausalConv
from src.train import predict, train_model
from viz_data.viz_samples import SampleBrowser


def _cfg():
    data = SimpleNamespace(
        sample_rate_hz=67, window_frames=15, imu_max_age_ms=40,
        tpd_max_age_ms=40, label_tolerance_ms=30,
        label_peak_threshold=300, horizons_ms=(100, 200), stride_ms=30,
    )
    model = dict(
        channels=(4, 4, 4), dilations=(1, 2, 4), kernel_size=3,
        gru_hidden=4, dropout=0.0,
    )
    models = SimpleNamespace(**{name: SimpleNamespace(**model) for name in NAMES})
    return SimpleNamespace(sensor=load_config().sensor, data=data, models=models)


def _session():
    sensor = _cfg().sensor
    imu_t = np.arange(0, 1001, 10, dtype=float)
    tpd_t = np.arange(0, 1001, 15, dtype=float)
    acc = np.stack([imu_t, imu_t + 1, imu_t + 2], axis=1).astype(np.float32)
    gyro = -acc
    tpd = np.zeros((len(tpd_t), sensor.tpd_total), np.float32)
    return Session("001", "s", imu_t, acc, imu_t, gyro, tpd_t, tpd)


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


def test_future_tpd_label():
    session = _session(); cfg = _cfg()
    index = np.argmin(abs(session.tpd_t - 600))
    session.tpd[index, cfg.sensor.tpd_total - 1] = 500
    assert _label(session, 600, cfg) == 1
    session.tpd[index] = 0; session.tpd[index, 0] = 500
    assert _label(session, 600, cfg) == 0
    assert is_right_bottom(cfg.sensor.tpd_total - 1, cfg.sensor)
    assert not is_right_bottom(0, cfg.sensor)


def test_csv_loader(tmp_path):
    cfg = _cfg(); columns = tpd_columns(cfg.sensor)
    # 真实 CSV 是交错的稀疏宽表：IMU 行使用 x/y/z，TPD 行使用 tpd_*。
    rows = [
        {"event_type": "acc", "source_timestamp_ms": 0, "x": 1, "y": 2, "z": 3},
        {"event_type": "gyro", "source_timestamp_ms": 0, "x": 4, "y": 5, "z": 6},
        {"event_type": "tpd", "source_timestamp_ms": 0, **{name: 0 for name in columns}},
    ]
    path = tmp_path / "fused_native_events.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    sessions = load_subject(path, "001", cfg.sensor)
    assert len(sessions) == 1 and sessions[0].tpd.shape == (1, cfg.sensor.tpd_total)
    np.testing.assert_array_equal(sessions[0].acc[0], [1, 2, 3])
    np.testing.assert_array_equal(sessions[0].gyro[0], [4, 5, 6])


def test_collection_run_groups_sparse_session_ids(tmp_path):
    cfg = _cfg(); columns = tpd_columns(cfg.sensor)
    common = {"collection_run_id": "run-1"}
    rows = [
        {**common, "session_id": "imu-session", "event_type": "acc", "source_timestamp_ms": 0, "x": 1, "y": 2, "z": 3},
        {**common, "session_id": "imu-session", "event_type": "gyro", "source_timestamp_ms": 0, "x": 4, "y": 5, "z": 6},
        {**common, "session_id": np.nan, "event_type": "tpd", "source_timestamp_ms": 0, **{name: 0 for name in columns}},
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
    session = _session(); cfg = _cfg(); session.tpd[:, cfg.sensor.tpd_total - 1] = 500
    h100 = build_samples([session], 100, cfg)
    assert len(h100) == len(build_samples([session], 200, cfg))
    assert h100.tpd.shape[1:] == (
        cfg.data.window_frames, 1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols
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


def test_all_models_and_training():
    cfg = _cfg(); frames, total = cfg.data.window_frames, cfg.sensor.tpd_total
    imu = torch.randn(3, frames, 6)
    tpd = torch.randn(3, frames, 1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols)
    for name in NAMES:
        assert build_model(name, cfg)(imu, tpd).shape == (3,)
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


def test_causal_convolution_does_not_use_future_steps():
    layer = CausalConv(2, 3, kernel=3, dilation=2, dropout=0).eval()
    x = torch.randn(1, 2, 15); changed = x.clone(); changed[:, :, 10:] += 1000
    with torch.no_grad():
        before, after = layer(x), layer(changed)
    torch.testing.assert_close(before[:, :, :10], after[:, :, :10])


def test_sample_browser(tmp_path):
    session = _session(); cfg = _cfg()
    session.tpd[:, cfg.sensor.tpd_total - 1] = 500
    samples = build_samples([session], 100, cfg)
    browser = SampleBrowser(samples, cfg, 100)
    browser.move_frame(1); browser.move_sample(1)
    output = tmp_path / "sample.png"
    browser.save(output); plt.close(browser.fig)
    assert output.stat().st_size > 0
