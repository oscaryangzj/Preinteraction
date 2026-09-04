from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data_loader import Session, is_right_bottom, is_right_bottom_xy, load_subject, tpd_columns
from src.dataset import Samples, TouchAnchor, build_samples, build_touch_anchors, normalize, split_touch_anchors
from src.evaluation import best_threshold, binary_metrics
from src.imu_utils import align_times, align_window
from src.models import NAMES, build_model


def _cfg():
    data = SimpleNamespace(
        sample_interval_ms=15, window_frames=15, imu_max_age_ms=40,
        tpd_max_age_ms=40, horizons_ms=(100, 150, 200),
        tasks=("horizontal", "vertical"), min_touch_down_interval_ms=500,
        split=SimpleNamespace(train=.7, val=.15, test=.15),
    )
    model = dict(frame_dim=4, gru_hidden=4, dropout=0.0)
    models = SimpleNamespace(**{name: SimpleNamespace(**model) for name in NAMES})
    return SimpleNamespace(project=SimpleNamespace(seed=42), sensor=load_config().sensor,
                           data=data, models=models)


def _session():
    cfg = _cfg(); sensor = cfg.sensor
    imu_t = np.arange(0, 10001, 10, dtype=float)
    tpd_t = np.arange(0, 10001, 15, dtype=float)
    acc = np.stack([imu_t, imu_t + 1, imu_t + 2], axis=1).astype(np.float32)
    gyro = -acc
    tpd = np.zeros((len(tpd_t), sensor.tpd_total), np.float32)
    touch_t = np.arange(1000, 8201, 600, dtype=float)
    w, h = sensor.screen_width, sensor.screen_height
    points = [[.2*w, .2*h], [.8*w, .2*h], [.2*w, .8*h], [.8*w, .8*h]]
    touch_xy = np.asarray([points[i % 4] for i in range(len(touch_t))], np.float32)
    return Session("001", "s", imu_t, acc, imu_t, gyro, tpd_t, tpd, touch_t, touch_xy)


def test_interpolation_tail_hold_and_cutoff_causality():
    cfg = _cfg(); session = _session()
    session.acc_t = np.array([0., 20., 40., 60.]); session.gyro_t = session.acc_t.copy(); session.tpd_t = session.acc_t.copy()
    session.acc = np.stack([session.acc_t] * 3, axis=1).astype(np.float32)
    session.gyro = -session.acc
    session.tpd = np.repeat(session.acc[:, :1], cfg.sensor.tpd_total, axis=1)
    query = np.array([10., 20., 30., 50.])
    before = align_times(session, query, cfg)
    assert before is not None
    np.testing.assert_allclose(before.imu[:, 0], [10, 20, 30, 40])
    assert before.tpd[-1, 0] == 40
    assert np.all(before.acc_source_ms <= query[-1])

    changed = Session(session.subject, session.session, session.acc_t, session.acc.copy(), session.gyro_t, session.gyro.copy(), session.tpd_t, session.tpd.copy(), session.touch_down_t, session.touch_down_xy)
    changed.acc[changed.acc_t > 50] = 1e9; changed.gyro[changed.gyro_t > 50] = 1e9; changed.tpd[changed.tpd_t > 50] = 1e9
    after = align_times(changed, query, cfg)
    np.testing.assert_array_equal(before.imu, after.imu)
    np.testing.assert_array_equal(before.tpd, after.tpd)


def test_window_is_exactly_15ms():
    window = align_window(_session(), 500, _cfg())
    assert window is not None
    np.testing.assert_allclose(np.diff(window.time_ms), 15)
    assert window.time_ms[-1] == 500
    assert window.imu.shape == (15, 6)


def test_real_touch_coordinate_labels():
    cfg = _cfg(); w, h = cfg.sensor.screen_width, cfg.sensor.screen_height
    assert is_right_bottom_xy(.9 * w, .9 * h, cfg.sensor)
    assert not is_right_bottom_xy(.1 * w, .1 * h, cfg.sensor)
    assert is_right_bottom(cfg.sensor.tpd_total - 1, cfg.sensor)
    assert not is_right_bottom(0, cfg.sensor)
    anchors = build_touch_anchors([_session()], cfg)
    assert {(a.horizontal_label, a.vertical_label) for a in anchors} == {(0, 0), (1, 0), (0, 1), (1, 1)}


def test_csv_loader(tmp_path):
    cfg = _cfg(); columns = tpd_columns(cfg.sensor)
    rows = [
        {"event_type": "acc", "source_timestamp_ms": 0, "x": 1, "y": 2, "z": 3},
        {"event_type": "gyro", "source_timestamp_ms": 0, "x": 4, "y": 5, "z": 6},
        {"event_type": "tpd", "source_timestamp_ms": 0, **{name: 0 for name in columns}},
        {"event_type": "touch", "source_timestamp_ms": 500, "touch_phase": "down", "touch_x": .9 * cfg.sensor.screen_width, "touch_y": .9 * cfg.sensor.screen_height},
    ]
    path = tmp_path / "fused_native_events.csv"; pd.DataFrame(rows).to_csv(path, index=False)
    sessions = load_subject(path, "001", cfg.sensor)
    assert len(sessions) == 1 and sessions[0].tpd.shape == (1, cfg.sensor.tpd_total)


def test_task_samples_and_signed_train_normalization():
    cfg = _cfg(); anchors = build_touch_anchors([_session()], cfg)
    horizontal = build_samples(anchors, 100, cfg, "horizontal")
    vertical = build_samples(anchors, 100, cfg, "vertical")
    assert horizontal.task == "horizontal" and vertical.task == "vertical"
    assert set(horizontal.y) == {0, 1} and set(vertical.y) == {0, 1}

    train = Samples(np.ones((2, 15, 6), np.float32), np.zeros((2, 15, 1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols), np.float32), np.array([0, 1], np.float32))
    train.tpd[:, :, 0, 0, 0] = np.array([-100, 100], np.float32)[:, None]
    val = Samples(train.imu.copy(), train.tpd.copy(), train.y.copy())
    test = Samples(train.imu.copy(), train.tpd.copy(), train.y.copy())
    normalize(train, val, test)
    assert np.any(train.tpd < 0) and np.any(train.tpd > 0)


def test_touch_group_split_is_four_quadrant_and_deterministic():
    session = _session(); cfg = _cfg(); anchors = []
    points = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for group, (x_label, y_label) in enumerate(points):
        for index in range(3):
            anchors.append(TouchAnchor(f"touch-{group}-{index}", session, 1000 + len(anchors) * 600, 0, 0, x_label, y_label))
    first = split_touch_anchors(anchors, cfg); second = split_touch_anchors(anchors, cfg)
    assert {name: [a.touch_id for a in values] for name, values in first.items()} == {name: [a.touch_id for a in values] for name, values in second.items()}
    for values in first.values():
        assert {(a.horizontal_label, a.vertical_label) for a in values} == set(points)


def test_all_models_and_training_interface():
    cfg = _cfg(); frames = cfg.data.window_frames
    imu = torch.randn(3, frames, 6)
    tpd = torch.randn(3, frames, 1, cfg.sensor.tpd_rows, cfg.sensor.tpd_cols)
    for name in NAMES:
        assert build_model(name, cfg)(imu, tpd).shape == (3,)
    imu_model = build_model("b1_imu", cfg)
    assert imu_model.gru.input_size == cfg.models.b1_imu.frame_dim
    tpd_model = build_model("b2_tpd", cfg)
    assert not any(isinstance(layer, torch.nn.AdaptiveAvgPool2d) for layer in tpd_model.modules())
    assert tpd_model.gru.input_size == cfg.models.b2_tpd.frame_dim
    fusion_model = build_model("b4_late_fusion", cfg)
    assert fusion_model.gru.input_size == cfg.models.b4_late_fusion.frame_dim * 2

def test_metrics_and_validation_threshold():
    y = np.array([0, 0, 1, 1]); p = np.array([.1, .2, .8, .9])
    metrics = binary_metrics(y, p, best_threshold(y, p))
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 1
    assert metrics["accuracy"] == metrics["balanced_accuracy"] == 1
    assert binary_metrics([0, 1], [.5, .5], .5)["roc_auc"] == .5
