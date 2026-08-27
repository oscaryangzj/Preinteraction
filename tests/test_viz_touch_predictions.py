from types import SimpleNamespace

import numpy as np

from viz_data.viz_touch_predictions import plot_touch_predictions


def test_plot_touch_predictions_counts_and_saves(tmp_path):
    sensor = SimpleNamespace(
        screen_width=100, screen_height=200, target_col=.25, target_row=.15,
    )
    anchors = [
        SimpleNamespace(touch_x=10, touch_y=20),
        SimpleNamespace(touch_x=20, touch_y=30),
        SimpleNamespace(touch_x=80, touch_y=180),
        SimpleNamespace(touch_x=90, touch_y=190),
    ]
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([.1, .2, .9, .7])
    output = tmp_path / "touch_predictions.png"

    assert plot_touch_predictions(
        anchors, y_true, probabilities, .75, sensor, output, "model, h=100"
    ) == (3, 1)
    assert output.stat().st_size > 0
