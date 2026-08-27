from types import SimpleNamespace

import pandas as pd

from viz_data.viz_touch_points import (
    classify_touch_downs,
    load_touch_downs,
    plot_touch_downs,
)


def _sensor():
    return SimpleNamespace(
        screen_width=100,
        screen_height=200,
        target_col=.25,
        target_row=.15,
    )


def test_touch_down_plot_filters_phases_and_counts_regions(tmp_path):
    csv_path = tmp_path / "fused_native_events.csv"
    pd.DataFrame([
        {"event_type": "touch", "touch_phase": "down", "touch_x": 10, "touch_y": 20},
        {"event_type": "TOUCH", "touch_phase": " DOWN ", "touch_x": 75, "touch_y": 170},
        {"event_type": "touch", "touch_phase": "down", "touch_x": 99, "touch_y": 199},
        {"event_type": "touch", "touch_phase": "up", "touch_x": 99, "touch_y": 199},
        {"event_type": "acc", "touch_phase": None, "touch_x": None, "touch_y": None},
    ]).to_csv(csv_path, index=False)

    touches = load_touch_downs(csv_path, _sensor())
    assert len(touches) == 3
    assert classify_touch_downs(touches, _sensor()).tolist() == [False, True, True]

    output = tmp_path / "touches.png"
    assert plot_touch_downs(touches, _sensor(), output) == (2, 1)
    assert output.stat().st_size > 0
