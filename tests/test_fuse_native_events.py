import csv
import json
from pathlib import Path

from src.config import load_config
from scripts.fuse_native_events import fuse


CONFIG = Path(__file__).parents[1] / "config.yaml"


def test_fuse_native_events(tmp_path):
    sensor = load_config(CONFIG).sensor
    metadata = {
        "collectionRunId": "run-1",
        "collectorSessionId": "session-1",
        "screen": {"physicalWidthPx": 100, "physicalHeightPx": 200, "orientation": "portrait"},
        "touchEvents": [
            {"phase": "down", "timestampMs": 30, "globalSeq": 3, "x": 80, "y": 150},
        ],
    }
    (tmp_path / "collection_run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with (tmp_path / "imu_continuous.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=(
            "collection_run_id", "global_seq", "timestamp_ms", "sensor", "x", "y", "z",
        ))
        writer.writeheader()
        writer.writerow({"collection_run_id": "run-1", "global_seq": 1, "timestamp_ms": 10,
                         "sensor": "acc", "x": 1, "y": 2, "z": 3})
        writer.writerow({"collection_run_id": "run-1", "global_seq": 2, "timestamp_ms": 20,
                         "sensor": "gyro", "x": 4, "y": 5, "z": 6})
    values = list(range(1, sensor.tpd_total + 1))
    values[0] *= -1
    lines = [
        " ".join(map(str, values[start:start + sensor.tpd_cols]))
        for start in range(0, sensor.tpd_total, sensor.tpd_cols)
    ]
    records = [
        {"schema": "preinteraction.diffdata.v1", "collectionRunId": "run-1", "pollIntervalMs": 12},
        {"sequence": 1, "timestampMs": 15,
         "raw": "\n".join([*lines, "LineData= 9, 8, 7, 6, 5,"])},
    ]
    (tmp_path / "diffdata_continuous.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )

    output, shape, counts = fuse(tmp_path, config=CONFIG, grip_style="wrap")
    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert shape == (sensor.tpd_rows, sensor.tpd_cols)
    assert counts == {"acc": 1, "gyro": 1, "tpd": 1, "touch": 1}
    assert [row["event_type"] for row in rows] == ["acc", "tpd", "gyro", "touch"]
    tpd = next(row for row in rows if row["event_type"] == "tpd")
    assert [int(tpd[f"tpd_{index}"]) for index in range(sensor.tpd_total)] == values
    assert f"tpd_{sensor.tpd_total}" not in tpd
    touch = next(row for row in rows if row["event_type"] == "touch")
    assert (touch["touch_phase"], touch["touch_x"], touch["touch_y"]) == ("down", "80", "150")
    assert touch["grip_style"] == "wrap"
