#!/usr/bin/env python3
"""将一次采集的 IMU、TPD 和 touch 原生事件合并为稀疏宽表 CSV。"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from src.config import load_config


BASE_FIELDS = (
    "collection_run_id", "session_id", "event_type", "source_timestamp_ms",
    "source_sequence", "x", "y", "z", "touch_phase", "touch_x", "touch_y",
    "screen_width", "screen_height", "orientation",
    "grip_style",
)


def _tpd_grid(raw):
    """解析 LineData 之前的二维主矩阵；LineData 暂不写入模型输入。"""
    matrix_text = raw.split("LineData=", 1)[0]
    rows = [
        [int(value) for value in re.findall(r"[-+]?\d+", line)]
        for line in matrix_text.splitlines()
        if line.strip()
    ]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("TPD 主矩阵不是规则二维数组")
    return rows


def fuse(input_dir, output=None, config="config.yaml", grip_style=None):
    input_dir = Path(input_dir)
    output = Path(output) if output else input_dir / "fused_native_events.csv"
    sensor = load_config(config).sensor
    expected_shape = (sensor.tpd_rows, sensor.tpd_cols)

    with (input_dir / "collection_run_metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    run_id = str(metadata["collectionRunId"])
    session_id = str(metadata.get("collectorSessionId", "default"))
    screen = metadata["screen"]
    common = {
        "collection_run_id": run_id,
        "session_id": session_id,
        "screen_width": screen["physicalWidthPx"],
        "screen_height": screen["physicalHeightPx"],
        "orientation": screen.get("orientation", ""),
        "grip_style": str(grip_style or metadata.get("gripStyle", "unknown")).lower(),
    }

    events = []
    with (input_dir / "imu_continuous.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            event_type = row.get("sensor", "").strip().lower()
            if event_type not in {"acc", "gyro"}:
                continue
            if row.get("collection_run_id") and row["collection_run_id"] != run_id:
                raise ValueError("IMU 与 metadata 的 collectionRunId 不一致")
            events.append({
                **common,
                "event_type": event_type,
                "source_timestamp_ms": row["timestamp_ms"],
                "source_sequence": row.get("global_seq", row.get("source_seq", "")),
                "x": row["x"], "y": row["y"], "z": row["z"],
            })

    found_tpd = False
    with (input_dir / "diffdata_continuous.jsonl").open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if "raw" not in record:
                if record.get("collectionRunId") not in (None, run_id):
                    raise ValueError("TPD 与 metadata 的 collectionRunId 不一致")
                continue
            grid = _tpd_grid(record["raw"])
            current_shape = (len(grid), len(grid[0]))
            if current_shape != expected_shape:
                raise ValueError(
                    f"TPD 主矩阵尺寸为 {current_shape}，"
                    f"但 config.yaml 配置为 {expected_shape}"
                )
            found_tpd = True
            values = [value for row in grid for value in row]
            events.append({
                **common,
                "event_type": "tpd",
                "source_timestamp_ms": record["timestampMs"],
                "source_sequence": record.get("sequence", ""),
                **{f"tpd_{index}": value for index, value in enumerate(values)},
            })

    if not found_tpd:
        raise ValueError("没有找到 TPD 事件")

    for touch in metadata.get("touchEvents", []):
        phase = str(touch.get("phase", "")).lower()
        if phase not in {"down", "move", "up"}:
            continue
        events.append({
            **common,
            "event_type": "touch",
            "source_timestamp_ms": touch["timestampMs"],
            "source_sequence": touch.get("globalSeq", ""),
            "touch_phase": phase,
            "touch_x": touch["x"],
            "touch_y": touch["y"],
        })

    events.sort(key=lambda row: (float(row["source_timestamp_ms"]), str(row["event_type"])))
    tpd_fields = [f"tpd_{index}" for index in range(sensor.tpd_total)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[*BASE_FIELDS, *tpd_fields])
        writer.writeheader()
        writer.writerows(events)

    counts = Counter(row["event_type"] for row in events)
    print(
        f"wrote {output}: TPD={sensor.tpd_rows}x{sensor.tpd_cols}, "
        f"events={dict(counts)}"
    )
    return output, expected_shape, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path, help="单次采集目录")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--grip-style", choices=("wrap", "bottom", "unknown"), default=None)
    args = parser.parse_args()
    fuse(args.input_dir, args.output, args.config, args.grip_style)


if __name__ == "__main__":
    main()
