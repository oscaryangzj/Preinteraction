"""把交错 CSV 拆成按被试、session 排序的传感器流与真实触摸事件。"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


TIME = "source_timestamp_ms"


def tpd_columns(sensor):
    return [f"tpd_{i}" for i in range(sensor.tpd_total)]


class DataSchemaError(ValueError):
    pass


@dataclass
class Session:
    subject: str
    session: str
    acc_t: np.ndarray
    acc: np.ndarray
    gyro_t: np.ndarray
    gyro: np.ndarray
    tpd_t: np.ndarray
    tpd: np.ndarray
    touch_down_t: np.ndarray
    touch_down_xy: np.ndarray
    grip_style: str = "unknown"


def _numeric(frame, columns, name):
    values = frame[columns].apply(pd.to_numeric, errors="coerce")
    if values.isna().any(axis=None):
        raise DataSchemaError(f"{name} 中存在缺失或非数字值")
    return np.ascontiguousarray(values.to_numpy(dtype=np.float32))


def load_subject(csv_path, subject, sensor):
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, low_memory=False)
    tpd_cols = tpd_columns(sensor)
    missing = sorted(
        {"event_type", TIME, "touch_phase", "touch_x", "touch_y"} - set(df.columns)
    )
    if missing:
        raise DataSchemaError(f"{path} 缺少基础列: {missing}")

    df[TIME] = pd.to_numeric(df[TIME], errors="coerce")
    if df[TIME].isna().any():
        raise DataSchemaError(f"{path} 含非法时间戳")
    df["event_type"] = df["event_type"].astype(str).str.lower().str.strip()
    # collection_run_id 覆盖同一次采集的所有事件；session_id 在 TPD 行可能为空。
    if "collection_run_id" in df:
        session = df["collection_run_id"].fillna("default").astype(str)
    else:
        session = df.get(
            "session_id", pd.Series("default", index=df.index)
        ).fillna("default").astype(str)
    df["_session"] = session

    result = []
    for sid, group in df.groupby("_session", sort=False):
        streams = {}
        for event, columns in (("acc", ["x", "y", "z"]), ("gyro", ["x", "y", "z"]), ("tpd", tpd_cols)):
            part = group[group.event_type == event].sort_values(TIME, kind="stable")
            if part.empty:
                break
            missing = [column for column in columns if column not in df.columns]
            if missing:
                raise DataSchemaError(f"{path} 的 {event} 流缺少列: {missing[:8]}")
            streams[event] = (
                part[TIME].to_numpy(dtype=np.float64),
                _numeric(part, columns, f"{path} 的 {event} 流"),
            )
        if len(streams) != 3:
            continue

        phase = group["touch_phase"].astype(str).str.lower().str.strip()
        touch = group[(group.event_type == "touch") & (phase == "down")].sort_values(
            TIME, kind="stable"
        )
        if touch.empty:
            touch_t = np.empty(0, np.float64)
            touch_xy = np.empty((0, 2), np.float32)
        else:
            touch_t = touch[TIME].to_numpy(dtype=np.float64)
            touch_xy = _numeric(touch, ["touch_x", "touch_y"], f"{path} 的 touch/down 流")
            valid = (
                (touch_xy[:, 0] >= 0)
                & (touch_xy[:, 0] <= sensor.screen_width)
                & (touch_xy[:, 1] >= 0)
                & (touch_xy[:, 1] <= sensor.screen_height)
            )
            if not np.all(valid):
                raise DataSchemaError(
                    f"{path} 的 touch/down 流有 {int((~valid).sum())} 个坐标超出屏幕范围"
                )
        grip_values = group.get("grip_style", pd.Series("unknown", index=group.index)).dropna().astype(str)
        grip_style = grip_values.iloc[0].strip().lower() if len(grip_values) else "unknown"
        result.append(Session(
            str(subject), str(sid),
            *streams["acc"], *streams["gyro"], *streams["tpd"],
            touch_t, touch_xy, grip_style,
        ))
    return result


def load_subjects(root, subject_ids, sensor, csv_name="fused_native_events.csv"):
    sessions = []
    for subject in subject_ids:
        sid = str(subject).zfill(3)
        sessions += load_subject(Path(root) / sid / csv_name, sid, sensor)
    return sessions


def is_right_bottom(index, sensor):
    row, col = divmod(int(index), sensor.tpd_cols)
    x = (col + 0.5) / sensor.tpd_cols * sensor.screen_width
    y = (row + 0.5) / sensor.tpd_rows * sensor.screen_height
    return is_right_bottom_xy(x, y, sensor)


def is_right_bottom_xy(x, y, sensor):
    """判断真实屏幕坐标是否位于配置定义的右下目标区域。"""
    target_width = sensor.screen_width * sensor.target_col
    target_height = sensor.screen_height * sensor.target_row
    return x >= sensor.screen_width - target_width and y >= sensor.screen_height - target_height
