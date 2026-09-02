"""读取并检查 config.yaml。"""
from pathlib import Path
from types import SimpleNamespace

import yaml


class ConfigError(ValueError):
    pass


def _namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(value)
    return value


def load_config(path="config.yaml"):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    for section in ("project", "sensor", "data", "models", "train"):
        if section not in raw:
            raise ConfigError(f"config 缺少 {section} 段")

    cfg = _namespace(raw)
    cfg.path = path
    cfg.data_dir = (path.parent / cfg.project.data_dir).resolve()
    cfg.output_dir = (path.parent / cfg.project.output_dir).resolve()

    s, d, models = cfg.sensor, cfg.data, cfg.models
    if s.tpd_rows * s.tpd_cols != s.tpd_total:
        raise ConfigError("sensor.tpd_total 必须等于 tpd_rows * tpd_cols")
    if s.screen_width <= 0 or s.screen_height <= 0 or s.tpd_noise < 0:
        raise ConfigError("屏幕尺寸必须为正数，TPD 噪声阈值不能为负数")
    if not 0 < s.target_row <= 1 or not 0 < s.target_col <= 1:
        raise ConfigError("sensor.target_row/target_col 必须在 (0,1] 内")
    if d.sample_rate_hz <= 0 or d.window_frames < 2:
        raise ConfigError("sample_rate_hz 必须>0，window_frames 必须>=2")
    if not d.subjects or len(set(d.subjects)) != len(d.subjects):
        raise ConfigError("data.subjects 必须非空且不能重复")
    if not d.horizons_ms or any(h <= 0 for h in d.horizons_ms):
        raise ConfigError("data.horizons_ms 必须全部为正数")
    if d.min_touch_down_interval_ms < 0:
        raise ConfigError("min_touch_down_interval_ms 不能为负数")
    splits = [float(getattr(d.split, name)) for name in ("train", "val", "test")]
    if any(value <= 0 for value in splits) or abs(sum(splits) - 1.0) > 1e-9:
        raise ConfigError("data.split 的 train/val/test 必须为正数且总和为1")
    for name in models.names:
        if not hasattr(models, name):
            raise ConfigError(f"models.names 中的 {name} 没有对应配置")
        model = getattr(models, name)
        if model.epochs <= 0 or model.batch_size <= 0 or model.patience <= 0:
            raise ConfigError(f"models.{name} 的 epochs、batch_size、patience 必须为正数")
        if name.startswith("b6_"):
            if model.left_cols < 1 or model.left_cols > s.tpd_cols:
                raise ConfigError(f"models.{name}.left_cols 必须在 [1, tpd_cols]")
            if model.col_start < 0 or model.col_start + model.left_cols > s.tpd_cols:
                raise ConfigError(f"models.{name}.col_start+left_cols 超出 tpd_cols")
            if model.trace_tau_ms <= 0:
                raise ConfigError(f"models.{name}.trace_tau_ms 必须为正")
            for attr in ("spatial_channels", "trace_hidden", "fusion_hidden"):
                if getattr(model, attr) <= 0:
                    raise ConfigError(f"models.{name}.{attr} 必须为正")
            continue
        if len(model.channels) != len(model.dilations):
            raise ConfigError(f"models.{name}.channels 与 dilations 长度必须一致")
    return cfg
