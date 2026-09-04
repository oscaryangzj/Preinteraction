"""单模态消融与逐帧融合二分类模型。"""
import torch
import torch.nn as nn


NAMES = ("b1_imu", "b2_tpd", "b4_late_fusion")


class ImuEncoder(nn.Module):
    """把每个时刻的六轴 IMU 投影到统一的帧特征空间。"""
    def __init__(self, input_size, cfg):
        super().__init__()
        self.frame_projection = nn.Sequential(
            nn.Linear(input_size, cfg.frame_dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.frame_projection(x)


class TpdEncoder(nn.Module):
    """逐帧提取配置所定义网格的空间特征。"""
    def __init__(self, cfg, sensor):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, ceil_mode=True),
        )
        pooled_rows = (sensor.tpd_rows + 3) // 4
        pooled_cols = (sensor.tpd_cols + 3) // 4
        self.frame_projection = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(32 * pooled_rows * pooled_cols, cfg.frame_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        batch, steps = x.shape[:2]
        x = self.cnn(x.reshape(batch * steps, *x.shape[2:]))
        x = self.frame_projection(x)
        return x.reshape(batch, steps, -1)


class BinaryModel(nn.Module):
    def __init__(self, name, cfg, sensor):
        super().__init__()
        if name not in NAMES:
            raise ValueError(f"未知模型 {name}; 可选 {NAMES}")
        self.name = name
        if name == "b1_imu":
            self.imu_encoder = ImuEncoder(6, cfg)
            sequence_dim = cfg.frame_dim
        elif name == "b2_tpd":
            self.tpd_encoder = TpdEncoder(cfg, sensor)
            sequence_dim = cfg.frame_dim
        else:
            self.imu_encoder = ImuEncoder(6, cfg)
            self.tpd_encoder = TpdEncoder(cfg, sensor)
            sequence_dim = cfg.frame_dim * 2
        self.gru = nn.GRU(sequence_dim, cfg.gru_hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(cfg.gru_hidden, cfg.gru_hidden), nn.ReLU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.gru_hidden, 1),
        )

    def forward(self, imu, tpd):
        if self.name == "b1_imu":
            sequence = self.imu_encoder(imu)
        elif self.name == "b2_tpd":
            sequence = self.tpd_encoder(tpd)
        else:
            sequence = torch.cat([self.imu_encoder(imu), self.tpd_encoder(tpd)], dim=-1)
        _, hidden = self.gru(sequence)
        return self.head(hidden[-1]).squeeze(-1)


def build_model(name, cfg):
    return BinaryModel(name, getattr(cfg.models, name), cfg.sensor)
