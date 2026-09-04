"""单模态消融与双路 CRNN 后融合二分类模型。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


NAMES = ("b1_imu", "b2_tpd", "b4_late_fusion")


class CausalConv(nn.Module):
    def __init__(self, cin, cout, kernel, dilation, dropout):
        super().__init__()
        self.left = (kernel - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, kernel, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(F.relu(self.conv(F.pad(x, (self.left, 0)))))


class ImuEncoder(nn.Module):
    def __init__(self, input_size, cfg):
        super().__init__()
        layers, cin = [], input_size
        for cout, dilation in zip(cfg.channels, cfg.dilations):
            layers.append(CausalConv(cin, cout, cfg.kernel_size, dilation, cfg.dropout))
            cin = cout
        self.cnn = nn.Sequential(*layers)
        self.gru = nn.GRU(cin, cfg.gru_hidden, batch_first=True)

    def forward(self, x):
        x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        _, hidden = self.gru(x)
        return hidden[-1]


class TpdEncoder(nn.Module):
    """逐帧提取配置所定义网格的空间特征，再用单向 GRU 编码时间变化。"""
    def __init__(self, cfg):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 3)),
        )
        self.frame_projection = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(32 * 5 * 3, cfg.gru_hidden),
            nn.ReLU(),
        )
        self.gru = nn.GRU(cfg.gru_hidden, cfg.gru_hidden, batch_first=True)

    def forward(self, x):
        batch, steps = x.shape[:2]
        x = self.cnn(x.reshape(batch * steps, *x.shape[2:]))
        x = self.frame_projection(x)
        x = x.reshape(batch, steps, -1)
        _, hidden = self.gru(x)
        return hidden[-1]


class BinaryModel(nn.Module):
    def __init__(self, name, cfg, sensor):
        super().__init__()
        if name not in NAMES:
            raise ValueError(f"未知模型 {name}; 可选 {NAMES}")
        self.name = name
        if name == "b1_imu":
            self.imu_encoder = ImuEncoder(6, cfg)
            head_in = cfg.gru_hidden
        elif name == "b2_tpd":
            self.tpd_encoder = TpdEncoder(cfg)
            head_in = cfg.gru_hidden
        else:
            self.imu_encoder = ImuEncoder(6, cfg)
            self.tpd_encoder = TpdEncoder(cfg)
            head_in = cfg.gru_hidden * 2
        self.head = nn.Sequential(
            nn.Linear(head_in, cfg.gru_hidden), nn.ReLU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.gru_hidden, 1),
        )

    def forward(self, imu, tpd):
        if self.name == "b1_imu":
            hidden = self.imu_encoder(imu)
        elif self.name == "b2_tpd":
            hidden = self.tpd_encoder(tpd)
        else:
            hidden = torch.cat([self.imu_encoder(imu), self.tpd_encoder(tpd)], dim=-1)
        return self.head(hidden).squeeze(-1)


def build_model(name, cfg):
    return BinaryModel(name, getattr(cfg.models, name), cfg.sensor)
