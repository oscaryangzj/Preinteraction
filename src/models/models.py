"""单模态消融与双路 CRNN 后融合二分类模型。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


EDGE_CONCAT_NAMES = ("b3_edge_concat_last", "b3_edge_concat_last_tail")
TIME_SURFACE_NAME = "b5_time_surface_residual"
NAMES = ("b1_imu", "b2_tpd", *EDGE_CONCAT_NAMES, "b4_late_fusion", TIME_SURFACE_NAME)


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
    """逐帧提取 40x18 空间特征，再用单向 GRU 编码时间变化。"""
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


class EdgeFeatureExtractor(nn.Module):
    """逐帧提取固定 k=2 的左、右、下边缘 energy/centroid/spread。"""

    def __init__(self, rows, cols):
        super().__init__()
        if rows < 2 or cols < 2:
            raise ValueError("TPD 网格至少需要 2 行 2 列")
        self.register_buffer(
            "row_position", (torch.arange(rows, dtype=torch.float32) + 0.5) / rows
        )
        self.register_buffer(
            "col_position", (torch.arange(cols, dtype=torch.float32) + 0.5) / cols
        )

    @staticmethod
    def _moments(profile, position):
        energy = profile.sum(dim=-1)
        denominator = energy.clamp_min(1e-8)
        centroid = (profile * position).sum(dim=-1) / denominator
        centroid = torch.where(energy > 1e-8, centroid, torch.full_like(centroid, 0.5))
        variance = (
            profile * (position - centroid.unsqueeze(-1)).square()
        ).sum(dim=-1) / denominator
        spread = torch.sqrt(variance.clamp_min(0))
        spread = torch.where(energy > 1e-8, spread, torch.zeros_like(spread))
        return torch.stack((torch.log1p(energy), centroid, spread), dim=-1)

    def forward(self, tpd):
        if tpd.ndim != 5 or tpd.shape[2] != 1:
            raise ValueError(f"TPD 输入应为 [B,T,1,H,W]，实际 {tuple(tpd.shape)}")
        x = tpd[:, :, 0].clamp_min(0)
        left_profile = x[..., :, :2].sum(dim=-1)
        right_profile = x[..., :, -2:].sum(dim=-1)
        bottom_profile = x[..., -2:, :].sum(dim=-2)
        return torch.cat((
            self._moments(left_profile, self.row_position),
            self._moments(right_profile, self.row_position),
            self._moments(bottom_profile, self.col_position),
        ), dim=-1)


def temporal_delta(x):
    """保持序列长度的一阶差分；第一帧差分固定为零。"""
    return torch.cat((torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]), dim=1)


class EdgeEarlyConcatModel(nn.Module):
    """TPD 边缘 18 维与 IMU 12 维逐帧直接拼接，再由单个 GRU 建模。"""

    def __init__(self, name, cfg, sensor):
        super().__init__()
        if name not in EDGE_CONCAT_NAMES:
            raise ValueError(f"未知边缘拼接模型 {name}")
        self.name = name
        self.readout = "last" if name.endswith("_last") else "last_tail"
        hidden = cfg.gru_hidden
        self.edge_features = EdgeFeatureExtractor(sensor.tpd_rows, sensor.tpd_cols)
        self.input_norm = nn.BatchNorm1d(30)
        self.fusion = nn.Sequential(
            nn.Linear(30, hidden), nn.SiLU(), nn.LayerNorm(hidden),
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        head_in = hidden if self.readout == "last" else hidden * 2
        head_hidden = max(hidden // 2, 1)
        self.head = nn.Sequential(
            nn.Linear(head_in, head_hidden), nn.SiLU(),
            nn.Dropout(cfg.dropout), nn.Linear(head_hidden, 1),
        )

    def forward(self, imu, tpd):
        edge = self.edge_features(tpd)
        edge_input = torch.cat((edge, temporal_delta(edge)), dim=-1)
        imu_input = torch.cat((imu, temporal_delta(imu)), dim=-1)
        fused_input = torch.cat((edge_input, imu_input), dim=-1)
        batch, steps, features = fused_input.shape
        fused_input = self.input_norm(fused_input.reshape(batch * steps, features))
        fused_input = fused_input.reshape(batch, steps, features)
        sequence, _ = self.gru(self.fusion(fused_input))
        last = sequence[:, -1]
        if self.readout == "last":
            summary = last
        else:
            tail = sequence[:, -min(3, steps):].mean(dim=1)
            summary = torch.cat((last, tail), dim=-1)
        return self.head(summary).squeeze(-1)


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


class TimeSurfaceResidualModel(nn.Module):
    """用 endpoint [time-surface, TPD] 小图对冻结的 IMU logit 做有界修正。"""

    def __init__(self, cfg):
        super().__init__()
        model_cfg = getattr(cfg.models, TIME_SURFACE_NAME)
        self.name = TIME_SURFACE_NAME
        self.delta_max = float(model_cfg.delta_max)
        self.base = BinaryModel("b1_imu", cfg.models.b1_imu, cfg.sensor)
        for parameter in self.base.parameters():
            parameter.requires_grad = False

        hidden = model_cfg.trace_hidden
        self.trace_encoder = nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 2)),
            nn.Flatten(), nn.Linear(16 * 4 * 2, hidden), nn.ReLU(),
        )
        self.gate = nn.Linear(hidden, 1)
        self.residual = nn.Sequential(
            nn.Linear(cfg.models.b1_imu.gru_hidden + hidden, hidden), nn.SiLU(),
            nn.Dropout(model_cfg.dropout), nn.Linear(hidden, 1),
        )
        nn.init.constant_(self.gate.bias, -2.0)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def load_base_state(self, state):
        self.base.load_state_dict(state)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, imu, tpd_image):
        if tpd_image.ndim != 4 or tpd_image.shape[1] != 2:
            raise ValueError(
                f"time-surface 输入应为 [B,2,H,W]，实际 {tuple(tpd_image.shape)}"
            )
        with torch.no_grad():
            imu_hidden = self.base.imu_encoder(imu)
            base_logit = self.base.head(imu_hidden).squeeze(-1)
        trace_hidden = self.trace_encoder(tpd_image)
        gate = torch.sigmoid(self.gate(trace_hidden)).squeeze(-1)
        available = (tpd_image[:, 0].abs().sum(dim=(1, 2)) > 0).to(gate.dtype)
        residual = self.residual(
            torch.cat((imu_hidden, trace_hidden), dim=-1)
        ).squeeze(-1)
        return base_logit + available * gate * self.delta_max * torch.tanh(residual)


def build_model(name, cfg):
    if name in EDGE_CONCAT_NAMES:
        return EdgeEarlyConcatModel(name, getattr(cfg.models, name), cfg.sensor)
    if name == TIME_SURFACE_NAME:
        return TimeSurfaceResidualModel(cfg)
    return BinaryModel(name, getattr(cfg.models, name), cfg.sensor)
