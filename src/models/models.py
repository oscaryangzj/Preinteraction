"""单模态消融、双路 CRNN 后融合，以及 B6 因果余迹残差二分类模型。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


NAMES = (
    "b1_imu",
    "b2_tpd",
    "b4_late_fusion",
    "b6_causal_left_trace_residual",
    "b6_causal_right_trace_residual",
)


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
        return self.forward_sequence(x)[:, -1]

    def forward_sequence(self, x):
        x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        output, _ = self.gru(x)
        return output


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


class ConvGRUCell(nn.Module):
    """单步因果 ConvGRU 单元；隐藏状态保留空间布局。"""

    def __init__(self, input_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        self.conv_zr = nn.Conv2d(
            input_channels + hidden_channels, 2 * hidden_channels,
            kernel_size, padding=padding,
        )
        self.conv_g = nn.Conv2d(
            input_channels + hidden_channels, hidden_channels,
            kernel_size, padding=padding,
        )

    def forward(self, x, h):
        combined = torch.cat([x, h], dim=1)
        z, r = self.conv_zr(combined).chunk(2, dim=1)
        z = torch.sigmoid(z)
        r = torch.sigmoid(r)
        g = torch.tanh(self.conv_g(torch.cat([x, r * h], dim=1)))
        return (1 - z) * h + z * g


class ConvGRU(nn.Module):
    """严格因果的单向 ConvGRU，逐帧返回所有前缀隐藏状态 [B, T, C, H, W]。"""

    def __init__(self, input_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.cell = ConvGRUCell(input_channels, hidden_channels, kernel_size)

    def forward(self, x):
        B, T, C, H, W = x.shape
        h = torch.zeros(B, self.cell.hidden_channels, H, W, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(T):
            h = self.cell(x[:, t], h)
            outputs.append(h)
        return torch.stack(outputs, dim=1)


class LeftTraceEncoder(nn.Module):
    """4 通道 B6 余迹输入 -> 逐前缀 [B, T, trace_hidden] 序列。

    不做横向 pooling；纵向 7x1 卷积后做 max+mean 拼接。
    """

    def __init__(self, in_channels, spatial_channels, trace_hidden, dropout):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, spatial_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(spatial_channels, spatial_channels, kernel_size=(5, 3), padding=(2, 1)),
            nn.SiLU(),
        )
        self.conv_gru = ConvGRU(spatial_channels, spatial_channels, kernel_size=3)
        self.agg_conv = nn.Sequential(
            nn.Conv2d(spatial_channels, spatial_channels, kernel_size=(7, 1), padding=(3, 0)),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(2 * spatial_channels, trace_hidden),
            nn.SiLU(),
            nn.LayerNorm(trace_hidden),
            nn.Dropout(dropout),
        )

    def forward(self, trace):
        # trace: [B, T, C=4, H, W]
        B, T, C, H, W = trace.shape
        stem = self.stem(trace.reshape(B * T, C, H, W))
        stem = stem.reshape(B, T, *stem.shape[1:])
        h_seq = self.conv_gru(stem)  # [B, T, C_spatial, H, W]
        T_spatial = self.agg_conv(h_seq.reshape(B * T, *h_seq.shape[2:]))
        T_spatial = T_spatial.reshape(B, T, *T_spatial.shape[1:])
        feat = T_spatial.reshape(B * T, *T_spatial.shape[2:])  # [B*T, C_spatial, H, W]
        max_p = feat.amax(dim=(2, 3))
        mean_p = feat.mean(dim=(2, 3))
        pooled = torch.cat([max_p, mean_p], dim=1)  # [B*T, 2*C_spatial]
        return self.proj(pooled).reshape(B, T, -1)


class CausalLeftTraceResidualModel(nn.Module):
    """B6：冻结 B1 主分支 + 余迹门控修正。

    forward 返回 final_logit[:, -1]；forward_with_aux 提供 prefix 调试信息。
    """

    def __init__(self, name, cfg, b1_cfg, sensor):
        super().__init__()
        if name not in NAMES:
            raise ValueError(f"未知模型 {name}; 可选 {NAMES}")
        self.name = name
        self.dropout = nn.Dropout(cfg.dropout)
        # IMU 主分支：复用 B1 的 ImuEncoder + head。
        self.imu_encoder = ImuEncoder(6, b1_cfg)
        self.imu_head = nn.Sequential(
            nn.Linear(b1_cfg.gru_hidden, b1_cfg.gru_hidden), nn.ReLU(),
            nn.Dropout(b1_cfg.dropout), nn.Linear(b1_cfg.gru_hidden, 1),
        )
        self.trace_encoder = LeftTraceEncoder(
            in_channels=4,
            spatial_channels=cfg.spatial_channels,
            trace_hidden=cfg.trace_hidden,
            dropout=cfg.dropout,
        )
        fusion_in = b1_cfg.gru_hidden + cfg.trace_hidden
        self.fusion_gru = nn.GRU(fusion_in, cfg.fusion_hidden, batch_first=True)
        self.gate = nn.Linear(cfg.trace_hidden, 1)
        self.correction_mlp = nn.Sequential(
            nn.Linear(cfg.fusion_hidden, cfg.fusion_hidden), nn.SiLU(),
            nn.Linear(cfg.fusion_hidden, 1),
        )
        self._zero_init_tail()
        self._freeze_imu()

    def _zero_init_tail(self):
        # correction 最后一层零初始化，使 avail*gate*correction 严格等于 0。
        # 此时 final_logit = imu_logits + 0 = imu_logits，无论 gate 取何值。
        last_linear = self.correction_mlp[-1]
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)
        # gate 全零：sigmoid(0) = 0.5。仅用于回退 gate 梯度，不影响最终输出。
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def _freeze_imu(self):
        for module in (self.imu_encoder, self.imu_head):
            for p in module.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        self.imu_encoder.eval()
        self.imu_head.eval()
        return self

    def _trace_available(self, trace):
        # trace: [B, T, 4, H, W]；available[t] 表示从起点到 t 是否出现过非零事件。
        any_event = (trace != 0).any(dim=(2, 3, 4))  # [B, T]
        return torch.cumsum(any_event.float(), dim=1) > 0  # [B, T] bool

    def forward(self, imu, tpd_trace):
        return self.forward_with_aux(imu, tpd_trace)["logit"]

    def forward_with_aux(self, imu, tpd_trace):
        imu_seq = self.imu_encoder.forward_sequence(imu)  # [B, T, imu_hidden]
        imu_logits = self.imu_head(imu_seq).squeeze(-1)  # [B, T]
        trace_seq = self.trace_encoder(tpd_trace)  # [B, T, trace_hidden]
        fusion_in = torch.cat([imu_seq, trace_seq], dim=-1)
        fusion_out, _ = self.fusion_gru(fusion_in)  # [B, T, fusion_hidden]
        gate = torch.sigmoid(self.gate(trace_seq).squeeze(-1))  # [B, T]
        correction = self.correction_mlp(self.dropout(fusion_out)).squeeze(-1)  # [B, T]
        available = self._trace_available(tpd_trace).to(gate.dtype)  # [B, T]
        final_logit = imu_logits + available * gate * correction
        return {
            "logit": final_logit[:, -1],
            "prefix_logits": final_logit,
            "imu_prefix_logits": imu_logits,
            "gates": gate,
            "available": available,
            "trace_features": trace_seq,
        }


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
        elif name == "b4_late_fusion":
            self.imu_encoder = ImuEncoder(6, cfg)
            self.tpd_encoder = TpdEncoder(cfg)
            head_in = cfg.gru_hidden * 2
        else:
            raise ValueError(f"{name} 不应通过 BinaryModel 构建，请用 build_model")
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
    if name.startswith("b6_"):
        return CausalLeftTraceResidualModel(
            name, getattr(cfg.models, name), cfg.models.b1_imu, cfg.sensor,
        )
    return BinaryModel(name, getattr(cfg.models, name), cfg.sensor)
