# B6 Causal Left-Trace Residual：实现规格

本文档用于交给另一个 AI agent 直接实现代码。目标不是继续还原 TPD raw level，而是把当前 CSV 中的 TPD 一阶差分视为有符号事件流，在严格因果的 15 帧窗口内提取左侧余迹的强度、先后顺序和空间移动，并让它作为辅助证据修正 IMU 主模型。

## 1. 本版固定决策

- 新模型名：`b6_causal_left_trace_residual`。
- 每个样本继续使用 15 个查询时刻，窗口终点仍为 `touch_down - horizon_ms`。
- IMU 输入不变：`[B, 15, 6]`。
- TPD 只使用左侧前 6 列，默认输入区域为 `[row=0:40, col=0:6]`。
- B6 直接读取 `Session.tpd` 中的原生 signed 一阶差分，不使用前缀还原的 relative level。
- B6 完全忽略 `sensor.tpd_noise=30`：不做 deadband、不按 30 清零，任意正差分和负差分都保留。
- 不做每个样本独立归一化，因为那会抹掉样本之间的真实幅值差异。
- TPD 用来修正 IMU，而不是替代 IMU。模型初始状态必须等价于已经训练好的 B1。
- 所有时序模块必须严格因果：第 `t` 个输出只能依赖第 `0..t` 帧及更早的原生事件。

## 2. 为什么不使用 count/mass

“当前连续正差分次数 + 当前正 run 总量”只描述同一个 taxel 是否持续增加，不能完整描述余迹：

- 余迹移动时，通常是相邻 taxel 依次激活，而不是同一 taxel 长时间连续为正。
- 正前缘和负尾缘共同描述移动方向；只保留正值会丢掉一半结构。
- 把 15 帧提前压成 endpoint 两张图会丢失出现顺序。

因此 B6 应保留一个左侧有符号时空事件体，并通过因果 ConvGRU 学习“某个位置先变化，随后相邻位置变化”的路径。

## 3. B6 的 TPD 输入定义

### 3.1 查询时间轴

对某个样本，查询时间记为：

```text
q[0] < q[1] < ... < q[14] = touch_down - horizon_ms
```

查询时间与现有 `align_window()` 完全相同。IMU 仍使用现有 backward-as-of 结果。

### 3.2 原生差分只消费一次

不能先把差分 backward-as-of 到 15 帧再送入 B6。差分不是 level；这样做可能：

- 多个查询时刻命中同一个原生帧，导致同一差分重复出现；
- 一个查询区间跨过多个原生帧，只保留最后一个差分，导致事件丢失。

必须直接在 `session.tpd_t/session.tpd` 原生时间轴上，将每个事件分入唯一的查询区间。

第一帧作为窗口起点：

```text
feature[0] = 0
```

对 `t=1..14`，处理满足以下条件的所有原生 TPD 差分：

```text
q[t-1] < native_timestamp <= q[t]
```

每个原生事件只能进入一个区间。

### 3.3 每帧四个通道

设某个查询区间内的原生差分为 `d_e[row, col]`。在左侧前 6 列分别聚合正、负幅值：

```python
positive[t] = sum(max(d_e, 0) for e in interval_t)
negative[t] = sum(max(-d_e, 0) for e in interval_t)
```

注意正、负幅值必须分开聚合，不能先把多个 signed delta 求和，否则同一区间中的正负事件会互相抵消。

另外，为每个 taxel 维护最近一次正/负事件的原生时间戳：

```python
last_positive_ms[row, col]
last_negative_ms[row, col]
```

任意 `d_e > 0` 更新 `last_positive_ms`；任意 `d_e < 0` 更新 `last_negative_ms`；`d_e == 0` 不更新时间。这里不使用 30 或任何其他阈值。

在查询时刻 `q[t]` 生成两个时间表面：

```python
positive_recency[t] = exp(-(q[t] - last_positive_ms) / tau_ms)
negative_recency[t] = exp(-(q[t] - last_negative_ms) / tau_ms)
```

从未发生过对应事件的 taxel 取 0。`tau_ms` 是记忆衰减常数，不是噪声阈值；建议初始值为 100 ms，并放入 B6 配置。

最终 B6 TPD 输入形状：

```text
[B, T=15, C=4, H=40, W=6]

C0: positive magnitude
C1: negative magnitude
C2: positive recency
C3: negative recency
```

这四个通道分别表达：

- 当前区间增加了多少；
- 当前区间减少了多少；
- 正变化最近何时经过这里；
- 负变化最近何时经过这里。

相邻 taxel 的 recency 梯度提供移动方向，例如沿行方向出现 `0.3, 0.6, 0.9`，表示较新的事件逐步移动到了后面的 taxel。

### 3.4 幅值归一化

只使用训练集拟合两个全局尺度：

```python
positive_scale = P99(train positive magnitude 的非零值)
negative_scale = P99(train negative magnitude 的非零值)
```

然后：

```python
positive /= max(positive_scale, 1.0)
negative /= max(negative_scale, 1.0)
```

第一版不要裁剪，不要按样本标准化，也不要按 taxel 单独标准化。这样可以保留不同样本和不同位置之间的强弱关系。recency 已在 `[0, 1]` 内，不再归一化。

如果极端值导致训练不稳定，可以在后续消融中尝试 `log1p`；不要在第一版同时引入，避免改变幅值语义。

## 4. TPD 余迹编码器

### 4.1 每帧空间 stem

每帧输入为 `[B, 4, 40, 6]`。建议使用共享权重的小型 2D-CNN：

```text
Conv2d(4, 8, kernel=3x3, padding=1)
SiLU
Conv2d(8, 16, kernel=5x3, padding=2x1)
SiLU
```

约束：

- 不要在 stem 中做横向 pooling；6 列已经很窄，过早池化会抹掉细线和横向移动。
- 不使用把每个样本幅值重新拉平的空间归一化。
- `5x3` 卷积用于观察较长的纵向局部线段，同时允许少量横向偏移。

stem 输出：

```text
[B, 16, 40, 6]
```

### 4.2 因果 ConvGRU

将 15 帧 stem 特征按顺序送入单向 ConvGRU：

```text
H[t] = ConvGRU(frame_feature[t], H[t-1])
```

建议配置：

```text
input_channels = 16
hidden_channels = 16
kernel_size = 3x3
```

ConvGRU 的隐藏状态保留空间布局。`3x3` 隐藏卷积允许模型比较：

- 当前 taxel 的事件；
- 上一帧同一 taxel 的状态；
- 上一帧周围 8 个相邻 taxel 的状态。

因此它能学习纵向、横向或轻微斜向移动。禁止 bidirectional ConvGRU，也禁止任何读取未来帧的时间 padding。

ConvGRU 应返回所有前缀状态：

```text
[B, 15, 16, 40, 6]
```

而不是只返回最后一帧，以便后续逐前缀融合和因果测试。

### 4.3 余迹空间汇聚

对每个 `H[t]` 使用共享的纵向卷积：

```text
Conv2d(16, 16, kernel=7x1, padding=3x0)
SiLU
```

然后同时做全局 max pooling 和 average pooling：

```text
max_feature[t]  = spatial_max(...)
mean_feature[t] = spatial_mean(...)
```

拼接后通过：

```text
Linear(32, trace_hidden=32)
SiLU
LayerNorm(32)
```

得到：

```text
trace_sequence: [B, 15, 32]
```

max pooling 保留细而强的余迹，average pooling 保留整体覆盖和幅值。两者都要保留。

## 5. IMU 分支与融合方式

### 5.1 IMU 主分支

继续使用现有 B1 的因果 1D-CNN + 单向 GRU。需要让 `ImuEncoder` 支持返回全部 GRU 状态：

```text
imu_sequence: [B, 15, imu_hidden=64]
```

保持现有 `forward()` 兼容：B1/B2/B4 的外部行为不能改变。可以新增 `forward_sequence()`，原 `forward()` 返回 `sequence[:, -1]`。

把现有 B1 head 应用于每个前缀状态，得到：

```text
imu_logits: [B, 15]
```

正式 IMU baseline 仍为 `imu_logits[:, -1]`。

### 5.2 因果融合分支

逐帧拼接：

```text
fusion_input[t] = concat(imu_sequence[t], trace_sequence[t])
```

形状为 `[B, 15, 96]`。送入单向 Fusion GRU：

```text
GRU(input=96, hidden=32, batch_first=True, bidirectional=False)
```

输出：

```text
fusion_sequence: [B, 15, 32]
```

从 TPD trace feature 预测 gate：

```python
gate[t] = sigmoid(Linear(trace_sequence[t]))
```

从 fusion state 预测修正量：

```python
correction[t] = MLP(fusion_sequence[t])
```

最终逐前缀 logit：

```python
final_logit[t] = imu_logit[t] + available[t] * gate[t] * correction[t]
```

其中 `available[t]` 表示从窗口起点到第 `t` 帧，左侧区域是否出现过任意非零正/负差分。没有任何 TPD 事件时，输出必须严格退化为 B1。

第一版不要沿用 B5 式的 `tanh` 或 `delta_max=1` 硬限制。通过零初始化和 gate 控制修正，而不是预先限制 TPD 最多能改多少。

### 5.3 初始化和冻结

- B6 内部包含与当前 horizon 对应的已训练 B1。
- 加载 `b1_imu_h<horizon>.pt` 中的 B1 权重。
- 第一版训练中冻结整个 B1。
- correction MLP 最后一层权重和 bias 初始化为 0。
- 这样 B6 训练开始时的输出与 B1 完全一致。
- 第一版只训练 TPD stem、ConvGRU、纵向汇聚、Fusion GRU、gate 和 correction。
- 只有在冻结版稳定超过 B1 后，才考虑用较小学习率解冻 IMU；这不属于本次实现范围。

## 6. 模型输出与损失

标准 `forward(imu, tpd_trace)` 返回：

```text
final_logit[:, -1]  # shape [B]
```

该输出仍表示“触点是否位于右下目标区域”的二分类 logit，与现有模型完全一致。

建议额外提供调试接口，例如：

```python
forward_with_aux(...) -> {
    "logit": final_logit[:, -1],
    "prefix_logits": final_logits,  # [B, 15]
    "gates": gates,                 # [B, 15]
    "trace_features": trace_sequence,
}
```

第一版训练损失只使用最后一帧：

```python
loss = BCEWithLogitsLoss(final_logit[:, -1], y)
```

不要在第一版同时加入 prefix auxiliary loss 或 TPD-only auxiliary loss，避免无法判断收益来自哪里。`prefix_logits` 先用于检查因果性和分析“看到多少帧以后开始有帮助”。

## 7. 需要修改的代码位置

### 7.1 新增 `src/tpd_trace.py`

建议包含：

- `build_left_event_trace(session, query_ms, left_cols, tau_ms)`：从原生 TPD signed delta 构造未归一化 `[15,4,40,left_cols]`。
- 明确按 `(q[t-1], q[t]]` 分桶，每个原生事件只能消费一次。
- 第一帧全零。
- 正负 magnitude 分开聚合。
- 生成正负 recency surface。
- 输入校验：查询时间严格递增、`left_cols` 合法、时间与 TPD 长度一致。

### 7.2 修改 `src/dataset.py`

- `Samples` 新增可选字段 `tpd_trace`。
- `_empty_samples()` 补对应空数组。
- `build_samples()` 在得到 `window.time_ms` 后调用 `build_left_event_trace()`。
- 现有 `samples.tpd` 保持不变，避免破坏 B2/B4。
- `normalize()` 只用 train 的 `tpd_trace[:, :, 0:2]` 分别拟合正负 P99，并应用到 train/val/test。
- recency 两通道不缩放。
- 不允许 B6 trace path 调用 `sensor.tpd_noise`。

### 7.3 修改 `src/models/models.py`

- 将 `NAMES` 加入 `b6_causal_left_trace_residual`。
- `ImuEncoder` 新增 `forward_sequence()`，保持原模型兼容。
- 新增 `ConvGRUCell`，必要时新增 `ConvGRU` wrapper。
- 新增 `LeftTraceEncoder`。
- 新增 `CausalLeftTraceResidualModel`。
- `build_model()` 对 B6 单独构造，不要塞进当前通用 `BinaryModel` 分支。

### 7.4 修改 `src/models/__init__.py`

- 导出新模型名、模型类和必要的测试类。

### 7.5 修改 `src/train.py`

- `make_loader()` 对 B6 使用 `(samples.imu, samples.tpd_trace, samples.y)`。
- `predict()`、`run_epoch()`、`latency_p95()` 支持 B6 输入。
- `run_experiment()` 在 B6 训练前加载对应 horizon 的 B1 checkpoint。
- 如果用户只选择 B6，训练入口需要自动先训练 B1，或给出明确、可操作的缺失 checkpoint 错误。优先建议自动补跑 B1。
- checkpoint 中保存 B6 模型权重、B1 权重来源、正负 magnitude scale、`left_cols` 和 `tau_ms`。

### 7.6 修改 `main.py`

- 注册 B6。
- 处理 B6 对 B1 checkpoint 的依赖，避免模型执行顺序导致失败。
- 输出的 metrics/figures/checkpoint 名称沿用模型名和 horizon，不覆盖 B1。

### 7.7 修改 `config.yaml` 和 `src/config.py`

建议配置：

```yaml
models:
  names: [b1_imu, b2_tpd, b4_late_fusion, b6_causal_left_trace_residual]

  b6_causal_left_trace_residual:
    left_cols: 6
    trace_tau_ms: 100
    spatial_channels: 16
    trace_hidden: 32
    fusion_hidden: 32
    dropout: 0.1
    epochs: 50
    batch_size: 128
    lr: 0.001
    weight_decay: 0.0001
    patience: 8
```

配置校验至少包括：

- `1 <= left_cols <= sensor.tpd_cols`
- `trace_tau_ms > 0`
- 所有 hidden/channel 数为正数
- B6 配置存在且模型名合法

`sensor.tpd_noise=30` 可以继续保留给旧模型使用，但 B6 实现不得读取它。

### 7.8 修改 README

- 说明 B6 输入是左侧原生 signed delta 的四通道因果事件体。
- 明确 B6 不使用 `tpd_noise=30`。
- 说明 B6 冻结 B1 并学习 gated residual。
- 增加单独运行 B6 的命令。

## 8. 必须补充的测试

至少增加以下测试，不能只测试输出 shape。

### 8.1 原生事件只消费一次

构造不规则原生时间戳，使多个查询点可能命中同一个 as-of 帧。验证：

- 每个原生事件只进入一个 `(q[t-1], q[t]]` 区间；
- 不重复；
- 不丢失区间内多个事件；
- 同一区间正负事件分别进入 positive/negative，不能互相抵消。

### 8.2 第一帧全零

验证四个通道在 `t=0` 全部为零。

### 8.3 正负幅值和 recency

使用手算小矩阵验证：

- 正差分更新 positive magnitude 和 positive recency；
- 负差分更新 negative magnitude 和 negative recency；
- 零差分不更新时间；
- 任意绝对值小于 30 的非零差分仍被保留。

### 8.4 严格因果

分别在数据特征层和模型层测试：

- 修改 `q[t]` 之后的原生 TPD 事件，`0..t` 的 trace feature 不变；
- 修改第 `t` 帧之后的 IMU/TPD，`prefix_logits[:, :t+1]` 不变；
- 模型中不存在 bidirectional RNN。

### 8.5 空 TPD 严格回退 B1

当整个左侧窗口四通道均为零时：

```text
B6 logit == B1 logit
```

不仅初始化时如此，任意训练后的权重也必须由 `available` mask 保证回退。

### 8.6 冻结 B1

一次 B6 训练 step 后验证：

- B1 参数无梯度或梯度为零；
- B1 参数没有变化；
- B6 参数能够得到非零梯度。

### 8.7 现有模型回归

- B1/B2/B4 输出 shape 和训练测试继续通过。
- 修改 `ImuEncoder` 后，加载旧 B1 state dict 不应失败。

## 9. 实验顺序与必要对照

第一轮只跑以下三个模型，使用完全相同的数据 split、seed 和 horizon：

1. `b1_imu`
2. `b6_causal_left_trace_residual`
3. `b6_causal_right_trace_residual` 或用同一 B6 配置把 ROI 镜像到右侧 6 列

右侧模型不一定要永久加入默认 `NAMES`，但必须能作为对照运行。其架构、参数量和训练配置必须与左侧完全一致，只改变列切片。

另做一个离线诊断：在 validation/test 推理前固定随机种子，打乱 TPD 的 15 帧顺序，但保持 IMU 不变。若打乱后性能几乎不下降，说明模型没有真正利用余迹的出现顺序和移动。

主要关注：

- PR-AUC；
- 固定 precision 下的 recall；
- 多个随机种子的均值与波动；
- 左侧是否稳定优于右侧；
- B6 是否稳定优于同一 B1。

不要只用在 test 上重新挑阈值后的单次 accuracy/F1 判断成功。

## 10. 验收标准

实现完成至少满足：

- B6 的标准输入 shape 为 `[B,15,4,40,6]`。
- B6 特征构造代码不读取 `sensor.tpd_noise`。
- 任意小的正负差分都进入对应 magnitude/recency 通道。
- 每个原生 TPD 事件只被使用一次。
- 第一帧四通道全零。
- B6 输出 shape 为 `[B]`，且内部可返回 `[B,15]` prefix logits。
- 修改未来输入不影响更早 prefix logits。
- 空左侧 TPD 时严格等价于 B1。
- B6 初始输出严格等价于加载的 B1。
- B1 在第一版 B6 训练中冻结。
- 现有 B1/B2/B4 行为和测试不回归。
- 新旧完整测试全部通过。

## 11. 本次不做的事情

- 不还原绝对 raw TPD。
- 不使用 300 ms 空白假设。
- 不使用“首帧为零的无限前缀累计 level”作为 B6 输入。
- 不使用 `tpd_noise=30` 或其他事件阈值。
- 不使用 count/mass positive-run 特征。
- 不使用全屏 40x18 TPD；B6 主模型只看左侧 6 列。
- 不解冻 B1。
- 不加入 prefix auxiliary loss、TPD-only auxiliary loss或更深的 3D-CNN。
- 不根据 test 结果反复调整左侧列宽。

这些内容应作为后续独立消融，而不是与 B6 第一版一起实现。
