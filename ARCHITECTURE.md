# 架构说明

## 当前实现

```text
原始采集目录
→ scripts/fuse_native_events.py：合并 IMU、TPD主矩阵和 touch 原生事件
→ fused_native_events.csv
→ src/data_loader.py：按用户和 session 拆分传感器流
→ src/imu_utils.py：以预测截止点为界插值到15ms时间轴
→ src/dataset.py：以 touch_down 取窗、生成左右/上下标签、划分和归一化
→ src/models/models.py：IMU、TPD、后融合模型
→ src/train.py：训练、早停、预测和 checkpoint
→ src/evaluation.py：阈值与二分类指标
→ main.py：组织完整实验并调用 viz_data/ 生成图片
```

当前模型：

- `b1_imu`：因果 1D CNN + 单向 GRU。
- `b2_tpd`：逐帧 2D CNN + 单向 GRU。
- `b4_late_fusion`：拼接 IMU 和 TPD 编码向量后分类。

当前运行入口写入 `runs/E001/<run_id>/`，保存配置、Git commit、划分、逐轮 loss、指标和 checkpoint。

## E001 方向信号诊断方案（当前实现）

本轮目的不是寻找最复杂的模型，而是公平比较 IMU、TPD 和融合数据对左/右、上/下方向的预测能力。

### 样本与对齐

```text
cutoff = touch_down - horizon
grid = cutoff - [210, 195, ..., 15, 0] ms
```

- 每个样本固定 15 帧，相邻目标时刻严格相差 15 ms。
- 先删除来源时间晚于 `cutoff` 的数据，任何模型输入都不能越过预测截止点。
- IMU 六个维度和 TPD 每个单元分别沿时间线性插值。
- 目标时刻落在最后一个合法原始帧之后时，使用最后历史值；其年龄不得超过配置上限。
- 开头没有历史值或原始采样出现过大断层时，样本无效。
- TPD 输入为单通道有符号 `raw - baseline`，不使用噪声阈值、前缀累加、绝对值或正负双通道。
- IMU 用 train 的逐轴 mean/std 标准化；TPD 用 train 的 `abs(TPD)` P99 统一缩放并裁剪到 `[-3, 3]`。

输出形状：

```text
IMU: [batch, 15, 6]
TPD: [batch, 15, 1, sensor.tpd_rows, sensor.tpd_cols]
```

### 两个独立任务

- `horizontal`：`touch_x < screen_width / 2` 为 left=0，否则 right=1。
- `vertical`：`touch_y < screen_height / 2` 为 up=0，否则 down=1。
- 两个任务分开训练，不共享输出头；同一个 touch 在所有任务、模态和 horizon 中使用同一数据划分。
- 两种右下点击方式暂不作为预测目标，只作为 `wrap`、`bottom`、`unknown` 子组分别统计结果。

### B1：IMU

```text
IMU [B, 15, 6]
→ 因果 1D CNN
→ 单向 GRU
→ h_imu [B, H]
→ 小型分类头
→ 1 个方向 logit
```

保留当前小型因果卷积和单向 GRU，不加入额外物理特征或多尺度分支。

### B2：TPD

```text
TPD [B, 15, 1, rows, cols]
→ 每帧共享的小型 2D CNN
→ 帧特征 [B, 15, H]
→ 单向 GRU
→ h_tpd [B, H]
→ 小型分类头
→ 1 个方向 logit
```

CNN直接接收有正有负的原始TPD归一化值，学习空间位置；GRU学习15帧内的变化顺序。

### B4：简单后融合

```text
IMU → 与B1相同的编码器 → h_imu
TPD → 与B2相同的编码器 → h_tpd
[h_imu, h_tpd] → concatenate → 小型MLP → 1个方向logit
```

- 两个编码器从头联合训练，不冻结任何分支。
- 融合仅拼接两个末态向量，不加入门控、注意力、残差交互或额外 GRU。
- B1、B2、B4的对应单模态编码器保持相同结构，便于比较。

### 实验矩阵

每个 horizon 运行以下六组实验：

| 任务 | B1 IMU | B2 TPD | B4 IMU+TPD |
|---|---|---|---|
| 左/右 | 运行 | 运行 | 运行 |
| 上/下 | 运行 | 运行 | 运行 |

使用 validation 早停并选择阈值；test 只做最终评估。至少记录 accuracy、balanced accuracy、precision、recall、F1、ROC-AUC、PR-AUC和混淆矩阵，并分别报告两种右下握持子组的召回率。

### 本轮明确不做

- B6、ConvGRU、双专家、门控和注意力。
- 冻结 IMU 或 TPD 分支。
- TPD前缀还原、正负双通道和手工余迹特征。
- 同时预测上下和左右的多任务头。
- 复杂模型搜索；先完成六组公平对比。

## 仓库职责

- `AGENTS.md`：Codex必须遵守的稳定规则。
- `scripts/fuse_native_events.py`：将单次采集的三路原生事件转换为统一稀疏CSV，不负责重采样。
- `DATA.md`：数据事实、当前处理方式和未知问题。
- `ARCHITECTURE.md`：当前实现与目标数据流。
- `DECISIONS.md`：重要决定及其理由。
- `config.yaml`：公共默认配置；`experiments/configs/` 保存固定实验配置。
- `experiments/README.md`：实验问题、结果和结论。
- `experiments/splits/`：各实验复用的固定样本划分。
- `runs/<experiment>/<run_id>/`：配置快照、逐轮日志、指标、模型和图片，不提交Git。
- `tests/`：对齐、因果性、标签、划分和模型接口测试。
- `viz_data/`：数据与模型结果可视化。

目标目录不等于已实现功能；以“当前实现”一节和实际代码为准。
