# Preinteraction 预感知项目

从手机 IMU（加速度计、陀螺仪）与 TPD（接近/触摸电容感应）判断 100–200 ms 后的明确点击响应是否位于 `config.yaml` 的 `sensor.target_row/target_col` 定义的右下区域。

当前仅考虑左手握持，目标是在手指真正落到屏幕前，提前决定是否放大右下角接听按钮，用于预交互。

要求严格因果，不可以查看未来数据！

## 任务定义

```aiignore
数据：  X: t 时刻前 15 帧的窗口 (双流： IMU + TPD 前兆流)
    IMU 流：acc + gyro 重采样到 67 hz 时间轴：[15, 6]
    TPD 流：由 sensor.tpd_rows/tpd_cols 定义的 TPD 网格，[window_frames, tpd_total]
    
标签:   y = t + horizon 时刻 TPD 响应峰值像素是否位于配置的右下目标区域
```

取该时刻 `tpd_total` 个 TPD 像素的 argmax 像素中心。已经验证过，TPD 峰值像素中心坐标和真实触点坐标高度重合。

TPD 数据在 200ms 之前有微弱响应，200 - 100 ms 之间响应逐渐增强，用 IMU 数据来辅助（左手点击，手机向左倾斜）

## 数据格式（`Dataset_Presinteraction/`）

每个被试目录（`001`~`020`）含 `fused_native_events.csv`，按 `source_timestamp_ms` 统一时间轴，`event_type` 列区分四类事件：

| event_type | 内容 | 频率 |
|-----------|------|------|
| `acc` / `gyro` | IMU 三轴 (x,y,z) | ~100Hz |
| `tpd` | `tpd_0..tpd_<tpd_total-1>`，形状由 sensor 配置决定 | ~67Hz |
| `touch` | 触摸事件 (phase: down/move/up, touch_x, touch_y) | 事件驱动 |

屏幕尺寸和 TPD 行列数来自 `sensor` 配置。网格映射：`tpd_idx = row*tpd_cols + col`，taxel 中心按配置行列数映射到屏幕像素。

## 项目结构

```
PreInteraction/
├── config.yaml              # 全局配置：窗口/horizon/采样/划分/模型超参
├── main.py                  # 主入口：构建→训练→评估→可视化
├── requirements.txt
├── viz_data/
├── ├── viz_tpd.py           # 可视化随时间变化的 tpd 热力图
│   ├── viz.py               # 散点/直方图/时间轴案例
│   ├── viz_compare.py       # 跨模型/跨 horizon 对比图
├── src/
│   ├── config.py            # 配置加载
│   ├── data_loader.py       # 数据加载、时间对齐、TPD 网格工具
│   ├── imu_utils.py         # IMU 重采样、窗口化、TPD 前兆流重采样
│   ├── dataset.py           # 样本生成(双流)、按被试划分、标准化
│   ├── models/models.py     # CausalCNN+GRU(单流&双流)
│   ├── train.py             # 训练循环、早停、checkpoint
│   ├── evaluation.py        # Precision/Recall/F1/PR-AUC、阈值与混淆矩阵
├── output/                  # 生成：metrics.csv, figures/, checkpoints/
└── Dataset_Presinteraction/ # 原始数据(20 被试)
```

## 第一版实现要求

### 标签定义

对样本末端 $t$ 与 horizon $h$，令 $t_{\text{lab}}=t+h$。取 $t_{\text{lab}}$ 最近 TPD 帧 $\mathbf{p}^*$（要求 $|t^*-t_{\text{lab}}|\le30$ ms，否则丢弃），其峰值

$$
i^*=\arg\max_i p^*_i,\qquad p^*_{\max}=p^*_{i^*}.
$$

**有效样本条件**：$p^*_{\max}\ge \tau_{\text{label}}=300$（否则该样本无明确目标，丢弃）。

峰值归一化坐标（用于判断是否落在目标区域）

$$
\mathbf{y}_{t+h}=\left(\frac{(i^*\bmod N_c)+0.5}{N_c},\ \frac{\lfloor i^*/N_c\rfloor+0.5}{N_r}\right)\in[0,1]^2.
$$

最终二分类标签：若该 taxel 中心位于底部 `target_row` 比例且右侧 `target_col` 比例的区域则 `y=1`，否则 `y=0`。

### 滑窗采样

在被试 session 的有效区间 $[t_0+W,\ t_1-h_{\max}]$ 上以步长 $S=30$ ms 滑动 $t$；
对每个 $t$ 与每个 $h\in\mathcal{H}$ 生成一个样本 $(\mathbf{X}^{\text{imu}},\mathbf{X}^{\text{tpd}},\mathbf{y}_{t+h})$（若满足 标签定义 有效条件）。

### model

因果膨胀 CNN + GRU -> MLP 二分类

B1: 仅喂归一化后 [15, 6] IMU 时序数据
B2: 仅喂归一化后 [window_frames, tpd_total] TPD 时序数据
B3: 仅喂归一化后 IMU + TPD 时序数据
B4: GRU 之后再融合喂给 MLP

### 打印测试结果

| model | horizon | precision | recall | f1 | PR-AUC | latency_p95_ms |
|-------|---------|-----------|--------|----|--------|----------------|

### 右下角区域由 sensor.target_row 和 sensor.target_col 定义
