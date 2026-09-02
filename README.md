# PreInteraction 二分类实验

目标：左手持机时，仅使用真实 `touch/down` 前 100/150/200 ms 及更早的 IMU 与完整 TPD 网格，判断该触点是否位于 `sensor.target_row/target_col` 定义的右下目标区域。窗口、horizon、屏幕和传感器尺寸全部来自 `config.yaml`。

当前保留两个单模态消融、双路后融合以及 B6 因果余迹残差实验：

| 模型 | 输入 |
|---|---|
| `b1_imu` | `window_frames × 6` IMU |
| `b2_tpd` | `window_frames × 1 × tpd_rows × tpd_cols` TPD 网格 |
| `b4_late_fusion` | IMU、TPD 各自经过 CRNN，GRU 末态拼接后输入 MLP |
| `b6_causal_left_trace_residual` | IMU + 左侧前 6 列 TPD 四通道余迹 |
| `b6_causal_right_trace_residual` | IMU + 右侧 6 列 TPD 四通道余迹（架构与左版完全相同，仅切列） |

IMU 分支为左填充因果 1D-CNN + 单向 GRU。B2/B4 的 TPD 分支为逐帧 2D-CNN + 单向 GRU；B6 使用左/右侧有符号差分事件体 + 因果 ConvGRU，对冻结 B1 做门控残差修正。

## 数据

路径：

```text
<project.data_dir>/<subject_id>/fused_native_events.csv
```

必需列：

```text
event_type, source_timestamp_ms, x, y, z, touch_phase, touch_x, touch_y,
tpd_0, ..., tpd_<tpd_total-1>
```

可选 `session_id` 和 `collection_run_id`。每个 session 单独取窗，不跨 session。

输入规则：

- IMU 约 100 Hz，TPD 约 67 Hz；acc、gyro 分别 backward-as-of 到同一条 67 Hz 查询时间轴。B2/B4 的 TPD 使用旧对齐路径；B6 直接按 `(q[t-1],q[t]]` 分桶原生 signed 差分，每个事件只消费一次。
- 对齐结果保留统一时间轴及三路 source timestamp，保证每个来源时刻都不晚于对应查询时刻。
- CSV 中的 TPD 是一阶差分。B2/B4 仍使用旧的 `D>sensor.tpd_noise` 路径；B6 完全绕过该阈值，保留任意非零正负差分。
- IMU 只用训练集拟合各通道 mean/std。B6 的正负 magnitude 分别使用训练集 P99 缩放，不裁剪；recency 保持在 `[0,1]`。

采样与标签规则：

- 只使用 `event_type=touch` 且 `touch_phase=down` 的真实触摸事件。
- 在同一 session 内，当前 down 与前一个原始 down 至少相隔 `min_touch_down_interval_ms=500`。
- 对每个 down，在 `down-horizon` 结束窗口并向前取 15 帧；所有传感器都严格 backward-as-of，不使用未来帧。
- 只有能同时构建 100/150/200 ms 三个窗口的 touch 才进入数据集。
- 直接用真实 `touch_x/touch_y` 判断右下目标区，不再用 TPD 强响应筛样本或生成标签。
- `001/002/003` 的有效 touch 按 touch ID 和类别分层随机划分为 70%/15%/15%；同一个 touch 的三个 horizon 永远属于同一集合。
- 随机种子来自 `project.seed`；每次运行把实际划分保存到 `output/touch_split.csv`。

因此当前 Precision/Recall 的条件是“未来存在一次合格的真实 touch/down”。负类表示触摸落在其他区域，不是无触摸背景；当前随机划分也不代表对未见过被试者的泛化性能。

## 运行

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python main.py
```

只跑部分实验：

```bash
python main.py --models b1_imu b4_late_fusion --horizons 100 150
```

只跑 B6 左侧（会自动补跑 B1 checkpoint）：

```bash
python main.py --models b6_causal_left_trace_residual --horizons 100
```

如果想强制重训 B1，删除 `output/checkpoints/b1_imu_h<horizon>.pt` 即可。B1 与 B6 顺序无关；B6 训练会先尝试复用对应 horizon 的 B1 checkpoint，缺失时自动补跑。

### B6 输入语义

- B6 不读取 `sensor.tpd_noise`，输入是 `Session.tpd` 中每行原生 signed 差分；不做 deadband，小幅差分原样进入 magnitude 与 recency 通道。
- 四通道 `[B, T=15, 4, 40, left_cols]`：
  - C0 `positive magnitude`：当前 `(q[t-1], q[t]]` 区间内每个 taxel 的原生正差分之和。
  - C1 `negative magnitude`：同上，符号取反。
  - C2 `positive recency`：`exp(-(q[t] - last_positive_ms) / tau_ms)`，`tau_ms` 在配置中可调（默认 100ms）。
  - C3 `negative recency`：同上，负事件时间。
- 每个原生事件在 `(q[t-1], q[t]]` 内只被消费一次；首帧四通道全零。
- B6 冻结已训练好的 B1，仅训练 TPD stem / 因果 ConvGRU / 纵向汇聚 / Fusion GRU / gate / correction。
- 当整个左侧窗口没有任何事件时，B6 严格等于 B1（gate 与 correction 都被 available mask 屏蔽）。

逐样本、逐帧查看模型裁剪出的原始 IMU 和阈值处理后 TPD：

```bash
python -m viz_data.viz_samples Dataset_Preinteraction/001/fused_native_events.csv --horizon 100
```

左右方向键切换帧，上下方向键切换样本；也可以使用窗口底部按钮。青色框表示配置定义的右下目标区域。使用 `--output snapshot.png` 可只保存指定画面，不打开交互窗口。

绘制一个 CSV 中的全部真实 touch-down 落点和类别数量：

```bash
python -m viz_data.viz_touch_points Dataset_Preinteraction/001/fused_native_events.csv \
  --output touch_down_points.png
```

仓库不附带真实数据；把实际 CSV 放入上述目录后直接运行即可。

输出：

```text
output/
├── metrics.csv
├── touch_split.csv
├── checkpoints/<model>_h<h>.pt
└── figures/
    ├── <model>_h<h>.png
    └── <model>_h<h>_touch_predictions.png
```

`metrics.csv` 包含 Precision、Recall、F1、PR-AUC、ROC-AUC、混淆矩阵和 batch=1 推理 p95。模型用 validation 早停并选择最大 F1 阈值，test 只使用冻结阈值。每张 `touch_predictions` 图使用深绿色表示分类正确的真实触点，红色表示分类错误的真实触点。

## 测试

```bash
pytest -q
```
