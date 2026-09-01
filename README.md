# PreInteraction 二分类实验

目标：左手持机时，仅使用真实 `touch/down` 前 100/150/200 ms 及更早的 IMU 与完整 TPD 网格，判断该触点是否位于 `sensor.target_row/target_col` 定义的右下目标区域。窗口、horizon、屏幕和传感器尺寸全部来自 `config.yaml`。

当前保留两个单模态消融、两个边缘提前拼接、一个双路后融合和一个 time-surface 残差实验：

| 模型 | 输入 |
|---|---|
| `b1_imu` | `window_frames × 6` IMU |
| `b2_tpd` | `window_frames × 1 × tpd_rows × tpd_cols` TPD 网格 |
| `b3_edge_concat_last` | k=2 的左/右/下边缘统计及差分，与 IMU 原值及差分逐帧拼接；只读联合 GRU 最后一帧 |
| `b3_edge_concat_last_tail` | 与上面相同，同时读取联合 GRU 最后一帧和最后三帧均值 |
| `b4_late_fusion` | IMU、TPD 各自经过 CRNN，GRU 末态拼接后输入 MLP |
| `b5_time_surface_residual` | endpoint 的 `[time-surface, TPD]` 双通道经小型 2D-CNN，对冻结的 `b1_imu` logit 做有界修正 |

IMU 分支为左填充因果 1D-CNN + 单向 GRU；TPD 分支为逐帧 2D-CNN + 单向 GRU。当前 CSV 的 TPD 是一阶差分；每个 15 帧样本把第一帧作为零，分别重建每个 taxel 的相对 level。B5 的 time-surface 基于重建后的 level 上升沿，衰减常数来自 `data.tpd_time_surface_tau_ms`；TPD endpoint 继续使用训练集 P99 归一化。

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

- IMU 约 100 Hz，TPD 约 67 Hz；acc、gyro 分别 backward-as-of 到同一条 67 Hz 时间轴。TPD 先在原生时间轴按样本前缀累计，再查询同一时间轴，组成严格逐帧对齐的 15 帧双流窗口。
- 对齐结果保留统一时间轴及三路 source timestamp，保证每个来源时刻都不晚于对应查询时刻。
- 每个样本以自己的第一个对齐帧为零；对每个 taxel 独立累计满足 `first_frame_time < t <= query` 的完整 signed 一阶差分。重建结果是该 taxel 相对样本首帧的 level 变化，不是可辨识的绝对 raw；重建阶段不做阈值或裁剪。
- IMU 只用训练集拟合各通道 mean/std；TPD 使用训练集非零值的全局 P99 缩放并截断至 `[0,3]`，所有 taxel 共用一个尺度，噪声零值保持为零。
- B5 在每个 horizon 先训练并冻结同一次运行的 `b1_imu`，再只训练双通道 2D-CNN、gate 和残差 head；单独选择 B5 时会自动先运行 B1。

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

只比较两个边缘提前拼接 readout：

```bash
python main.py \
  --models b3_edge_concat_last b3_edge_concat_last_tail \
  --horizons 100
```

逐样本、逐帧查看模型裁剪出的原始 IMU 和以样本第一帧为零重建的 TPD：

```bash
python -m viz_data.viz_samples Dataset_Preinteraction/001/fused_native_events.csv --horizon 100
```

左右方向键切换帧，上下方向键切换样本；也可以使用窗口底部按钮。热图红色表示正累计值、蓝色表示负累计值；标题同时显示样本首帧零点与当前色阶。青色框表示配置定义的右下目标区域。使用 `--output snapshot.png` 可只保存指定画面，不打开交互窗口。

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
