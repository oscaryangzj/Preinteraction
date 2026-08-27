# PreInteraction 二分类实验

目标：左手持机时，仅使用时刻 `t` 及以前的 IMU 与完整 TPD 网格，判断未来明确 TPD 点击是否位于 `sensor.target_row/target_col` 定义的右下目标区域。窗口、horizon、屏幕和传感器尺寸全部来自 `config.yaml`。

当前保留两个单模态消融和一个双路后融合实验：

| 模型 | 输入 |
|---|---|
| `b1_imu` | `window_frames × 6` IMU |
| `b2_tpd` | `window_frames × 1 × tpd_rows × tpd_cols` TPD 网格 |
| `b4_late_fusion` | IMU、TPD 各自经过 CRNN，GRU 末态拼接后输入 MLP |

IMU 分支为左填充因果 1D-CNN + 单向 GRU；TPD 分支为逐帧 2D-CNN + 单向 GRU。没有质心、角速度积分、二维坐标回归、门控、注意力或逐帧直接拼接。

## 数据

路径：

```text
<project.data_dir>/<subject_id>/fused_native_events.csv
```

必需列：

```text
event_type, source_timestamp_ms, x, y, z, tpd_0, ..., tpd_<tpd_total-1>
```

可选 `session_id` 和 `collection_run_id`。每个 session 单独取窗，不跨 session。

输入规则：

- IMU 约 100 Hz，TPD 约 67 Hz；acc、gyro、TPD 分别 backward-as-of 到同一条 67 Hz 时间轴，再组成严格逐帧对齐的 15 帧双流窗口。
- 对齐结果保留统一时间轴及三路 source timestamp，保证每个来源时刻都不晚于对应查询时刻。
- TPD 是 `raw-baseline`，执行 `D<=sensor.tpd_noise → 0`，不再减一次阈值。
- IMU 只用训练被试拟合各通道 mean/std；TPD 使用训练集非零值的全局 P99 缩放并截断至 `[0,3]`，所有 taxel 共用一个尺度，噪声零值保持为零。

标签规则：

- 在 `t+h±30 ms` 内找最近 TPD 帧。
- 峰值 `<300` 的窗口丢弃。
- argmax taxel 中心位于底部 `target_row` 比例且右侧 `target_col` 比例的区域时为正类，否则为负类。

因此当前 Precision/Recall 的条件是“未来存在明确 TPD 响应”。它不是包含无点击背景窗口的在线误触发率。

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

逐样本、逐帧查看模型裁剪出的原始 IMU 和阈值处理后 TPD：

```bash
python -m viz_data.viz_samples Dataset_Preinteraction/001/fused_native_events.csv --horizon 100
```

左右方向键切换帧，上下方向键切换样本；也可以使用窗口底部按钮。青色框表示配置定义的右下目标区域。使用 `--output snapshot.png` 可只保存指定画面，不打开交互窗口。

仓库不附带真实数据；把实际 CSV 放入上述目录后直接运行即可。

输出：

```text
output/
├── metrics.csv
├── checkpoints/<model>_h<h>.pt
└── figures/
```

`metrics.csv` 包含 Precision、Recall、F1、PR-AUC、ROC-AUC、混淆矩阵和 batch=1 推理 p95。模型用 validation 早停并选择最大 F1 阈值，test 只使用冻结阈值。

## 测试

```bash
pytest -q
```
