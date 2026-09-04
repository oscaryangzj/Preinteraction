# PreInteraction 二分类实验

目标：使用真实 `touch/down` 前的 IMU 与完整 TPD 网格，分别预测触摸的左右、上下方向。窗口、horizon、屏幕和传感器尺寸全部来自 `config.yaml`。

当前保留两个单模态消融和一个 IMU+TPD 融合实验：

| 模型 | 输入 |
|---|---|
| `b1_imu` | `window_frames × 6` IMU |
| `b2_tpd` | `window_frames × 1 × tpd_rows × tpd_cols` TPD 网格 |
| `b4_late_fusion` | IMU、TPD 逐帧特征拼接后经过一个 GRU |

IMU 分支为逐帧 Linear + 单向 GRU；TPD 分支为逐帧 2D-CNN + 单向 GRU；融合模型在每个对齐时刻拼接两路特征后只使用一个 GRU。没有质心、角速度积分、二维坐标回归、门控或注意力。

## 数据

路径：

```text
<project.data_dir>/<subject_id>/fused_native_events.csv
```

新采集目录可先转换为统一事件文件：

```bash
python -m scripts.fuse_native_events Dataset_Preinteraction/zijianyang --config config.yaml
```

如果本次采集使用了固定握持方式，可显式记录：

```bash
python -m scripts.fuse_native_events Dataset_Preinteraction/zijianyang \
  --config config.yaml --grip-style wrap
```

脚本读取 `imu_continuous.csv`、`diffdata_continuous.jsonl` 和
`collection_run_metadata.json`，保留原生时间戳与 TPD 正负差分，不执行重采样。
TPD 尺寸统一读取 `config.yaml`；如果原始主矩阵尺寸与配置不一致，脚本会直接报错。

必需列：

```text
event_type, source_timestamp_ms, x, y, z, touch_phase, touch_x, touch_y,
tpd_0, ..., tpd_<tpd_total-1>
```

可选 `session_id` 和 `collection_run_id`。每个 session 单独取窗，不跨 session。

输入规则：

- acc、gyro、TPD 都在预测截止点内线性插值到配置定义的15ms时间轴；尾部无右邻居时使用不超过最大年龄的最后历史值。
- 对齐结果保留统一时间轴及三路 source timestamp，保证每个来源时刻都不晚于对应查询时刻。
- TPD 是有符号的 `raw-baseline`，不执行噪声阈值、前缀累加或正负拆通道。
- IMU只用训练集拟合各通道mean/std；TPD使用训练集`abs(TPD)`的全局P99缩放并截断至`[-3,3]`。

采样与标签规则：

- 只使用 `event_type=touch` 且 `touch_phase=down` 的真实触摸事件。
- 在同一 session 内，当前 down 与前一个原始 down 至少相隔 `min_touch_down_interval_ms=500`。
- 对每个 down，在 `down-horizon` 结束窗口并向前取 15 帧；原始来源时间不得晚于预测截止点。
- 只有能同时构建 100/150/200 ms 三个窗口的 touch 才进入数据集。
- 直接用真实 `touch_x/touch_y` 和屏幕中线生成左右、上下标签。
- 有效 touch 按四象限分层随机划分为 70%/15%/15%；同一个 touch 的两个任务和多个 horizon 永远属于同一集合。
- 随机种子来自 `project.seed`；每次运行把配置、Git commit、划分、逐轮loss和指标保存到 `runs/E001/<run_id>/`。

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

逐样本、逐帧查看模型对齐后的 IMU 和 signed TPD：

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
runs/E001/<run_id>/
├── metrics.csv
├── split.csv
├── history.csv
├── config.yaml
├── git.txt
├── checkpoints/<task>_<model>_h<h>.pt
└── figures/
    ├── <model>_h<h>.png
    └── <model>_h<h>_touch_predictions.png
```

`metrics.csv` 包含 Accuracy、Balanced Accuracy、Precision、Recall、F1、PR-AUC、ROC-AUC、混淆矩阵和 batch=1 推理 p95。模型用 validation 早停并选择最大 F1 阈值，test 只使用冻结阈值。每张 `touch_predictions` 图使用深绿色表示分类正确的真实触点，红色表示分类错误的真实触点。

## 测试

```bash
pytest -q
```
