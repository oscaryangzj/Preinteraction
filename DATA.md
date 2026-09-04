# 数据说明

## 已确认事实

- 数据位于 `Dataset_Preinteraction/<subject>/fused_native_events.csv`，仓库不提交真实数据。
- 每个 CSV 混合记录 `acc`、`gyro`、`tpd` 和 `touch` 事件，时间字段为 `source_timestamp_ms`。
- `collection_run_id` 优先作为 session；没有时使用 `session_id`，不同 session 不跨界取窗。
- IMU 包含三轴加速度和三轴角速度；具体坐标方向仍需用采集设备校准。
- TPD 主矩阵的行数、列数和展平长度统一读取 `config.yaml` 的 `sensor.tpd_rows`、`sensor.tpd_cols` 和 `sensor.tpd_total`。
- 产品已确认 TPD 主矩阵是 `raw - baseline`，不是相邻帧时间差分。新采集每帧还包含 `LineData`，当前不作为主矩阵输入。
- 触摸监督只使用真实 `touch/down` 的 `touch_x`、`touch_y` 和时间戳。
- 屏幕尺寸读取 `config.yaml`；坐标是否始终使用同一方向需要在数据检查中确认。

## 当前代码行为

- `scripts/fuse_native_events.py` 将原始 IMU、TPD 和 touch 文件合并为 `fused_native_events.csv`，不做重采样或归一化。
- 以 `touch_down - horizon` 为窗口终点，horizon 为 100、150、200 ms。
- 当前实现以 `sample_interval_ms=15` 建立15帧时间轴，使用截止点内的线性插值；尾部无右邻居时保持最后历史值。
- 当前 TPD 保留全部有符号 `raw - baseline`，不使用 `tpd_noise`。
- 当前分别生成 `horizontal`（左/右）和 `vertical`（上/下）标签。
- 当前按四象限分层划分 train/val/test；同一 touch 的不同任务和 horizon 复用同一划分。
- IMU逐轴标准化、TPD按 `abs(TPD)` 的P99缩放，都只从 train 计算。

## 当前实现约束

- 所有原始来源时间不得晚于预测截止点；插值不能跨越超过配置上限的采样断层。
- 每个任务分别运行 IMU、TPD、IMU+TPD 三个模型，结果写入独立 run 目录。
- `grip_style` 只用于右下样本子组分析，不作为模型输入或预测目标。

## 尚待确认

- 三路传感器和 touch 是否真正共享同一时钟，是否存在固定延迟或漂移。
- IMU各轴在真实设备上的方向和单位。
- TPD正负变化对应的具体物理含义。
- `LineData` 的驱动层精确定义；当前只确认其长度等于配置中的 `tpd_cols + tpd_rows`，且与主矩阵行列响应高度相关。
- session级或用户级泛化是否需要作为最终评估协议。
