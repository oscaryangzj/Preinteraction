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
- 使用约 67 Hz、15 帧查询时间轴，通过 backward-as-of 取得最近的 acc、gyro 和 TPD。
- 当前 TPD 路径只保留 `D > sensor.tpd_noise`，会丢弃负值和较小正值。
- 当前标签是“触点是否位于右下目标区域”，还不是左/右、上/下两个任务。
- 当前按 touch 和右下标签随机分成 train/val/test；同一 touch 的不同 horizon 使用同一划分。
- IMU 均值和标准差、TPD P99 都只从 train 计算。

## 下一步目标（尚未实现）

- 以 `touch_down - horizon` 为预测截止点，建立严格间隔 15 ms 的 15 帧时间轴。
- 截止点之后的原始数据一律不用。时间轴内部线性插值；尾部缺少右邻居时使用不超过配置最大年龄的最后历史值。
- TPD保持单通道有符号 `raw - baseline`，不累加、不拆正负通道、不使用噪声阈值。
- 分别构建左/右和上/下二分类，使用真实触点和屏幕中线生成标签。
- IMU、TPD和融合实验必须复用相同样本与划分。
- IMU用train逐轴标准化；TPD用train的 `abs(TPD)` P99统一缩放并保留符号。

## 尚待确认

- 三路传感器和 touch 是否真正共享同一时钟，是否存在固定延迟或漂移。
- IMU各轴在真实设备上的方向和单位。
- TPD正负变化对应的具体物理含义。
- `LineData` 的驱动层精确定义；当前只确认其长度等于配置中的 `tpd_cols + tpd_rows`，且与主矩阵行列响应高度相关。
- session级或用户级泛化是否需要作为最终评估协议。
