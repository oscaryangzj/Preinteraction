# 数据说明

## 已确认事实

- 数据位于 `Dataset_Preinteraction/<subject>/fused_native_events.csv`，仓库不提交真实数据。
- 每个 CSV 混合记录 `acc`、`gyro`、`tpd` 和 `touch` 事件，时间字段为 `source_timestamp_ms`。
- `collection_run_id` 优先作为 session；没有时使用 `session_id`，不同 session 不跨界取窗。
- IMU 包含三轴加速度和三轴角速度；具体坐标方向仍需用采集设备校准。
- TPD 网格当前配置为 `40 × 18`。产品已确认 CSV 中是 TPD 一阶差分，暂时无法获得 raw。
- 触摸监督只使用真实 `touch/down` 的 `touch_x`、`touch_y` 和时间戳。
- 屏幕当前配置为 `1216 × 2688`，坐标是否始终使用同一方向需要在数据检查中确认。

## 当前代码行为

- 以 `touch_down - horizon` 为窗口终点，horizon 为 100、150、200 ms。
- 使用约 67 Hz、15 帧查询时间轴，通过 backward-as-of 取得最近的 acc、gyro 和 TPD。
- 当前 TPD 路径只保留 `D > sensor.tpd_noise`，会丢弃负差分和较小正差分。
- 当前标签是“触点是否位于右下目标区域”，还不是左/右、上/下两个任务。
- 当前按 touch 和右下标签随机分成 train/val/test；同一 touch 的不同 horizon 使用同一划分。
- IMU 均值和标准差、TPD P99 都只从 train 计算。

## 下一步目标

- 改成严格的 15 ms 区间：IMU按区间汇总，TPD事件按区间累加。
- TPD输出正、负两个通道，保留大小、空间位置和先后顺序，不使用噪声阈值。
- 分别构建左/右和上/下二分类，先使用屏幕中线生成标签。
- IMU、TPD和融合实验必须复用相同样本与划分。

## 尚待确认

- 三路传感器和 touch 是否真正共享同一时钟，是否存在固定延迟或漂移。
- IMU各轴在真实设备上的方向和单位。
- TPD正负变化对应的具体物理含义。
- session级或用户级泛化是否需要作为最终评估协议。
