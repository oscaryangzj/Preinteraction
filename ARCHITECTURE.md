# 架构说明

## 当前实现

```text
CSV
→ src/data_loader.py：按用户和 session 拆分传感器流
→ src/imu_utils.py：按查询时刻因果对齐
→ src/dataset.py：以 touch_down 取窗、生成右下标签、划分和归一化
→ src/models/models.py：IMU、TPD、后融合模型
→ src/train.py：训练、早停、预测和 checkpoint
→ src/evaluation.py：阈值与二分类指标
→ main.py：组织完整实验并调用 viz_data/ 生成图片
```

当前模型：

- `b1_imu`：因果 1D CNN + 单向 GRU。
- `b2_tpd`：逐帧 2D CNN + 单向 GRU。
- `b4_late_fusion`：拼接 IMU 和 TPD 编码向量后分类。

当前输出统一写入 `output/`，同名运行可能互相覆盖。

## 目标实现

```text
原始事件流
→ 15 ms 严格因果分桶
→ IMU [T, 6]；TPD [T, 2, 40, 18]
→ 左/右或上/下标签
→ IMU、TPD、IMU+TPD 三种简单基线
→ 独立 run 目录和实验结论
```

- IMU：简单单向时序编码器。
- TPD：小型逐帧 CNN + 简单单向时序编码器。
- 融合：直接拼接两路编码向量后分类。
- 暂不加入 B6、ConvGRU、冻结分支、残差门控、TPD前缀还原或额外物理特征。

## 仓库职责

- `AGENTS.md`：Codex必须遵守的稳定规则。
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
