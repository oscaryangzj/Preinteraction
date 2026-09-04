# PreInteraction 预感知任务数学模型

> 本文档对「从手机 IMU + TPD 前兆流预测未来点击落点」这一预感知任务进行严格的数学建模，
> 形式化定义数据、坐标、采样、标签、各预测模型、因果性约束、损失与评估指标。
> 记号与 `config.yaml` / `src/` 实现一一对应。

---

## 1. 任务陈述

设一部手机在屏幕交互过程中，持续输出三类同步时间序列：

- **IMU 流**：加速度计 `acc` 与陀螺仪 `gyro`，标称 ~100 Hz；
- **TPD 流**：触摸功率检测帧（网格尺寸读取 `config.yaml`），~67 Hz；
- **Touch 流**：真实触摸事件（down/move/up），事件驱动。

**预感知目标**：在时刻 $t$，仅使用截止 $t$ 的历史观测（不含任何 $t$ 之后的信息），
预测 $t+h$ 时刻手指将落到的屏幕位置 $\hat{\mathbf{y}}_{t+h}\in[0,1]^2$（归一化坐标），
其中预测时长 $h\in\mathcal{H}=\{100,150,200\}\,\text{ms}$。

监督信号取 $t+h$ 时刻 TPD 响应峰值像素的中心坐标——已验证其与真实 `touch down` 触点高度吻合
（中位误差 ~11 px），且 TPD 本身比真实触点早 ~3–7 ms 触发；我们要在其触发**之前** 100–200 ms 给出预测，
此即"预感知"。

形式上，寻求一个**因果**映射 $f_\theta$：

$$
f_\theta:\ \bigl(\mathbf{X}^{\text{imu}}_{[t-W,t]},\ \mathbf{X}^{\text{tpd}}_{[t-W,t]}\bigr)
\;\longmapsto\;
\hat{\mathbf{y}}_{t+h}\in[0,1]^2,
\qquad W=150\,\text{ms},
$$

满足因果性约束 $f_\theta$ 的输出在 $t$ 时刻仅依赖 $\{s\le t\}$ 的输入（见 §6）。

---

## 2. 记号表

| 记号 | 含义 |
|------|------|
| $t$ | 当前（观测窗口末端）时刻，单位 ms |
| $W$ | 观测窗口长度，$W=150$ ms |
| $\Delta$ | 重采样步长，$\Delta=10$ ms |
| $T$ | 窗口内时间步数，$T=W/\Delta=15$ |
| $h$ | 预测时长 horizon，$h\in\{100,150,200\}$ ms |
| $N_r,N_c$ | `sensor.tpd_rows` 和 `sensor.tpd_cols`，$N_p=N_rN_c=\texttt{sensor.tpd_total}$ |
| $S_w,S_h$ | 屏幕像素宽/高，$S_w\approx374.15,\ S_h\approx827.08$ |
| $\mathbf{a}_k,\mathbf{g}_k$ | 第 $k$ 步 acc/gyro 三轴向量 $\in\mathbb{R}^3$ |
| $\mathbf{x}^{\text{imu}}_k$ | IMU 第 $k$ 步 6 维观测 $=[\mathbf{a}_k;\mathbf{g}_k]\in\mathbb{R}^6$ |
| $\mathbf{p}_k$ | TPD 第 $k$ 步 $N_p$ 维帧 $\in\mathbb{R}^{N_p}_{\ge0}$ |
| $\mathbf{x}^{\text{tpd}}_k$ | TPD 前兆流第 $k$ 步 3 维特征 $=[c_x,c_y,v]_k\in\mathbb{R}^3$ |
| $\mathbf{y}_{t+h}$ | 标签：$t+h$ 处 TPD 峰值像素中心归一化坐标 $\in[0,1]^2$ |
| $\eta$ | TPD 基线噪声地板，$\eta=30$ |
| $V$ | TPD peak 归一化上限，$V=3000$ |
| $\tau_{\text{label}}$ | 标签有效阈值，$\tau_{\text{label}}=300$（horizon 处峰值下限） |

---

## 3. 坐标系与归一化

### 3.1 TPD 像素 ↔ 归一化坐标

TPD 平铺索引 $i\in\{0,\dots,N_p-1\}$ 按行优先排列：$i = r\cdot N_c + c$，即

$$
r=\left\lfloor i/N_c\right\rfloor,\qquad c=i\bmod N_c,\qquad r\in[0,N_r),\ c\in[0,N_c).
$$

像素**中心**归一化坐标（与屏幕短/长边对齐，$c\to x$，$r\to y$）：

$$
x_{\text{norm}}=\frac{c+0.5}{N_c},\qquad y_{\text{norm}}=\frac{r+0.5}{N_r}.
$$

### 3.2 归一化 ↔ 像素 ↔ 毫米

设屏幕物理对角线 $D_{\text{mm}}=90$ mm，像素对角线 $D_{\text{px}}=\sqrt{S_w^2+S_h^2}$，
则毫米/像素换算

$$
\rho=\frac{D_{\text{mm}}}{D_{\text{px}}}\ \approx\ 0.099\ \text{mm/px}.
$$

对归一化坐标 $\mathbf{u}=(u_x,u_y)\in[0,1]^2$：

$$
\text{px}(\mathbf{u})=(u_x S_w,\ u_y S_h),\qquad
\text{mm}(\mathbf{u})=\rho\cdot\text{px}(\mathbf{u}).
$$

---

## 4. 输入流构造

### 4.1 IMU 重采样

原始 acc/gyro 非均匀采样（间隔 ~8–15 ms）。在时间区间 $[t_0,t_1]$ 上建立均匀网格

$$
\mathcal{G}=\{t_0,\ t_0+\Delta,\ t_0+2\Delta,\ \dots,\ t_1\},
$$

对每个轴用线性插值得到均匀序列 $\{\mathbf{a}_k,\mathbf{g}_k\}_{k=0}^{K-1}$，拼接为

$$
\mathbf{x}^{\text{imu}}_k=\begin{bmatrix}\mathbf{a}_k\\ \mathbf{g}_k\end{bmatrix}\in\mathbb{R}^6.
$$

### 4.2 TPD 前兆流（每帧 3 维）

对每个网格点 $t_k$ 取最近邻 TPD 帧 $\mathbf{p}_k\in\mathbb{R}^{N_p}_{\ge0}$，
按下式提炼 3 维前兆特征 $\mathbf{x}^{\text{tpd}}_k=[c_x,c_y,v]_k$：

**(a) 减基线能量权**

$$
w_{k,i}=\max\bigl(p_{k,i}-\eta,\ 0\bigr),\qquad
W_k=\sum_{i=0}^{N_p-1} w_{k,i}.
$$

**(b) 能量加权质心**（比 argmax 对弱前兆更稳健；无信号时回落到屏幕中心）

$$
c_{x,k}=\frac{\sum_i w_{k,i}\,\tfrac{(i\bmod N_c)+0.5}{N_c}}{W_k},\qquad
c_{y,k}=\frac{\sum_i w_{k,i}\,\tfrac{\lfloor i/N_c\rfloor+0.5}{N_r}}{W_k},
$$

$$
\text{若 }W_k<10^{-6}:\quad (c_{x,k},c_{y,k})=(0.5,0.5).
$$

**(c) 归一化峰值强度（val 通道，作为"是否有前兆"的门控信号）**

$$
v_k=\operatorname{clip}\!\left(\frac{\max_i p_{k,i}}{V},\ 0,\ 1\right).
$$

于是 TPD 前兆流 $\mathbf{X}^{\text{tpd}}=\{\mathbf{x}^{\text{tpd}}_k\}$，与 IMU 流共享同一网格 $\mathcal{G}$，
逐帧对齐。

> **物理含义**：$c_{x,k},c_{y,k}$ 是当下容性耦合响应的"质心"——手指接近时它已偏向真实落点附近，
> 但这是"当下/过去"的峰位，与未来落点存在时移 $h$；$v_k$ 量化该帧前兆的可信度（弱前兆 $v\approx0$，
> 强前兆 $v\to1$）。网络须学"前兆质心 + IMU 运动趋势 → 未来落点"。

### 4.3 观测窗口

对末端时刻 $t$，取窗口 $\mathbf{X}^{\text{imu}}_{[t-W,t]},\mathbf{X}^{\text{tpd}}_{[t-W,t]}\in\mathbb{R}^{T\times \cdot}$，
$T=15$。按张量记：

$$
\mathbf{X}^{\text{imu}}=\bigl[\mathbf{x}^{\text{imu}}_{k}\bigr]_{k=1}^{T}\in\mathbb{R}^{T\times6},\qquad
\mathbf{X}^{\text{tpd}}=\bigl[\mathbf{x}^{\text{tpd}}_{k}\bigr]_{k=1}^{T}\in\mathbb{R}^{T\times3}.
$$

---

## 5. 标签与样本生成

### 5.1 标签定义

对样本末端 $t$ 与 horizon $h$，令 $t_{\text{lab}}=t+h$。取 $t_{\text{lab}}$ 最近 TPD 帧 $\mathbf{p}^*$（要求 $|t^*-t_{\text{lab}}|\le30$ ms，否则丢弃），其峰值

$$
i^*=\arg\max_i p^*_i,\qquad p^*_{\max}=p^*_{i^*}.
$$

**有效样本条件**：$p^*_{\max}\ge \tau_{\text{label}}=300$（否则该样本无明确目标，丢弃）。

标签归一化坐标

$$
\mathbf{y}_{t+h}=\left(\frac{(i^*\bmod N_c)+0.5}{N_c},\ \frac{\lfloor i^*/N_c\rfloor+0.5}{N_r}\right)\in[0,1]^2.
$$

### 5.2 滑窗采样

在被试 session 的有效区间 $[t_0+W,\ t_1-h_{\max}]$ 上以步长 $S=30$ ms 滑动 $t$；
对每个 $t$ 与每个 $h\in\mathcal{H}$ 生成一个样本 $(\mathbf{X}^{\text{imu}},\mathbf{X}^{\text{tpd}},\mathbf{y}_{t+h})$（若满足 §5.1 有效条件）。

### 5.3 数据划分

按**被试**留出（避免同一人数据泄漏）：

$$
\mathcal{S}_{\text{test}}=\{018,019,020\},\quad
\mathcal{S}_{\text{val}}=\{015,016,017\},\quad
\mathcal{S}_{\text{train}}=\text{其余 14 个}.
$$

### 5.4 统计特征与标准化

对 IMU 窗口额外提取统计特征向量 $\phi(\mathbf{X}^{\text{imu}})\in\mathbb{R}^F$
（每轴 mean/std/min/max/p25/p75/median + 模长统计 + jerk 模长统计，共 $F=58$ 维），
供 MLP 基线使用。在训练集上估计均值 $\boldsymbol{\mu}$、标准差 $\boldsymbol{\sigma}$，标准化

$$
\tilde{\phi}=\frac{\phi-\boldsymbol{\mu}}{\boldsymbol{\sigma}+10^{-6}}.
$$

标签 $\mathbf{y}$ 已在 $[0,1]$，不再标准化。

---

## 6. 因果性约束

预感知要求在线逐帧推理，预测只依赖历史。对窗口 $\mathbf{X}=[\mathbf{x}_1,\dots,\mathbf{x}_T]$，
定义第 $k$ 步输出表征 $\mathbf{z}_k$ 的**严格因果性**：

$$
\mathbf{z}_k \text{ 仅依赖于 } \{\mathbf{x}_j:j\le k\}.
\quad\Longleftrightarrow\quad
\frac{\partial \mathbf{z}_k}{\partial \mathbf{x}_j}=0,\ \forall j>k.
$$

实现层面两条保证：
1. **因果 1D 卷积**：核长 $K$、膨胀 $d$ 的卷积仅在时间维**左侧**补 $(K-1)d$ 个零，
   输出点 $k$ 的感受野为 $\{k-(K-1)d,\dots,k\}$，不含未来；
2. **单向 GRU**：递推 $\mathbf{h}_k=\mathrm{GRU}(\mathbf{x}_k,\mathbf{h}_{k-1})$，天然因果。

非因果模型（MLP/CNN/Fusion）使用全局 pooling，可离线训练评估但不满足在线因果；
因果模型（CausalCNN+GRU 系列）严格在线可推理。感受野

$$
\mathrm{RF}=1+(K-1)\sum_{l}d_l,\qquad K=3,\ (d_1,d_2,d_3)=(1,2,4)\Rightarrow \mathrm{RF}=13\ (<T=15).
$$

---

## 7. 预测模型族

记 $\sigma$ 为 sigmoid。各模型输出 $\hat{\mathbf{y}}=\sigma(\cdot)\in[0,1]^2$。

### 7.1 MLP 基线（仅统计特征）

$$
\hat{\mathbf{y}}=\sigma\bigl(W_2\,\mathrm{ReLU}(W_1\tilde{\phi}+\mathbf{b}_1)+\mathbf{b}_2\bigr),\qquad
\tilde{\phi}\in\mathbb{R}^{58}.
$$

### 7.2 LSTM（IMU 时序）

$$
\mathbf{h}_k=\mathrm{LSTM}(\mathbf{x}^{\text{imu}}_k,\mathbf{h}_{k-1}),\qquad
\hat{\mathbf{y}}=\sigma\bigl(W\,\mathrm{ReLU}(W'\mathbf{h}_T+\mathbf{b}')+\mathbf{b}\bigr).
$$

### 7.3 1D-CNN（IMU 时序）

卷积栈（同零填充 + BN + ReLU + MaxPool）编码 $\mathbf{X}^{\text{imu}}$ 为 $\mathbf{Z}\in\mathbb{R}^{C\times T'}$，
全局平均池化 $\mathbf{z}=\mathrm{GAP}(\mathbf{Z})\in\mathbb{R}^C$，再

$$
\hat{\mathbf{y}}=\sigma\bigl(\mathrm{MLP}(\mathbf{z})\bigr).
$$

### 7.4 双流 Fusion（IMU + TPD，非因果）

两个 1D-CNN 分支：

$$
\mathbf{z}^{\text{imu}}=\mathrm{GAP}\bigl(\mathrm{CNN}_{\text{imu}}(\mathbf{X}^{\text{imu}})\bigr)\in\mathbb{R}^{C_1},
$$

$$
\mathbf{Z}^{\text{tpd}}=\mathrm{CNN}_{\text{tpd}}(\mathbf{X}^{\text{tpd}})\in\mathbb{R}^{C_2\times T''},\qquad
\boldsymbol{\alpha}=\sigma\bigl(\mathrm{Resample}(v_{1:T})\bigr)\in[0,1]^{T''},
$$

$$
\mathbf{z}^{\text{tpd}}=\mathrm{GAP}\bigl(\mathbf{Z}^{\text{tpd}}\odot\boldsymbol{\alpha}\bigr)\in\mathbb{R}^{C_2},\qquad
\mathbf{c}_{\text{last}}=\mathbf{x}^{\text{tpd}}_{T,1:2}\in\mathbb{R}^2,
$$

$$
\hat{\mathbf{y}}=\sigma\bigl(\mathrm{MLP}\bigl([\mathbf{z}^{\text{imu}};\mathbf{z}^{\text{tpd}};\mathbf{c}_{\text{last}}]\bigr)\bigr).
$$

其中 $\boldsymbol{\alpha}$ 是由 val 通道 $v$ 经 sigmoid 得到的时间门控注意力（前兆越强的步权重越大），
$\mathbf{c}_{\text{last}}$ 是末帧质心，作为强先验直连 head（前兆稳定时微调，前兆为噪声 $v\approx0$ 时回退到 IMU 分支）。

### 7.5 因果 CNN+GRU 单流（纯 IMU 消融）

膨胀因果卷积栈（不下采样，保 $T=15$ 全分辨率）→ 单向 GRU：

$$
\mathbf{Z}=\mathrm{CausalConvStack}(\mathbf{X}^{\text{imu}})\in\mathbb{R}^{C\times T},\qquad
\mathbf{h}_k=\mathrm{GRU}(\mathbf{Z}_{:,k},\mathbf{h}_{k-1}),\qquad
\hat{\mathbf{y}}=\sigma\bigl(\mathrm{MLP}(\mathbf{h}_T)\bigr).
$$

### 7.6 因果 CNN+GRU 双流 Fusion（最佳模型）

IMU 分支取 GRU 末步隐状态；TPD 分支取每步隐状态并做 val 门控加权摘要：

$$
\mathbf{h}^{\text{imu}}_T\in\mathbb{R}^{H_g},
\qquad
\mathbf{H}^{\text{tpd}}=[\mathbf{h}^{\text{tpd}}_1,\dots,\mathbf{h}^{\text{tpd}}_T]\in\mathbb{R}^{T\times H_g},
$$

$$
\boldsymbol{\beta}_k=\sigma\bigl(\mathrm{MLP}_{\text{gate}}(v_k)\bigr)\in[0,1]
\quad(\text{逐元素 sigmoid 门控, 非 softmax, 保量纲}),
$$

$$
\mathbf{e}_{\text{last}}=\mathbf{h}^{\text{tpd}}_T,\qquad
\mathbf{e}_{\text{wsum}}=\sum_{k=1}^{T}\boldsymbol{\beta}_k\odot\mathbf{h}^{\text{tpd}}_k,\qquad
\mathbf{c}_{\text{last}}=\mathbf{x}^{\text{tpd}}_{T,1:2},
$$

$$
\boxed{\;\hat{\mathbf{y}}=\sigma\bigl(\mathrm{MLP}\bigl([\mathbf{h}^{\text{imu}}_T;\ \mathbf{e}_{\text{last}};\ \mathbf{e}_{\text{wsum}};\ \mathbf{c}_{\text{last}}]\bigr)\bigr).\;}
$$

设计要点：$\mathbf{e}_{\text{last}}$=最新前兆，$\mathbf{e}_{\text{wsum}}$=前兆轨迹摘要，
$\mathbf{c}_{\text{last}}$=末帧质心先验；门控用 sigmoid 而非 softmax，避免把弱前兆样本压成均匀噪声。

---

## 8. 损失函数

采用归一化坐标空间下的均方误差（MSE）：

$$
\mathcal{L}(\theta)=\frac{1}{N}\sum_{n=1}^{N}\bigl\|\hat{\mathbf{y}}^{(n)}-\mathbf{y}^{(n)}\bigr\|_2^2
=\frac{1}{N}\sum_{n=1}^{N}\Bigl[(\hat{y}^{(n)}_x-y^{(n)}_x)^2+(\hat{y}^{(n)}_y-y^{(n)}_y)^2\Bigr].
$$

优化器 Adam（学习率、权重衰减见表），早停：val loss 连续 `patience` 轮不降（$\Delta<10^{-6}$）则停，
恢复 best-val 权重。每个 $(模型,h)$ 独立训练。

---

## 9. 评估指标

设测试集预测 $\{\hat{\mathbf{y}}^{(n)}\}$、真值 $\{\mathbf{y}^{(n)}\}$。转像素距离

$$
d^{(n)}_{\text{px}}=\sqrt{(S_w(\hat y^{(n)}_x-y^{(n)}_x))^2+(S_h(\hat y^{(n)}_y-y^{(n)}_y))^2},
\qquad
d^{(n)}_{\text{mm}}=\rho\,d^{(n)}_{\text{px}}.
$$

报告：

$$
\text{mean}=\tfrac{1}{N}\sum_n d^{(n)}_{\text{mm}},\quad
\text{median}=\mathrm{median}_n d^{(n)}_{\text{mm}},\quad
\text{p90}=\mathrm{Percentile}_{90}\bigl(d^{(n)}_{\text{mm}}\bigr),
$$

$$
\text{hit}@r=\frac{1}{N}\sum_n\mathbf{1}\bigl[d^{(n)}_{\text{mm}}\le r\bigr],\qquad r\in\{5,10,15,20\}\,\text{mm}.
$$

主指标为 **median(mm)** 与 **hit@20mm**。

---

## 10. 优化目标与因果一致性问题（综合表述）

整体求解的是约束经验风险最小化：

$$
\theta^*=\arg\min_{\theta}\ \mathbb{E}_{(\mathbf{X}^{\text{imu}},\mathbf{X}^{\text{tpd}},\mathbf{y})\sim\mathcal{D}_{\text{train}}}
\bigl\|f_\theta(\mathbf{X}^{\text{imu}},\mathbf{X}^{\text{tpd}})-\mathbf{y}\bigr\|_2^2,
$$

$$
\text{s.t.}\quad f_\theta\ \text{严格因果}\ (\partial f_{\theta,k}/\partial \mathbf{x}_j=0,\ \forall j>k)
\quad\text{（因果模型族）}.
$$

关键张力：**标签来自未来 $t+h$ 的 TPD 峰值，但输入严格截止 $t$**——时移 $h$ 使任务从"插值当下峰位"
变为"外推未来落点"，必须借助 IMU 运动趋势补偿该时移。horizon 越长，TPD 前兆越弱（中位峰值
从触前 30 ms 的 ~520 衰减到 100–200 ms 前的 ~45–50），融合增益随之减小——这正反映了
前兆信号随时间衰减的物理规律。

---

## 11. 实测结果摘要（test = 被试 018/019/020）

| model | horizon | mean(mm) | median(mm) | p90(mm) | hit@20mm |
|-------|---------|----------|------------|---------|----------|
| causal_fusion | 100 | 23.5 | **19.0** | 46.0 | **0.53** |
| fusion        | 150 | **23.3** | **19.6** | 44.4 | **0.52** |
| causal_fusion | 200 | **24.0** | **20.0** | 51.1 | **0.50** |

要点：因果约束未牺牲精度，反因 GRU 显式建模接近动力学 + val 门控抑制 TPD 噪声帧，
在长 horizon（200 ms，前兆最弱）上相对纯 IMU 优势最大（hit@20mm 0.50 vs cnn 0.38，+32%）。
单流 `causal_cnn_gru` 中位误差尚可但 hit 率偏低，证明 TPD 前兆流仍是主要增益来源。

---

## 12. 模型局限与可扩展方向（数学视角）

1. **不确定性建模**：当前回归单点 $\hat{\mathbf{y}}\in[0,1]^2$，可改为配置尺寸的热力图回归
   $\hat{\mathbf{P}}\in\mathbb{R}^{N_r\times N_c}$，以高斯峰参数化 $\hat P_{r,c}\propto
   \exp\!\bigl(-\tfrac{(c-c_x)^2}{2\sigma_x^2}-\tfrac{(r-c_y)^2}{2\sigma_y^2}\bigr)$，
   损失换为 KL 或 soft-L2，显式表达落点不确定性。
2. **样本增密**：减小滑窗步长 $S$（30→10）使样本量 ~3×，配合 IMU 时序增强
   （加性高斯噪声、时间抖动 $\Delta'$-重采样）。
3. **TPD 流增维**：每帧从 3 维（质心+峰值）扩展加入 blob 面积、二阶矩（形状）、多峰分离度，
   或直接以配置尺寸的热力图作 TPD 分支输入（空间卷积），保留更多空间结构。
4. **难度降阶**：把回归改为目标区域分类（将屏幕离散为 $G\times G$ 格，softmax 交叉熵），
   缓解单人单 session 内触点强相关、IMU 100–200 ms 前判别力有限的问题。

---

## 13. 预测置信度模型（TPD 前兆强度驱动）

§7 各模型输出确定性单点 $\hat{\mathbf{y}}\in[0,1]^2$，不含置信度。但预感知最核心的体验是：
**随着手指接近屏幕、时间推进到 touch-down，落点预测应越来越确定**。本节定义一个由 TPD 前兆强度
驱动、并随时间**单调不降**的置信度 $c(t)\in[0,1]$，用于可视化（`viz_confidence_timeline.py`）与
潜在的门控/拒识。其物理依据是：前兆强度通道 $v_k=\operatorname{clip}(\max_i p_{k,i}/V,0,1)$
随手指接近从噪声电平（$\sim0.01$）单调增至触前强响应（$\sim0.17$）。

### 13.1 运行最大前兆强度（单调不降量）

对游标时刻 $t$，记 $\mathcal{K}_t=\{k\le t:k\text{ 为有效观测帧}\}$，定义**运行最大**前兆强度

$$
v_{\text{win}}(t)=\max_{k\in\mathcal{K}_t} v_k.
$$

因取运行最大（累计自首个有效帧），$\mathcal{K}_t\subseteq\mathcal{K}_{t'}\ (t<t')$ 故
$v_{\text{win}}(t)\le v_{\text{win}}(t')$，即 $v_{\text{win}}$ **严格单调不降**。

> **为何不用滑动窗口最大** $\max_{k\in[t-W,t]}v_k$：旧强帧滑出 $W$ 窗口时该量会**回退**，
> 破坏"置信度只升不降"的保证。运行最大以"一旦观测到更强前兆便永久记持"换取单调性，
> 与"接近过程中前兆整体渐强"的物理事实一致。

### 13.2 置信度函数

设 sigmoid $\sigma$、horizon 衰减因子 $\delta(h)=\exp(-h/H_{\text{decay}})$（$H_{\text{decay}}=600$ ms，
$h=100\to0.85$、$h=200\to0.72$），前兆分界 $\tau_v=0.04$（$\approx120/3000$）、过渡斜率 $s_v=0.025$、
地板系数 $\tau_f=0.20$。定义

$$
\sigma_v(t)=\sigma\!\left(\frac{v_{\text{win}}(t)-\tau_v}{s_v}\right),\qquad
c(t)=\operatorname{clip}\!\Bigl(\tau_f\,\delta(h)+\sigma_v(t)\,\delta(h)\bigl(1-\tau_f\,\delta(h)\bigr),\ 0,\ 1\Bigr).
$$

第二项把 $\sigma_v\delta$ 仿射映到 $[\tau_f\delta,\ \delta]$，使远端无前兆（$\sigma_v\to0$）时
$c\to\tau_f\delta$ 仍有可见地板，强前兆（$\sigma_v\to1$）时 $c\to\delta(\tau_f+1-\tau_f\delta)$ 为天花板。
因 $\delta(h)<1,\ \tau_f<1\Rightarrow \partial c/\partial\sigma_v=\delta(1-\tau_f\delta)>0$，$c$ 关于
$\sigma_v$ 单调增；又 $\sigma_v$ 关于 $v_{\text{win}}$ 单调增、$v_{\text{win}}$ 单调不降，故

$$
\boxed{\;t<t'\ \Rightarrow\ c(t)\le c(t')\quad(\text{置信度随时间推进单调不降})\;}
$$

horizon 衰减 $\delta(h)$ 使长 horizon 整体天花板更低（$h=100$ 天花板 $\approx0.872$，$h=200\approx0.757$），
体现"预测越远越不确定"。

### 13.3 可视化映射

在触摸画布上把 $c$ 映射为置信度圆环：半径 $r=r_{\min}+(r_{\max}-r_{\min})(1-c)$（低置信→大圆、高置信→小圆），
颜色取 `RdYlGn` colormap 在 $c$ 处的色值（$c=0\to$红，$c=1\to$绿）。时间轴上以 $c(t)$ 灰色曲线 +
当前帧红点为主舞台，次轴叠 $v_{\text{win}}(t)$ 紫色曲线佐证"TPD 前兆强度驱动"。已验证：触前接近过程中
$c$ 单调上升 0 处回退、圆环由大变小且红→绿、预测点轨迹向真实 touch-down 收敛至 $\sim1.2$ mm。
