# 第 3 章（支柱 C）：熵引导动态概念分块、潜世界状态预测与符号残差跳连

## 1. 消除等步长自回归的时间轴算力错配

在标准自回归语言模型中，静态分词器（BPE / Unigram）按离线词频切分文本。无论是高度可预测的语法模板（如 `if __name__ == "__main__":`），还是决定程序算法走向的关键分支点，模型都在每个 Token 位置执行同等规模的全局注意力与深层矩阵乘。

从率失真理论视角看，理想的序列处理器应当按局部信息密度自适应分配主干算力：当局部上下文足以低熵预测后续符号流时，将连续符号跨度压缩为一个高维**概念状态向量（Concept Vector）**；当局部模型遭遇不确定性尖峰（Surprisal / Entropy Spike）或达到最大跨度上限时，才闭合当前概念块并唤醒中央循环推理核。

支柱 C 构建了一条“**轻量因果局部编码与 STE 硬边界耦合熵分块 $\to$ $O(B \cdot T \cdot d)$ 分段归约概念池化与 JEPA/流匹配预测 $\to$ $O(T \cdot W_{\text{sym}})$ 分块滑窗符号残差局部解码**”三级流水线。

```mermaid
flowchart TB
    subgraph Stage1["1. 轻量因果局部编码与 STE 硬边界分块 (Token 尺度 T)"]
        Tok["输入序列 x_1, ..., x_T"] --> CausalConv["轻量因果局部编码器 E_loc\n(左填充因果深度可分离卷积 + 门控前馈)"]
        CausalConv --> U["局部精细表征 u_{1:T}"]
        U --> LocHead["轻量局部分布头 p̂_loc(x_{t+1} | u_t)"]
        LocHead --> Ent["在线条件预测熵 H_t & 观测惊奇度 I_t"]
        Ent -->|"STE 硬边界耦合 b̂_t = b_t + π_t - sg(π_t)"| Bound["因果闭合边界指示器 b_t ∈ {0,1}"]
    end

    subgraph Stage2["2. O(B·T·d) 分段归约池化与潜轨迹预测 (已闭合概念尺度 C)"]
        U --> Pool["scatter_reduce_ 分段注意力池化\n(零 B×C×T 稠密矩阵分配)"]
        Bound --> Pool
        Pool --> Z["已闭合概念序列 Z_{1:C} ∈ R^{B×C×d}"]
        Z --> Backbone["支柱 A+B 中央核心\n(共享权重循环推理 + 活跃打包 PKM 记忆)"]
        Backbone --> Hc["概念条件上下文 h_{1:C}"]
        Hc --> Predictor["确定性潜预测头 Ẑ_{c+1} + 条件流匹配速度场 v_ψ"]
    end

    subgraph Stage3["3. 严格因果上采样与 O(T·W) 分块滑窗解码 (Token 尺度 T)"]
        Predictor -->|"因果计数映射 m(t) = Σ_{τ≤t} b_τ\n绑定 Ẑ_{m(t)+1} (m(t)=0 时取 z_BOS)"| FiLM["门控 FiLM 宏观概念调制"]
        U ===>|"分块局部滑窗符号残差通路 (掩码仅 [W, 2W], 增量解码环存 O(W))"| SymAttn["局部因果符号自注意力解码器 D_loc"]
        FiLM --> SymAttn
        SymAttn --> Out["精确下一符号分布 p(x_{t+1} | x_{≤t})"]
    end
```

---

## 2. 熵引导动态概念分块器、STE 硬边界耦合与诚实压缩统计

### 2.1 局部因果编码与在线信息量测度

给定输入序列 $x_{1:T}$（对边界空序列 $T=0$ 直接安全返回空张量，对单符号序列 $T=1$ 跳过空目标交叉熵防止 `NaN`），经词嵌入与 $L_{\text{loc}}$ 层左填充因果深度可分离卷积模块生成精细局部表征 $u_{1:T} \in \mathbb{R}^{B \times T \times d_{\text{loc}}}$。

挂载轻量局部预测头输出下一符号近似分布 $\hat{p}_{\text{loc}}(\cdot \mid u_t)$，在每个位置 $t \in \{1, \dots, T\}$ 计算两项**严格依赖前缀 $x_{1:t}$** 的在线信息量信号：

1. **前瞻预测熵（Predictive Entropy）**：
   $$H_t = -\sum_{v \in V} \hat{p}_{\text{loc}}(v \mid u_t) \log \hat{p}_{\text{loc}}(v \mid u_t)$$
2. **已实现惊奇度（Realized Surprisal，规定 $I_1 = 0$）**：
   $$I_t = -\log \hat{p}_{\text{loc}}(x_t \mid u_{t-1})$$

利用严格因果指数移动平均统计量 $\mu_t = \gamma \mu_{t-1} + (1-\gamma)s_t$、$\sigma_t^2 = \gamma \sigma_{t-1}^2 + (1-\gamma)(s_t - \mu_t)^2$ 对混合信息分 $s_t = \alpha_H H_t + (1 - \alpha_H) I_t$ 做在线标准化，并叠加局部可学习门控投影：

$$\tilde{g}_t = \frac{s_t - \mu_t}{\sigma_t + \epsilon} + w_b^\top u_t + \beta_{\text{bias}}, \qquad \pi_t = \sigma(\tilde{g}_t / \tau_b) \in (0, 1)$$

### 2.2 STE 硬边界直通耦合与消除软/硬压缩比背离（`[原型实测]`）

设自上次闭合边界以来的当前跨度累积长度为 $\ell_t$，给定最小块长 $L_{\min}$ 与最大块长 $L_{\max}$ 硬约束，离散闭合指示器 $b_t \in \{0, 1\}$ 定义为：

$$b_t = \begin{cases} 0, & \ell_t < L_{\min} \\ 1, & \ell_t \ge L_{\max} \\ \mathbb{I}\big[\pi_t > 0.5\big], & L_{\min} \le \ell_t < L_{\max} \end{cases}$$

**为什么压缩率正则绝不能只约束软概率均值 $\bar{\pi}$？**
- **精确失配反例**：设目标压缩比 $\rho_{\text{target}} = 5.0$（目标边界密度 $1/\rho_{\text{target}} = 0.20$），最大块长 $L_{\max} = 10$。若损失仅惩罚 $(\frac{1}{BT}\sum_{b,t}\pi_{b,t} - 0.20)^2$，分块器只需输出恒定软概率 $\pi_t \equiv 0.20 < 0.5$，即可令软比率损失恒等于 **$0$**！然而由于 $\pi_t < 0.5$ 从未跨过硬阈值，离散边界 $b_t$ **仅在到达强制上限 $\ell_t = L_{\max} = 10$ 时才被动触发**，导致实际硬分块压缩比退化为 $10.0\times$（偏离目标整整一倍）且边界偏置梯度消失。

为彻底消除软硬背离，我们将比率控制损失直接绑定在**直通硬边界估计量（STE Hard Boundary Estimator）** $\hat{b}_t = b_t + \pi_t - \operatorname{sg}(\pi_t)$ 上（前向数值精确等于离散硬边界 $b_t \in \{0, 1\}$，反向导数精确直通 $\partial \pi_t$）：

$$\mathcal{L}_{\text{surp}} = -\frac{1}{T-1}\sum_{t=1}^{T-1}\log \hat{p}_{\text{loc}}(x_{t+1} \mid u_t) + \eta_{\text{ratio}} \left( \frac{1}{B T}\sum_{b=1}^B\sum_{t=1}^T \hat{b}_{b,t} - \frac{1}{\rho_{\text{target}}} \right)^2$$

在上述 $\pi_t \equiv 0.20, L_{\max} = 10$ 的情形下，前向实际发射密度 $\frac{1}{T}\sum_t \hat{b}_t = 0.10 \ne 0.20$，STE 比率损失立即给出 $(0.10 - 0.20)^2 = 0.01 > 0$，并对边界偏置产生负梯度（推动偏置上调直至硬边界真实触发密度达到 $0.20$）。

### 2.3 解耦尾部余量的四维诚实压缩比统计（`[原型实测]`）

对于长度为 $T$ 的有限序列，记所有满足 $b_t = 1$ 的已闭合边界位置为 $e_1 < e_2 < \dots < e_C \le T$（当 $T < L_{\min}$ 时 $C = 0$）。若简单用 $T / \max(1, C)$ 计算压缩比，会把序列末尾尚未闭合的余量区间 $(e_C, T]$ 一并算进已闭合块平均长度（例如 $T=19, L_{\max}=10, C=1, e_1=10$ 时错误报出 $19.0 > L_{\max}$），而在末端解码器处还额外存在全局起始锚点 $z_{\text{BOS}}$。因此 `ChunkingOutput` 显式分解并报告四项精确指标：

1. **`closed_chunk_mean_len`（已闭合概念块真实平均跨度）**：$\frac{\sum_{b} e_{b, C_b}}{\sum_b C_b}$（当 $\sum_b C_b > 0$ 时严格落在 $[L_{\min}, L_{\max}]$ 区间内；`compression_ratio` 主指标即取该真实闭合块均长）；
2. **`tail_len` / `mean_tail_len`（末尾未闭合余量 Token 数）**：$T - e_{b, C_b} \in [0, L_{\max}-1]$，由最后一个已闭合概念导出的预测态 $\hat{Z}_{C_b+1}$（若 $C_b=0$ 则为 $z_{\text{BOS}}$）配合局部滑窗残差通路解码；
3. **`backbone_positions`（进入主干循环核的已闭合概念槽位数）**：$C_b = \sum_{t=1}^T b_{b,t}$（全批次合计为 `total_backbone_positions` $= \sum_{b=1}^B C_b$）；
4. **`effective_compression_ratio`（计入非空未闭合尾段的实际宏观跨度压缩比）**：$\frac{B \cdot T}{\sum_{b=1}^B (C_b + \mathbb{I}[\text{tail\_len}_b > 0])}$。

### 2.4 $O(B \cdot T \cdot d)$ 分段归约概念池化（零 $B \times C \times T$ 矩阵分配，`[原型实测]`）

若在 `ConceptSpanPooler` 中构造形状为 $[B, C_{\max}, T]$ 的布尔段掩码与稠密注意力权重矩阵，当长序列 $T = 32,768, C \approx 4,096$ 时单次池化就会分配数十亿元素（数十 GB）的 $O(T^2 / \rho)$ 张量。`src/dmlc/concept_chunker.py` 采用**一维分段索引散列归约（Segment Scatter-Reduction）**，将池化空间与时间复杂度严格降至 $O(B \cdot T \cdot d)$：

1. 利用前缀闭合计数直接赋予每个 Token 所属概念段编号 $c(t) = \sum_{\tau < t} b_\tau \in \{0, \dots, C_b\}$，仅保留属于已闭合段（$c(t) < C_b$）的扁平有效位置；
2. 对打分标量 $a_\tau = q_{\text{pool}}^\top u_\tau$ 按段编号执行 `scatter_reduce_("amax")` 求段内最大值 $a^{\max}_c$，再对 $\exp(a_\tau - a^{\max}_{c(\tau)})$ 执行 `scatter_add_` 求段内归一化分母，在**完全不实例化任何 $[B, C, T]$ 张量**的前提下算出精确段内 Softmax 权重 $\omega_\tau$；
3. 按段执行加权特征 `scatter_add_` 汇聚，并在闭合右端点 $e_c$ 处耦合 STE 边界梯度乘子：

$$Z_c = \operatorname{RMSNorm}\!\left( \Big(1 + \hat{b}_{e_c} - \operatorname{sg}(\hat{b}_{e_c})\Big) W_{\text{up}} \sum_{\tau=s_c}^{e_c} \omega_\tau u_\tau + W_{\text{end}} u_{e_c} \right)$$

---

## 3. 严格零未来泄漏因果对齐证明（Theorem of Zero Causal Leakage）

**定理 3.1（动态分块自回归零泄漏定理，`[原型实测]`）**：令 $m(t) = \sum_{\tau=1}^t b_\tau$ 表示前缀 $x_{1:t}$ 中已闭合的概念块数量，令位置 $t$ 解码器预测 $x_{t+1}$ 时绑定的宏观概念向量为：

$$\tilde{Z}^{\text{up}}_t = \begin{cases} z_{\text{BOS}}, & m(t) = 0 \\ \hat{Z}_{m(t)+1} = \mathcal{P}_\theta\big(Z_1, \dots, Z_{m(t)}\big), & m(t) \ge 1 \end{cases}$$

其中中央循环核心与预测器 $\mathcal{P}_\theta$ 施加概念级因果掩码且对已停机位置严格冻结状态。则对任意 $T \ge 1$、任意 $t \in \{1, \dots, T-1\}$ 及任意未来位置 $t' > t$，输出对数几率 $\ell_t$ 对未来输入嵌入 $e(x_{t'})$ 的雅可比导数恒为零：

$$\frac{\partial \ell_t}{\partial e(x_{t'})} \equiv \mathbf{0}$$

**证明**：
1. 局部编码器 $\mathcal{E}_{\text{loc}}$ 仅使用左填充因果卷积（核宽 $K$，左填充 $K-1$ 后截断右端多余位），故对一切 $\tau \le t$，$u_\tau$ 仅依赖 $x_{1:\tau} \subseteq x_{1:t}$。
2. 在线熵 $H_\tau$、惊奇度 $I_\tau$、因果 EMA $(\mu_\tau, \sigma_\tau)$ 与块长计数器 $\ell_\tau$ 均由 $u_{1:\tau}$ 前向递推，故 $b_{1:t}$ 与 $m(t)$ 仅依赖 $x_{1:t}$。
3. 若 $m(t) = 0$，$\tilde{Z}^{\text{up}}_t = z_{\text{BOS}}$ 为独立于 $x_{>t}$ 的参数常量；若 $m(t) = c \ge 1$，第 $c$ 个闭合位置满足 $e_c \le t$，前 $c$ 个概念块覆盖区间 $[1, e_c] \subseteq [1, t]$，分段归约池化仅聚合 $\tau \le e_c$ 的 $u_\tau$，故 $(Z_1, \dots, Z_c)$ 严格独立于 $x_{>t}$。
4. 中央循环核带下三角因果掩码且停机冻结不引入反向时间耦合，故 $\hat{Z}_{c+1}$ 仅依赖 $Z_{1:c}$；末端局部解码器在步 $t$ 仅读取 $\tilde{Z}^{\text{up}}_t$ 与局部滑窗前缀 $u_{\max(1, t-W_{\text{sym}}+1):t}$。全图不存在从 $x_{t'}$ ($t' > t$) 指向 $\ell_t$ 的有向路径。证毕。

---

## 4. 概念流形上的 JEPA 轨迹预测与严格掩码条件流匹配

中央循环推理核输出第 $c$ 步的收敛潜上下文 $h_c = z_c^{\text{out}} \in \mathbb{R}^d$ 后，并行驱动两个预测头：

1. **快速确定性预测头**：$\hat{Z}_{c+1} = h_c + \operatorname{MLP}_{\text{pred}}(\operatorname{RMSNorm}(h_c))$，实时提供下游符号解码器的 FiLM 调制信号。
2. **最优传输条件流匹配速度场头（OT-CFM Velocity Head）**：对相邻**均有效**的概念转移对 $\mathcal{T}_{\text{valid}} = \{(b, c) \mid v_{b,c} = 1 \land v_{b, c+1} = 1\}$，采样 $\epsilon \sim \mathcal{N}(0, I_d), \; \tau \sim \mathcal{U}[0, 1]$，构造直线插值 $z_\tau = (1 - \tau)\epsilon + \tau \operatorname{sg}(\bar{Z}_{b,c+1})$（目标取自 Stop-Grad EMA 编码器）：

$$\mathcal{L}_{\text{CFM}} = \begin{cases} \displaystyle \frac{1}{|\mathcal{T}_{\text{valid}}|} \sum_{(b,c) \in \mathcal{T}_{\text{valid}}} \mathbb{E}_{\tau, \epsilon}\Big[ \big\| v_\psi\big(z_\tau, \tau \mid h_{b,c}\big) - \big(\operatorname{sg}(\bar{Z}_{b, c+1}) - \epsilon\big) \big\|_2^2 \Big], & |\mathcal{T}_{\text{valid}}| \ge 1 \\[10pt] 0, & |\mathcal{T}_{\text{valid}}| = 0 \end{cases}$$

当批次内最大有效概念数 $\le 1$（即 $|\mathcal{T}_{\text{valid}}| = 0$）时，`ConditionalFlowMatchingLoss` 精确返回可微零值，绝不将填充槽位当作虚假下一概念拟合。

---

## 5. $O(T \cdot W_{\text{sym}})$ 分块局部滑窗符号残差解码器（`[原型实测]`）

概念池化在时间轴上做低通语义汇聚，而精确代码标识符、括号配对与多位数算术依赖无损局部符号细节。`SymbolicResidualDecoder` 通过 FiLM 宏观注入与**零 $T \times T$ 分配的分块局部滑窗因果注意力**兼顾两者：

1. **FiLM 宏观语义注入**：
   $$(\gamma^{\text{dec}}_t, \beta^{\text{dec}}_t, \delta^{\text{dec}}_t) = W_{\text{film}} \tilde{Z}^{\text{up}}_t, \qquad v^{(0)}_t = \big(1 + \tanh(\gamma^{\text{dec}}_t)\big) \odot \operatorname{RMSNorm}(u_t) + \beta^{\text{dec}}_t + \delta^{\text{dec}}_t$$
2. **$O(T \cdot W_{\text{sym}})$ 分块局部滑窗注意力（`_block_sliding_window_sdpa`）**：
   - 若直接用 `(idx[:, None] - idx[None, :])` 构造全局 $T \times T$ 滑窗布尔掩码再调用注意力，空间与时间复杂度仍会退化为 $O(T^2)$。
   - 原型实现将长度为 $T$ 的查询序列切分为 $\lceil T / W_{\text{sym}} \rceil$ 个不重叠的查询块（每块长 $W = W_{\text{sym}}$），并将键值序列在左端零填充 $W$ 位后用 `unfold` 提取每个查询块对应的长度 $2W$ 的局部上下文窗口 $[K_{\text{blk}}, V_{\text{blk}}]$（涵盖前一块末尾 $W$ 个历史位置与当前块 $W$ 个位置）。
   - 所有块共享同一张极小的 **$[W, 2W]$ 局部因果带状布尔掩码**（约束块内第 $i \in [0, W)$ 个查询仅能关注偏移 $j \in [i+1, i+W]$ 的最多 $W$ 个键值，同时屏蔽左端填充与右端尾部补齐），再交由融合 `F.scaled_dot_product_attention` 并行计算。
   - 全程**零 $T \times T$ 矩阵分配**，注意力掩码尺寸恒为常数 $2 W_{\text{sym}}^2$，显存与算力严格随序列长度 $T$ 呈 **$O(T \cdot W_{\text{sym}})$ 线性扩展**，且计算结果与精确逐位置因果滑窗注意力在浮点精度内完全恒等（实测偏差 $< 10^{-6}$）。
3. **$O(W_{\text{sym}})$ 环形缓存增量步进解码（`forward_step`）**：在自回归逐 Token 生成阶段，`SymbolicResidualDecoder.forward_step` 仅维护每层最近 $W_{\text{sym}}$ 步的键值环形缓冲（`cache_len <= W_sym`），每生成一个新 Token 仅执行 $1 \times W_{\text{sym}}$ 的常数级点积注意力。
