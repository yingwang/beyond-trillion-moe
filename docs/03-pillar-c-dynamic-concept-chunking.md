# 第 3 章（支柱 C）：熵引导动态概念分块、潜世界状态预测与符号残差跳连

## 1. 消除等步长自回归的时间轴算力错配

在标准自回归语言模型中，分词器（BPE / Unigram）基于离线静态词频构建固定词表。无论是可预测性高达 99.9% 的模板语法（如 Python 中的 `if __name__ == "__main__":` 或常见成语后半截），还是决定整段程序算法走向的关键分支点，模型都在每一个 Token 位置死板地执行同等规模的全局注意力与深层矩阵乘法。

从香农率失真理论（Rate-Distortion Theory）视角看，理想的序列处理器应当是一个**等熵率（Iso-Information-Rate）计算引擎**：当局部上下文足以预测后续符号流时，应将整段低惊奇度符号打包压缩为一个高维**概念状态向量（Concept Vector）**；唯有当局部模型遭遇不确定性尖峰（Surprisal / Entropy Spike）时，才闭合当前概念块并唤醒高算力的中央循环推理核介入决策。

支柱 C 构建了一条非对称的“**轻量局部编码与熵分块 $\to$ 5×–10× 时间压缩概念流形 JEPA/流匹配预测 $\to$ 符号残差无损局部解码**”三级流水线。

```mermaid
flowchart TB
    subgraph Stage1["1. 轻量因果局部编码与动态分块 (Token/Byte 尺度 T)"]
        Tok["输入序列 x_1, x_2, ..., x_T"] --> CausalConv["轻量因果局部编码器 E_loc\n(因果卷积 + 滑窗注意力, d_loc)"]
        CausalConv --> U["局部精细表征 u_{1:T}"]
        U --> LocHead["轻量局部分布头 p̂_loc(x_{t+1} | u_t)"]
        LocHead --> Ent["条件预测熵 H_t & 观测惊奇度 I_t"]
        Ent -->|"g_t > τ_adapt 或块长 = L_max"| Bound["因果闭合边界指示器 b_t ∈ {0,1}"]
    end

    subgraph Stage2["2. 概念池化与潜世界轨迹预测 (概念尺度 C ≈ T/8)"]
        U --> Pool["软边界掩码注意力池化"]
        Bound --> Pool
        Pool --> Z["已完成概念序列 Z_{1:C} ∈ R^{B×C×d}"]
        Z --> Backbone["支柱 A+B 中央核心\n(共享权重循环推理 + PKM 外部记忆)"]
        Backbone --> Hc["概念条件上下文 h_{1:C}"]
        Hc --> Predictor["确定性潜预测头 Ẑ_{c+1} + 条件流匹配速度场 v_ψ(z_τ, τ | h_c)"]
    end

    subgraph Stage3["3. 严格因果上采样与符号残差解码 (Token/Byte 尺度 T)"]
        Predictor -->|"因果索引映射 m(t) = Σ_{τ≤t} b_τ\n绑定 Ẑ_{m(t)+1}"| FiLM["门控 FiLM 宏观概念调制"]
        U ===>|"滑窗符号残差跳连通路 (窗口 W_sym = 256)\n直接暴露精确拼写、缩进、数字与括号栈"| SymAttn["局部因果符号自注意力解码器 D_loc"]
        FiLM --> SymAttn
        SymAttn --> Out["精确下一符号分布 p(x_{t+1} | x_{≤t})"]
    end
```

---

## 2. 熵引导动态概念分块器（Entropy-Guided Dynamic Concept Patcher）

### 2.1 局部因果编码与在线信息量测度

给定输入序列 $x_{1:T}$，首先经词嵌入与 $L_{\text{loc}}$ 层（如 $L_{\text{loc}} = 2$，宽度 $d_{\text{loc}} \ll d$）严格因果的局部编码器（因果深度可分离一维卷积叠加以窗口大小 $W_{\text{loc}}$ 的局部旋转位置自注意力）生成精细局部表征 $u_{1:T} \in \mathbb{R}^{B \times T \times d_{\text{loc}}}$。

在局部表征之上挂载一个极轻量的局部预测头（共享嵌入矩阵的低秩投影），输出下一位置符号的局部近似分布 $\hat{p}_{\text{loc}}(\cdot \mid u_t)$。在每个时间步 $t \in \{1, \dots, T\}$，定义两个**纯粹依赖前缀 $x_{1:t}$** 的信息量信号：

1. **前瞻预测熵（Predictive Entropy）**：衡量仅凭局部语法上下文预测下一符号 $X_{t+1}$ 的不确定度：
   $$H_t = -\sum_{v \in V} \hat{p}_{\text{loc}}(v \mid u_t) \log \hat{p}_{\text{loc}}(v \mid u_t)$$
2. **已实现惊奇度（Realized Surprisal）**：衡量刚刚观测到的符号 $x_t$ 相对于前一步局部预期的意外程度（规定 $I_1 = 0$）：
   $$I_t = -\log \hat{p}_{\text{loc}}(x_t \mid u_{t-1})$$

定义综合边界打分标量 $g_t$ 为经因果指数移动平均（Causal EMA）标准化后的信息量加权和与可学习边界微调偏置的组合：

$$s_t = \alpha_H H_t + (1 - \alpha_H) I_t, \qquad \tilde{g}_t = \frac{s_t - \mu_t}{\sigma_t + \epsilon} + w_b^\top u_t + \beta_{\text{bias}}$$

其中 $\mu_t = \gamma \mu_{t-1} + (1-\gamma)s_t$，$\sigma_t^2 = \gamma \sigma_{t-1}^2 + (1-\gamma)(s_t - \mu_t)^2$ 均为严格因果在线统计量。

### 2.2 软硬耦合边界门控与压缩比拉格朗日控制

令连续边界概率为 $\pi_t = \sigma(\tilde{g}_t / \tau_b) \in (0, 1)$。为避免极端病态切分（如连续单符号碎片或超长不切分跨度），施加最小块长 $L_{\min}$（如 $L_{\min}=2$）与最大块长 $L_{\max}$（如 $L_{\max}=16$）硬约束：设自上次闭合边界以来的当前块累积长度为 $\ell_t$，则离散闭合指示器 $b_t \in \{0, 1\}$ 为：

$$b_t = \begin{cases} 0, & \ell_t < L_{\min} \\ 1, & \ell_t \ge L_{\max} \\ \mathbb{I}\big[\pi_t > 0.5\big], & L_{\min} \le \ell_t < L_{\max} \end{cases}$$

为了使边界决策阈值能够接收来自下游语言建模与潜预测损失的反向传播梯度，采用**直通软边界调制（Straight-Through Gated Boundary）**：

$$\hat{b}_t = b_t + \pi_t - \operatorname{sg}(\pi_t)$$

同时引入目标平均压缩比 $\rho_{\text{target}} \in [5, 10]$ 的辅助比率控制损失，使全序列边界密度自动稳定在 $1 / \rho_{\text{target}}$ 附近：

$$\mathcal{L}_{\text{surp}} = -\frac{1}{T-1}\sum_{t=1}^{T-1}\log \hat{p}_{\text{loc}}(x_{t+1} \mid u_t) + \eta_{\text{ratio}} \left( \frac{1}{B T}\sum_{b=1}^B\sum_{t=1}^T \pi_{b,t} - \frac{1}{\rho_{\text{target}}} \right)^2$$

### 2.3 段内因果池化构造概念向量 $Z_c$

设序列中所有满足 $b_t = 1$ 的闭合位置依次为 $e_1 < e_2 < \dots < e_C \le T$，规定 $s_1 = 1, \; s_c = e_{c-1} + 1$。第 $c$ 个已完成概念块覆盖区间 $[s_c, e_c]$。通过带段内注意力的加权池化与上投影矩阵 $W_{\text{up}} \in \mathbb{R}^{d \times d_{\text{loc}}}$ 将该变长跨度压缩为单一概念潜向量 $Z_c \in \mathbb{R}^d$：

$$\omega_\tau = \frac{\exp(q_{\text{pool}}^\top u_\tau)}{\sum_{\tau'=s_c}^{e_c} \exp(q_{\text{pool}}^\top u_{\tau'})}, \qquad Z_c = \operatorname{RMSNorm}\!\left( \Big(1 + \hat{b}_{e_c} - \operatorname{sg}(\hat{b}_{e_c})\Big) W_{\text{up}} \sum_{\tau=s_c}^{e_c} \omega_\tau u_\tau + W_{\text{end}} u_{e_c} \right)$$

注意到乘子 $(1 + \hat{b}_{e_c} - \operatorname{sg}(\hat{b}_{e_c}))$ 在前向传播时恒等于 $1$（不扭曲表征幅值），在反向传播时将 $\partial \mathcal{L} / \partial Z_c$ 与 $Z_c$ 的内积信号精确传导至边界概率 $\pi_{e_c}$！

---

## 3. 严格零未来泄漏因果对齐证明（Theorem of Zero Causal Leakage）

**定理 3.1（动态分块自回归零泄漏定理）**：在按上述规则构造的 DMLC 模型中，令 $m(t) = \sum_{\tau=1}^t b_\tau$ 表示前缀 $x_{1:t}$ 中已闭合的概念块数量，令位置 $t$ 解码器预测 $x_{t+1}$ 时接收的宏观概念向量为：

$$\tilde{Z}^{\text{up}}_t = \begin{cases} z_{\text{BOS}}, & m(t) = 0 \\ \hat{Z}_{m(t)+1} = \mathcal{P}_\theta\big(Z_1, \dots, Z_{m(t)}\big), & m(t) \ge 1 \end{cases}$$

其中中央预测器 $\mathcal{P}_\theta$ 施加标准下三角概念级因果掩码。则对于任意序列长度 $T$、任意时间步 $t \in \{1, \dots, T-1\}$ 以及任意未来索引 $t' > t$，位置 $t$ 的输出对数几率 $\ell_t \in \mathbb{R}^{|V|}$ 对未来输入 $x_{t'}$ 的雅可比导数恒为零：

$$\frac{\partial \ell_t}{\partial e(x_{t'})} \equiv \mathbf{0}$$

**证明**：
1. 局部编码器 $\mathcal{E}_{\text{loc}}$ 仅含左填充因果卷积与下三角掩码注意力，故对任意 $\tau \le t$，$u_\tau$ 仅为 $x_{1:\tau} \subseteq x_{1:t}$ 的函数。
2. 在线熵 $H_\tau$、惊奇度 $I_\tau$、因果 EMA 统计量 $(\mu_\tau, \sigma_\tau)$ 与当前块长计数器 $\ell_\tau$ 均由 $u_{1:\tau}$ 递推算出，故对一切 $\tau \le t$，$b_\tau$ 与 $m(t) = \sum_{\tau=1}^t b_\tau$ 仅依赖 $x_{1:t}$。
3. 若 $m(t) = 0$，则 $\tilde{Z}^{\text{up}}_t = z_{\text{BOS}}$ 为常数参数向量，与 $x_{>t}$ 无关。
4. 若 $m(t) = c \ge 1$，由 $m(t)$ 定义知第 $c$ 个闭合位置满足 $e_c = \max\{\tau \le t : b_\tau = 1\} \le t$。因此前 $c$ 个概念块覆盖的并集区间为 $\bigcup_{j=1}^c [s_j, e_j] = [1, e_c] \subseteq [1, t]$。从而全部概念向量 $(Z_1, \dots, Z_c)$ 仅依赖 $u_{1:e_c}$，进而仅依赖 $x_{1:t}$。
5. 中央核心 $\mathcal{P}_\theta$ 带概念级因果掩码，故 $\hat{Z}_{c+1} = \mathcal{P}_\theta(Z_{1:c})$ 仅依赖 $Z_{1:c}$。最后，局部解码器在步 $t$ 仅融合 $\tilde{Z}^{\text{up}}_t$ 与滑窗前缀 $u_{\max(1, t-W_{\text{sym}}+1):t}$。全计算图中不存在任何从 $x_{t'}$ ($t' > t$) 通向 $\ell_t$ 的有向边。证毕。

---

## 4. 概念流形上的 JEPA 轨迹预测与条件流匹配（Conditional Flow Matching）

在压缩比 $\rho \approx 8\times$ 下，相邻概念块 $Z_c \to Z_{c+1}$ 不再是低层次的词缀拼接，而是**语义命题或程序逻辑状态之间的宏观跃迁**（例如从“函数异常边界检查块”跃迁至“核心矩阵分解主循环块”）。单一的确定性 L2 回归在面对多模态语义分支时容易输出多个合理后续概念的模糊均值（Mean-Blurring Effect）。

因此，中央循环推理核输出第 $c$ 步的聚合潜上下文 $h_c = z_c^{\text{out}} \in \mathbb{R}^d$ 后，并行驱动两个互补预测头：

1. **快速解码点估计头（Fast Deterministic Predictor）**：$\hat{Z}_{c+1} = h_c + \operatorname{MLP}_{\text{pred}}(\operatorname{RMSNorm}(h_c))$，为下游符号解码器提供零迭代开销的实时宏观引导，并与动量目标编码器输出 $\bar{Z}_{c+1} = \operatorname{Pool}_{\theta_{\text{EMA}}}(\bar{u}_{s_{c+1}:e_{c+1}})$ 对齐余弦距离。
2. **最优传输条件流匹配速度场头（OT-CFM Velocity Head）**：建模给定历史上下文 $h_c$ 时下一概念状态的条件概率密度 $p(\bar{Z}_{c+1} \mid h_c)$。采样高斯先验噪声 $\epsilon \sim \mathcal{N}(0, I_d)$ 与连续流时间 $\tau \sim \mathcal{U}[0, 1]$，构造最优传输直线插值轨迹：
   $$z_\tau = (1 - \tau)\epsilon + \tau \operatorname{sg}\big(\bar{Z}_{c+1}\big)$$
   训练条件速度场网络 $v_\psi(z_\tau, \tau \mid h_c)$ 拟合目标常向量场 $u_t(z_\tau \mid \epsilon, \bar{Z}_{c+1}) = \bar{Z}_{c+1} - \epsilon$：
   $$\mathcal{L}_{\text{CFM}} = \frac{1}{\sum_b \max(1, C_b - 1)} \sum_{b=1}^B \sum_{c=1}^{C_b - 1} \mathbb{E}_{\tau, \epsilon}\Big[ \big\| v_\psi\big((1-\tau)\epsilon + \tau \operatorname{sg}(\bar{Z}_{b, c+1}), \; \tau \;\big|\; h_{b,c}\big) - \big(\operatorname{sg}(\bar{Z}_{b, c+1}) - \epsilon\big) \big\|_2^2 \Big]$$

在需要高多样性规划或树搜索推理的场景下，可在概念级通过 4–8 步欧拉/中点 ODE 积分 $z_{\tau + \Delta\tau} = z_\tau + \Delta\tau \cdot v_\psi(z_\tau, \tau \mid h_c)$ 从 $p(Z_{c+1} \mid h_c)$ 中采样出多条截然不同的宏观推理方案，再交由局部解码器渲染成具体代码或证明文本。

---

## 5. 细粒度符号残差跳连解码器（Symbolic Residual Skip Decoder）

任何潜空间时间压缩架构都必须回答一个尖锐的工程质疑：**把 8 个 Token 压成一个向量后，模型还能一字不差地写出 `_cuda_stream_synchronize_v2`、12 位有效数字或复杂的正则表达式吗？**

如果解码器只接收概念向量 $\tilde{Z}^{\text{up}}_t$，答案是否定的——概念池化本质上是一个语义低通滤波器，高频字面符号细节在压缩中必然受损。DMLC 通过在局部解码器 $\mathcal{D}_{\text{loc}}$ 中铺设一条**宽度受限、零信息瓶颈的滑窗符号残差跳连通路（Sliding-Window Symbolic Residual Skip Pathway）**彻底解决这一矛盾：

1. **FiLM 宏观语义注入**：将因果对齐后的预测概念向量 $\tilde{Z}^{\text{up}}_t \in \mathbb{R}^d$ 投影至局部维度 $d_{\text{loc}}$，对局部精细特征 $u_t$ 执行特征级线性调制（Feature-wise Linear Modulation）：
   $$(\gamma^{\text{dec}}_t, \beta^{\text{dec}}_t, \delta^{\text{dec}}_t) = W_{\text{film}} \tilde{Z}^{\text{up}}_t, \qquad v^{(0)}_t = \big(1 + \tanh(\gamma^{\text{dec}}_t)\big) \odot \operatorname{RMSNorm}(u_t) + \beta^{\text{dec}}_t + \delta^{\text{dec}}_t$$
2. **滑窗精确符号注意力（Windowed Symbolic Attention）**：在 $L_{\text{dec}}$ 层（如 $L_{\text{dec}} = 2\text{--}4$）局部解码块中，$v_t$ 通过带 RoPE 相对位置编码的局部滑窗因果注意力（窗口半径 $W_{\text{sym}} = 256$）直接读取原始局部符号流 $u_{\max(1, t-W_{\text{sym}}+1):t}$ 的键值特征：
   $$v^{(l)}_t = v^{(l-1)}_t + \operatorname{LocalWindowAttn}\!\Big(Q = v^{(l-1)}_t, \; K,V = \big[u \;;\; v^{(l-1)}\big]_{t-W_{\text{sym}}+1 : t}\Big)$$
   $$\ell_t = W_{\text{vocab}} \operatorname{RMSNorm}\big(v^{(L_{\text{dec}})}_t\big)$$

**分工机制的精妙之处**：
- 跨度在数千至十万 Token 之外的**长程语义依赖、算法规划与外部百科事实**，全部由中央循环核在 $8\times$ 压缩的概念序列 $Z_{1:C}$ 上低成本完成，并通过 $\tilde{Z}^{\text{up}}_t$ 下发高层指令（例如：“此处应当调用刚才定义的数据加载器变量并传入批大小参数”）；
- 而近距离的**精确标识符拼写抄写、括号配对栈、缩进对齐与算术进位**，则由局部滑窗符号通路在 $O(W_{\text{sym}})$ 常数级微小环存内以 100% 原始分辨率直接完成。
- 全局长程 KV-Cache 严格按压缩比 $\rho$ 缩减 $5\times\text{--}10\times$，而局部滑窗 KV-Cache 仅为一个固定大小 $256 \times d_{\text{loc}}$ 的环形缓冲区（不足 1.5 MB），实现了**长程低成本规划与局部零损符号精度**的完美兼得。
