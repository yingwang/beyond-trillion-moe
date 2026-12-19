# 第 2 章（支柱 B）：权重共享循环深度与连续潜空间推理

## 1. 参数容量与计算深度的彻底正交化

标准 Transformer 的一个深层结构缺陷是将**参数数量（Parameter Count）**与**顺序计算深度（Sequential Circuit Depth）**硬性绑定为 $1:1$：一个 80 层模型不管面对多么琐碎的语法补全都必须串行执行 80 层变换；而面对需要 200 步逻辑演绎的组合数学或程序静态分析问题，80 层电路深度又远远不够，只能把内部思维过程外化（Externalize）为冗长的明文 CoT Token 序列。

然而，明文 CoT 作为通用推理介质存在三重固有瓶颈：
1. **离散符号窄带截断（Discrete Bottleneck）**：设隐空间维度 $d = 4096$（BF16 下单向量携带 $65,536$ bits 连续几何姿态）。每输出一个 CoT Token，模型必须通过 $\operatorname{Softmax}(W_U z)$ 坍缩至词表 $|V| \approx 128,256$ 中的某一个离散点，单步信道容量骤降至 $\log_2 |V| \approx 17$ bits。在图搜索、回溯或模糊消歧问题中，模型原本可以在连续正交子空间中**同时维护多条候选推理分支的线性叠加态（Superposition of Hypotheses）**，一旦被迫坍缩成自然语言文字，未选中分支的相位与相对置信度即永久丢失。
2. **自然语言表达冗余**：人类语言为了兼顾可读性与语法完整性，包含了大量连接词、客套铺垫与重复抄写（如“接下来我们把方程两边同时乘以……”），真正推进逻辑状态演化的有效算子占比极低。
3. **KV-Cache 线性膨胀**：数千个中间铺垫 Token 永久占据全局自注意力窗口，严重挤占后续生成步骤的内存带宽。

支柱 B 通过**权重共享循环推理核（Weight-Tied Looped Reasoning Core）+ 连续潜空间自适应停机门（Adaptive Ponder Gate）**打破这一束缚：物理上仅保留 $L_{\text{core}}$ 层紧凑稠密层（如 $L_{\text{core}} = 8$，总参数 3B–15B），但在每个概念时间步上允许状态向量在连续潜流形 $\mathbb{R}^d$ 内按需原地循环 $k \in \{1, \dots, K_{\max}\}$ 次（例如简单步 $k=1\text{--}2$，复杂逻辑步 $k=10\text{--}30$，等效顺序电路深度高达 **240 层**），全程不经过任何词表 Softmax 投影，亦不新增任何额外 KV-Cache 槽位。

```mermaid
flowchart LR
    Z0["初始概念输入 z^(0) ∈ R^{B×C×d}\n(作为防漂移残差锚点持续注入)"] --> Inject["输入锚定融合\n u^(k) = LN(z^(k-1) + W_inj z^(0))"]
    StepEmb["循环步索引编码 e_k"] --> AdaLN["AdaLN-Zero 调制器\n(γ_k, β_k, α_k)"]
    Inject --> Block["共享权重 Transformer 核心层组 F_θ\n(因果概念自注意力 + SwiGLU + PKM 记忆查询)"]
    AdaLN --> Block
    Block --> Zk["第 k 步潜状态 z̃^(k)"]
    Zk --> Gate["几何风险率停机门\nλ^(k) = σ(w_h^T z̃^(k) + b_h)"]
    Gate -->|"生存概率 S^(k) ≥ ε 且 k < K_max\n继续潜空间深思考"| Inject
    Gate -->|"S^(k) < ε 或 k = K_max\n收敛早退"| Out["期望加权潜输出\nz_out = Σ_{j=1}^N p^(j) z̃^(j)"]
```

---

## 2. 输入锚定（Input-Injected）步条件化循环核心数学公式

单纯将同一组标准 Pre-LN Transformer 层直接首尾相连循环 30 次，在训练中极易引发两类退化：**隐状态范数随步数指数发散**，或者**表示过平滑退化为与输入无关的不动点常数**。为此，我们在循环动力学中引入两项关键结构设计：**输入残差锚定（Input Injection Anchor）**与**步条件化自适应归一化（Step-Conditioned AdaLN-Zero）**。

### 2.1 状态演化方程

设第 $c$ 个概念块进入推理核心前的初始潜向量为 $z_c^{(0)} \in \mathbb{R}^d$，初始化循环状态 $z_c^{\text{state},(0)} = z_c^{(0)}$。对于循环步 $k = 1, 2, \dots, K_{\max}$：

1. **输入锚定融合（受深度均衡模型 DEQ 启发）**：每一步重新混入经门控投影的原始输入 $z^{(0)}$，确保即便迭代 30 步，梯度回传始终拥有直达第 0 步的短路径，且不动点严格依赖于当前问题上下文：
   $$r^{(k-1)} = z^{\text{state},(k-1)} + g_k \odot \big(W_{\text{inj}} z^{(0)}\big)$$
   其中 $g_k = \sigma(w_{g}^\top e_k + b_g) \in (0, 1)^d$ 为步依赖注入门。
2. **步条件化 AdaLN-Zero 共享层组变换**：令正弦-可学习混合步嵌入为 $e_k \in \mathbb{R}^{d_{\text{step}}}$，经轻量两层 MLP 生成共享核心内各子层的缩放、平移与残差门参数 $(\gamma_{k,l}, \beta_{k,l}, \alpha_{k,l}) = \operatorname{MLP}_l(e_k)$（初始化时令输出层权重接近零，$\alpha_{k,l} \approx 0$ 或单位恒等附近，保证深循环初期前向方差平稳）。对于核心内的 $L_{\text{core}}$ 个物理子层 $l = 1, \dots, L_{\text{core}}$：
   $$\operatorname{AdaRMSNorm}(x; \gamma, \beta) = \frac{x}{\sqrt{\frac{1}{d}\|x\|_2^2 + \epsilon_{\text{rms}}}} \odot (1 + \gamma) + \beta$$
   $$y_l = y_{l-1} + \alpha_{k,l}^{\text{attn}} \odot \operatorname{CausalAttn}_\theta\!\Big(\operatorname{AdaRMSNorm}\big(y_{l-1}; \gamma_{k,l}^{\text{attn}}, \beta_{k,l}^{\text{attn}}\big)\Big)$$
   $$y_l \leftarrow y_l + \alpha_{k,l}^{\text{ffn}} \odot \operatorname{SwiGLU}_\theta\!\Big(\operatorname{AdaRMSNorm}\big(y_l; \gamma_{k,l}^{\text{ffn}}, \beta_{k,l}^{\text{ffn}}\big)\Big)$$
   在指定中间层（例如 $l = \lfloor L_{\text{core}}/2 \rfloor$），嵌入第 1 章的 `ProductKeyExternalMemory` 读取外部事实，使模型能够在**多跳推理（Multi-Hop Reasoning）**中实现真正的迭代查表：第 1 个循环步检索“某药物的靶点蛋白 A”，第 2 个循环步基于更新后的潜向量继续检索“蛋白 A 调控的下游通路 B”，无需生成任何中间文本 Token！
3. **循环态更新**：令核心层组输出为 $\tilde{z}^{(k)} = y_{L_{\text{core}}}$，状态平滑推进 $z^{\text{state},(k)} = \tilde{z}^{(k)}$。

> **跨步因果性细节**：在循环步 $k$ 执行序列维度上的 `CausalAttn` 时，位置 $c$ 允许关注前序概念位置 $c' \le c$ 的同层循环态（或在推理期直接关注前序位置已收敛的最终稳态输出 $z^{\text{out}}_{c'}$）。在自回归推理期按概念块顺序推进时，由于前序块 $c' < c$ 已完成全部循环并锁定其最终 KV 表示，当前块 $c$ 在内部迭代 1–30 步时**仅需对自身单个位置执行向量-矩阵运算与历史缓存读取**，不需要重算任何历史概念块的循环步！

---

## 3. 几何风险率自适应停机门（Geometric Hazard Ponder Gate）

早期自适应计算时间（Graves ACT）采用加法截断余量 $R_c = 1 - \sum_{k=1}^{N-1} h_c^{(k)}$，其停机边界处存在分段不可导折点，训练中常坍缩至恒定最大步或恒定 1 步。DMLC 采用基于**离散时间生存分析（Discrete-Time Survival Analysis / PonderNet 几何风险率）**的光滑概率构造，同时兼具推理期确定性阈值早退能力。

### 3.1 停机分布构造

在第 $k$ 个循环步结束时，由单层线性停机头计算位置 $c$ 的瞬时停机风险率（Instantaneous Halting Hazard）：

$$\lambda_c^{(k)} = \sigma\!\big(w_{\text{halt}}^\top \tilde{z}_c^{(k)} + b_{\text{halt}}\big) \in (0, 1), \quad k \in \{1, \dots, K_{\max}-1\}$$

定义截至第 $k-1$ 步尚未停机的累积生存概率（Survival Probability）$S_c^{(k-1)}$：

$$S_c^{(0)} = 1, \qquad S_c^{(k)} = S_c^{(k-1)} \big(1 - \lambda_c^{(k)}\big) = \prod_{j=1}^{k} \big(1 - \lambda_c^{(j)}\big)$$

设早退截断阈值为 $\epsilon_{\text{halt}} \in (0, 1)$（例如 $\epsilon_{\text{halt}} = 0.05$）。实际有效停机步定义为：

$$N_c = \min \Big( \big\{ k \in \{1, \dots, K_{\max}-1\} \;\big|\; S_c^{(k)} < \epsilon_{\text{halt}} \big\} \cup \{K_{\max}\} \Big)$$

各步分配的归一化停机概率权重 $p_c^{(k)}$ 为：

$$p_c^{(k)} = \begin{cases} S_c^{(k-1)} \lambda_c^{(k)}, & 1 \le k < N_c \\[4pt] S_c^{(N_c - 1)}, & k = N_c \\[4pt] 0, & k > N_c \end{cases}$$

容易验证恒有 $\sum_{k=1}^{N_c} p_c^{(k)} = 1$，且对任意 $k < N_c$，$p_c^{(k)}$ 关于所有前序 $\lambda_c^{(j)}$ 处处无穷阶光滑可微。最终聚合潜输出与期望思考步数（Expected Ponder Steps）分别为：

$$z_c^{\text{out}} = \sum_{k=1}^{N_c} p_c^{(k)} \tilde{z}_c^{(k)}, \qquad \bar{\kappa}_c = \sum_{k=1}^{N_c} k \cdot p_c^{(k)}$$

在推理部署期，一旦批内活跃位置满足 $S_c^{(k)} < \epsilon_{\text{halt}}$（或采用最大后验采样停机），硬件直接跳过后续所有循环步，真正将账面理论稀疏算力转化为实测延迟下降。

### 3.2 几何先验 KL 正则化损失

为赋予模型无偏的默认思考预算先验（例如平均每个概念块循环 $\bar{k}_{\text{prior}} = 3$ 步，对应先验几何参数 $\lambda_p = 1 / \bar{k}_{\text{prior}}$），定义截断几何先验分布 $p_G^{(k)}(\lambda_p) = (1 - \lambda_p)^{k-1}\lambda_p$（末步截断归一 $p_G^{(K_{\max})} = (1-\lambda_p)^{K_{\max}-1}$）。停机正则损失为精确闭式 KL 散度：

$$\mathcal{L}_{\text{ponder}} = \frac{1}{B C} \sum_{b=1}^B \sum_{c=1}^C D_{\text{KL}}\!\Big( p_{b,c}^{(1:K_{\max})} \;\Big\|\; p_G^{(1:K_{\max})}(\lambda_p) \Big) = \frac{1}{B C} \sum_{b,c} \sum_{k=1}^{K_{\max}} p_{b,c}^{(k)} \log \frac{p_{b,c}^{(k)}}{p_G^{(k)}(\lambda_p)}$$

当某个语法过渡块无需深思时，任务损失对额外循环步不产生收益，KL 项将其压缩至 1–2 步；当遇到多步代数消元或跨跳记忆检索时，降低交叉熵 $\mathcal{L}_{\text{AR}}$ 带来的数个 nat 收益远远压过支付 $D_{\text{KL}}$ 的零点几 nat 代价，停机门便自发学会拉长循环至 15–30 步。

---

## 4. 连续潜空间推理两阶段训练方程：课程蒸馏 + 算力感知 RL

如果仅在普通网页语料上从零随机初始化训练循环核，模型往往只会把循环层当成普通的特征平滑器，而不会自发涌现出多步算法式演绎。DMLC 采用**“先内化推理轨迹，再优化算力-准确率帕累托前沿”**的两阶段训练协议。

### 4.1 阶段一：渐进式 CoT-to-Latent 课程蒸馏（Progressive Curriculum Internalization）

给定带显式推理步骤的监督语料轨迹 $\tau = (x_{\text{prompt}}, \; r^{(1)}, r^{(2)}, \dots, r^{(M)}, \; y_{\text{ans}})$，其中 $r^{(1:M)}$ 为拆分为 $M$ 个逻辑子句的明文推理步骤：

- 定义课程进度调度参数 $s \in \{0, 1, \dots, M\}$。在第 $s$ 课程轮次中，抹去前 $s$ 个明文推理子句 $r^{(1:s)}$，替换为在提示词末尾插入或直接在边界概念块上强制分配 $k_{\text{curr}}(s) = \min(K_{\max}, \nu \cdot s)$ 个连续潜循环步（$\nu \in \{2, 3\}$ 为每逻辑步对应的潜循环倍率），随后仅生成剩余明文步骤 $r^{(s+1:M)}$ 与最终答案 $y_{\text{ans}}$。
- 同时维护一个冻结或慢速更新的完整明文教师分支，对第 $m \le s$ 个被抹除子句末尾的教师概念表示 $h^{\text{teacher}}_m$ 与学生第 $\nu m$ 个潜循环步的隐状态 $\tilde{z}^{(\nu m)}$ 施加余弦流形引导：

$$\mathcal{L}_{\text{distill}}(s) = -\log p_\theta\big(r^{(s+1:M)}, y_{\text{ans}} \;\big|\; x_{\text{prompt}}, \tilde{z}^{(1:\nu s)}\big) + \eta(s) \sum_{m=1}^{s} \left(1 - \frac{\big\langle P_{\text{proj}}\tilde{z}^{(\nu m)}, \; \operatorname{sg}(h^{\text{teacher}}_m) \big\rangle}{\|P_{\text{proj}}\tilde{z}^{(\nu m)}\|_2 \, \|h^{\text{teacher}}_m\|_2}\right)$$

随着训练推进，$s$ 从 $0$ 平滑递增至 $M$，同时衰减对齐辅助权重 $\eta(s) \to 0$，允许连续潜空间摆脱自然语言线性叙述的束缚，演化出比明文教师更紧凑的高维并行搜索表征。

### 4.2 阶段二：带单步计算惩罚的潜空间强化学习（Compute-Penalized Latent GRPO）

在数学、编程与形式逻辑可验证环境（Verifiable Rewards）中，将每个概念块的实际停机步数 $k_c \sim p_c^{(1:K_{\max})}$ 视为离散策略动作，联合最终生成答案 $y \sim \pi_\theta(\cdot \mid x, \{k_c\})$ 采样组内 $G$ 条潜思考轨迹 $\{\tau_g\}_{g=1}^G$。定义单条轨迹的净算力效率回报：

$$R(\tau_g) = R_{\text{verify}}(y_g, y^*) - \beta_{\text{loop}} \cdot \frac{1}{C_g}\sum_{c=1}^{C_g} k_{g,c} - \beta_{\text{io}} \cdot \frac{N_{\text{DRAM\_fetch}}(\tau_g)}{C_g}$$

计算组内标准化优势 $\hat{A}_g = \frac{R(\tau_g) - \operatorname{mean}(\{R(\tau_j)\})}{\operatorname{std}(\{R(\tau_j)\}) + \delta}$，联合策略梯度目标同时更新循环核生成参数与停机门策略：

$$\mathcal{L}_{\text{RL}} = -\frac{1}{G}\sum_{g=1}^G \hat{A}_g \left( \sum_{t} \log \pi_\theta\big(y_{g,t} \;\big|\; y_{g,<t}, \{k_{g,c}\}\big) + \sum_{c=1}^{C_g} \log p_{\theta, c}^{(k_{g,c})} \right) + \beta_{\text{KL}} D_{\text{KL}}\big(\pi_\theta \parallel \pi_{\text{ref}}\big)$$

在这一目标驱动下：若多思考 10 步不能提升答题正确率，算力惩罚 $-\beta_{\text{loop}} k_c$ 产生负优势，迫使模型果断早退；若面对难题时多循环 18 步成功翻盘拿到 $+1$ 验证奖励，停机门在难样本上的深度思考倾向即被精准强化。
