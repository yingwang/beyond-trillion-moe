# 第 0 章：万亿参数稀疏 MoE 的结构性困境与 DMLC 全局架构契约

## 1. 为什么 1T–2.8T 稀疏 MoE 正在逼近工程与热力学收益递减区

过去三年里，大语言模型的主流扩展路径从稠密参数堆叠转向了细粒度稀疏混合专家（Fine-Grained Sparse MoE）：从 8×7B 到 671B（37B 激活），再到 1.8T–2.8T 级别。客观而言，MoE 成功将单 Token 前向乘加运算量（FLOPs）与总参数量解耦，但在系统架构层面，它并未触及标准自回归 Transformer 的四个根本病灶，反而将代价转移到了存储容量与互联带宽上：

1. **知识记忆与逻辑推理算子混杂在同质 FFN 权重中**
   Transformer 中约三分之二的参数位于前馈网络（FFN）。大量机制可解释性研究（如将双层 MLP 视作隐式键值记忆库 $m(x) = \sum_i \sigma(x \cdot k_i) v_i$）表明，万亿参数 MoE 中绝大多数专家槽位实质上只是一张昂贵的、静态烘焙在 HBM 显存里的长尾事实查找表（例如某座冷门山峰的海拔、某个历史人物的卒年、某个 API 的罕见参数签名）。为了记住这些低频静态事实，推理集群不得不把数 TB 的静态矩阵常驻在单价最高、容量最紧缺的 HBM3e 显存内；且一旦事实发生变更，模型无法在不触发灾难性遗忘或高昂重训练的前提下定点更新单一事实。
2. **跨节点专家并行（EP）的 All-to-All 通信墙与负载倾斜**
   当总参数达到 1T–2.8T 时，即便采用 FP8 量化，单实例权重也需占用 1–2.8 TB HBM，强制跨越 16–32 张高端 GPU 部署。在 Decode 阶段，每个自回归步都必须执行两次跨卡/跨节点 All-to-All Dispatch 与 Combine。在小批量低延迟服务场景下，专家矩阵本身退化为极低算术强度（Arithmetic Intensity $< 10$ FLOPs/Byte）的访存受限算子，同时网络尾延迟被最热门专家所在节点的拥塞死死卡住。
3. **固定浅层前向计算与离散明文思维链（Plaintext CoT）的信道截断**
   无论是输出一个显而易见的闭合括号 `)`，还是推导一道多步非交换代数证明，671B–2.8T MoE 在单次前向传播中都只能穿过固定层数（例如 61–128 层）的有向无环图。为了获得更高的有效逻辑深度，现有范式被迫通过强化学习拉长明文思维链（动辄数千至数万输出 Token）。然而，每生成一个中间 CoT Token，高维连续隐藏态 $h_t \in \mathbb{R}^d$（携带 $d \times 16$ bit 连续几何信息与多假设叠加态）就必须经过一次词表 Softmax 投影坍缩为单一离散符号（仅约 $\log_2 |V| \approx 17$ bit），再重新查表嵌入。这种“连续流形 $\to$ 离散窄带符号 $\to$ 连续流形”的反复坍缩不仅带来严重的假设早熟截断，还把全局 KV-Cache 撑爆了一个数量级。
4. **逐 Token 等步长自回归的时间轴冗余**
   自然语言、源代码与格式化数据中的信息密度在时间轴上高度非均匀。在 `import numpy as np` 或常见固定搭配内部，局部双层小模型即可达到接近零的条件熵；但在函数签名命名、逻辑转折词、定理关键引理分支处，条件熵急剧飙升。传统架构对每一个 Token 一视同仁地唤醒百亿级激活参数并追加全局 KV-Cache 槽位，导致超过 75%–85% 的主干算力消耗在毫无悬念的局部补全上。

---

## 2. 四支柱正交解耦设计原则

**DMLC（Decoupled Memory, Latent-Recurrence & Concept-Chunking）** 的核心思想，是将原本强行揉进同一组巨型 FFN + 自注意力堆栈中的三种异质职能——**百科事实存储**、**可变深度逻辑推演**、**多尺度序列建模**——沿物理存储层级与计算时间轴彻底拆开：

- **支柱 A（空间解耦：推理核心 vs 外部键值记忆）**：将常驻 HBM 的稠密推理主干严格收敛在 **3B–15B** 规模，仅负责语法组合、形式逻辑、因果图变换与指针解引用算子；将海量长尾事实剥离到驻留主机 DDR5 DRAM 乃至 NVMe SSD 的 **千万至亿级槽位可微乘积键外部记忆库（Product-Key External Memory）** 中，并通过预训练期的**反事实实体/事实随机置换（Counterfactual Permutation）**在信息论层面封死稠密权重靠死记硬背降低训练损失的路径。
- **支柱 B（深度解耦：参数规模 vs 连续潜空间思考步数）**：主干采用**输入锚定（Input-Injected）的权重共享循环 Transformer 核**，配以步条件化 AdaLN-Zero 调制与**几何风险率自适应停机门（Geometric Hazard Ponder Gate）**。简单概念步 1–2 次循环即早退；高难度推理步在 $d$ 维连续潜空间内直接迭代 10–30 步，无需每步投射回离散词表。
- **支柱 C（时间解耦：局部符号流 vs 宏观概念潜轨迹）**：前端轻量因果编码器实时估计局部预测熵与惊奇度（Surprisal），仅在信息量尖峰处切分边界，实现 **5×–10× 序列时间压缩**；中央循环+记忆主干仅在压缩后的概念流形上执行 **JEPA / 条件流匹配（Conditional Flow Matching）** 世界状态预测；末端局部解码器通过**滑窗符号残差跳连通路（Symbolic Residual Skip Pathway）**直接读取局部高频符号特征，确保代码缩进、变量标识符与数学推导零精度损失。
- **支柱 D（动力学保障：防坍缩、跨离散边界信用分配与硬件亲和性）**：通过直通软路由退火、截断反向传播残差锚定、**VICReg 方差-协方差正则 + EMA 目标编码器**消除潜空间退化坍缩，使整套系统在单台配备大容量 DDR5 的工作站或单张 24GB–48GB 显卡上即可复现超越传统超大稀疏模型的知识容量与推理深度。

---

## 3. 全链路数据流与张量维度契约

设输入离散序列为 $x_{1:T} \in \{0, \dots, |V|-1\}^{B \times T}$。下表给出生产级 **DMLC-15B** 配置与本仓库 **PyTorch 参考原型** 的统一张量符号与维度映射：

| 阶段 / 模块 | 数学符号 | 张量形状 (Batch $B$) | DMLC-15B 生产典型值 | PyTorch 原型默认值 | 驻留存储层级 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 输入 Token 序列 | $x_{1:T}$ | $\mathbb{Z}_{|V|}^{B \times T}$ | $T \le 131072, |V|=128256$ | $T=64, |V|=512$ | HBM |
| 局部因果编码态 | $u_{1:T}$ | $\mathbb{R}^{B \times T \times d_{\text{loc}}}$ | $d_{\text{loc}} = 1536$ | $d_{\text{loc}} = 128$ | HBM |
| 因果惊奇度与预测熵 | $I_{1:T}, H_{1:T}$ | $\mathbb{R}_{\ge 0}^{B \times T}$ | 标量序列 | 标量序列 | HBM |
| 概念块闭合指示器 | $b_{1:T}$ | $\{0, 1\}^{B \times T}$ | 期望密度 $\mathbb{E}[b_t] \in [0.1, 0.2]$ | $\rho \approx 4\times\text{--}8\times$ | HBM |
| 压缩概念潜序列 | $Z_{1:C}$ | $\mathbb{R}^{B \times C \times d}$ | $C \approx T/8, d = 4096$ | $C \le T, d = 256$ | HBM |
| PKM 子码本 $\mathcal{K}^{(1)}, \mathcal{K}^{(2)}$ | $\mathcal{K}^{(1,2)}$ | $\mathbb{R}^{H_m \times M \times (d_q/2)}$ | $H_m=4, M=8192, d_q=256$ | $H_m=2, M=64, d_q=64$ | HBM (~16 MB) |
| 外部记忆值表 $\mathcal{V}$ | $\mathcal{V}$ | $\mathbb{R}^{N_{\text{mem}} \times d_v}$ | $N_{\text{mem}}=6.71\times 10^7, d_v=1024$ | $N_{\text{mem}}=4096, d_v=256$ | **DDR5 DRAM / NVMe** |
| 第 $k$ 步循环潜状态 | $\tilde{z}^{(k)}_{1:C}$ | $\mathbb{R}^{B \times C \times d}$ | $k \in \{1, \dots, 30\}$ | $k \in \{1, \dots, 8\}$ | HBM (原地复用) |
| 停机步概率分布 | $p^{(1:K)}_{1:C}$ | $[0, 1]^{B \times C \times K_{\max}}$ | $\sum_k p^{(k)} = 1$ | $\sum_k p^{(k)} = 1$ | HBM |
| 预测下一概念潜态 | $\hat{Z}_{2:C+1}$ | $\mathbb{R}^{B \times C \times d}$ | $d = 4096$ | $d = 256$ | HBM |
| 因果对齐上采样概念上下文 | $\tilde{Z}^{\text{up}}_{1:T}$ | $\mathbb{R}^{B \times T \times d}$ | $\tilde{Z}^{\text{up}}_t = \hat{Z}_{m(t)+1}$ | $\tilde{Z}^{\text{up}}_t = \hat{Z}_{m(t)+1}$ | HBM |
| 局部解码输出对数几率 | $\ell_{1:T}$ | $\mathbb{R}^{B \times T \times |V|}$ | $|V|=128256$ | $|V|=512$ | HBM |

---

## 4. 严格因果对齐不变量（Zero-Leakage Causal Invariant）

在任何动态分块与多尺度层级模型中，最容易出现的致命工程缺陷是**跨块边界的未来信息泄漏（Future Token Leakage）**：若第 $c$ 个概念块汇总了区间 $[s_c, e_c]$ 内的所有 Token，而解码器在位置 $t \in [s_c, e_c)$ 预测 $x_{t+1}$ 时直接读取了包含 $x_{e_c}$ 信息的 $Z_c$，模型在训练期就会退化为平凡的“偷看未来”恒等映射，而在自回归推理期彻底崩溃。

DMLC 在全链路强制执行如下**严格因果对齐定理**（详细证明见第 3 章，且在 `tests/test_architecture.py` 中通过未来扰动零梯度测试严格校验）：

1. **因果边界判定**：位置 $t$ 的块闭合指示器 $b_t \in \{0, 1\}$ 仅由局部因果状态 $u_{\le t}$ 导出的预测熵 $H(X_{t+1} \mid x_{\le t})$ 与已观测惊奇度 $I(x_t \mid x_{<t})$ 决定，即 $\frac{\partial b_t}{\partial x_{t'}} \equiv 0 \quad (\forall t' > t)$。
2. **已完成块计数映射**：令 $m(t) = \sum_{\tau=1}^{t} b_\tau$ 表示截至位置 $t$（含 $t$）**已经闭合完成**的概念块总数。
   - 当 $m(t) = 0$（序列起始、首个块尚未闭合）时，解码器仅使用可学习的全局起始概念向量 $\hat{Z}_1 \equiv z_{\text{BOS}}$ 配合局部符号残差通路 $u_{1:t}$ 预测 $x_{t+1}$。
   - 当 $m(t) = c \ge 1$ 时，前 $c$ 个闭合块的右端点满足 $e_1 < e_2 < \dots < e_c \le t$。因此汇总向量 $Z_{1:c}$ 仅依赖 $x_{1:e_c} \subseteq x_{1:t}$。
3. **跨层预测对齐**：中央循环主干在因果掩码下由 $Z_{1:c}$ 预测下一概念潜状态 $\hat{Z}_{c+1} = \mathcal{P}_\theta(Z_{1:c})$。在任意 Token 步 $t$ 预测 $x_{t+1}$ 时，解码器绑定的宏观概念上下文严格定义为 $\tilde{Z}^{\text{up}}_t = \hat{Z}_{m(t)+1}$。由于 $m(t)$ 与 $Z_{1:m(t)}$ 均完全包含于历史前缀 $x_{1:t}$ 内，对于任意 $t' > t$，恒有：
   $$\frac{\partial \ell_t}{\partial x_{t'}} = \mathbf{0}$$

---

## 5. 端到端联合优化目标概览

DMLC 的总训练目标由主自回归生成项、反事实记忆解耦项、潜世界流匹配项、自适应思考步数正则项与防坍缩正则项五部分构成：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{AR}} + \lambda_{\text{loc}}\mathcal{L}_{\text{surp}} + \lambda_{\text{CF}}\mathcal{L}_{\text{CF}} + \lambda_{\text{CFM}}\mathcal{L}_{\text{CFM}} + \lambda_{\text{ponder}}\mathcal{L}_{\text{ponder}} + \lambda_{\text{vic}}\mathcal{L}_{\text{VICReg}}$$

其中：
- $\mathcal{L}_{\text{AR}} = -\frac{1}{T-1}\sum_{t=1}^{T-1} \log p_\theta(x_{t+1} \mid \tilde{Z}^{\text{up}}_t, u_{\max(1, t-W+1):t})$ 为精确符号生成交叉熵；
- $\mathcal{L}_{\text{surp}}$ 训练前端轻量因果分布估计器 $\hat{p}_{\text{loc}}(x_{t+1} \mid u_t)$，提供准确的在线条件熵信号与目标压缩比约束；
- $\mathcal{L}_{\text{CF}}$ 为反事实实体置换与动态外部槽位注入一致性损失（第 1 章）；
- $\mathcal{L}_{\text{CFM}}$ 为概念流形上的条件流匹配速度场回归损失（第 3 章）；
- $\mathcal{L}_{\text{ponder}} = D_{\text{KL}}(p_c^{(1:K)} \parallel \operatorname{Geom}(\lambda_p))$ 控制连续潜空间循环思考的计算预算（第 2 章）；
- $\mathcal{L}_{\text{VICReg}}$ 为概念表征的方差-协方差防坍缩约束（第 4 章）。
