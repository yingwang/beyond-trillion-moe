# 第 2 章（支柱 B）：权重共享循环深度与连续潜空间推理

## 1. 参数容量与计算深度的彻底正交化

标准 Transformer 的一个深层结构缺陷是将**参数数量（Parameter Count）**与**顺序计算深度（Sequential Circuit Depth）**硬性绑定为 $1:1$：一个 80 层模型不管面对多么琐碎的语法补全都必须串行执行 80 层变换；而面对需要数百步逻辑演绎的组合数学或程序静态分析问题，固定浅层电路深度又不够用，只能把内部计算过程外化为冗长的明文 CoT Token 序列。

明文 CoT 作为唯一推理介质存在三重固有瓶颈：
1. **离散符号窄带截断（Discrete Bottleneck）**：设隐空间维度 $d \in \{4096, 6144\}$（BF16 下单向量携带 $65,536\text{--}98,304$ bits 连续几何信息）。每输出一个 CoT Token，模型必须通过 $\operatorname{Softmax}(W_U z)$ 坍缩至词表 $|V| \approx 128,256$ 中的单一离散点，单步信道容量骤降至 $\log_2 |V| \approx 17$ bits，难以在正交子空间内并行保持多条候选分支的连续叠加态。
2. **自然语言叙述冗余**：明文叙述包含大量连接词与重复抄写，有效推进逻辑状态演化的算子密度低。
3. **KV-Cache 线性膨胀**：数千个中间铺垫 Token 长期占用全局自注意力窗口，推高后续生成步的显存带宽开销。

支柱 B 通过**权重共享循环推理核（Weight-Tied Looped Reasoning Core）+ 连续潜空间自适应停机门（Adaptive Ponder Gate）**解耦参数量与电路深度：物理上仅维护 $L_{\text{core}}$ 层紧凑稠密层（如紧凑版 $L_{\text{core}}=8$、旗舰版 $L_{\text{core}}=16$），但在每个已闭合概念位置上允许状态向量在连续潜流形 $\mathbb{R}^d$ 内按需循环 $k \in \{1, \dots, K_{\max}\}$ 次（支持第 $1$ 次循环后即刻停机早退；深度步可迭代至 $K_{\max}=30$，等效顺序电路深度达 **240–480 层**）。

```mermaid
flowchart LR
    Z0["初始概念输入 z^(0) ∈ R^{B×C×d}\n(作为防漂移残差锚点)"] --> FreezeCheck{"位置 c 是否已停机\n或属填充位?"}
    FreezeCheck -->|"已停机 (k > N_c): 严格冻结\nz^(k)_c ≡ z^(N_c)_c, 跳过记忆查询"| Frozen["保持收敛潜状态不变\n(保障全序列与增量早退 0 偏差)"]
    FreezeCheck -->|"活跃未停机 (k ≤ N_c)"| Inject["输入锚定融合\n r^(k-1) = z^(k-1) + g_k ⊙ W_inj z^(0)"]
    StepEmb["循环步索引编码 e_k"] --> AdaLN["AdaLN-Zero 调制器\n(γ_k, β_k, α_k)"]
    Inject --> Block["共享权重 Transformer 层组 F_θ\n(因果概念注意力 + SwiGLU + 仅活跃位置打包 PKM 查询)"]
    AdaLN --> Block
    Block --> Zk["归一化第 k 步潜状态 z̃^(k)"]
    Zk --> Gate["几何风险率停机门 (k ≥ 1 均可触发停机)\nλ^(k) = σ(w_h^T z̃^(k) + b_h)"]
    Gate -->|"生存概率 S^(k) ≥ ε 且 k < K_max"| FreezeCheck
    Gate -->|"S^(k) < ε (含 k=1 首步即停) 或 k = K_max"| Out["概率加权收敛输出\nz_out = Σ_{j=1}^{N_c} p^(j) z̃^(j)"]
    Frozen --> Out
```

---

## 2. 输入锚定步条件化循环核心与停机状态严格冻结定理

单纯将同一组标准 Pre-LN Transformer 层首尾相连循环 30 次，在训练中易引发隐状态范数发散或过平滑退化；而在自适应可变步数设置下，若不同概念位置停机步数 $N_{c'} \ne N_c$，还必须严防**已停机位置的状态漂移污染下游未停机位置的因果注意力读取**。

### 2.1 带停机冻结掩码的状态演化方程（`[原型实测]`）

设第 $c$ 个概念块进入推理核心前的初始潜向量为 $z_c^{(0)} \in \mathbb{R}^d$，有效概念掩码为 $v_c \in \{0, 1\}$，初始化循环状态 $z_c^{\text{state},(0)} = v_c z_c^{(0)}$，初始活跃指示器 $a_c^{(1)} = v_c$。对于循环步 $k = 1, 2, \dots, K_{\max}$（代码中对应 0-indexed `k = 0 .. max_loops - 1`）：

1. **仅对活跃位置执行输入锚定融合**：
   $$r_c^{(k-1)} = \begin{cases} z_c^{\text{state},(k-1)} + g_k \odot \big(W_{\text{inj}} z_c^{(0)}\big), & a_c^{(k)} = 1 \\[4pt] z_c^{\text{state},(k-1)}, & a_c^{(k)} = 0 \end{cases}$$
   其中 $g_k = \sigma(w_g^\top e_k + b_g)$ 为步依赖注入门。
2. **步条件化 AdaLN-Zero 共享层组变换与逐层冻结**：令步嵌入 $e_k$ 经两层 MLP 生成各子层调制参数 $(\gamma_{k,l}, \beta_{k,l}, \alpha_{k,l})$。对物理子层 $l = 1, \dots, L_{\text{core}}$，令 $y_0 = r^{(k-1)}$：
   - 对所有有效位置构造因果自注意力键值（两条路径均在输入投影前清理无效填充位并在 SDPA 注意力掩码中严格屏蔽 `valid_mask == False` 的历史无效键，包括跨多次流式追加位于序列中段的早先批次尾部填充位；已停机前序有效位置 $c' < c$ 暴露的恰为其停机时刻锁定的稳态向量 $z_{c'}^{\text{state},(N_{c'})}$），但**残差更新仅写入当前活跃位置 $a_c^{(k)} = 1$**（注：在批级并行模式 `forward` 中，只要当前循环步仍有至少一个未停机概念 $|\mathcal{A}_k| > 0$，共享自注意力与前馈子层仍在当前步按序列宽度 $C$ 执行张量计算；仅外部记忆查询按活跃子集 $|\mathcal{A}_k|$ 稀疏打包，且当整批全部停机 $\mathcal{A}_k = \varnothing$ 时物理跳出外层循环；而在自回归流式增量模式 `forward_incremental(..., cache=cache)` 中，通过绑定模型实例与权重代次、逐轮按需分页分配的 `IncrementalLoopKVCache` 原地写入逐 `(loop_k, layer_l)` 的真 `(K, V)` 与有效位缓存，消除逐步 `torch.cat` 前缀重写流量，每个活跃概念步仅以 `q_len = 1` 跑完整 `qkv`，而当后续概念首次进入更深轮次 $k$ 时对前序已冻结位置仅执行 `project_kv` 纯 K/V 补齐投影——跳过无用 Q 分支，单补齐位置权重/乘加数从 $3 d^2$ 降至 $2 d^2$ MACs，即按第 4 章 $1\text{ MAC} = 2\text{ FLOPs}$ 口径为 **$4 d^2$ FLOPs**）：
     $$\tilde{y}_{l,c} = y_{l-1,c} + a_c^{(k)} \cdot \alpha_{k,l}^{\text{attn}} \odot \operatorname{CausalAttn}_\theta\!\Big(\operatorname{AdaRMSNorm}(y_{l-1}; \gamma_{k,l}^{\text{attn}}, \beta_{k,l}^{\text{attn}})\Big)_c$$
   - **活跃位置稀疏打包外部记忆查询（Active-Only Memory Packing）**：在挂载 `ProductKeyExternalMemory` 的中间层 $l_{\text{mem}}$，收集批内所有活跃坐标集合 $\mathcal{A}_k = \{(b, c) \mid a_{b,c}^{(k)} = 1\}$，仅将形状为 $[1, |\mathcal{A}_k|, d]$ 的活跃子集送入 PKM 检索与值表 Gather，再散列写回活跃位置。已停机位置与填充位置既不消耗任何子码本内积算力，也不触发任何主机 DRAM 槽位读取！
   - SwiGLU 前馈子层与输出 `RMSNorm` 同样严格受活跃掩码 $a_c^{(k)}$ 保护：
     $$z_c^{\text{state},(k)} = \begin{cases} y_{L_{\text{core}}, c}, & a_c^{(k)} = 1 \\ z_c^{\text{state},(k-1)}, & a_c^{(k)} = 0 \end{cases}, \qquad \tilde{z}_c^{(k)} = \begin{cases} \operatorname{RMSNorm}_{\text{out}}\big(z_c^{\text{state},(k)}\big), & a_c^{(k)} = 1 \\ \tilde{z}_c^{(k-1)}, & a_c^{(k)} = 0 \end{cases}$$

> **定理 2.1（同自适应停机规则下批早退、满轮逻辑冻结与真 K/V 增量推理等价定理，`[原型实测]`）**：
> 在早期未冻结已停机状态的循环实现中，若前序概念 $c_1$ 在第 1 步即满足 $S_{c_1}^{(1)} < \epsilon_{\text{halt}}$，而后续概念 $c_2 > c_1$ 需要循环 6 步：当批内因为 $c_2$ 未停机而继续运行第 $2\dots 6$ 步时，若 $c_1$ 的状态继续演化，则 $c_2$ 在第 $2\dots 6$ 步通过 `CausalAttn` 读到的是 $c_1$ 停机后继续漂移的未采用状态；而当序列截断至 $c_1$ 单独推理早退、或采用增量缓存解码时，$c_1$ 在第 1 步后即停止更新，导致两种模式下 $z^{\text{out}}$ 出现显著数值偏差。
> `LoopedReasoningCore` 将**逻辑停机冻结规则**（`use_adaptive_halting`）与**外层物理跳出优化**（`physical_early_exit`）显式解耦。在**精确实数算术及离散停机步 $N_c$、Top-$k$ 记忆路由选择一致**的前提下，共享同一自适应停机规则（`use_adaptive_halting=True`）的三条执行路径——即：（1）**批级物理早退模式** `forward(allow_early_exit=True)`（等价于 `use_adaptive_halting=True, physical_early_exit=True`）、（2）**跑满 $K_{\max}$ 轮的逻辑冻结参考模式** `forward(use_adaptive_halting=True, physical_early_exit=False)`、以及（3）**逐概念步维护逐 `(k, l)` 真 `(K, V)` 缓存的增量模式** `forward_incremental`——对任意 $k > N_{c_1}$ 恒有 $z_{c_1}^{\text{state},(k)} \equiv z_{c_1}^{\text{state},(N_{c_1})}$ 且 $p_{c_1}^{(k)} \equiv 0$，所有有效概念位置的输出潜向量、停机步分布与外部记忆查询次数恒等。
> **有限精度浮点边界与实测观测范围（`[原型实测]`）**：在有限精度浮点（FP32 / BF16）下，批级全宽 SDPA 与逐概念 `q_len=1` SDPA 之间存在归约舍入差；此外，当批次内存在**左侧填充或序列中段空洞**时，批级 SDPA 需显式传入每次前向共享一次的 $[B, 1, C, C]$ 二维因果有效掩码（而在全有效、全空以及常规变长**右侧连续填充**批次下，有效查询天然无法越过因果三角阵读取右侧填充后缀，`LoopedReasoningCore` 保持无显式二维掩码的 `is_causal=True` 快速路径，既做到零 $[B, 1, C, C]$ 掩码分配，又消除了右填充与紧凑单条/流式路径间的 BF16 SDPA 内核分歧）。若某位置的生存概率 $S_c^{(k)}$ 恰好落在早退阈值 $\epsilon_{\text{halt}}$ 的双路径舍入分歧区间内（例如对抗构造将 `halt_eps` 精确设在两条 FP32 路径首次生存概率之间的 `0.6614536046981812`，或含中间空洞的显式掩码路径在 BF16 下触发不同 SDPA 内核舍入并贴近 `halt_eps` / Top-$k$ 分数并列点），离散分支跳变会使停机轮数或检索集合相差一步（该现象源于硬阈值阶跃函数的不连续性与内核舍入，而非读取未来词泄漏）。在常规右填充工作区（默认 `halt_eps=0.08` 下跨 12 个随机种子 × FP32 / CPU BF16 autocast / 直接 BF16 共 36 组 `11/17` 异长双样本测试，以及种子 7、`halt_head.bias=1.6` 探针），`36/36` 组均未发生任何离散停机或检索分歧：批早退与满轮逻辑冻结最大差为 `0.0`，整段增量与五段分块流式最大差为 `0.0`，批处理与流式 `forward_incremental` 最大潜向量绝对差分别为 **`7.15e-7`（FP32）、`4.77e-7`（CPU BF16 autocast）与 `0.0`（直接 BF16）**。
> **适用范围边界（与固定深度无停机模式的区分）**：当显式调用 `forward(allow_early_exit=False)`（即 `use_adaptive_halting=False`）时，模型进入**固定深度无早退演化模式**（用于固定深度训练或消融对照），此时不触发阈值停机截断（`halts_now = False`），所有有效概念均持续演化跑满 $K_{\max}$ 轮（同探针下执行全部 `60` 次 PKM 查询，潜状态继续演化），因此该模式与上述三条自适应停机路径具有不同的动力学语义，不在等价范围内。

---

## 3. 支持首步即停的几何风险率停机门与四维步数统计口径

### 3.1 停机分布构造（支持 $N_c = 1$ 单步早退）

在第 $k \in \{1, \dots, K_{\max}-1\}$ 个循环步结束时，由线性停机头计算活跃位置 $c$ 的瞬时停机风险率：

$$\lambda_c^{(k)} = \sigma\!\big(w_{\text{halt}}^\top \tilde{z}_c^{(k)} + b_{\text{halt}}\big) \in (0, 1)$$

定义累积生存概率 $S_c^{(0)} = 1, \; S_c^{(k)} = S_c^{(k-1)}(1 - \lambda_c^{(k)})$。给定早退生存阈值 $\epsilon_{\text{halt}} \in (0, 1)$（默认 $\epsilon_{\text{halt}} = 0.08$），**从第 $k=1$ 步（首次循环完成时）起即判定早退条件**，绝不强制至少运行 2 轮：

$$N_c = \min \Big( \big\{ k \in \{1, \dots, K_{\max}-1\} \;\big|\; S_c^{(k)} < \epsilon_{\text{halt}} \big\} \cup \{K_{\max}\} \Big)$$

当第 $k = N_c$ 步触发 $S_c^{(N_c)} < \epsilon_{\text{halt}}$（或到达 $k = K_{\max}$）时，将剩余全部生存质量 $S_c^{(N_c - 1)}$ 一次性吸收至当前步 $N_c$，并置后续所有步的活跃标志 $a_c^{(k')} \leftarrow 0 \; (\forall k' > N_c)$：

$$p_c^{(k)} = \begin{cases} S_c^{(k-1)} \lambda_c^{(k)}, & 1 \le k < N_c \\[4pt] S_c^{(N_c - 1)}, & k = N_c \\[4pt] 0, & k > N_c \end{cases}$$

恒有 $\sum_{k=1}^{N_c} p_c^{(k)} = 1$。特别地，当某低熵概念块在首轮循环后即给出高停机门值（满足 $1 - \lambda_c^{(1)} < \epsilon_{\text{halt}}$）时，$N_c = 1, \; p_c^{(1)} = 1.0$，该位置仅执行 **1 次**核心层传递与 **1 次**外部记忆查询即彻底锁定状态；若整批活跃集 $\mathcal{A}_{k+1} = \varnothing$ 且 `allow_early_exit=True`，外层循环立即终止。最终聚合输出与连续期望步数分别为：

$$z_c^{\text{out}} = \sum_{k=1}^{N_c} p_c^{(k)} \tilde{z}_c^{(k)}, \qquad \bar{\kappa}_c = \sum_{k=1}^{N_c} k \cdot p_c^{(k)}$$

### 3.2 步数、投影单位与单次/累计统计口径严格区分（`[原型实测]`）

为避免将“软概率加权期望步数”、“时间列计数”、“批宽样本位置计数”以及“流式单次调用与跨调用累计计数”混为一谈，`RecurrentOutput` 同时独立暴露以下正交字段：

1. **`expected_steps` ($\bar{\kappa}_{b,c} = \sum_k k p_{b,c}^{(k)}$)**：可微停机概率分布下的连续期望步数；
2. **`executed_steps` ($\max_{b,c} N_{b,c}$)**：当前调用外层循环实际执行的物理轮次数；
3. **有效 $(b, c)$ 样本-概念步与外部记忆查询计数（区分本次调用与流式累计）**：
   - `active_concept_steps` / `memory_query_count`：**本次调用内**处于活跃未停机状态的有效 $(b, c)$ 样本概念步总数与实际触发 PKM 检索次数；
   - `cumulative_active_concept_steps` / `cumulative_memory_query_count`：跨多次 `forward_incremental` 流式调用的**历史累计**活跃样本概念步与 PKM 查询总数；
4. **每层时间列位置数 vs 全批宽投影样本位置数 vs 逻辑/物理缓存容量**：
   - `q_projected_positions` / `backfill_kv_positions`（及单次增量 `call_q_projected_positions` / `call_backfill_kv_positions`）：按**时间列（至少一个样本在该列活跃）**统计的累计 / 本次 QKV 查询列数与纯 K/V 补齐列数（仅在单请求 $B=1$、相同统计区间且挂载 PKM 时，`q_projected_positions` 才与对应区间的 PKM 查询次数数值相等）；
   - `q_projected_sample_positions`（及 `call_q_projected_sample_positions`）：按实际送入 `qkv` 线性层的 **$B \times \text{列宽}$ 样本位置总数**统计的物理投影工作量；
   - `total_kv_cache_positions` / `logical_kv_bytes` vs `allocated_kv_positions` / `allocated_kv_bytes`：严格区分**等价流式逻辑前缀用量**与**实际物理缓存分配量**。在流式 `forward_incremental` 中，前者报告 $\sum_k L_k$ 逻辑有效前缀列数与字节数，后者报告 `IncrementalLoopKVCache` 分页缓冲区实际已分配的物理列数与字节数；而在批级 `forward` 中，由于直接执行全宽 QKV（物理投影工作量由 `q_projected_sample_positions` 精确计量）且并未实例化 `IncrementalLoopKVCache`，`allocated_kv_positions = 0` 且 `allocated_kv_bytes = 0`，仅在 `total_kv_cache_positions` / `logical_kv_bytes` / `backfill_kv_positions` 中报告同停机轨迹对应的等价流式逻辑调度指标以供分析对比。

### 3.3 严格有效掩码保护的几何先验 KL 正则化损失

设目标先验平均步数为 $\bar{k}_{\text{prior}}$（默认 `prior_mean_steps = 2.8`，与 `BeyondMoEConfig` 及 `DMLCCompositeLoss` 默认配置严格一致），对应截断几何先验 $p_G^{(k)}(\lambda_p) = (1 - \lambda_p)^{k-1}\lambda_p \; (k < K_{\max}), \; p_G^{(K_{\max})} = (1 - \lambda_p)^{K_{\max}-1}$，其中 $\lambda_p = 1/\bar{k}_{\text{prior}}$。`PonderKLRegularizer` 仅在有效概念集合 $\mathcal{V}_{\text{valid}} = \{(b, c) \mid v_{b,c} = 1\}$ 上计算闭式 KL 散度：

$$\mathcal{L}_{\text{ponder}} = \begin{cases} \displaystyle \frac{1}{|\mathcal{V}_{\text{valid}}|} \sum_{(b,c) \in \mathcal{V}_{\text{valid}}} \sum_{k=1}^{K_{\max}} p_{b,c}^{(k)} \log \frac{p_{b,c}^{(k)}}{p_G^{(k)}(\lambda_p)}, & |\mathcal{V}_{\text{valid}}| \ge 1 \\[10pt] 0, & |\mathcal{V}_{\text{valid}}| = 0 \end{cases}$$

当短序列（如 $T < L_{\min}$）尚未闭合任何概念块（$|\mathcal{V}_{\text{valid}}| = 0$）时，精确返回与计算图相连的可微零标量，绝不对填充行计算伪 KL 梯度。

---

## 4. 连续潜空间推理两阶段训练协议（`[设计目标]`）

为在大规模预训练后充分激发可变深度循环核的多步算法推演能力，生产级训练路线规划如下两阶段后训练协议（注：属于面向阶段 3 大规模实验的训练规范设计，不包含在本仓库轻量架构原型单测内）：

### 4.1 阶段一：渐进式 CoT-to-Latent 课程蒸馏（Progressive Curriculum Internalization）

给定带显式推理子句的监督轨迹 $\tau = (x_{\text{prompt}}, \; r^{(1)}, \dots, r^{(M)}, \; y_{\text{ans}})$，按课程进度 $s: 0 \to M$ 逐步隐去前 $s$ 个明文步骤 $r^{(1:s)}$，在边界概念块上分配 $\min(K_{\max}, \nu s)$ 个潜循环步，并以慢速教师分支隐状态 $\operatorname{sg}(h^{\text{teacher}}_m)$ 施加退火余弦流形引导：

$$\mathcal{L}_{\text{distill}}(s) = -\log p_\theta\big(r^{(s+1:M)}, y_{\text{ans}} \;\big|\; x_{\text{prompt}}, \tilde{z}^{(1:\nu s)}\big) + \eta(s) \sum_{m=1}^{s} \left(1 - \frac{\big\langle P_{\text{proj}}\tilde{z}^{(\nu m)}, \; \operatorname{sg}(h^{\text{teacher}}_m) \big\rangle}{\|P_{\text{proj}}\tilde{z}^{(\nu m)}\|_2 \, \|h^{\text{teacher}}_m\|_2}\right)$$

### 4.2 阶段二：带单步计算惩罚的潜空间强化学习（Compute-Penalized Latent GRPO）

在可验证数学与代码环境中，将概念块的实际停机步数 $k_c \sim p_c^{(1:K_{\max})}$ 与输出序列联合视为策略动作，显式对实际活跃循环步与外部 DRAM 读取次数施加边际算力成本：

$$R(\tau_g) = R_{\text{verify}}(y_g, y^*) - \beta_{\text{loop}} \cdot \frac{N_{\text{active\_steps}}(\tau_g)}{C_g} - \beta_{\text{io}} \cdot \frac{N_{\text{mem\_queries}}(\tau_g)}{C_g}$$

通过组内标准化优势 $\hat{A}_g$ 更新生成参数与停机门，使模型在无需深思的简单跨度上果断第 1 步早退，而在复杂多跳推理节点上主动分配深度潜空间循环。
