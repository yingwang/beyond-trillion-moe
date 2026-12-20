# 第 4 章（支柱 D）：训练稳定性、防坍缩机制、硬件 Roofline 定量核算与消融路线图

## 1. 跨三重非光滑机制的信用分配与严格有效掩码护栏

将外部稀疏记忆检索（支柱 A）、可变深度潜循环（支柱 B）与动态熵分块（支柱 C）耦合进同一计算图时，训练动力学不仅要处理离散 Top-$k$ 与深循环雅可比稳定性，还必须严防**变长动态分块产生的填充槽位（Padding）污染记忆库与统计正则项**。

### 1.1 稀疏检索的温度退火、负载均衡与零有效概念保护

1. **查询归一化与精确候选保证**：对每个记忆头的两个子查询独立归一化，并强制满足精确 Top-$k$ 完备性条件 $k_0 \ge \min(k, M)$。
2. **仅统计真实活跃概念的子码本边际熵均衡**：仅在有效且未停机的活跃查询集合 $\mathcal{A}$ 上统计子码本 $\mathcal{K}^{(1)}, \mathcal{K}^{(2)}$ 的软命中边际分布 $\bar{p}^{(1)}, \bar{p}^{(2)} \in \Delta^{M-1}$，附加负熵正则 $-\lambda_{\text{bal}}(H(\bar{p}^{(1)}) + H(\bar{p}^{(2)}))$。
3. **零有效概念严格早退（`[原型实测]`）**：当输入序列长度小于最小块长（如 $T < L_{\min}$）导致整批有效概念数 $|\mathcal{V}_{\text{valid}}| = 0$ 时，`ProductKeyExternalMemory` 与 `LoopedReasoningCore` 直接短路返回可微零损失，**绝不读取或向 `value_bank` 及子码本回传任何由填充零向量引发的伪梯度**。

### 1.2 可变深度循环核的谱稳定与默认配置闭环对齐

1. **AdaLN-Zero 近似零残差门初始化**：循环核所有残差门 $\alpha_{k,l}$ 初始化在小幅值区间，配合每步对活跃位置的输入残差锚定 $g_k \odot W_{\text{inj}} z^{(0)}$，提供 $O(1)$ 长度直通梯度路径。
2. **配置与复合损失开箱即用对齐及 BF16 自动混合精度累加护栏（`[原型实测]`）**：`DMLCCompositeLoss` 默认超参数（`max_loops=6, prior_mean_steps=2.8, target_compression=5.0`）与 `BeyondMoEConfig` 默认值严格一致，同时支持 `DMLCCompositeLoss(cfg=cfg)` 或 `DMLCCompositeLoss.from_config(cfg)` 自动同步配置，并对 $T \le 1$ 退化短序列做空目标零损失保护，杜绝维度失配异常与 `0/0 = NaN`。此外，`ConceptSpanPooler` 的分段归约（`scatter_reduce_` 最大值、指数与 `scatter_add` 归一化）、`RMSNorm`/`ada_rms_norm`、PKM 子码本寻址以及复合损失/反事实损失均显式在 `torch.float32` 中累加后再回转目标激活精度，确保在 `torch.autocast(..., dtype=torch.bfloat16)`（含存在未闭合尾部跨度的序列）下前向与反向梯度有限且无类型冲突。

### 1.3 动态分块冷启动预热与 STE 硬边界梯度通路

在训练极早期局部预测头 $\hat{p}_{\text{loc}}$ 尚未收敛时，可先对均匀切分与在线熵打分做短步数线性预热，随后完全切换至在线因果熵切分；由于压缩率损失直接耦合在 STE 硬边界发射率 $\hat{b}_t = b_t + \pi_t - \operatorname{sg}(\pi_t)$ 上，一旦实际闭合块密度偏离 $1/\rho_{\text{target}}$，边界投影偏置立即收到校正梯度。

---

## 2. 连续潜空间防表征坍缩三重护栏（Anti-Collapse Triad）

为防止 JEPA / 流匹配预测器通过将所有概念向量映射至常向量（Constant Collapse）或低秩子空间（Dimensional Collapse）来走捷径归零预测误差，DMLC 联合部署三重护栏：

### 2.1 护栏一：Stop-Gradient 动量目标概念编码器（EMA Target Encoder）

维护不直接接受梯度更新的目标局部编码与概念池化参数 $\theta_{\text{EMA}}$，按动量系数 $\mu_{\text{ema}} \in [0.996, 0.9999]$ 跟踪在线编码器：

$$\theta_{\text{EMA}} \leftarrow \mu_{\text{ema}} \, \theta_{\text{EMA}} + (1 - \mu_{\text{ema}}) \, \theta_{\text{enc}}$$

所有世界状态流匹配目标严格取自停止梯度分支 $\operatorname{sg}(\bar{Z}_{c+1})$。

### 2.2 护栏二：严格有效掩码过滤的 VICReg 方差-协方差正则（`[原型实测]`）

仅提取当前批次内 `concept_valid_mask == True` 的真实已闭合概念向量组成样本矩阵 $\mathbf{Z} \in \mathbb{R}^{N_{\text{valid}} \times d}$（**当 $N_{\text{valid}} < 2$ 无法定义无偏样本方差与协方差时，精确返回与输入相连的可微零值，绝不回退至未过滤的零填充张量**）。当 $N_{\text{valid}} \ge 2$ 时，记中心化矩阵为 $\tilde{\mathbf{Z}} = \mathbf{Z} - \frac{1}{N_{\text{valid}}}\mathbf{1}\mathbf{1}^\top \mathbf{Z}$：

1. **逐维标准差铰链损失**：
   $$\mathcal{L}_{\text{var}}(\mathbf{Z}) = \frac{1}{d} \sum_{j=1}^d \max\!\left(0, \; \gamma_{\text{std}} - \sqrt{\operatorname{Var}(\mathbf{Z}_{:, j}) + \epsilon_{\text{var}}}\right)$$
2. **非对角协方差去相关损失**：令 $\Sigma(\mathbf{Z}) = \frac{1}{N_{\text{valid}} - 1} \tilde{\mathbf{Z}}^\top \tilde{\mathbf{Z}}$，
   $$\mathcal{L}_{\text{cov}}(\mathbf{Z}) = \frac{1}{d} \sum_{i \ne j} \big[\Sigma(\mathbf{Z})\big]_{i,j}^2$$

### 2.3 护栏三：长程自回归交叉熵互信息下界拉力

超过局部滑窗跨度 $W_{\text{sym}}$ 的一切长程语义依赖只能通过上采样概念预测态 $\tilde{Z}^{\text{up}}_t$ 传递以降低 $\mathcal{L}_{\text{AR}}$，持续为概念潜流形提供高互信息下界约束。

---

## 3. 硬件 Roofline、参数账本、片上缓存边界与能耗定量核算

### 3.1 两档生产参考规格与精确算力/访存前提条件

所有定量对比必须建立在可精确复算的模型结构与透明的运行前提之上。根据第 0 章在 `torch.device("meta")` 上精确复核的参数账本（`[原型实测]`）：

- **旗舰规格 `DMLC-15B`（$L_{\text{core}}=16, d=6144, H=48, \gamma_{\text{ffn}}=3.875, K_{\max}=30; \; d_{\text{loc}}=2048, L_{\text{loc}}=8/8$）**：
  - 常驻 HBM 稠密算子总计 **`15,011,934,212` (15.01B)**：其中逐 Token 运行的局部前端与符号残差解码栈为 **`1.29B`**（`1,287,335,938`）；概念级循环核 `reasoning_core`（不含 PKM）为 **`13.18B`**（`13,175,107,585`，内含按活跃概念执行矩阵乘的 16 层共享堆栈 `layers` **`9.44B`**，以及每循环步仅对一维步向量 $e_k$ 执行一次的 `step_mlp` **`3.70B`**）；潜世界预测器 `world_predictor` 为 **`0.53B`**；PKM 路由与子码本为 **`0.02B`**。
  - 主机卸载外部记忆值表（$M=8192 \implies N_{\text{mem}}=67,108,864, \; d_v=1024$）：**`68,719,476,736` (68.72B)**。
- **紧凑规格 `DMLC-3.4B`（$L_{\text{core}}=8, d=4096, H=32, \gamma_{\text{ffn}}=2.5, K_{\max}=30; \; d_{\text{loc}}=1536, L_{\text{loc}}=4/4$）**：
  - `LoopedReasoningCore`（不含 PKM）精确为 **`2,399,477,761` (2.40B)**（其中 8 层共享堆栈 `layers` 为 **`1.54B`**，`step_mlp` 为 **`0.84B`**）；全模型常驻 HBM 稠密算子总计 **`3,396,392,964` (3.40B)**，同样搭配 **`68.72B`** 外部记忆值表。

#### 单 Token 计算量（FLOPs/Token）理论推算与三项必要前提（`[理论推算]`）

日常推理平均每 Token 算力指标依赖于以下**三项同时成立的运行前提**（不可从全序列未压缩随机初始化演示直接外推）：
1. **前提一**：已闭合概念块平均跨度稳定在 $\rho = 8.0$ Tokens/概念；
2. **前提二**：活跃概念平均循环步数稳定在 $\bar{\kappa} = 3.0$ 轮；
3. **前提三**：推理引擎执行**真 `(K, V)` 逐概念增量缓存解码**（`LoopedReasoningCore.forward_incremental` 按 `(loop_k, layer_l)` 缓存已投影 `(K, V)`，每个新概念步仅投影单位置 `q_len = 1`，绝不重投影历史前缀；配合 `SymbolicResidualDecoder.forward_step` 环形局部缓存），且**固定权重推理期按循环步索引 $k \in \{0, \dots, K_{\max}-1\}$ 一次性预计算并跨概念/跨请求缓存复用 `step_mlp` 步调制向量表**（`_get_step_modulations`）。

在此三项前提下，按 $2 \times N_{\text{active\_params}}$ 核算单输出 Token 乘加运算量：
- **按 `DMLC-15B` 精确活跃算子账本核算**：
  - Token 级局部编解码栈（`1.29B` 参数，每 Token 执行 1 次）：$\approx 2 \times 1.29\text{B} = \mathbf{2.57\text{ GFLOPs/token}}$；
  - 概念级循环层组（`layers = 9.44B` 每轮执行，每 $\rho=8$ 个 Token 触发 $\bar{\kappa}=3$ 轮，外加单次确定性预测头 `~0.19B`）：$\frac{3 \times 2 \times 9.44\text{B} + 2 \times 0.19\text{B}}{8} = \mathbf{7.13\text{ GFLOPs/token}}$；
  - **`step_mlp` 步调制表预计算前提辨析**：`DMLC-15B` 的 `step_mlp` 两层线性矩阵共含 `3,699,376,128`（`3.70B`）权重，仅依赖整数循环步号 $k$ 而与输入 Token/概念内容无关。若未做预计算而在每个概念循环步重复调用，仅该项就会产生 $\frac{3 \times 2 \times 3.70\text{B}}{8} \approx \mathbf{2.77\text{ GFLOPs/token}}$ 冗余开销！`LoopedReasoningCore._get_step_modulations` 在训练期每次前向仅批量计算一次 $K_{\max}$ 步表，在 `eval()` 固定权重推理（含 `forward_incremental` 全程）中将调制表直接缓存复用（实测二次增量调用 `step_mlp` 触发 `0` 次），使跨请求/长序列平摊算力严格满足 **$< 0.001\text{ GFLOPs/token}$**；
  - PKM 子码本检索与稀疏聚合：$< 0.01\text{ GFLOPs/token}$；
  - **精确活跃矩阵乘合计为 $\mathbf{9.71\text{ GFLOPs/token}}$**（若按简化上界模型将局部栈计为 $1.5\text{B}$、整个 $13.5\text{B}$ 概念核心均按每轮逐概念矩阵乘计，则上界为 $2\times 1.5 + \frac{3}{8}\times 2 \times 13.5 = \mathbf{13.13\text{ GFLOPs/token}}$；对于 `DMLC-3.4B` 紧凑规格，同前提下仅需 $2\times 0.75 + \frac{3}{8}\times 2 \times 1.54 \approx \mathbf{2.66\text{ GFLOPs/token}}$）。

#### 32K 上下文概念级与局部滑窗 KV-Cache 精确容量公式（`[理论推算]` + `[原型实测]` 结构验证）

按当前标准多头自注意力（MHA，$d_k = d_v = d$）与 BF16（2 Bytes/元素）精确核算单请求 32K Token（$\rho = 8 \implies C = 4,096$ 个概念）的缓存逻辑容量（注：以下不同缓存方案互斥，不可混加；实机显存峰值还包含临时激活与分配器对齐开销）：
1. **单套完整概念 `(K, V)` 集合容量**（$2 \times L_{\text{core}} \times C \times d \times 2\text{ B}$，对应跨轮共享最终收敛态 K/V 方案，或单轮 K/V 切片大小）：
   - `DMLC-15B`（$L_{\text{core}}=16, d=6144$）：$2 \times 16 \times 4096 \times 6144 \times 2 = 1,610,612,736\text{ B} = \mathbf{1.50\text{ GiB}}$（`1.61 GB`）；
   - `DMLC-3.4B`（$L_{\text{core}}=8, d=4096$）：$2 \times 8 \times 4096 \times 4096 \times 2 = 536,870,912\text{ B} = \mathbf{0.50\text{ GiB}}$（`0.54 GB`）。
2. **逐 `(loop_k, layer_l)` 独立概念 `(K, V)` 缓存的位置依赖精确公式与预分配分页存储**（当前 `forward_incremental` + `IncrementalLoopKVCache` 为与批处理逐轮因果注意力保持 $< 10^{-6}$ 浮点精确等价所采用的真 K/V 缓存方案）：
   - **位置依赖缓存长度定律**：设请求中第 $i \in \{1, \dots, C\}$ 个概念实际运行 $N_i$ 轮，则第 $k \in \{1, \dots, K_{\max}\}$ 轮所需维护的因果 K/V 前缀长度由**最晚一个达到第 $k$ 轮的概念位置**决定：
     $$L_k = \max\!\big(\{i \in \{1, \dots, C\} \mid N_i \ge k\} \cup \{0\}\big), \qquad \text{Bytes}_{\text{KV}}^{\text{BF16}} = 4 \, L_{\text{core}} \, d \sum_{k=1}^{K_{\max}} L_k$$
     其中外部记忆实际查询次数与完整 `qkv` 活跃查询位置数严格等于 $\sum_{i=1}^C N_i$（代码字段 `q_projected_positions`），而因后续概念首次进入更深轮次所触发的前序冻结态纯 K/V 补齐位置数为 $\sum_{k=1}^{K_{\max}} L_k - \sum_{i=1}^C N_i$（代码字段 `backfill_kv_positions`；由 `CausalConceptSelfAttention.project_kv` 仅切片投影 $2 d^2$ 的 K/V 权重而跳过无用 Q 分支）。
   - **均匀/前重分布 vs 极端尾端深轮突发的峰值边界对比**（以 `DMLC-15B`，$C=4096$，$\bar{\kappa}=3.0$ 为例）：
     - *均匀 3 轮或前重深轮（如首概念跑 30 轮、其余跑 $\le 3$ 轮）*：$\sum_k L_k \approx 3 C = 12,288$，补齐位置数接近 $0$，逐轮 K/V 逻辑容量为 $3 \times 1.50\text{ GiB} = \mathbf{4.50\text{ GiB}}$（紧凑版 `DMLC-3.4B` 为 $\mathbf{1.50\text{ GiB}}$）；
     - *刻意构造的极端尾端突发上界（如前 27 个跑 2 轮、中间 4068 个跑 3 轮、唯独第 4096 个末尾概念跑满 30 轮，平均仍为 $\bar{\kappa}=3.0$）*：此时对所有 $k=1\dots 30$ 均有 $L_k = 4096 \implies \sum_k L_k = 30 C = 122,880$，逐轮 MHA K/V 逻辑峰值会升至 **$\mathbf{45.00\text{ GiB}}$**（紧凑版 `DMLC-3.4B` 为 **$\mathbf{15.00\text{ GiB}}$**；若采用 GQA-8 则降至 $\mathbf{5.63\text{ GiB}}$），并产生 $27 C = 110,592$ 个冻结补齐位置——得益于 `project_kv` 纯 K/V 投影（$2 \times 2 d^2 L_{\text{core}} \frac{27}{8}$），该极端尾端补齐的平摊附加算力从旧版完整 `qkv` 的 `12.23 GFLOPs/token` 降至 **`8.15 GFLOPs/token`**。
   - **消除逐步 `torch.cat` 累计前缀重写流量与跨调用持久化**：旧版若在每步用 `torch.cat` 拼接延长 K/V，在 4096 概念 × 16 层 × 3 轮 BF16 解码全程会产生约 `9.00 TiB` 的冗余前缀重写带宽；`IncrementalLoopKVCache` 采用预分配 / 按页倍增缓冲原地写入（`copy_`）并支持作为 `cache` 参数跨多次 `forward_incremental` 流式调用持久保留，彻底消除 $O(C^2)$ 拼接复制开销，同时在 `RecurrentOutput` 中实时暴露 `per_step_cache_lengths`、`total_kv_cache_positions`、`backfill_kv_positions` 与 `q_projected_positions` 供部署监控。
3. **局部滑窗符号残差解码器环形 `(K, V)` 缓存**（$W_{\text{sym}} = 256 \implies$ 保留 $W_{\text{sym}} - 1 = 255$ 个历史位置，$2 \times L_{\text{dec}} \times 255 \times d_{\text{loc}} \times 2\text{ B}$，与全局序列长度 $T$ 无关）：
   - `DMLC-15B`（$L_{\text{dec}}=8, d_{\text{loc}}=2048$）：$2 \times 8 \times 255 \times 2048 \times 2 = 16,711,680\text{ B} = \mathbf{15.94\text{ MiB}}$；
   - `DMLC-3.4B`（$L_{\text{dec}}=4, d_{\text{loc}}=1536$）：$2 \times 4 \times 255 \times 1536 \times 2 = 6,266,880\text{ B} = \mathbf{5.98\text{ MiB}}$。

#### 权重共享的物理边界：HBM 容量节省 vs 片上 L2/SRAM 缓存复用辨析

必须严格区分**“HBM 显存驻留容量节省”**与**“每轮循环是否能直接命中片上 SRAM/L2 缓存”**：
- **HBM 容量收益（确定成立）**：16 层共享循环核迭代 30 步等效于 480 层顺序深度，但物理上只需在 HBM 中存放一份 `15.01 GB`（FP8）稠密权重，无需像非共享超深模型那样占用数百 GB 显存。
- **片上缓存与 `Batch=1` HBM 带宽边界（客观物理约束）**：现代单颗 GPU 的片上 L2 Cache 容量通常仅为 **50 MB–128 MB**（如 RTX 4090 为 72 MB，H100 为 50 MB，B200 约 126 MB）。无论是 `DMLC-15B` 的 `9.44 GB`（FP8）共享层堆栈，还是 `DMLC-3.4B` 的 `1.54 GB`（FP8）共享层堆栈，**整体体积均远超单卡 L2 Cache 容量**！因此在严格单请求 `Batch=1` 解码时，**不能假设整个循环核权重在循环轮次间常驻片上缓存免读 HBM**：每执行一轮概念循环，GPU 仍需从 HBM 流式读取一次 `layers` 权重。
  - 在 `Batch=1, ρ=8, κ̄=3`（FP8）下，**不假设跨轮 L2 权重驻留**的真实 HBM 权重读取量为：$1.29\text{ GB} + \frac{3}{8} \times 9.44\text{ GB} = \mathbf{4.83\text{ GB/token}}$（简化 1.5B/13.5B 上界口径下为 $\mathbf{6.56\text{ GB/token}}$；紧凑版 `DMLC-3.4B` 则低至 $0.75 + \frac{3}{8}\times 1.54 = \mathbf{1.33\text{ GB/token}}$），相比 671B MoE 每 Token 搬运 `37.0 GB` 激活专家权重与 2.0T MoE 搬运 `110.0 GB` 权重，**在不依赖任何片上权重缓存神话的前提下已降低 $5.6\times\text{--}22.8\times$ HBM 带宽开销**；
  - 唯有当服务端采用**跨请求概念批处理（Concept Continuous Batching，如同时聚合 $B_{\text{act}} \ge 16\text{--}64$ 个处于同一循环层组的活跃概念同步做 GEMM）**时，单次从 HBM 加载的共享层权重才会在 TensorCore 寄存器/共享内存瓦片（Tile）内被数十个并发请求复用，使单请求分摊 HBM 流量进一步逼近 $1.5\text{--}2.0\text{ GB/token}$。

### 3.2 综合硬件与系统指标对比表（逐项标注证据等级）

对比基准：32K 上下文长度，FP8 推理权重 / BF16 激活；`DMLC-15B` 按 $\rho=8, \bar{\kappa}=3$（日常）/ $\bar{\kappa}=16$（深度推理）核算，同时括注 `DMLC-3.4B` 紧凑版数值。

| 物理与系统指标 | 671B 稀疏 MoE (37B 激活) | 2.0T 稀疏 MoE (110B 激活) | **DMLC-15B (括注 DMLC-3.4B) + 67.1M 槽位** | 证据等级 | 核算依据与边界说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **稠密算子参数 + 外部记忆维** | 671 B + 0 | 2,000 B + 0 | **15.01B (3.40B) 稠密 + 68.72B 外部记忆维** | `[原型实测]` | `torch.device("meta")` 精确复算（第 0 章 3.2 节） |
| **推理期常驻 GPU HBM 权重 (FP8)** | ~671 GB | ~2,000 GB | **15.01 GB (3.40 GB)**（可选 +1 GB 热槽缓存） | `[理论推算]` | 外部值表钉死主机 CPU 内存，不占 GPU HBM |
| **主机 DDR5 DRAM 记忆占用 (推理 INT8)** | ~0 GB | ~0 GB | **68.85 GB**（$6.71\times 10^7 \times 1024$ INT8 + FP16 缩放） | `[理论推算]` | 128 GB 主机内存即可完整容纳推理表 |
| **主机 DDR5 DRAM 记忆占用 (训练 BF16)** | ~0 GB | ~0 GB | **137.44 GB 权重 + 行稀疏梯度 (~数十 MB/步)** | `[原型实测]` 机制 / `[理论推算]` 容量 | `mem_sparse=True` 消除 137 GB 稠密梯度；训练机需 256–512 GB 内存 |
| **推理最低硬件部署门槛** | 8×H800 (80GB) 节点 | 32×H100 (80GB) 集群 | **单张 24GB–48GB GPU + 128GB DDR5 主机** | `[设计目标]` | 24GB 卡可跑 `DMLC-15B` (FP8, 单套/GQA KV) 或 `DMLC-3.4B` (BF16)；48GB 卡宽裕容纳逐轮全量 MHA KV |
| **跨卡 EP All-to-All 通信次数/Token** | 116 次 | 192 次 | **0 次（单卡部署无跨卡专家路由）** | `[理论推算]` | 消除跨节点专家并行尾延迟 |
| **单 Token 计算量 (日常 $\bar{\kappa}=3$ / 深度 $\bar{\kappa}=16$)** | ~74 GFLOPs | ~220 GFLOPs | **9.71–13.13 GFLOPs / 40.7–57.0 GFLOPs** (紧凑版 **2.66 / 7.67**) | `[理论推算]` | 依赖 $\rho=8$、真 K/V 增量、活跃早退及 `step_mlp` 预计算；极端尾端 30 轮纯 K/V 补齐附加 $\le 8.15$ GFLOPs |
| **Batch=1 每 Token HBM 权重读取量** | ~37.0 GB | ~110.0 GB | **4.83–6.56 GB** (紧凑版 **1.33 GB**；**不假设跨轮 L2 驻留**) | `[理论推算]` | 每轮活跃循环均按实从 HBM 流式读取 `layers` 计费 |
| **32K 上下文 KV-Cache 占用 (BF16, MHA)** | ~2.2 GB (MLA) / ~10 GB (GQA) | ~16.4 GB (GQA-8) | **单套 1.50 GiB**；逐轮 $4 L_{\text{core}} d \sum_k L_k$：**均匀/前重 4.50 GiB，极端尾端 30 轮上界 45.00 GiB (16L)**；紧凑版 **0.50 / 1.50–15.00 GiB (8L)** + **15.94 MiB (5.98 MiB) 局部 K/V** | `[理论推算]` / `[原型实测]` | $C = 4096$，`IncrementalLoopKVCache` 预分配原地写入消除逐步 `torch.cat` 复制；局部保留 255 历史位 |
| **每千有效语义 Token 相对能耗比** | ~2,800–6,500 J | ~9,500–22,000 J | **~320–680 J** | `[理论推算]` / `[设计目标]` | 按 HBM3 ~12 pJ/bit 与 FP8 ~0.4 pJ/FLOP 折算，尚待实机功耗仪实测 |

---

## 4. 四阶段可证伪消融实验路线图（Staged Falsifiable Ablation Roadmap）

为确保每一项架构主张均接受严格证伪检验，DMLC 制定从单机验证到 15B 全尺寸落地的四阶段实验路线，所有定量判据均标记为 **`[设计目标 / Go-No-Go 判据]`**：

```mermaid
flowchart LR
    S1["阶段 1：350M-1B 机制解耦验证\n(4-8×GPU, 20B Tokens)\n四指标事实编辑协议 + 停机冻结验证"] --> S2["阶段 2：DMLC-3.4B + 16M/67M 槽位\n(16×GPU, 150B Tokens)\n真实检索流缓存命中率 + PCIe 预取实测"]
    S2 --> S3["阶段 3：7B 循环核 + 16.7M 槽位\n(64×GPU, 500B Tokens)\nCoT-to-Latent 课程蒸馏 + 算力惩罚 RL"]
    S3 --> S4["阶段 4：DMLC-15B + 67.1M 槽位\n(256×GPU, 2T+ Tokens)\n全基准与实机延迟/功耗对决 671B MoE"]
```

### 阶段 1：机制独立可证伪消融（350M–1B 核心 + 26 万槽位，20B Tokens）
- **消融与评测协议**：
  - *A1（四指标记忆编辑检验：区分已见组合刷新与留出未见配对泛化）*：在 50 万条实体属性对合成百科 + FineWeb 子集上，对比“标准训练 + PKM”、“纯盲目 KL 边际 + PKM”与“独立 `EntitySlotRegistry` + 回答前因果掩码子键寻址 $\mathcal{L}_{\text{addr}}$ + Top-1 翻转边际 $\mathcal{L}_{\text{flip}}$”。训练后冻结全部稠密参数，在严格回答前前缀（`slot_overrides=None`）下对 10,000 条事实执行 `hot_swap_slots`，分别汇报已见组合值刷新与**训练期从未共现的留出实体-属性配对**下的四项严格条件指标（`[原型实测]` 小规模基线：在 4 实体 × 4 属性合成问答上——注：`CausalLocalEncoder` 宽 5 因果卷积仍可见首词，因果外部记忆依赖由随机属性置换与冻结单槽位干预检验——31 个种子 `0..29` + `101` 在 `lr=0.015` 160/240 步及 `lr=0.0075` 80/160/240 步均达 `31/31` 全项通过；在留出未见配对设置 `lr=0.0075` 下，种子 `0..9` 达 `40/40` 改答、`30..39` 达 `39/40` 改答）。
  - *B1（深度解耦检验）*：等参数对比 24 层固定深度 Transformer 与 6 层共享权重 × 自适应循环 1–12 步。
  - *C1（STE 硬边界分块与符号跳连检验）*：对比纯软比率损失 vs STE 硬边界比率损失，以及有无 $W_{\text{sym}}$ 滑窗符号残差通路的代码精确标识符匹配率。
- **通过判据（`[设计目标]`）**：
  1. 冻结主干热替换后：**自然槽位命中率 $\ge 95\%$**、**目标改答翻转率 $\ge 92\%$**、**无关实体误伤率 $\le 0.5\%$**（同時通过线性探针量化稠密权重残留记忆率）；
  2. 多跳逻辑合成集准确率超越等参固定层基线 $\ge +10\%$，且低熵跨度首步（$N_c=1$）早退比例 $\ge 45\%$；
  3. 已闭合块均长与目标压缩比相对偏差 $\le 5\%$，代码精确标识符匹配率差距 $\le 0.3\%$。

### 阶段 2：存储分级吞吐与真实轨迹缓存命中率实测（`DMLC-3.4B` + 16.7M–67.1M 槽位，150B Tokens）
- **评测重点**：在真实多领域语料推理流上记录 1 GB HBM L1 热槽缓存的稳态 `L1_hits / memory_query_count`，验证第 1 章 70%–85% 命中率假设是否成立；使用 Nsight Systems 实测 PCIe Gen4/Gen5 双流异步 Gather 的延迟掩蔽率与 `mem_sparse=True` 主机端稀疏优化器吞吐。
- **通过判据（`[设计目标]`）**：开启主机 DDR5 外部记忆相比纯 HBM 无记忆主干端到端吞吐下降 $\le 8\%$；多语种闭合块均长稳定在 $[6.0, 9.0]$ 区间。

### 阶段 3：连续潜空间推理内化与算力感知 RL（7B 核心 + 16.7M 槽位，500B Pretrain + 30B Post-train）
- **评测重点**：执行第 2 章渐进式 CoT-to-Latent 课程蒸馏与算力惩罚 Latent GRPO，实测平均活跃概念步 `active_concept_steps` 与 MATH-500 / LiveCodeBench 准确率的帕累托缩放曲线。
- **通过判据（`[设计目标]`）**：在输出可见 Token 减少 $\ge 65\%$ 的条件下达到同数据 7B 明文 CoT 基线准确率。

### 阶段 4：旗舰 `DMLC-15B` 全尺寸训练与实机硬件指标复核（`DMLC-15B` + 67.1M 槽位，2T+ Tokens）
- **终极验证**：在单卡 24GB/48GB 工作站与 8×H800 (671B MoE) 上同步实测 SimpleQA/PopQA 长尾问答、动态事实热修复、AIME/SWE-bench 推理准确率，以及**实机端到端延迟（TTFT / TPOT）、峰值显存、PCIe 实际流量与板载功耗计焦耳能耗**，用实测数据逐项回填并核验表 3.2 中的全部理论推算值。
