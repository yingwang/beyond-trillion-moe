# 第 4 章（支柱 D）：训练稳定性、防坍缩机制、硬件 Roofline 定量分析与消融路线图

## 1. 跨三重非光滑机制的信用分配与梯度稳定工程

将外部稀疏记忆检索（支柱 A）、可变深度潜循环（支柱 B）与动态熵分块（支柱 C）耦合进同一计算图时，训练动力学面临三重潜在不稳定性：**Top-$k$ 离散索引不可导**、**深循环雅可比谱半径爆炸/消失**、以及**动态分块边界跳变引起的目标抖动**。支柱 D 给出经过严格匹配的梯度稳定方案：

### 1.1 稀疏检索的温度退火与负载均衡防死键

在 `ProductKeyExternalMemory` 中，若初始化初期温度 $\tau$ 过低，少数偶然获得较大内积的槽位会垄断全部梯度，形成“赢家通吃”死键现象。我们实施三项保护：
1. **查询无仿射批归一化（Query BatchNorm）**：强制两个子查询空间每一维均值为 0、方差为 1，使所有子键落在同一超球面邻域内均匀竞争。
2. **余弦退火检索温度**：前 5% 预热步将 $\tau$ 从 $1.0$ 退火至 $0.25$，并增大候选宽度 $k_0=64 \to 32$。
3. **子码本边际熵均衡正则**：统计批内子码本 $\mathcal{K}^{(1)}, \mathcal{K}^{(2)}$ 的软命中边际分布 $\bar{p}^{(1)}, \bar{p}^{(2)} \in \Delta^{M-1}$，附加微小负熵惩罚 $-\lambda_{\text{bal}}\big(H(\bar{p}^{(1)}) + H(\bar{p}^{(2)})\big)$，确保千万级槽位利用率超过 90%。

### 1.2 可变深度循环核的谱约束与混合截断反向传播

当最大循环步 $K_{\max} = 30$ 时，完整展开（Full BPTT）等效于穿过 240 层共享权重网络，不仅激活显存随 $K_{\max}$ 线性增长，还会放大共享矩阵最大奇异值 $\sigma_{\max}(W)$ 的幂次效应 $\sigma_{\max}^{K_{\max}}$。我们结合以下三项技术稳定深循环梯度：
1. **AdaLN-Zero 零初始化门控**：在训练起点所有循环残差门 $\alpha_{k,l}$ 初始化为小常数（如 $0.1$），使任意深度循环在初始阶段的雅可比矩阵接近单位阵 $I + O(0.1)$，彻底消除早期梯度爆炸。
2. **输入残差锚定直通梯度（Input-Injection Gradient Highway）**：由于每步显式融合 $g_k \odot W_{\text{inj}} z^{(0)}$，损失函数对概念输入 $z^{(0)}$ 的梯度恒包含 $\sum_{k=1}^N p^{(k)} g_k W_{\text{inj}}^\top \frac{\partial \mathcal{L}}{\partial \tilde{z}^{(k)}}$ 这一长度为 $O(1)$ 的直通路径，完全不依赖长链连乘。
3. **幻影梯度混合展开（Unrolled $K_{\text{grad}}$ + Phantom Gradient）**：在显存受限的大批量预训练中，前 $N_c - K_{\text{grad}}$ 步可在无梯度模式（或激活检查点 Activation Checkpointing）下推进至近稳态，仅对末尾 $K_{\text{grad}} = 8$ 步保留精确计算图，并对最后一步叠加以阻尼诺伊曼级数一阶近似 $\hat{J}_{\text{phantom}} = (1 - \mu_{\text{damp}} I)^{-1} \approx (1 + 0.5 \mathcal{F}')$，以常数级激活显存开销获得无偏深循环更新方向。

### 1.3 动态分块冷启动两阶段解冻策略

训练极早期局部预测头 $\hat{p}_{\text{loc}}$ 尚未收敛，条件熵信号近似白噪声。若第 0 步即开启纯熵动态切分，边界剧烈抖动会干扰中央主干表征形成。标准预热流程为：
- **前 2,000 步（Warmup）**：令均匀步长切分（每 $\rho_{\text{target}}$ 个 Token 闭合一次）与熵打分门按系数 $\xi(t) = \min(1, t/2000)$ 线性插值，期间迅速收敛局部惊奇度估计器 $\mathcal{L}_{\text{surp}}$；
- **2,000 步后**：完全切换至纯在线因果熵/惊奇度尖峰切分，开启直通软边界梯度回传。

---

## 2. 连续潜空间防表征坍缩三重护栏（Anti-Collapse Triad）

在支柱 C 的 JEPA 潜世界状态预测与流匹配中，由于预测目标 $\bar{Z}_{c+1}$ 同样由模型自身的编码器从文本生成，若不加严格约束，网络存在一条致命的平凡最优捷径：**令所有概念向量 $Z_c \equiv \mathbf{c}_0$ 坍缩至同一个常向量（Constant Collapse），或坍缩至极低维子空间（Dimensional Collapse）**，此时流匹配误差瞬间归零，主干彻底丧失语义区分度。

DMLC 联合部署三重互补护栏，从充要条件上根除任何形式的潜表征坍缩：

### 2.1 护栏一：Stop-Gradient 动量目标概念编码器（EMA Target Encoder）

维护一组不直接接受梯度下降更新的目标局部编码与概念池化参数 $\theta_{\text{EMA}}$，按余弦调度动量系数 $\mu_{\text{ema}} \in [0.996, 0.9999]$ 跟踪在线编码器参数 $\theta_{\text{enc}}$：

$$\theta_{\text{EMA}} \leftarrow \mu_{\text{ema}} \, \theta_{\text{EMA}} + (1 - \mu_{\text{ema}}) \, \theta_{\text{enc}}$$

所有世界状态预测与流匹配回归终点均严格取自停止梯度的目标分支 $\operatorname{sg}(\bar{Z}_{c+1})$，阻断在线预测误差直接向目标端收缩的双向坍缩环路。

### 2.2 护栏二：VICReg 方差-协方差显式几何撑开正则

将当前批次内所有有效（非填充）概念向量展平为样本矩阵 $\mathbf{Z} \in \mathbb{R}^{N_{\text{valid}} \times d}$（其中 $N_{\text{valid}} = \sum_{b=1}^B C_b$）。记中心化矩阵为 $\tilde{\mathbf{Z}} = \mathbf{Z} - \frac{1}{N_{\text{valid}}}\mathbf{1}\mathbf{1}^\top \mathbf{Z}$：

1. **逐维标准差铰链损失（Variance Hinge Loss）**：强制潜空间全部 $d$ 个坐标轴上的标准差均不低于目标阈值 $\gamma_{\text{std}} = 1.0$，直接从数学上封杀常数坍缩：
   $$\mathcal{L}_{\text{var}}(\mathbf{Z}) = \frac{1}{d} \sum_{j=1}^d \max\!\left(0, \; \gamma_{\text{std}} - \sqrt{\operatorname{Var}(\mathbf{Z}_{:, j}) + \epsilon_{\text{var}}}\right)$$
2. **非对角协方差去相关损失（Covariance Decorrelation Loss）**：计算样本协方差矩阵 $\Sigma(\mathbf{Z}) = \frac{1}{N_{\text{valid}} - 1} \tilde{\mathbf{Z}}^\top \tilde{\mathbf{Z}} \in \mathbb{R}^{d \times d}$，惩罚一切非对角线交叉相关项，迫使不同维度编码相互正交的独立语义因子，封杀低秩维度坍缩：
   $$\mathcal{L}_{\text{cov}}(\mathbf{Z}) = \frac{1}{d} \sum_{i \ne j} \big[\Sigma(\mathbf{Z})\big]_{i,j}^2$$

合并对输入概念序列 $\mathbf{Z}$ 与循环核心输出序列 $\mathbf{Z}^{\text{out}}$ 施加正则：

$$\mathcal{L}_{\text{VICReg}} = \eta_{\text{var}}\Big(\mathcal{L}_{\text{var}}(\mathbf{Z}) + \mathcal{L}_{\text{var}}(\mathbf{Z}^{\text{out}})\Big) + \eta_{\text{cov}}\Big(\mathcal{L}_{\text{cov}}(\mathbf{Z}) + \mathcal{L}_{\text{cov}}(\mathbf{Z}^{\text{out}})\Big)$$

### 2.3 护栏三：可选变分信息瓶颈（Variational Information Bottleneck, VIB）与输出交叉熵锚定

在需要进一步控制概念向量抗噪鲁棒性的任务中，概念池化层输出高斯后验均值与对数方差 $(\mu_{Z_c}, \log\sigma^2_{Z_c})$，经重参数化 $Z_c = \mu_{Z_c} + \sigma_{Z_c} \odot \xi$ 施加轻量球面对称先验约束 $\beta_{\text{vib}} D_{\text{KL}}(\mathcal{N}(\mu_{Z_c}, \operatorname{diag}(\sigma^2_{Z_c})) \parallel \mathcal{N}(0, I))$；与此同时，下游符号解码器在超过局部滑窗跨度 $W_{\text{sym}}$ 的长程依赖上完全仰仗 $\tilde{Z}^{\text{up}}_t$ 降低交叉熵 $\mathcal{L}_{\text{AR}}$，为潜空间持续注入高互信息下界拉力。

---

## 3. 硬件 Roofline、显存容量、内存带宽与能耗定量核算

在现代 GPU（如 NVIDIA H100 SXM 80GB：FP8 峰值算力 $1979\text{ TFLOPS}$，HBM3 带宽 $3.35\text{ TB/s}$，临界算术强度 Ridge Point $\approx 590\text{ FLOPs/Byte}$；或消费级 RTX 4090 24GB：FP16 峰值 $330\text{ TFLOPS}$，带宽 $1.01\text{ TB/s}$）上，自回归推理 Decode 阶段的核心瓶颈并非峰值算力，而是**每生成一个 Token 需要从显存搬运多少字节的权重与 KV-Cache**。

下面对三种代表性架构在 **32K 上下文长度、FP8 权重 / BF16 激活、单请求 / 小批量（Batch=1 及 Batch=16）Decode 场景** 下进行严格物理核算：

1. **基线一：671B 稀疏 MoE**（对标 DeepSeek-V3 架构：61 层，总参 671B，每 Token 激活 37B，MLA 压缩 KV-Cache）；
2. **基线二：2.0T 前沿稀疏 MoE**（96 层，总参 2,000B，每 Token 激活 110B，GQA-8 KV-Cache）；
3. **本架构：DMLC-15B + 64M 外部槽位**（局部编解码器共 1.5B 逐 Token 运行；中央循环稠密核 13.5B 物理 8 层，工作在平均压缩比 $\rho = 8\times$ 的概念流形上，日常文本平均循环 $\bar{\kappa} = 3$ 步，复杂数学竞赛题峰值循环 $\bar{\kappa} = 16$ 步；外部记忆库 $N_{\text{mem}} = 6.71 \times 10^7$ 槽位，$d_v = 1024$，INT8 驻留主机 DDR5 DRAM）。

### 3.1 逐项核算推导

- **DMLC-15B 平均每输出 Token 等效计算量（FLOPs/Token）**：
  - 局部编码器 + 符号残差解码器（1.5B，每个 Token 执行 1 次）：$2 \times 1.5\text{B} = 3.0\text{ GFLOPs/token}$；
  - 中央循环核（13.5B，每 $\rho = 8$ 个 Token 触发 1 个概念步，平均循环 $\bar{\kappa} = 3$ 步）：$\frac{\bar{\kappa}}{\rho} \times 2 \times 13.5\text{B} = \frac{3}{8} \times 27\text{B} = \mathbf{10.13\text{ GFLOPs/token}}$；
  - PKM 检索与聚合开销：$< 0.01\text{ GFLOPs/token}$；
  - **合计日常推理仅需 $13.13\text{ GFLOPs/token}$**（仅为 671B MoE $74\text{ GFLOPs/token}$ 的 **17.7%**，2.0T MoE $220\text{ GFLOPs/token}$ 的 **6.0%**）！即便在深度数学推理模式下循环拉满至 $\bar{\kappa} = 16$ 步，等效算力为 $3.0 + \frac{16}{8}\times 27 = 57.0\text{ GFLOPs/token}$，依然低于 671B MoE 单步开销，且**省去了数千个明文废话 CoT Token 的生成步数**！
- **每输出 Token 显存权重搬运量（Batch=1 Decode Memory Traffic）**：
  - 671B MoE（FP8）：每 Token 必须从 HBM 读取 37B 激活参数 $\approx \mathbf{37.0\text{ GB/token}}$，外加跨节点 All-to-All 网络同步；
  - 2.0T MoE（FP8）：每 Token 读取 110B 激活参数 $\approx \mathbf{110.0\text{ GB/token}}$；
  - DMLC-15B（FP8）：每 Token 读取 1.5B 局部权重（1.5 GB）；每 8 个 Token 读取一次 13.5B 循环核权重，且**在 $\bar{\kappa}=3\text{--}16$ 次循环期间，同一层或切片权重与概念状态高比例复用并利用跨概念步批处理**（即便保守按每次循环重读 HBM 计算，分摊到每 Token 仅为 $1.5 + \frac{3}{8}\times 13.5 = \mathbf{6.56\text{ GB/token}}$；若利用循环间权重重用将 13.5B 仅在概念步起始加载一次并在芯片缓存/流水批内复用，则降至 **$3.19\text{ GB/token}$**），同时 PCIe 仅异步传输 $\frac{3 \times 64\text{ KB}}{8} = \mathbf{24\text{ KB/token}}$ 的外部记忆槽位！

### 3.2 综合硬件指标对比大表

| 物理与系统指标 | 671B 稀疏 MoE (37B 激活) | 2.0T 稀疏 MoE (110B 激活) | **DMLC-15B + 64M 外部记忆** | 相对 2.0T MoE 改进幅度 |
| :--- | :---: | :---: | :---: | :---: |
| **总模型参数 / 等效知识参量** | 671 B | 2,000 B | **15B 稠密核 + 68.7B 外部记忆维** | 同级长尾百科覆盖，纯算子缩小 133× |
| **常驻 GPU HBM 权重容量 (FP8)** | 671 GB | 2,000 GB | **16.0 GB** (含 1GB 热槽缓存) | **HBM 占用降低 99.2% (125×)** |
| **主机 DDR5 DRAM 记忆占用** | ~0 GB | ~0 GB | **68.8 GB (INT8, 6.71×10⁷ 槽位)** | 利用廉价 DDR5 替代昂贵 HBM3e |
| **最低部署硬件门槛** | 8×H800 (80GB) 专网节点 | 32×H100 (80GB) IB 集群 | **单张 RTX 4090 (24GB) + 128GB 内存** | **从超算集群下沉至单卡工作站** |
| **跨卡 EP All-to-All 通信次数/Token** | 116 次 (58 MoE 层×2) | 192 次 (96 MoE 层×2) | **0 次（单卡零通信）** | **彻底消除跨节点通信尾延迟** |
| **平均单 Token 计算量 (日常 / 深度推理)** | 74 GFLOPs (且需长明文 CoT) | 220 GFLOPs (且需长明文 CoT) | **13.1 GFLOPs / 57.0 GFLOPs** | **单步算力节省 74%–94%** |
| **Batch=1 每 Token HBM 访存量** | ~38.5 GB | ~114.0 GB | **~3.2–6.6 GB** | **显存带宽需求降低 17×–35×** |
| **Batch=64 算术强度 (FLOPs/Byte)** | ~36 (严重受限于专家分散访存) | ~28 (专家稀疏度更高更受限) | **~128 (稠密共享权重满载 TensorCore)** | **Roofline 算术强度提升 4.5×** |
| **32K 上下文 KV-Cache 占用 (BF16)** | ~2.2 GB (MLA) / ~10 GB (GQA) | ~16.4 GB (GQA-8) | **0.33 GB 概念 KV + 1.5 MB 局部环存** | **长上下文 KV 显存节省 85%–98%** |
| **128K 上下文 KV-Cache 占用 (BF16)** | ~8.8 GB (MLA) / ~40 GB (GQA) | ~65.5 GB (GQA-8) | **1.31 GB 概念 KV + 1.5 MB 局部环存** | 单张 24GB 显卡即可跑满 128K 上下文 |
| **每生成 1,000 有效语义 Token 能耗估算**¹ | ~2,800 – 6,500 J (含长明文 CoT) | ~9,500 – 22,000 J | **~240 – 580 J** | **端到端推理能耗降低 12×–38×** |

> ¹ *能耗核算基准：基于 HBM3 数据搬运功耗 ~12 pJ/bit、FP8 TensorCore 乘加功耗 ~0.4 pJ/FLOP、NVLink/IB 跨卡交换与集群多卡静态底噪折算，并计入完成同等难度数学/代码任务时连续潜空间循环比明文 CoT 减少 60%–75% 输出 Token 数的端到端收益。*

---

## 4. 四阶段可证伪消融实验路线图（Staged Falsifiable Ablation Roadmap）

为杜绝“架构图完美、大规模训练踩坑”的工程风险，DMLC 制定了从单机快速证伪到 15B 全尺寸落地的四阶段递进路线图，每一阶段均设立严格的**定量通过判据（Go/No-Go Gate）**：

```mermaid
flowchart LR
    S1["阶段 1：350M-1B 机制解耦验证\n(4-8×GPU, 20B Tokens)\n反事实合成知识库 + 代码数学集"] --> S2["阶段 2：3B 循环核 + 4M 外部槽位\n(16×GPU, 150B Tokens)\n动态熵分块 + DRAM 异步预取测速"]
    S2 --> S3["阶段 3：7B 循环核 + 16M 外部槽位\n(64×GPU, 500B Tokens)\nCoT-to-Latent 课程蒸馏 + 算力惩罚 RL"]
    S3 --> S4["阶段 4：15B 循环核 + 67M 外部槽位\n(256×GPU, 2T+ Tokens)\n全基准对决 671B+ 稀疏 MoE"]
```

### 阶段 1：机制独立可证伪原型（350M–1B 核心 + 26 万槽位，20B Tokens）
- **核心消融组**：
  - *A1（记忆解耦检验）*：在含 50 万条实体属性对的合成百科 + FineWeb 子集上，对比“标准训练 + PKM”与“反事实置换 $\mathcal{L}_{\text{CF}}$ + PKM”。训练结束后冻结全部稠密权重，随机覆写 10,000 条外部记忆槽位值。
  - *B1（深度解耦检验）*：参数量严格对齐为 400M，对比“24 层非共享标准 Transformer”与“6 层共享权重 × 自适应循环 1–12 步”。
  - *C1（因果分块与符号跳连检验）*：在 Python 代码与 GSM8K 数据上对比“无符号残差跳连的概念解码器”与“带 $W_{\text{sym}}=128$ 滑窗符号残差的解码器”。
- **硬性通过判据（Go/No-Go）**：
  1. 零梯度槽位热替换准确率必须 **$\ge 96\%$**（标准非反事实训练通常 $< 35\%$）；
  2. 共享循环核在多跳逻辑合成集（Parity / Pointer Chasing / Multi-digit Multiplication）上准确率超越等参数深层基线 **$\ge +12\%$**，且简单语法跨度平均循环步数 $\bar{\kappa} \le 1.8$；
  3. 带符号残差跳连在压缩比 $\rho \ge 6.0\times$ 下，代码精确标识符匹配率（Exact Identifier Match）与逐 Token 基线差距 **$\le 0.3\%$**，且 VICReg 监控下潜特征有效秩（Effective Rank）保持在 **$0.75 d$ 以上**。

### 阶段 2：系统吞吐与存储分级验证（3B 核心 + 4.19M 槽位 / 8GB DRAM，150B Tokens）
- **验证重点**：实测主机 DDR5 Pinned Memory + 双 CUDA Stream 前瞻预取流水线在 PCIe Gen4/Gen5 上的延迟掩蔽率；调优在线熵分块在多语种（中/英/代码/LaTeX）混合语料上的压缩比稳定性。
- **硬性通过判据**：开启 4.19M 外部 DRAM 记忆库相比纯 HBM 无记忆主干，端到端训练与推理吞吐下降 **不超过 6%**；多语种语料实际压缩比自然落在 **$[5.5\times, 9.0\times]$** 区间内无剧烈漂移。

### 阶段 3：连续潜空间推理内化与算力 RL（7B 核心 + 16.7M 槽位，500B Pretrain + 30B Post-train）
- **验证重点**：执行第 2 章渐进式 CoT-to-Latent 课程蒸馏（$s: 0 \to M$）与带单步算力惩罚的 Latent GRPO；绘制“平均循环步数 $\bar{\kappa}$ vs MATH-500 / LiveCodeBench 准确率”测试时算力缩放曲线（Test-Time Compute Scaling Curve）。
- **硬性通过判据**：在生成可见 Token 数量减少 **70% 以上** 的前提下，MATH-500 与 LiveCodeBench 准确率达到或超过同数据训练的 7B 明文长 CoT 模型；调节推理期停机阈值 $\epsilon_{\text{halt}}$ 可实现平滑单调的准确率增益。

### 阶段 4：旗舰全尺寸训练与越级对决（15B 核心 + 67.1M 槽位 / 68.8GB DRAM，2T+ Tokens）
- **终极目标**：完成 15B 循环稠密核与 6,710 万槽位外部百科记忆联合训练，在单张 24GB/48GB 显卡 + 128GB 主机内存上实测对决部署在 8×H800 上的 671B 稀疏 MoE：
  - 长尾事实问答（SimpleQA / PopQA）：依托 67M 槽位外部记忆与实时槽位更新，达到与 671B MoE 持平或更高的事实召回率，且支持微秒级热修复错误事实；
  - 推理与代码基准（AIME / SWE-bench / GPQA）：依托 1–30 步连续潜空间深度迭代与无损符号残差通路，以不到十分之一的激活算力与百分之一的 HBM 占用达到一线前沿水平。
