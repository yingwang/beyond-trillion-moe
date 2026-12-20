# Beyond Trillion-Parameter MoE: DMLC 架构设计专著与 PyTorch 参考原型

**Decoupled Memory, Latent-Recurrence & Concept-Chunking (DMLC)** 是一套面向下一代高参数效率、高算力密度语言模型的系统级架构设计规范与可运行 PyTorch 原型实现。

当前主流前沿模型通过将稀疏混合专家（Sparse MoE）扩展至 671B–2.8T 参数规模来换取知识容量与基准分数，但这一路线正同时撞上三堵物理墙：**FFN 静态记忆与逻辑算子的强耦合导致 HBM 容量爆炸**、**浅层固定前向深度迫使模型依赖冗长明文思维链（CoT）传递中间状态**、以及**逐 Token 等步长自回归在低熵文本跨度上浪费 80% 以上的主干 FLOPs 与 KV-Cache 带宽**。

本仓库提出并形式化检验了一种四支柱替代架构：**以 3.4B–15.0B 紧凑稠密循环核心承载纯推理算子，将百科知识卸载至驻留主机 DRAM/NVMe 的千万槽位可微乘积键外部记忆库，并在 5×–10× 动态压缩的连续概念潜空间中按需分配自适应思考步数。**

---

## 全局架构拓扑

```mermaid
flowchart TB
    subgraph InputLayer["支柱 C-1：因果局部编码与熵引导动态分块"]
        X["输入 Token / Byte 流 x_{1:T}"] --> LocEnc["轻量因果局部编码器 E_loc"]
        LocEnc --> Surp["局部惊奇度 / 条件熵估计器 I_t, H_t"]
        LocEnc --> Pool["O(B·T·d) 分段归约概念池化"]
        Surp -->|"STE 硬边界耦合门控 b_t ∈ {0,1}"| Pool
    end

    subgraph CoreLayer["支柱 B & A：共享权重潜空间循环核心 + 外部可微记忆库"]
        Pool -->|"已闭合概念序列 Z_{1:C} (5x-10x 时间压缩)"| LoopCore["共享权重循环 Transformer 核 F_θ (3.4B-15.0B)"]
        LoopCore <-->|"几何停机门 (支持 1 步早退 + 停机后状态严格冻结)"| LoopCore
        LoopCore -->|"仅打包未停机活跃概念 → O(√N) 子键查询"| PKM["Product-Key 索引层 (常驻 HBM, 精确 Top-k 保证)"]
        PKM <-->|"活跃槽位稀疏读取 / 行稀疏梯度回传"| ExtBank[("千万槽位外部 KV 记忆库 V (主机 CPU DRAM 常驻钉死 / NVMe)")]
    end

    subgraph WorldLayer["支柱 C-2 & D：潜世界状态预测与防坍缩正则"]
        LoopCore --> CFM["JEPA 潜轨迹预测 / 条件流匹配头 v_ψ"]
        Pool -.->|"动量更新 stop-grad"| EMATarget["EMA 目标概念编码器 + 严格有效掩码 VICReg"]
        CFM -.->|"有效概念转移流匹配损失 L_CFM"| EMATarget
    end

    subgraph OutputLayer["支柱 C-3：细粒度符号残差局部解码"]
        CFM -->|"因果对齐概念预测 Ẑ_{m(t)+1} (含 z_BOS)"| SymDec["轻量局部自回归解码器 D_loc"]
        LocEnc ===>|"O(T·W) 分块局部滑窗符号残差通路 (零 T×T 掩码分配)"| SymDec
        SymDec --> Y["输出下一 Token 分布 p(x_{t+1} | x_{≤t})"]
    end
```

---

## 核心设计指标对比与证据边界（DMLC-15B vs 671B–2.8T 稀疏 MoE）

> **证据等级标注约定**：本仓库区分三类指标——
> - **`[原型实测 | Prototype Verified]`**：已在本仓库 PyTorch 原型及 `pytest` 回归套件中直接通过数值或 `meta` 设备精确复核；
> - **`[理论推算 | Analytical Estimate]`**：由精确参数账本、FLOPs 计数公式及硬件规格在明确假设下推导得出（尚未在大规模 GPU 集群上端到端实测）；
> - **`[设计目标 | Design Target]`**：面向生产级预训练与系统实现的可证伪工程目标，需按各章给定的实验协议独立验证。

| 维度 | 671B 稀疏 MoE (37B 激活) | 2.0T 稀疏 MoE (110B 激活) | **DMLC-15B + 67.1M 外部槽位** | 证据等级 | 结构性收益来源与前提条件 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **稠密算子参数量 (`meta` 精确复核)** | 671 B 总参 / 37 B 激活 | 2,000 B 总参 / 110 B 激活 | **15.01B** (`15,011,934,212`)；紧凑版 **3.40B** (`2.40B` 循环核) | `[原型实测]` | `BeyondMoEModel(cfg).parameter_breakdown()` 在 `meta` 设备精确复算（见第 0、4 章） |
| **常驻 HBM 模型权重 (FP8 / BF16)** | ~671 GB (FP8) | ~2,000 GB (FP8) | **15.01 GB (FP8) / 30.02 GB (BF16)**（不含热槽缓存） | `[理论推算]` | 百科值表从 FFN 剥离并通过 `_apply` 钉死在主机 CPU 内存 |
| **外部知识库容量（推理 / 训练）** | 0（混杂于专家 FFN） | 0（混杂于专家 FFN） | **6.71×10⁷ 槽位**：推理 INT8 **68.85 GB**；训练 BF16 主表 **137.44 GB** + 行稀疏梯度 | `[原型实测]` / `[理论推算]` | $8192^2 \times 1024$ 槽位；`mem_sparse=True` 仅对命中行分配 COO 稀疏梯度 |
| **推理节点最低配置** | 8×H800/H100 (80GB) | 32×H100 / 16×B200 | **单卡 24GB–48GB GPU + 128GB/256GB 主机内存** | `[设计目标]` | 48GB 卡容纳 `15.01 GB` FP8 权重 + 日常 `4.50–4.51 GiB` MHA KV；32K 极端 30 轮尾端突发需 GQA (逻辑 `7.50`/`5.63 GiB`)、限深或卸载 |
| **等效逻辑计算深度** | 固定 61 层 | 固定 96–128 层 | **物理 16 层 × 循环 1–30 步（等效 16–480 层；紧凑版 8×30=240 层）** | `[原型实测]` | 支持第 1 步即停机早退；同离散停机/路由决定下批早退、满轮逻辑冻结与真 K/V 增量解码实数恒等（常规右填充非并列区跨 FP32/BF16 实测差 `< 10^{-6}`） |
| **主干序列时间步压缩比** | 1.0×（逐 Token 等算力） | 1.0×（逐 Token 等算力） | **5.0×–10.0×**（STE 硬边界耦合目标控制） | `[设计目标]` / `[原型实测]` | 损失直接约束硬边界发射率 `b_ste`，分别统计闭合块均长与末尾未闭合余量 |
| **单 Token 算力代理估算** | ~74 GFLOPs/token | ~220 GFLOPs/token | **日常 9.71–13.13 / 深度 40.38–57.0 GFLOPs/token**（紧凑版 **2.67 / 7.69**；8× 压缩、平均 3 / 16 轮、真 K/V 增量 + 跨请求缓存 `step_mlp`；极端尾端 30 轮纯 K/V 补齐附加 $\approx 8.15$、严格 `< 8.16` GFLOPs/token） | `[理论推算]` | 统一参数代理 $2[\text{loc}+(\bar{\kappa}W_{\text{core}}+W_{\text{det}})/8]$（详见第 4 章 3.1 节 `tok_emb` 查表边界、`input_inj`/PKM/注意力分项） |
| **32K 上下文全局 KV-Cache (BF16)** | ~2.2–10 GB (MLA/GQA) | ~16.4 GB (GQA-8) | **单套 1.50 GiB (16L; 0.50 GiB 8L)**；逐轮页对齐分页 (`page_size=64`)：**均匀 4.50 GiB、前重逻辑 4.50 / 预留 4.51 GiB (8L 1.50 GiB)**，极端单/双尾端 30 轮突发 **逻辑与预留均 45.00 GiB**（任意长度页尾余量 `< 0.70 GiB`；GQA-8KV/6KV 逻辑 **7.50 / 5.63 GiB**；8L **15.00 GiB**） + **15.94 MiB 局部滑窗 K/V** | `[理论推算]` / `[原型实测]` | $L_k = \max\{i \mid N_i \ge k\}$；`IncrementalLoopKVCache` 页对齐扩容限制页尾余量、跨调用校验权重与记忆代次并全过程事务回滚 |

---

## 技术设计专著目录（`docs/`）

完整的数学推导、张量维度契约、信息论假设边界与硬件 Roofline 定量核算按章节组织于 [`docs/`](docs/) 目录：

1. **[`docs/00-architecture-overview.md`](docs/00-architecture-overview.md)** — 问题定义、双档生产参考配置（`DMLC-15B` 与 `DMLC-3.4B` 的 `meta` 设备精确参数账本）、严格因果对齐不变量与联合优化目标。
2. **[`docs/01-pillar-a-decoupled-memory.md`](docs/01-pillar-a-decoupled-memory.md)** — 支柱 A：静态知识与推理核心解耦。涵盖精确 Top-$k$ 完备性条件（$k_0 \ge \min(k, M)$）、主机内存推理/训练分项预算与行稀疏梯度、反事实置换命题的精确统计假设与逻辑边界、独立实体槽位注册表与子键分解寻址监督、Top-1 改答翻转边际损失，以及四指标可证伪评测协议。
3. **[`docs/02-pillar-b-recurrent-latent-reasoning.md`](docs/02-pillar-b-recurrent-latent-reasoning.md)** — 支柱 B：权重共享循环深度与连续潜空间推理。涵盖步条件化 AdaLN-Zero 循环核（支持推理期 `step_mlp` 步调制表预计算复用）、支持单步（$k=1$）早退的几何风险率停机门、**同自适应停机规则下停机冻结等价定理**（保证批级物理早退、满轮逻辑冻结参考与逐 `(k, l)` 真 `(K, V)` 缓存增量推理精确等价，并明确区分固定深度无早退演化模式）、活跃概念稀疏打包记忆查询，以及两阶段潜推理课程与算力感知 RL。
4. **[`docs/03-pillar-c-dynamic-concept-chunking.md`](docs/03-pillar-c-dynamic-concept-chunking.md)** — 支柱 C：熵引导动态概念分块与符号残差跳连。涵盖零未来泄漏因果分块证明、**STE 硬边界直通耦合压缩率正则**、解耦闭合块均长与尾部余量的诚实压缩口径、**$O(B \cdot T \cdot d)$ 分段归约概念池化**（零 $B \times C \times T$ 稠密矩阵分配），以及 **$O(T \cdot W)$ 分块滑窗因果注意力**与 $O(W)$ 增量步进解码缓存。
5. **[`docs/04-pillar-d-stability-roofline-roadmap.md`](docs/04-pillar-d-stability-roofline-roadmap.md)** — 支柱 D：训练稳定性、严格有效掩码防污染护栏、片上缓存与 HBM 带宽物理边界核算、逐项标注证据等级的 Roofline 对比表，以及四阶段可证伪消融路线图。

---

## PyTorch 参考原型结构（`src/dmlc/`）

本仓库在 [`src/dmlc/`](src/dmlc/) 下提供了纯 PyTorch、模块化、零外部重依赖且端到端可微的参考实现：

- [`src/dmlc/memory.py`](src/dmlc/memory.py)：`ProductKeyExternalMemory` 与 `EntitySlotRegistry` —— 实现 $O(\sqrt{N})$ 双子空间精确 Top-$k$ 检索（强制校验 `top_k0 >= min(top_k, sub_codebook_size)`）、重写 `_apply` 保障 `offload_values_to_cpu=True` 时主机内存值表跨 `model.to(device)` 常驻 CPU、支持 `sparse=True` 行稀疏梯度与 `step_sparse_value_bank` 原地稀疏更新、独立实体到槽位确定性映射、子键分解寻址交叉熵监督，以及零梯度事实热替换 `hot_swap_slots`。
- [`src/dmlc/recurrent_core.py`](src/dmlc/recurrent_core.py)：`LoopedReasoningCore` —— 实现输入锚定共享权重循环层、支持第 1 步早退的几何生存率停机门、已停机位置跨后续循环步与 `out_norm` 严格状态冻结、仅打包未停机活跃位置查询外部记忆、逐概念增量推理 `forward_incremental`，以及 `expected_steps` / `executed_steps` / `active_concept_steps` / `memory_query_count` 分离统计。
- [`src/dmlc/concept_chunker.py`](src/dmlc/concept_chunker.py)：`EntropyDynamicChunker`、`ConceptSpanPooler`、`LatentWorldPredictor` 与 `SymbolicResidualDecoder` —— 实现零因果泄漏动态熵分块、STE 硬边界发射率暴露、$O(B \cdot T \cdot d)$ `scatter_reduce_` 分段注意力池化、$O(T \cdot W)$ 分块局部滑窗 SDPA 注意力与 `forward_step` 环形缓存解码，以及闭合块均长 / 尾部余量 / 主干等效压缩比完整分解统计。
- [`src/dmlc/losses.py`](src/dmlc/losses.py)：`DMLCCompositeLoss`（默认参数与 `BeyondMoEConfig` 严格对齐并提供 `from_config`）、`CounterfactualFactPerturber`（异属性样本配对与同属性跳过、$O(\sqrt{N})$ 子键寻址监督及双分支/单分支显式复用接口、防非目标概率洗牌欺骗的 Top-1 目标翻转边际 + 对数几率偏移损失、隔离 `autocast` 权重缓存的无梯度命中评测与吞参包装器语义校验）、以及全部带严格有效概念掩码零填充污染保护的 `VICRegLoss`、`PonderKLRegularizer` 与 `ConditionalFlowMatchingLoss`。
- [`src/dmlc/model.py`](src/dmlc/model.py)：`BeyondMoEModel`、`BeyondMoEConfig`、`DMLCDataParallelAdapter`（配合 `aggregate_parallel_outputs` 支持多副本变长概念汇集）与 `DMLCJointDDPModule`（单入口统一复合损失与反事实损失的 DDP 训练包装器）—— 端到端整合四大支柱、`dense_parameters()` 稠密/稀疏优化器参数分离、EMA 目标网络更新与 CLI 自检入口（`python3 -m dmlc`）。
- [`tests/test_architecture.py`](tests/test_architecture.py)：完整的单元与集成回归测试套件（覆盖全部架构不变量、边界退化输入、反事实未命中寻址与冻结主干端到端事实热替换翻转验证、早退状态冻结零偏差断言、滑窗分块因果等价性、`meta` 设备 15B/3.4B 参数账本复核及全参数有限梯度验证）。

---

## 快速运行与验证

环境要求：Python ≥ 3.9，PyTorch ≥ 2.0，`pytest`（用于运行回归测试套件）。

```bash
# 1. 运行完整单元与回归测试套件
PYTHONPATH=src python3 -m pytest -v -p no:cacheprovider

# 2. 运行端到端原型自检演示（输出分解压缩比、活跃概念步与记忆查询计数、未命中寻址率及梯度范数）
PYTHONPATH=src python3 -m dmlc
```

---

## License

MIT License
