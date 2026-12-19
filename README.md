# Beyond Trillion-Parameter MoE: DMLC 架构设计专著与 PyTorch 参考原型

**Decoupled Memory, Latent-Recurrence & Concept-Chunking (DMLC)** 是一套面向下一代高参数效率、高算力密度语言模型的系统级架构设计规范与可运行 PyTorch 原型实现。

当前主流前沿模型通过将稀疏混合专家（Sparse MoE）扩展至 671B–2.8T 参数规模来换取知识容量与基准分数，但这一路线正同时撞上三堵物理墙：**FFN 静态记忆与逻辑算子的强耦合导致 HBM 容量爆炸**、**浅层固定前向深度迫使模型依赖冗长明文思维链（CoT）传递中间状态**、以及**逐 Token 等步长自回归在低熵文本跨度上浪费 80% 以上的主干 FLOPs 与 KV-Cache 带宽**。

本仓库提出并形式化验证了一种四支柱替代架构：**以 3B–15B 紧凑稠密循环核心承载纯推理算子，将百科知识卸载至驻留 DRAM/NVMe 的千万槽位可微乘积键外部记忆库，并在 5x–10x 动态压缩的连续概念潜空间中按需分配自适应思考步数。**

---

## 全局架构拓扑

```mermaid
flowchart TB
    subgraph InputLayer["支柱 C-1：因果局部编码与熵引导动态分块"]
        X["输入 Token / Byte 流 x_{1:T}"] --> LocEnc["轻量因果局部编码器 E_loc"]
        LocEnc --> Surp["局部惊奇度 / 条件熵估计器 I_t, H_t"]
        LocEnc --> Pool["因果边界掩码概念池化"]
        Surp -->|"尖峰触发闭合边界 b_t ∈ {0,1}"| Pool
    end

    subgraph CoreLayer["支柱 B & A：共享权重潜空间循环核心 + 外部可微记忆库"]
        Pool -->|"概念序列 Z_{1:C} (5x-10x 时间压缩)"| LoopCore["共享权重循环 Transformer 核 F_θ (3B-15B)"]
        LoopCore <-->|"自适应停机门 Ponder Gate (1-2 步 vs 10-30 步)"| LoopCore
        LoopCore -->|"子空间笛卡尔积查询 q^(1), q^(2)"| PKM["Product-Key 索引层 (常驻 HBM, O(√N))"]
        PKM <-->|"Top-k 稀疏槽位异步预取 / 热缓存"| ExtBank[("千万槽位外部 KV 记忆库 V (驻留 DDR5 DRAM / NVMe)")]
    end

    subgraph WorldLayer["支柱 C-2 & D：潜世界状态预测与防坍缩正则"]
        LoopCore --> CFM["JEPA 潜轨迹预测 / 条件流匹配头 v_ψ"]
        Pool -.->|"动量更新 stop-grad"| EMATarget["EMA 目标概念编码器 + VICReg 协方差正则"]
        CFM -.->|"流匹配速度场损失 L_CFM"| EMATarget
    end

    subgraph OutputLayer["支柱 C-3：细粒度符号残差局部解码"]
        CFM -->|"因果对齐概念预测 Ẑ_{m(t)+1}"| SymDec["轻量局部自回归解码器 D_loc"]
        LocEnc ===>|"滑窗符号残差跳连通路 (精确代码/公式/标识符无损直通)"| SymDec
        SymDec --> Y["输出下一 Token 分布 p(x_{t+1} | x_{≤t})"]
    end
```

---

## 核心设计指标对比（15B DMLC vs 671B–2.8T 稀疏 MoE）

| 维度 | 671B 稀疏 MoE (37B 激活) | 2.0T 稀疏 MoE (110B 激活) | **DMLC-15B + 64M 外部槽位** | 结构性收益来源 |
| :--- | :--- | :--- | :--- | :--- |
| **常驻 HBM 模型权重 (FP8/BF16)** | ~671 GB (FP8) | ~2,000 GB (FP8) | **16.5 GB (FP8) / 31 GB (BF16)** | 百科知识从稠密/专家 FFN 卸载至 DDR5 DRAM / NVMe |
| **外部知识库容量** | 0（混杂于专家 FFN） | 0（混杂于专家 FFN） | **6.71×10⁷ 槽位 (~68.7 GB INT8 DRAM)** | $O(\sqrt{N})$ Product-Key 检索 + PCIe/CXL 异步预取 |
| **推理节点最低配置** | 8×H800/H100 (80GB) | 32×H100 / 16×B200 | **单卡 24GB–48GB GPU + 128GB 主机内存** | 消除跨节点 EP All-to-All 通信墙 |
| **等效逻辑计算深度** | 固定 61 层（需靠明文 CoT 展平深度） | 固定 96–128 层 | **物理 8 层 × 循环 1–30 步（等效 8–240 层）** | 连续高维潜空间迭代，免除每步词表 Softmax 信息截断 |
| **主干序列时间步压缩比** | 1.0×（逐 Token 等算力） | 1.0×（逐 Token 等算力） | **5.0×–10.0×（熵尖峰自适应分块）** | 可预测跨度合并为单一概念步，高熵分叉点精细切分 |
| **32K 上下文全局 KV-Cache** | ~4.5–18 GB (MLA/GQA) | ~16–48 GB | **~0.35 GB 全局概念 KV + 固定 256-token 局部环存** | 全局注意力仅作用于概念块序列 $C \approx T/\rho$ |

---

## 技术设计专著目录（`docs/`）

完整的数学推导、张量维度契约、梯度路由证明与硬件 Roofline 定量建模按章节组织于 [`docs/`](docs/) 目录：

1. **[`docs/00-architecture-overview.md`](docs/00-architecture-overview.md)** — 问题定义与全局架构契约：剖析万亿 MoE 的四重物理效率缺陷，定义 DMLC 全链路张量形状、因果对齐不变量与联合训练目标函数。
2. **[`docs/01-pillar-a-decoupled-memory.md`](docs/01-pillar-a-decoupled-memory.md)** — 支柱 A：静态知识与推理核心的彻底解耦。涵盖 3B–15B 纯算子核心边界、Product-Key 千万槽位 $O(\sqrt{N})$ 可微检索、DRAM/NVMe 三级存储异步预取流水线，以及**反事实实体/事实置换预训练（Counterfactual Permutation）**迫使稠密权重放弃死记硬背的信息论证明。
3. **[`docs/02-pillar-b-recurrent-latent-reasoning.md`](docs/02-pillar-b-recurrent-latent-reasoning.md)** — 支柱 B：权重共享循环深度与连续潜空间推理。推导步条件化 AdaLN-Zero 循环核、几何风险率（Geometric Hazard）自适应停机门、连续潜空间叠加态相对于离散 CoT 瓶颈（$\log_2|V|$ 比特截断）的信道容量优势，以及渐进式 CoT-to-Latent 课程蒸馏与带单步算力惩罚的强化学习方程。
4. **[`docs/03-pillar-c-dynamic-concept-chunking.md`](docs/03-pillar-c-dynamic-concept-chunking.md)** — 支柱 C：熵引导动态概念分块与潜世界状态预测。严格证明基于预测熵/惊奇度的零未来泄漏因果分块定理，推导概念流形上的 JEPA 目标对齐与条件流匹配（Conditional Flow Matching）速度场回归，以及保障代码、数学公式精确无损的滑窗符号残差跳连解码器。
5. **[`docs/04-pillar-d-stability-roofline-roadmap.md`](docs/04-pillar-d-stability-roofline-roadmap.md)** — 支柱 D：训练稳定性、防坍缩机制、硬件 Roofline 分析与分阶段消融路线图。解决离散检索+可变循环+动态边界下的信用分配与梯度爆炸，给出 VICReg + EMA + 变分瓶颈联合防坍缩方案，提供与 671B–2.8T MoE 的逐项算力/带宽/能耗定量核算表，以及从 1B 验证到 15B+64M 槽位全尺寸落地的四阶段可证伪实验路线图。

---

## PyTorch 参考原型结构（`src/dmlc/`）

本仓库在 [`src/dmlc/`](src/dmlc/) 下提供了纯 PyTorch、模块化、零外部重依赖且端到端可微的参考实现：

- [`src/dmlc/memory.py`](src/dmlc/memory.py)：`ProductKeyExternalMemory` —— 实现双子空间笛卡尔积 $O(\sqrt{N})$ 检索、Top-$k$ 稀疏可微聚合、以及无需重训练稠密权重的动态事实槽位热替换（Hot-Swap / Dynamic Slot Override）接口。
- [`src/dmlc/recurrent_core.py`](src/dmlc/recurrent_core.py)：`LoopedReasoningCore` —— 实现输入锚定（Input-Injected）共享权重 Transformer 循环层、步条件化 AdaLN-Zero 调制、几何生存率自适应停机门（Ponder Gate）与推理期阈值早退机制。
- [`src/dmlc/concept_chunker.py`](src/dmlc/concept_chunker.py)：`EntropyDynamicChunker`、`LatentWorldPredictor` 与 `SymbolicResidualDecoder` —— 实现零因果泄漏的动态概念分块、JEPA + 条件流匹配潜状态预测，以及带局部滑窗因果注意力的细粒度符号残差解码器。
- [`src/dmlc/losses.py`](src/dmlc/losses.py)：`CounterfactualFactPerturber`、`VICRegLoss`、`PonderKLRegularizer` 与 `DMLCCompositeLoss` —— 实现反事实实体置换一致性训练辅助器与防表征坍缩联合损失。
- [`src/dmlc/model.py`](src/dmlc/model.py)：`BeyondMoEModel` —— 端到端整合四大支柱、EMA 动量目标网络更新与推理诊断指标输出。
- [`tests/test_architecture.py`](tests/test_architecture.py)：完整的单元测试与端到端反向传播梯度流验证套件（含动态记忆热插拔测试、自适应思考步数测试、严格零未来泄漏因果性断言、VICReg 坍缩敏感性测试及全参数梯度非零有限性检查）。

---

## 快速运行与验证

环境要求：Python ≥ 3.9，PyTorch ≥ 2.0，`pytest`（可选，用于运行测试套件）。

```bash
# 1. 运行完整单元测试与端到端前向/反向梯度流验证
PYTHONPATH=src python3 -m pytest -v

# 2. 运行端到端原型演示脚本（打印压缩比、自适应循环步数、外部记忆热替换效应与各分项损失梯度范数）
PYTHONPATH=src python3 -m dmlc
```

---

## License

MIT License
