# 第 0 章：万亿参数稀疏 MoE 的结构性困境与 DMLC 全局架构契约

## 1. 为什么 1T–2.8T 稀疏 MoE 正在逼近工程与热力学收益递减区

过去三年里，大语言模型的主流扩展路径从稠密参数堆叠转向了细粒度稀疏混合专家（Fine-Grained Sparse MoE）：从 8×7B 到 671B（37B 激活），再到 1.8T–2.8T 级别。客观而言，MoE 成功将单 Token 前向乘加运算量（FLOPs）与总参数量解耦，但在系统架构层面，它并未触及标准自回归 Transformer 的四个根本病灶，反而将代价转移到了存储容量与互联带宽上：

1. **知识记忆与逻辑推理算子混杂在同质 FFN 权重中**
   Transformer 中约三分之二的参数位于前馈网络（FFN）。大量机制可解释性研究（如将双层 MLP 视作隐式键值记忆库 $m(x) = \sum_i \sigma(x \cdot k_i) v_i$）表明，万亿参数 MoE 中大量专家容量被用于静态存储长尾事实（例如冷门地理参数、历史人物生卒年、罕见 API 签名）。为了保留这些低频静态关联，推理集群不得不把数百 GB 至数 TB 的权重矩阵常驻在单价最高、容量受限的 HBM3e 显存内；且一旦事实发生变更，难以在不重训练稠密/专家权重的前提下隔离更新单一知识槽位。
2. **跨节点专家并行（EP）的 All-to-All 通信墙与负载倾斜**
   当总参数达到 1T–2.8T 时，即便采用 FP8 量化，单实例权重也需占用 1–2.8 TB HBM，强制跨越 16–32 张高端 GPU 部署。在 Decode 阶段，每个自回归步都必须执行跨卡/跨节点 All-to-All Dispatch 与 Combine。在小批量低延迟服务场景下，专家矩阵退化为极低算术强度（Arithmetic Intensity $< 10$ FLOPs/Byte）的访存受限算子，同时尾延迟易受热门专家节点拥塞影响。
3. **固定浅层前向计算与离散明文思维链（Plaintext CoT）的信道截断**
   无论是输出显而易见的闭合括号 `)`，还是推导多步非交换代数证明，固定深度模型在单次前向传播中只能穿过固定层数（例如 61–128 层）的有向无环图。为了获得更高的有效逻辑深度，现有范式依赖强化学习拉长明文思维链。然而，每生成一个中间 CoT Token，高维连续隐藏态 $h_t \in \mathbb{R}^d$（携带 $d \times 16$ bit 连续几何姿态与多假设叠加态）就必须经过词表 Softmax 投影坍缩为单一离散符号（约 $\log_2 |V| \approx 17$ bit），再重新查表嵌入，同时使全局 KV-Cache 随中间铺垫 Token 线性膨胀。
4. **逐 Token 等步长自回归的时间轴冗余**
   自然语言、源代码与格式化数据中的信息密度在时间轴上高度非均匀。在 `import numpy as np` 或固定语法模板内部，轻量局部模型即可达到极低条件熵；但在函数签名命名、逻辑转折词、定理关键引理分支处，条件熵急剧飙升。逐 Token 等算力唤醒百亿级激活参数并追加全局 KV-Cache，导致大量主干算力消耗在低熵局部补全上。

---

## 2. 四支柱正交解耦设计原则

**DMLC（Decoupled Memory, Latent-Recurrence & Concept-Chunking）** 将原本耦合在同一组巨型 FFN + 自注意力堆栈中的三种异质职能——**百科事实存储**、**可变深度逻辑推演**、**多尺度序列建模**——沿物理存储层级与计算时间轴正交拆解：

- **支柱 A（空间解耦：推理核心 vs 外部键值记忆）**：将常驻 HBM 的稠密推理主干收敛在 **3.4B–15.0B** 规模，专注于语法组合、形式逻辑与间接寻址算子；将海量长尾事实剥离至驻留主机 DDR5 DRAM / NVMe 的 **6,710 万槽位可微乘积键外部记忆库（Product-Key External Memory）** 中，并配合独立实体槽位注册表、$O(\sqrt{N_{\text{mem}}})$ 子键寻址监督与反事实属性置换训练，显式激励主干通过外部槽位读取受控事实。
- **支柱 B（深度解耦：参数规模 vs 连续潜空间思考步数）**：主干采用**输入锚定（Input-Injected）的权重共享循环 Transformer 核**，配以步条件化 AdaLN-Zero 调制与**几何风险率自适应停机门（Geometric Hazard Ponder Gate）**。简单概念步 1 次循环即可停机早退；停机位置在后续循环步严格冻结隐状态并退出外部记忆查询打包；复杂推理步可在 $\mathbb{R}^d$ 内连续迭代至 $K_{\max}=30$ 步。
- **支柱 C（时间解耦：局部符号流 vs 宏观概念潜轨迹）**：前端轻量因果编码器在线估计局部预测熵与惊奇度，通过 STE 硬边界耦合门控实现 **5×–10× 序列时间压缩** 与 $O(B \cdot T \cdot d)$ 分段归约池化；中央主干仅在已闭合概念流形上执行 **JEPA / 条件流匹配（Conditional Flow Matching）** 预测；末端局部解码器通过 **$O(T \cdot W_{\text{sym}})$ 分块局部滑窗符号残差通路**直接读取高频符号特征，保障标识符、缩进与公式精确还原。
- **支柱 D（动力学保障：防坍缩、严格有效掩码护栏与硬件亲和性）**：通过 **EMA 动量目标编码器 + 严格有效掩码 VICReg 方差-协方差正则** 防止潜表征坍缩，并在所有正则项与外部记忆负载均衡中杜绝填充槽位（Padding）梯度污染。

---

## 3. 全链路数据流、张量维度契约与 `meta` 设备精确参数账本

设输入离散序列为 $x_{1:T} \in \{0, \dots, |V|-1\}^{B \times T}$。为消除参数规模与结构维度的歧义，本仓库同时定义两档可在 `torch.device("meta")` 上零内存精确复算的生产参考规格，以及默认单机快速测试原型规格：

1. **`DMLC-15B`（旗舰 16 层 `d_model=6144` 参考配置）**：对应第 4 章 Roofline 预算表中的 ~15.0B 稠密算子（含 ~1.29B Token 级局部编解码栈 + ~13.72B 概念级循环与世界预测栈）+ 68.72B 外部记忆值参数；
2. **`DMLC-3.4B`（紧凑 8 层 `d_model=4096` 参考配置）**：保持 $d=4096, L_{\text{core}}=8, K_{\max}=30, \text{FFN 倍率}=2.5$，其不含 PKM 的 `LoopedReasoningCore` 精确为 **2.40B**（`2,399,477,761`），全模型稠密算子精确为 **3.40B**（`3,396,392,964`）；
3. **`PyTorch 原型默认配置`**：`BeyondMoEConfig()` 开箱即用默认参数，与 `DMLCCompositeLoss()` 默认超参严格对齐。

### 3.1 三档配置结构超参与张量形状对照表

| 阶段 / 模块 | 数学符号 / 配置键 | 张量形状 (Batch $B$) | `DMLC-15B` 旗舰参考值 | `DMLC-3.4B` 紧凑参考值 | PyTorch 原型默认值 | 驻留存储层级 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 词表与序列长度 | $x_{1:T}$ (`vocab_size`) | $\mathbb{Z}_{|V|}^{B \times T}$ | $|V|=128256, T \le 131072$ | $|V|=128256, T \le 131072$ | $|V|=512, T=64$ | HBM |
| 局部因果编解码栈 | $u_{1:T}$ (`d_local`, `L_enc/dec`) | $\mathbb{R}^{B \times T \times d_{\text{loc}}}$ | $d_{\text{loc}}=2048, L=8/8, H_{\text{loc}}=16$ | $d_{\text{loc}}=1536, L=4/4, H_{\text{loc}}=12$ | $d_{\text{loc}}=128, L=2/2, H_{\text{loc}}=4$ | HBM |
| 符号残差滑窗半径 | $W_{\text{sym}}$ (`symbolic_window_size`) | 块局部掩码 $[W, 2W]$ | $W_{\text{sym}} = 256$ | $W_{\text{sym}} = 256$ | $W_{\text{sym}} = 24$ | HBM 环形缓存 |
| 动态分块边界约束 | $b_{1:T}$ (`min/max_chunk_len`, $\rho^*$) | $\{0, 1\}^{B \times T}$ | $L\in[2, 16], \rho^*=8.0$ | $L\in[2, 16], \rho^*=8.0$ | $L\in[2, 10], \rho^*=5.0$ | HBM |
| 已闭合概念潜序列 | $Z_{1:C}$ (`d_model`) | $\mathbb{R}^{B \times C \times d}$ | $d = 6144, C \approx T/8$ | $d = 4096, C \approx T/8$ | $d = 256, C \le T/2$ | HBM |
| 循环推理核结构 | $\mathcal{F}_\theta$ (`L_core`, `H`, `ffn_mult`) | 物理共享层组 | $L_{\text{core}}=16, H=48, \gamma_{\text{ffn}}=3.875$ | $L_{\text{core}}=8, H=32, \gamma_{\text{ffn}}=2.5$ | $L_{\text{core}}=2, H=4, \gamma_{\text{ffn}}=2.5$ | HBM |
| 循环步上限与先验 | $p^{(1:K)}_{1:C}$ (`max_loops`, $\bar{k}_p$) | $[0, 1]^{B \times C \times K_{\max}}$ | $K_{\max}=30, \bar{k}_p=3.0$ | $K_{\max}=30, \bar{k}_p=3.0$ | $K_{\max}=6, \bar{k}_p=2.8$ | HBM |
| PKM 子码本与路由 | $\mathcal{K}^{(1,2)}$ (`H_m`, `M`, `d_q`, $k_0, k$) | $\mathbb{R}^{H_m \times M \times (d_q/2)}$ | $H_m=4, M=8192, d_q=256, k_0=32, k=16$ | $H_m=4, M=8192, d_q=256, k_0=32, k=16$ | $H_m=2, M=64, d_q=64, k_0=12, k=6$ | HBM (~16 MB) |
| 外部记忆值表 | $\mathcal{V}$ (`N_mem = M^2`, `d_v`) | $\mathbb{R}^{N_{\text{mem}} \times d_v}$ | $N_{\text{mem}}=67,108,864, d_v=1024$ | $N_{\text{mem}}=67,108,864, d_v=1024$ | $N_{\text{mem}}=4,096, d_v=192$ | **CPU DRAM / NVMe** |
| 因果上采样概念态 | $\tilde{Z}^{\text{up}}_{1:T}$ | $\mathbb{R}^{B \times T \times d}$ | $\tilde{Z}^{\text{up}}_t = \hat{Z}_{m(t)+1}$ (含 $z_{\text{BOS}}$) | $\tilde{Z}^{\text{up}}_t = \hat{Z}_{m(t)+1}$ | $\tilde{Z}^{\text{up}}_t = \hat{Z}_{m(t)+1}$ | HBM |

### 3.2 `torch.device("meta")` 精确参数分项复核表（`[原型实测]`）

直接实例化 `with torch.device("meta"): BeyondMoEModel(cfg)` 可精确核对两档参考配置的逐模块可训练参数量：

| 子模块层级 | `DMLC-15B` (`16L, d=6144, ffn=3.875`) | `DMLC-3.4B` (`8L, d=4096, ffn=2.5`) | 计算角色与调用频度说明 |
| :--- | ---: | ---: | :--- |
| `local_encoder` + `chunker` + `symbolic_decoder` | `1,287,335,938` (**1.29B**) | `745,232,386` (**0.75B**) | Token 级前端分块与末端滑窗残差解码（每 Token 执行 1 次） |
| `reasoning_core`（不含 PKM 总计） | `13,175,107,585` (**13.18B**) | `2,399,477,761` (**2.40B**) | 概念级共享循环核心总参数 |
| ├─ `reasoning_core.layers`（共享 Transformer 层堆栈） | `9,437,184,000` (**9.44B**) | `1,543,503,872` (**1.54B**) | **按活跃概念循环步执行矩阵乘**的核心算子栈 |
| ├─ `reasoning_core.step_mlp`（AdaLN-Zero 步调制器） | `3,699,978,240` (**3.70B**) | `839,065,600` (**0.84B**) | 仅作用于一维步嵌入 $e_k$（每循环步执行 1 次，与 $B, C$ 无关） |
| └─ `input_inj` + `step_embed` + `out_norm` + `halt_head` | `37,945,345` (**0.04B**) | `16,908,289` (**0.02B**) | 输入锚定投影与几何停机门 |
| `external_memory` 稠密路由投影与子码本（不含值表） | `20,971,521` (**0.02B**) | `16,777,217` (**0.02B**) | 仅对未停机活跃概念执行 $O(\sqrt{N_{\text{mem}}})$ 检索 |
| `world_predictor`（确定性预测头 + OT-CFM 速度场头） | `528,519,168` (**0.53B**) | `234,905,600` (**0.23B**) | 每个已闭合概念收敛后执行 1 次（CFM 头仅训练/采样时调用） |
| **常驻 HBM 稠密算子总计 (`dense_operator_params`)** | **`15,011,934,212` (15.01B)** | **`3,396,392,964` (3.40B)** | 四大稠密子模块精确加和，推理期常驻 GPU HBM |
| **主机卸载外部记忆值表 (`external_memory_value_params`)** | **`68,719,476,736` (68.72B)** | **`68,719,476,736` (68.72B)** | $8192^2 \times 1024$ 槽位，常驻主机 CPU DRAM |
| 训练期 Stop-Grad EMA 缓冲 (`ema_target_buffer_params`) | `321,513,473` (0.32B) | `219,071,489` (0.22B) | 仅预训练期用于构造防坍缩目标，推理部署期完全移除 |

---

## 4. 严格因果对齐不变量（Zero-Leakage Causal Invariant）

在动态分块与多尺度层级模型中，必须严防**跨块边界的未来信息泄漏（Future Token Leakage）**：若第 $c$ 个概念块汇总了区间 $[s_c, e_c]$ 内的所有 Token，而解码器在位置 $t \in [s_c, e_c)$ 预测 $x_{t+1}$ 时读取了包含 $x_{e_c}$ 信息的 $Z_c$，模型在训练期就会退化为偷看未来的平凡映射，而在自回归推理期崩溃。

DMLC 全链路强制执行如下**严格因果对齐定理**（证明见第 3 章，并在 `tests/test_architecture.py` 中通过前向未来扰动与反向梯度零泄漏断言严格检验）：

1. **因果边界判定**：位置 $t$ 的块闭合指示器 $b_t \in \{0, 1\}$ 仅由局部因果状态 $u_{\le t}$ 导出的预测熵 $H(X_{t+1} \mid x_{\le t})$ 与已观测惊奇度 $I(x_t \mid x_{<t})$ 递推决定，满足 $\frac{\partial b_t}{\partial x_{t'}} \equiv 0 \quad (\forall t' > t)$。
2. **已闭合块计数与未闭合尾部处理**：令 $m(t) = \sum_{\tau=1}^{t} b_\tau$ 表示截至位置 $t$（含 $t$）**已经闭合完成**的概念块总数：
   - 当 $m(t) = 0$（序列起始、首个块尚未闭合，包括全序列 $T < L_{\min}$ 导致 $C=0$ 的边界情形）时，解码器仅使用可学习全局起始概念向量 $\hat{Z}_1 \equiv z_{\text{BOS}}$ 配合局部滑窗残差通路 $u_{\max(1, t-W_{\text{sym}}+1):t}$ 预测 $x_{t+1}$；此时主干活跃概念数为 $0$，所有概念级正则项与外部记忆查询均精确跳过且返回可微零值，绝不对填充位做无效计算或梯度更新。
   - 当 $m(t) = c \ge 1$ 时，前 $c$ 个闭合块的右端点满足 $e_1 < e_2 < \dots < e_c \le t$，汇总向量 $Z_{1:c}$ 仅依赖 $x_{1:e_c} \subseteq x_{1:t}$；序列末尾尚未闭合的尾部余量 Token（`tail_len` $= T - e_C$）统一绑定最后一个已闭合概念导出的预测态 $\hat{Z}_{C+1}$ 与局部滑窗特征。
3. **停机状态冻结因果一致性**：在中央循环核内部，一旦前序概念 $c' < c$ 在第 $N_{c'}$ 步满足停机条件，其隐状态在后续所有循环步 $k > N_{c'}$ 严格冻结不变。因此无论后续概念 $c$ 思考多少步、也无论运行在全序列并行模式还是逐概念增量缓存模式下，位置 $c$ 注意力读取到的历史概念表示严格一致（前向最大绝对偏差为 $0$）。

---

## 5. 端到端联合优化目标概览

DMLC 的总训练目标由精确符号生成项、STE 硬边界耦合局部熵与压缩控制项、反事实寻址与改答监督项、潜世界流匹配项、自适应思考步数正则项与有效掩码防坍缩项组成：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{AR}} + \lambda_{\text{loc}}\mathcal{L}_{\text{surp}} + \lambda_{\text{CF}}\mathcal{L}_{\text{CF}} + \lambda_{\text{CFM}}\mathcal{L}_{\text{CFM}} + \lambda_{\text{ponder}}\mathcal{L}_{\text{ponder}} + \lambda_{\text{vic}}\mathcal{L}_{\text{VICReg}} + \lambda_{\text{bal}}\mathcal{L}_{\text{bal}}$$

其中：
- $\mathcal{L}_{\text{AR}} = -\frac{1}{T-1}\sum_{t=1}^{T-1} \log p_\theta(x_{t+1} \mid \tilde{Z}^{\text{up}}_t, u_{\max(1, t-W_{\text{sym}}+1):t})$ 为精确符号生成交叉熵（当 $T \le 1$ 时安全返回可微零值）；
- $\mathcal{L}_{\text{surp}}$ 同时训练前端在线条件熵估计器 $\hat{p}_{\text{loc}}(x_{t+1} \mid u_t)$，并通过**直通硬边界发射率** $\hat{b}_t = b_t + \pi_t - \operatorname{sg}(\pi_t)$ 施加比率约束 $(\frac{1}{BT}\sum_{b,t}\hat{b}_{b,t} - 1/\rho^*)^2$，杜绝软概率达标而硬边界全部退化至 $L_{\max}$ 的失配现象（第 3 章）；
- $\mathcal{L}_{\text{CF}}$ 包含反事实序列交叉熵、针对独立实体槽位 $\phi(e, r)$ 的 **$O(\sqrt{N_{\text{mem}}})$ 子键分解寻址交叉熵**，以及**Top-1 目标改答翻转边际 + 对数几率定向偏移损失**（第 1 章）；
- $\mathcal{L}_{\text{CFM}}$、$\mathcal{L}_{\text{ponder}}$、$\mathcal{L}_{\text{VICReg}}$ 与 $\mathcal{L}_{\text{bal}}$ 均严格过滤有效概念掩码 `concept_valid_mask`，在有效概念数为 $0$（或协方差样本数 $< 2$）时精确返回可微零张量，绝不回退到填充行（第 2、3、4 章）。
