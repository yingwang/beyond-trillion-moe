# 第 1 章（支柱 A）：静态知识与推理核心的彻底解耦

## 1. 设计目标与职责边界划分

在传统稠密或稀疏 MoE 模型中，参数矩阵同时承担两类性质截然不同的计算任务：
1. **高频通用推理算子（Procedural & Relational Operators）**：句法解析、指代消解、布尔与一阶谓词推演、代数变换、代码控制流追踪、以及“从给定槽位取值并代入模板”的间接寻址能力。这类能力具有较强的代数复合性（Compositionality），所需参数自由度相对紧凑（3.4B–15.0B 稠密算子即可承载丰富的结构化推理电路）。
2. **低频非结构化静态事实（Declarative Encyclopedic Facts）**：实体属性对 $(e, r, a)$、专有名词拼写、长尾 API 参数默认值、历史事件精确日期。这类信息缺乏可压缩的代数规律，若完全编码进静态权重，其存储容量受限于参数矩阵的信息论上界（约 1.5–2 bits/parameter）。

支柱 A 的设计准则是：**将常驻 GPU HBM 的稠密推理主干收敛在 3.4B–15.0B 规模，同时外挂一个拥有 $N_{\text{mem}} \in [10^7, 10^8]$ 独立槽位的可微乘积键外部键值记忆库（Product-Key External KV Memory）**，将其庞大的值矩阵 $\mathcal{V}$ 钉死在主机 DDR5 DRAM（及 NVMe 二级底表）中，并通过**独立实体寻址监督 + 反事实属性置换训练**显式建立从实体查询到外部槽位读取再到目标输出的因果通路。

```mermaid
flowchart LR
    subgraph HBM["GPU HBM3e (常驻稠密算子区: 15.01 GB FP8 / 30.02 GB BF16)"]
        H["活跃未停机概念隐状态 z_act ∈ R^{N_act×d}"] --> QProj["查询投影 + LayerNorm/BN W_q"]
        QProj --> Q1["子查询 q^(1) ∈ R^{d_q/2}"]
        QProj --> Q2["子查询 q^(2) ∈ R^{d_q/2}"]
        Q1 --> K1["子码本 K^(1) ∈ R^{M×d_q/2} (M=8192)"]
        Q2 --> K2["子码本 K^(2) ∈ R^{M×d_q/2} (M=8192)"]
        K1 -->|"Top-k0 (强制 k0 ≥ min(k, M))"| Grid["精确笛卡尔网格 k0×k0 → Top-k 索引 idx"]
        K2 -->|"Top-k0 (强制 k0 ≥ min(k, M))"| Grid
        AddrLoss["O(√N) 子键分解寻址监督 L_addr\n(未命中槽位仍建立可微寻址通路)"] -.-> K1
        AddrLoss -.-> K2
        HotCache["设备侧聚簇缓冲 / 可选 L1 热槽缓存"] --> Agg["可微稀疏加权聚合 Σ w_r V[idx_r]"]
        Grid --> HotCache
        Agg --> OutProj["门控残差写回 z + tanh(α)·W_o m"]
    end

    subgraph HostMem["Host CPU DDR5 DRAM (_apply 钉死防迁移 + sparse=True 行稀疏梯度)"]
        DRAM[("外部值表 V ∈ R^{N_mem × d_v}\nN_mem = M² = 6.71×10⁷ 槽位\n推理 INT8: 68.85 GB | 训练 BF16: 137.44 GB")]
        Reg["独立实体槽位注册表 EntitySlotRegistry\nφ(e, r) = (i*, j*) 独立于当前检索结果"] --> DRAM
    end

    Grid -.->|"仅拉取活跃唯一槽位 / 反传仅生成 COO 行稀疏梯度"| DRAM
    DRAM -.->|"微秒级批量 Gather + 动态槽位热替换"| HotCache
```

---

## 2. 千万槽位 $O(\sqrt{N_{\text{mem}}})$ 乘积键可微检索与精确 Top-$k$ 完备性条件

若直接对 $N_{\text{mem}} = 6.71 \times 10^7$ 个维度为 $d_q = 256$ 的键向量做全表内积检索，每次查询需 $1.7 \times 10^{10}$ 次乘加运算并扫描 34 GB 键矩阵。多头乘积空间分解（Multi-Head Product-Key Decomposition）将每次活跃查询的复杂度严格降至 $O(\sqrt{N_{\text{mem}}} d_q + k_0^2)$。

### 2.1 双子空间笛卡尔积索引构造

令总槽位数 $N_{\text{mem}} = M^2$（取 $M = 8192$，则 $N_{\text{mem}} = 8192^2 = 67,108,864$）。对于第 $h \in \{1, \dots, H_m\}$ 个记忆检索头，仅针对当前循环步**有效且未停机的活跃概念向量** $z \in \mathbb{R}^d$（填充槽位与已停机槽位严格排除在查询与负载均衡统计之外；若有效概念数为 $0$ 则直接跳过检索并返回可微零损失）生成归一化查询向量，并均分为两个子查询：

$$q^{(h)} = \operatorname{Norm}\big(W_q^{(h)} z\big) \in \mathbb{R}^{d_q}, \quad q^{(h)} = \big[q^{(h,1)} \;;\; q^{(h,2)}\big], \quad q^{(h,1)}, q^{(h,2)} \in \mathbb{R}^{d_q / 2}$$

每个头维护两组子键码本 $\mathcal{K}^{(h,1)}, \mathcal{K}^{(h,2)} \in \mathbb{R}^{M \times (d_q / 2)}$。任意全局槽位 $n \in \{0, \dots, M^2 - 1\}$ 对应唯一二维坐标 $(i, j) = (\lfloor n / M \rfloor, \; n \bmod M)$，组合键内积满足可加分解：

$$s^{(h)}_{i,j} = \big\langle q^{(h)}, k_{i,j}^{(h)} \big\rangle = \underbrace{\big\langle q^{(h,1)}, \mathcal{K}_i^{(h,1)} \big\rangle}_{s^{(h,1)}_i} + \underbrace{\big\langle q^{(h,2)}, \mathcal{K}_j^{(h,2)} \big\rangle}_{s^{(h,2)}_j}$$

### 2.2 两阶段精确 Top-$k$ 完备性定理与参数校验

1. **子码本粗筛**：分别在两个大小为 $M$ 的子码本上独立取前 $k_0$ 个最高分索引：
   $$\mathcal{I}_1 = \operatorname{TopK}_{k_0}\!\big(s^{(h,1)}\big), \qquad \mathcal{I}_2 = \operatorname{TopK}_{k_0}\!\big(s^{(h,2)}\big)$$
2. **精确性充要边界条件（`k_0 >= min(k, M)`）与并列消解约定**：
   - **定理**：若且唯若 $k_0 \ge \min(k, M)$ 时，对任意实数子分数向量 $s^{(1)}, s^{(2)} \in \mathbb{R}^M$，全局精确前 $k$ 大和分数多重集 $\operatorname{TopK}_k\{s^{(1)}_i + s^{(2)}_j \mid 0 \le i, j < M\}$ 及至少一组最优前 $k$ 槽位解 **必然完全落在笛卡尔网格 $\mathcal{I}_1 \times \mathcal{I}_2$ 之内**（证明：若某全局前 $k$ 最优分数对应的 $(i^*, j^*)$ 满足 $i^* \notin \mathcal{I}_1$，则 $\mathcal{I}_1$ 中 $k_0$ 个元素的子分数均 $\ge s^{(1)}_{i^*}$；若严格大于则产生 $\ge k_0 \ge k$ 个严格更高总分矛盾，若在截断边界处相等则可在 $\mathcal{I}_1 \times \mathcal{I}_2$ 内替换出同分最优槽位）。进一步地，**当子码本第 $k_0$ 名与全局第 $k$ 名截断边界处无分数并列（或两阶段粗筛与全表 $M^2$ 采用兼容的字典序并列消解规则）时**，返回的 Top-$k$ 索引集合与全表 $\operatorname{arg\,top-}k$ 严格一致（注：若存在截断并列，如 $M=2, k=k_0=1, s^{(1)}=s^{(2)}=[0,0]$ 时 4 个槽位同为满分 $0$，$1\times 1$ 网格包含合法最优解但无法覆盖任意不兼容并列顺序选出的网格外同分索引）。
   - **反例警示**：一旦违背该条件（例如 $M=3, k_0=2, k=3$，令 $s^{(1)}=[3,2,1], s^{(2)}=[4,0,-1]$），全局精确前 3 槽位为索引 `[0, 3, 6]`（得分 `7, 6, 5`），而 $2 \times 2$ 截断网格仅覆盖 `{0,1} × {0,1}`，会漏掉槽位 `6 = (2, 0)` 并错误返回 `[0, 3, 1]`（得分 `7, 6, 3`）。
   - **代码强制校验**：`ProductKeyExternalMemory` 默认强制断言 `top_k0 >= min(top_k, sub_codebook_size)`，违反时立即抛出 `ValueError`（仅在用户显式指定 `approximate_topk=True` 时允许近似网格搜索）。
3. **温度缩放稀疏读取与门控写回**：
   $$w_r^{(h)} = \frac{\exp\!\big((s^{(h,1)}_{i_r} + s^{(h,2)}_{j_r}) / (\tau \sqrt{d_q})\big)}{\sum_{r'=1}^k \exp\!\big((s^{(h,1)}_{i_{r'}} + s^{(h,2)}_{j_{r'}}) / (\tau \sqrt{d_q})\big)}, \qquad m^{(h)} = \sum_{r=1}^k w_r^{(h)} \, \mathcal{V}\big[\text{idx}_r\big]$$
   $$z \leftarrow z + \tanh(\alpha_{\text{mem}}) \cdot W_o \Big(\frac{1}{H_m}\sum_{h=1}^{H_m} m^{(h)}\Big)$$

子键码本总大小在 $H_m=4, M=8192, d_q=256$（BF16）下仅为 $2 \times 4 \times 8192 \times 128 \times 2\text{ B} = 16.78\text{ MB}$（`[原型实测]`），可完整常驻 GPU HBM / L2；单活跃概念步双子码本内积为 $2 \times 4 \times 8192 \times 128 = 8,388,608\text{ MACs} \approx \mathbf{16.78\text{ MFLOPs}}$（`16,777,216 FLOPs`，按全书统一 $1\text{ MAC} = 2\text{ FLOPs}$ 口径，`[理论推算]`；计入查询与输出投影的完整 PKM 分项见第 4 章）。

---

## 3. 主机内存常驻机制、训练 vs 推理内存分项账本与异步预取边界

### 3.1 防止 `.to(device)` 误迁移与行稀疏梯度实现（`[原型实测]`）

在标准 PyTorch `nn.Module` 中，简单在初始化时将 `nn.Embedding` 创建在 `cpu` 上并不能实现真正的主机卸载：一旦外层调用 `model.to("cuda")` 或 `model.to("meta")`，默认 `Module._apply` 会把数千万槽位的值表一并搬进 GPU HBM 导致显存瞬间溢出；同时默认反向传播会分配形状为 $[N_{\text{mem}}, d_v]$ 的稠密梯度张量。`src/dmlc/memory.py` 通过两项机制彻底解决该问题：

1. **重写 `_apply` 钉死主机存储**：当 `offload_values_to_cpu=True` 时，`ProductKeyExternalMemory._apply` 将父级递归设备/精度变换仅应用于查询投影、输出投影与子键码本，强制保持 `value_bank` 驻留在 `cpu` 上（对 `value_bank` 仅透传纯浮点精度转换而不改变其 `cpu` 设备归属），仅将当前批次活跃检索命中的稀疏行复制到加速器侧参与加权聚合。
2. **行稀疏梯度（`sparse=True`）与稠密/稀疏参数分离**：开启 `mem_sparse=True` 时，`value_bank` 使用 `nn.Embedding(..., sparse=True)`，反向传播仅针对本步实际读取的槽位索引生成 `torch.sparse_coo` 行稀疏梯度，内存复杂度从 $O(N_{\text{mem}} d_v)$ 降至 $O(N_{\text{active}} H_m k \cdot d_v)$。`BeyondMoEModel.dense_parameters()` 将稠密算子参数与 `value_bank.weight` 分离，支持稠密算子使用标准 `AdamW`，而外部值表通过 `step_sparse_value_bank()` 或 `torch.optim.SparseAdam` 在主机 CPU 上原地稀疏更新。

### 3.2 外部记忆库（$N_{\text{mem}} = 8192^2 = 67,108,864, \; d_v = 1024$）推理与训练内存独立核算表

| 运行模式与张量分项 | 数据格式 / 稀疏形态 | 精确字节数 (GiB / 十进制 GB) | 驻留位置 | 证据等级与说明 |
| :--- | :--- | :--- | :---: | :--- |
| **量化推理模式：外部值表 $\mathcal{V}$** | INT8 权重 + 每槽位 FP16 缩放因子 | **64.125 GiB (68.85 GB)** | 主机 DDR5 DRAM | `[理论推算]`：$6.71\times 10^7 \times (1024 + 2)$ Bytes，单机 128GB 内存可容纳 |
| **预训练模式：外部值表主权重 $\mathcal{V}$** | BF16 / FP16 工作表（或 FP32 主表） | **128.00 GiB (137.44 GB)**（FP32: **274.88 GB**） | 主机 DDR5 DRAM | `[理论推算]`：训练期需 256GB–512GB 主机内存服务器（非 128GB 推理机） |
| **预训练模式：单步反向梯度 $\nabla_{\mathcal{V}}\mathcal{L}$** | `sparse=True` 行稀疏 COO 梯度 | **~16–64 MB / 步**（若用稠密梯度则需 **137.44 GB**） | 主机 DDR5 DRAM | `[原型实测]` 机制 + `[理论推算]` 容量（按每步 $10^4$ 活跃查询 $\times 64$ 槽位计） |
| **预训练模式：主机稀疏优化器状态** | Row-wise Adagrad (1 状态) / SparseAdam (2 状态) | **137.44 GB** (Row-wise FP16/FP32 均方) 或 **274.88 GB** | 主机 DDR5 DRAM / NVMe | `[理论推算]`：仅对当前批次非零梯度行 `coalesce()` 后原地更新 |

### 3.3 跨 PCIe 异步预取与缓存命中率的可检验假设边界

- **带宽与延迟核算（`[理论推算]`）**：外部记忆查询仅在 $5\times\text{--}10\times$ 压缩后的活跃概念步触发。单活跃概念步在 $H_m=4, k=16$（INT8/BF16）下最多读取 $64\text{--}128\text{ KB}$ 有效载荷；在 PCIe Gen5 $\times 16$（单向峰值 64 GB/s）链路上纯传输时间约 $1\text{--}2\;\mu\text{s}$，配合跨层前瞻预取（Lookahead Prefetching）可与稠密层计算重叠。
- **L1 热槽位缓存命中率假设（`[设计目标 / 待实测假设]`）**：若在 GPU HBM 中划出 1 GB 作为 L1 LRU/LFU 热槽缓存（约容纳 $5\times 10^5\text{--}10^6$ 个槽位），在实体访问服从幂律指数 $\alpha_{\text{Zipf}} \in [1.05, 1.20]$ 的自然语言负载下，解析积分给出的稳态缓存命中率预期区间为 **70%–85%**。**证据边界声明**：本仓库当前仅提供架构原型，尚未附带真实大规模语料检索轨迹的缓存命中率实测日志；该指标须在阶段 2（见第 4 章）通过在 Wikipedia + FineWeb 真实查询流上记录冷启动后每百万次查询的 `L1_hits / memory_query_count` 实测检验。

---

## 4. 反事实属性置换训练、信息论前提边界与子键寻址监督

仅仅外挂大容量键值表**并不会自动阻止稠密主干在内部 FFN 中记忆高频事实**。支柱 A 通过**独立实体槽位注册 + 子键分解寻址监督 + 反事实属性置换**协同训练外部读取通路，同时严格界定其信息论保证的适用前提与推论边界。

### 4.1 信息论条件熵命题及其精确前提与逻辑边界

**命题 1.1（反事实槽位依赖性与可识别前提命题）**：设某同质实体类型对应的候选属性池为 $\mathcal{A}_\tau$（基数 $|\mathcal{A}_\tau| = S \ge 2$），模型全部静态参数为 $\theta_{\text{dense}}$。考虑以下充分前提条件：
1. **属性边缘均衡性**：目标实体 $e$ 的反事实属性 $A_{\text{cf}}(e)$ 在 $\mathcal{A}_\tau$ 上服从均匀边缘分布 $\operatorname{Unif}(\mathcal{A}_\tau)$；
2. **上下文前缀非泄漏性**：输入前缀 $x_{\le t}$ 仅包含查询实体与关系 $(e, r)$，不包含任何在读取动态外部表 $\mathcal{V}^{(\pi)}$ 前即可缩小 $A_{\text{cf}}(e)$ 候选集的信息（即 $A_{\text{cf}}(e) \perp (x_{\le t}, \theta_{\text{dense}})$）；
3. **跨实体独立无冗余单槽写入与有界读取**：不同实体的反事实属性相互独立抽取（$A_{\text{cf}}(e) \perp \{A_{\text{cf}}(e')\}_{e' \ne e}$，或在 $|\mathcal{E}_\tau| = S \gg k$ 的大池置换下每次检索仅允许读取至多 $k \ll S$ 个槽位以排除读齐其余 $S-1$ 个实体做排除法），且 $A_{\text{cf}}(e)$ 仅写入唯一注册槽位 $\phi(e, r)$（无跨槽位副本旁路）；
4. **值编码条件可解码性（单射性）**：给定 $(x_{\le t}, \theta_{\text{dense}})$，值编码映射 $a \mapsto \mathcal{V}^{(\pi)}[\phi(e, r)]$ 在 $\mathcal{A}_\tau$ 上单射可区分（不存在两个不同属性映射到混淆值向量的退化编码）。

则有两项分层结论成立：
- **无动态信息读取的交叉熵下界（仅需前提 1–2）**：在仅给定 $(x_{\le t}, \theta_{\text{dense}})$（或所读槽位集合 $\mathcal{R}$ 与 $A_{\text{cf}}(e)$ 条件独立）时，目标属性条件熵为
  $$H\big(A_{\text{cf}}(e) \;\big|\; x_{\le t}, \theta_{\text{dense}}\big) = \log S$$
  故任何未访问携带 $A_{\text{cf}}(e)$ 动态信息的外部槽位的预测器，其期望反事实交叉熵恒满足 $\mathbb{E}[-\log q(A_{\text{cf}}(e) \mid x_{\le t})] \ge H(A_{\text{cf}}(e) \mid x_{\le t}, \theta_{\text{dense}}) = \log S$；
- **零条件熵可恢复性与目标槽位必要性（需前提 1–4）**：在额外满足单射可解码（前提 4）时，读取注册槽位给出 $H\big(A_{\text{cf}}(e) \;\big|\; x_{\le t}, \theta_{\text{dense}}, \mathcal{V}^{(\pi)}[\phi(e, r)]\big) = 0$；在同时满足跨实体独立与单槽无副本写入（前提 3）时，任何不含 $\phi(e, r)$ 的读取集 $\mathcal{R} \not\ni \phi(e, r)$ 仍有 $H\big(A_{\text{cf}}(e) \;\big|\; x_{\le t}, \theta_{\text{dense}}, \mathcal{V}^{(\pi)}[\mathcal{R}]\big) = \log S$，即读取目标槽位 $\phi(e, r)$ 是突破 $\log S$ 交叉熵下界的必要通路。

> **关键退化情形与逻辑边界辨析（避免过度外推）**：
> 1. **小批量无不动点错位的退化效应**：若仅在两个已知具有不同属性 $\{a_1, a_2\}$ 的实体间强制执行无不动点错位（Derangement），则唯一合法置换就是互换 $(a_1 \leftrightarrow a_2)$，给定实体身份及该二元属性集后新属性是确定性的，条件熵退化为 $0$ 而非 $\log 2$。同理，对小批次施加固定偏移的 `torch.roll` 仅是一种低开销的批内异属性供体近似。为此，`CounterfactualFactPerturber` 显式检索批内**属性值严格不同**的供体样本进行配对（`_select_distinct_donors`），对批内所有候选属性完全相同的退化样本直接跳过（`valid_pair_count = 0` 时返回可微零损失，绝不产生伪梯度）；在正式大规模预训练中则应从全局大属性池 $\mathcal{A}_\tau$ ($S \gg 1$) 独立随机采样反事实属性值。
> 2. **“必须读槽位”不等于“稠密权重彻底遗忘旧事实”**：即便上述理想条件完全满足，$H(A_{\text{cf}} \mid x_{\le t}) = \log S$ 在逻辑上严格证明的也是**“要最小化反事实风险，模型必须读取并信任外部槽位 $\mathcal{V}^{(\pi)}$”（Slot-Reliance Necessity）**，而**不能从数学上直接推出静态稠密权重 $\theta_{\text{dense}}$ 内部不再保留任何自然语料中的历史统计相关性**。稠密权重是否仍残留内部事实偏置，必须通过训练后冻结主干的探针与零样本热替换冲突测试（见 4.4 节）实证检验。

### 4.2 独立实体槽位注册表与 $O(\sqrt{N_{\text{mem}}})$ 子键分解寻址损失

在早期朴素实现中，若直接从模型前向传播已经命中的 `retrieved_indices` 中挑一个槽位做反事实覆写，会产生严重的自证循环：当实体 $(e, r)$ 的真实目标槽位 $\phi(e, r)$ 尚未进入当前 Top-$k$ 检索集（即 `natural_hit_rate = 0%`）时，仅覆写外部值表中未被检索到的槽位不会改变前向输出，导致损失对查询投影和子码本的梯度恒为零，模型永远学不会去正确地址查表！

`src/dmlc/memory.py` 与 `src/dmlc/losses.py` 通过三步解耦彻底打通未命中寻址学习：

1. **独立实体到槽位确定性注册（`EntitySlotRegistry`）与严格回答前因果时间窗**：通过与模型当前检索结果完全解耦的确定性哈希/注册表 $\phi: (e, r) \mapsto n^* \in \{0, \dots, M^2-1\}$（唯一分解为行子键 $i^* = \lfloor n^*/M \rfloor$ 与列子键 $j^* = n^* \bmod M$）指定目标事实的权威存储地址。当给定目标预测位置 $t_{\text{ans}}$（由前缀 `input_ids[:, :t_ans + 1]` 预测位置 $t_{\text{ans}} + 1$ 的答案词）时，由 `build_pre_answer_concept_mask` 构造精确因果概念掩码 $e_c \le t_{\text{ans}}$：**唯有在看到答案词之前已闭合的概念块**才允许参与寻址监督与回答前自然命中统计（在精确实数算术及离散停机/Top-$k$ 路由一致下与截断前缀 `input_ids[:, :t_ans + 1]` 严格等价，且对未来答案词梯度恒为 `0.0`；在常规无中间空洞的右填充掩码下批处理与截断前缀共享同一无显式二维掩码的 `is_causal=True` SDPA 计算路径，若需跨含中间空洞批次消除 BF16 阈值边界舍入分歧，可直接以物理截断前缀 `input_ids[:, :t_ans + 1]` 为评测基准），杜绝答案出现后的概念块泄漏虚高命中率或窃取事后寻址奖励。同时通过独立无辅助前向（`slot_overrides=None`，见 `evaluate_pre_answer_hit_rate`）评测跨循环无污染的**回答前自然命中率（Pre-Answer Natural Hit Rate）**。
2. **$O(\sqrt{N_{\text{mem}}})$ 子键分解混合寻址负对数似然（Factorized Sub-Key Mixture Addressing Loss）与范数护栏**：子键码本采用与 `LayerNorm` 子查询匹配的单位 RMS 初始化并施加球面范数上界裁剪（`_cap_rms_last_dim`），外部槽位值与覆写向量采用软底 RMS 归一化（`_soft_rms_normalize_last_dim`，将有效事实向量投影至均衡单位幅值以防长程训练中单一属性范数垄断，同时避免对未初始化近零背景槽位做 $50\times$ 噪声放大）。无需枚举 $M^2$ 全表，令子空间缩放温度为 $\tilde{\tau}_a = \max(\tau_a, 10^{-3})\sqrt{d_{\text{sub}}}$，对满足 $e_c \le t_{\text{ans}}$ 的 $Q_b$ 个回答前可见查询（$q = 1, \dots, Q_b$）与 $H_m$ 个记忆头先计算目标槽位 $n^* = (i^*, j^*)$ 的子键联合对数概率 $\ell_{q,h}(i^*, j^*) = \log P_1^{(q,h)}(i^*) + \log P_2^{(q,h)}(j^*)$（其中 $P_m^{(q,h)}(i) = \operatorname{softmax}_i(s^{(q,h,m)} / \tilde{\tau}_a)$），再按 **`logsumexp` 概率混合**而非逐头硬平均构造负对数似然（允许不同头分工特化，无需强迫每个头重复检索同一槽位）：
   $$\mathcal{L}_{\text{mix}}(n^*) = \max\!\left(0, \; \log(Q_b H_m) - \operatorname{logsumexp}_{q,h}\big(\ell_{q,h}(i^*, j^*)\big)\right), \qquad \mathcal{L}_{\text{per-q}}(n^*) = \frac{1}{Q_b}\sum_{q=1}^{Q_b}\max\!\left(0, \; \log H_m - \operatorname{logsumexp}_{h}\big(\ell_{q,h}(i^*, j^*)\big)\right)$$
   当单样本目标槽位数 $S_{\text{ov}} \le H_m$ 时取 $\mathcal{L}_{\text{addr}}(n^*) = 0.5\,\mathcal{L}_{\text{mix}}(n^*) + 0.5\,\mathcal{L}_{\text{per-q}}(n^*)$，当 $S_{\text{ov}} > H_m$ 时取 $\mathcal{L}_{\text{addr}}(n^*) = \mathcal{L}_{\text{mix}}(n^*)$，最后对样本内目标槽位及有效批次求平均。`ProductKeyExternalMemory` 强制要求偶数查询维 $d_q \ge 4$（使每个子空间维数 $d_{\text{sub}} = d_q / 2 \ge 2$，排除 $d_{\text{sub}} = 1$ 时 `LayerNorm` 恒坍缩为零向量的退化配置）。即便目标槽位 $n^*$ 当前完全未落入 Top-$k$（`natural_hit = False`），$\mathcal{L}_{\text{addr}}$ 依然在查询投影 $W_q$、主干隐状态 $z$ 与目标子键 $\mathcal{K}^{(h,1)}_{i^*}, \mathcal{K}^{(h,2)}_{j^*}$ 之间建立端到端可微监督路径；在活跃隐状态 $z$ 与归一化子查询非退化（非全零/非常向量且铰链项未饱和为 $0$；注：若特殊输入满足 $z = 0$ 且无偏置线性投影使 $q^{(h,m)} = 0$，则该点处 $\nabla_{W_q}\mathcal{L}_{\text{addr}} = 0$、$\nabla_{\mathcal{K}}\mathcal{L}_{\text{addr}} = 0$ 而仅 $\nabla_z\mathcal{L}_{\text{addr}}$ 非零）的一般训练状态下，可将 $(i^*, j^*)$ 沿梯度方向持续拉入 Top-$k_0 \times k_0$ 检索网格。
3. **训练期覆写候选去重并集（Override Candidate Augmentation）**：在提供 `slot_overrides` 的反事实前向分支中，将受控槽位并入去重后的 Top-$k$ 候选集参与真实子键内积 Softmax 加权，使外部值编码器 $\operatorname{Enc}_{\text{val}}(a_{\text{cf}})$ 与主干输出头在寻址收敛初期即可同步获得端到端梯度；而在推理部署期调用 `hot_swap_slots` 时完全关闭任何辅助候选注入，纯粹依赖模型自然 Top-$k$ 检索命中。

### 4.3 为什么纯 KL 散度下界会失效？—— 定向改答翻转与对数几率偏移损失

仅要求槽位热替换前后输出分布满足 $D_{\text{KL}}(p_{\text{base}} \parallel p_{\text{cf}}) \ge \gamma_{\text{margin}}$ **无法保证模型真正改答目标新事实**！
- **精确反例**：设词表包含 3 个候选词（索引 `0` 为旧答案，索引 `2` 为新答案），令原始分布 $p_{\text{base}} = [0.900, 0.099, 0.001]$，槽位覆写后分布变为 $p_{\text{cf}} = [0.900, 0.001, 0.099]$。此时：
  $$D_{\text{KL}}(p_{\text{base}} \parallel p_{\text{cf}}) \approx 0.4503 > 0.25$$
  纯 KL 边际损失已经降为 **0**，但模型仅在两个非首选次要候选词之间洗牌了微小概率质量，首选预测 $\arg\max p_{\text{cf}} = 0$ **纹丝未动**！

为此，我们将反事实槽位覆写敏感度监督升级为**定向改答翻转边际 + 相对对数几率偏移损失**（`compute_target_flip_and_shift_loss`）。设保持前缀 $x_{\le t}$ 不变、仅覆写 $\mathcal{V} \to \mathcal{V}^{(\pi)}$ 前后的输出对数几率分别为 $\ell^{\text{base}}_t, \ell^{\text{cf}}_t \in \mathbb{R}^{|V|}$，原事实词为 $y_{\text{orig}}$，新目标事实词为 $y_{\text{cf}} \ne y_{\text{orig}}$：

1. **Top-1 目标胜出边际项（Target Top-1 Flip Margin）**：记除 $y_{\text{cf}}$ 外所有竞争词的最大对数几率为 $\ell^{\text{cf}}_{\text{best\_other}} = \max_{v \ne y_{\text{cf}}} \ell^{\text{cf}}_{t, v}$，强制 $y_{\text{cf}}$ 以边际 $\gamma_{\text{flip}}$ 成为严格全局第一名：
   $$\mathcal{L}_{\text{flip}} = \max\!\big(0, \; \gamma_{\text{flip}} - (\ell^{\text{cf}}_{t, y_{\text{cf}}} - \ell^{\text{cf}}_{\text{best\_other}})\big)$$
2. **定向对数几率翻转项（Directional Log-Odds Shift）**：强制新旧事实的相对对数几率差 $(\ell_{y_{\text{cf}}} - \ell_{y_{\text{orig}}})$ 在槽位覆写后相对于基线正向跃升至少 $\gamma_{\text{shift}}$：
   $$\mathcal{L}_{\text{shift}} = \max\!\Big(0, \; \gamma_{\text{shift}} - \big[(\ell^{\text{cf}}_{t, y_{\text{cf}}} - \ell^{\text{cf}}_{t, y_{\text{orig}}}) - (\ell^{\text{base}}_{t, y_{\text{cf}}} - \ell^{\text{base}}_{t, y_{\text{orig}}})\big]\Big)$$

总反事实联合损失为（其中 $\mathcal{L}_{\text{CE}}^{\text{perm}} = -\log p_{\text{cf}}(y_{\text{cf}})$ 为覆写分支在异属性配对集 $\mathcal{P}_{\text{valid}}$ 上的目标交叉熵，$\mathcal{L}_{\text{sens}} = \frac{1}{2}(\mathcal{L}_{\text{flip}} + \mathcal{L}_{\text{shift}})$ 为敏感度边际损失）：

$$\mathcal{L}_{\text{CF}} = \mathcal{L}_{\text{CE}}^{\text{perm}} + \lambda_{\text{sens}} \cdot \frac{1}{2}\big(\mathcal{L}_{\text{flip}} + \mathcal{L}_{\text{shift}}\big) + \lambda_{\text{addr}}\mathcal{L}_{\text{addr}}$$

其中寻址项 $\mathcal{L}_{\text{addr}}$ 严格区分两种显式调用口径，并由 `CounterfactualLossOutput.addressing_branch_count`（参与数值平均的寻址分支数）与 `grad_addressing_branch_count`（实际携带 `requires_grad=True` 计算图参与反传的寻址分支数）分别标记：
- **双分支对称寻址目标（默认标准口径，`addressing_branch_count = 2`）**：当未外部传入 `base_logits`（内部执行双前向，此时 `grad_addressing_branch_count = 2`），或复用外部基线前向并显式传入**带目标槽位寻址监督**的 `base_out` / `base_addressing_loss` 时，$\mathcal{L}_{\text{addr}} = \frac{1}{2}\big(\mathcal{L}_{\text{addr}}^{\text{base}} + \mathcal{L}_{\text{addr}}^{\text{cf}}\big)$（若外部传入的 `base_out` 未携带与 `target_slots` 匹配的回答前寻址监督，则立即抛出 `ValueError`/`TypeError`，绝不静默降级为单分支；若调用方故意传入 `detach()` 后的常量基线寻址损失，则 `addressing_branch_count = 2` 而 `grad_addressing_branch_count = 1`）；
- **单分支复用目标（`addressing_branch_count = 1, grad_addressing_branch_count = 1`）**：当调用方显式仅传入预计算 `base_logits` 而未提供 `base_out` 或 `base_addressing_loss` 时，基线寻址图不再重跑，目标函数显式切换为单分支 $\mathcal{L}_{\text{addr}} = \mathcal{L}_{\text{addr}}^{\text{cf}}$。

在上述 `[0.900, 0.001, 0.099]` 非目标洗牌反例中，尽管纯 KL 高达 `0.4503`，但 $\ell^{\text{cf}}_{y_{\text{cf}}} - \ell^{\text{cf}}_{\text{best\_other}} = \ln(0.099 / 0.900) \approx -2.207 < 0$，$\mathcal{L}_{\text{flip}}$ 立即产生超过 $2.7$ 的强纠偏惩罚！

### 4.4 零梯度事实热替换的可证伪评测协议（取代“100% 可控”绝对化表述）

我们将“冻结稠密主干、仅通过 `hot_swap_slots` 修改外部槽位即可实时可控更新知识”明确界定为一项**可证伪的工程与科学假设（`[设计目标]`，其中微型合成问答闭环已在 `tests/test_architecture.py` 中 `[原型实测]` 通过）**。在任何规模的模型上验证该假设时，必须拆分为以下四项正交指标独立报告：

1. **回答前无辅助自然槽位命中率（Unassisted Pre-Answer Natural Hit Rate）**：仅输入答案前前缀 `input_ids[:, :t_ans + 1]`（或等价施加 $e_c \le t_{\text{ans}}$ 因果掩码）且严格关闭候选注入（`slot_overrides=None`）时，推理核自然检索命中注册槽位 $\phi(e, r) \in \operatorname{TopK}$ 的比例；
2. **基线准确率与条件目标改答翻转率（Baseline Accuracy & Conditional Target Flip Rate）**：先记录热替换前基线预测正确率 $\mathbb{I}[\hat{y}_{\text{base}} = a_{\text{old}}]$；为避免将“基线原本答错、替换后碰巧命中新词”误计为成功改答，严格定义真实条件翻转率为**同时满足基线答对旧值且热替换后翻转为新供体值**的比例 $\mathbb{I}[\hat{y}_{\text{base}} = a_{\text{old}} \;\wedge\; \hat{y}_{\text{swap}} = a_{\text{new}}]$；
3. **多跳组合传播率（Multi-Hop Propagation Accuracy）**：修改 $(e, r_1) \mapsto a_{\text{new}}$ 后，依赖 $a_{\text{new}}$ 二次属性的间接问答准确率；
4. **条件无关事实不变性 / 副作用率（Conditional Unrelated-Entity Invariance & Locality）**：热替换实体 $e_1$ 的槽位前后，其他未修改实体 $e_2 \ne e_1$ **同时满足基线正确且替换后预测保持不变**的比例 $\mathbb{I}[\hat{y}_{\text{base}}(e_2) = a(e_2) \;\wedge\; \hat{y}_{\text{swap}}(e_2) = a(e_2)]$（大规模模型目标误伤率 $< 0.5\%$）。

> **微型合成问答多种子严格回答前基准与留出组合泛化实测（`[原型实测]`）**：在 4 实体 × 4 属性反事实随机置换合成问答基准上（注：`CausalLocalEncoder` 采用宽度 5 的因果一维卷积，因此位置 3 的局部编码分支在物理上仍能感知位置 0 的实体 Token，**不能声称仅靠解码滑窗 $W_{\text{sym}}=2$ 就物理隔绝了实体身份**；模型对外部记忆槽位的因果依赖由“训练期每步随机打乱属性映射 + $e_c \le t_{\text{ans}}$ 回答前寻址约束 + 评测期冻结全部主干权重、仅对 4-token 前缀 `input_ids[:, :4]` 做单槽位 `hot_swap_slots` 干预”严格验证），我们同时评测两套正交设置（`slot_overrides=None, allow_early_exit=False`）：
> 1. **全排列已见组合值更新追踪（31 个独立种子：`0..29` + `101`）**：原高学习率 `lr=0.015` 下，种子 `0..9` 在 `80 / 160 / 240` 步均达成 **`40/40` 命中、`40/40` 基线正确、`40/40` 条件改答、`120/120` 无关实体保持（`10/10` 全通过）**，全部 31 个种子在 `80 / 160 / 240` 步分别达成 **`29/31`、`31/31`（100%）、`31/31`（100%）** 全条件通过（第 80 步未全通的 2 个早期慢收敛样本为种子 `19` 与 `29`，二者在 `160 / 240` 步均收敛至全通；对 `LatentWorldPredictor.predict_deterministic` 残差施加与子键码本一致的 `_cap_rms_last_dim(..., max_rms=8.0)` 后消除了原 `seed=29` 的后期范数失稳，额外复核种子 `40..49` 在三个检查点亦达 `10/10`）；适度学习率 `lr=0.0075` 下，31 个种子在 `80 / 160 / 240` 三个检查点均稳定达成 **`31/31`（100%）全项通过**。
> 2. **留出未见实体-属性配对组合泛化（Held-Out Unseen Pairings）**：训练全程拒绝包含 `4→22, 5→23, 6→20, 7→21` 任一配对的排列（仅采样其余 9 种排列，每个实体与属性均单独出现过，但目标配对从未共现），评测时单槽位热替换为上述未见配对：在 `lr=0.0075` 下，种子 `0..9` 在 `80 / 160 / 240` 步均达 **`40/40` 改答（`10/10` 种子）**，独立复核种子 `30..39` 达 **`39/40` 改答（`9/10` 种子）**（唯一未翻转项为 `seed=39` 的 `6→20` 预测为 `21`，其训练期原始残差 RMS 峰值约 `2.41 < 8.0`，属未见组合泛化边界而非范数失稳；额外独立种子 `40..49` 在三个检查点亦达 `10/10`，而在 `lr=0.015` 240 步下，`0..9` 与 `30..39` 分别为 `37/40` 与 `40/40`）。种子 `19`、`29` 与留出种子 `39` 已纳入回归套件作为长期固定监测点。单独汇报已见组合更新率与未见配对泛化率可清晰区分“跟随已见组合值刷新”与“跨实体零样本属性绑定”，且微型合成实验结论不可替代第 4 章阶段 1–4 在大规模自然语料上的开放域评测。
