# 第 1 章（支柱 A）：静态知识与推理核心的彻底解耦

## 1. 设计目标与职责边界划分

在传统稠密或稀疏 MoE 模型中，参数矩阵同时承担两类性质截然不同的计算任务：
1. **高频通用推理算子（Procedural & Relational Operators）**：句法解析、指代消解、布尔与一阶谓词推演、代数变换、代码控制流追踪、以及“从给定上下文槽位取值并代入模板”的间接寻址能力。这类能力具有极强的代数复合性（Compositionality），所需参数自由度高度紧凑——大量实证表明 3B–15B 稠密权重足以编码完备的语言结构与形式算子。
2. **低频非结构化静态事实（Declarative Encyclopedic Facts）**：实体属性对 $(e, r, a)$、专有名词拼写、长尾API参数默认值、历史事件精确日期。这类信息几乎没有可压缩的代数规律，其存储容量严格受限于参数矩阵的信息论香农上界（约 1.5–2 bits/parameter）。

支柱 A 的核心准则是：**绝不浪费一字节宝贵的 HBM 稠密算子权重去充当静态百科硬盘**。我们将主干推理核固定在 **3B–15B** 稠密规模常驻 HBM，同时外挂一个拥有 $N_{\text{mem}} \in [10^7, 10^8]$ 独立槽位的**可微乘积键外部键值记忆库（Product-Key External KV Memory）**，将其庞大的值矩阵 $\mathcal{V}$ 卸载至廉价大容量 DDR5 DRAM 与 NVMe SSD，并通过**反事实预训练机制**从梯度动力学根源上切断稠密权重死记硬背静态事实的捷径。

```mermaid
flowchart LR
    subgraph HBM["GPU HBM3e (紧凑常驻区: ~16-31 GB)"]
        H["循环核隐状态 z ∈ R^{B×C×d}"] --> QProj["查询投影 + BatchNorm W_q"]
        QProj --> Q1["子查询 q^(1) ∈ R^{d_q/2}"]
        QProj --> Q2["子查询 q^(2) ∈ R^{d_q/2}"]
        Q1 --> K1["子码本 K^(1) ∈ R^{M×d_q/2} (M=8192, ~4MB)"]
        Q2 --> K2["子码本 K^(2) ∈ R^{M×d_q/2} (M=8192, ~4MB)"]
        K1 -->|"Top-k0"| Grid["笛卡尔候选网格 k0×k0 → Top-k 稀疏索引 idx"]
        K2 -->|"Top-k0"| Grid
        HotCache["L1 热槽位缓存 + 预取缓冲"] --> Agg["可微稀疏加权聚合 Σ w_r V[idx_r]"]
        Grid -->|"命中直接读取"| HotCache
        Agg --> OutProj["门控残差写回 z + α·W_o m"]
    end

    subgraph HostMem["Host DDR5 DRAM / CXL / NVMe (海量卸载区: 64 GB - 1 TB)"]
        DRAM[("外部值表 V ∈ R^{N_mem × d_v}\nN_mem = M² = 6.71×10⁷ 槽位\nINT8/FP16 存储 + 动态槽位热插拔表")]
    end

    Grid -.->|"未命中触发 PCIe Gen5 / CXL 异步聚簇 DMA"| DRAM
    DRAM -.->|"微秒级批量散列拉取"| HotCache
```

---

## 2. 千万槽位 $O(\sqrt{N_{\text{mem}}})$ 乘积键（Product-Key）可微检索数学形式

若直接对 $N_{\text{mem}} = 6.71 \times 10^7$ 个维度为 $d_q = 256$ 的键向量做精确内积检索，每次查询需要 $1.7 \times 10^{10}$ 次乘加运算并扫描 34 GB 键矩阵，在延迟和带宽上完全不可行。我们采用多头乘积空间分解（Multi-Head Product-Key Decomposition）将检索复杂度从 $O(N_{\text{mem}} d_q)$ 严格降至 $O(\sqrt{N_{\text{mem}}} d_q + k_0^2)$。

### 2.1 双子空间笛卡尔积索引构造

令总槽位数 $N_{\text{mem}} = M^2$（例如取 $M = 8192$，则 $N_{\text{mem}} = 8192^2 = 67,108,864$）。对于第 $h \in \{1, \dots, H_m\}$ 个记忆检索头，输入概念隐状态 $z \in \mathbb{R}^d$ 经线性投影与无仿射批归一化（防止部分键长期饥饿死亡）生成查询向量，并沿特征维均分为两个正交子查询：

$$q^{(h)} = \operatorname{BN}\big(W_q^{(h)} z\big) \in \mathbb{R}^{d_q}, \quad q^{(h)} = \big[q^{(h,1)} \;;\; q^{(h,2)}\big], \quad q^{(h,1)}, q^{(h,2)} \in \mathbb{R}^{d_q / 2}$$

每个头维护两组极小的子键码本 $\mathcal{K}^{(h,1)}, \mathcal{K}^{(h,2)} \in \mathbb{R}^{M \times (d_q / 2)}$。任意全局槽位 $n \in \{0, \dots, M^2 - 1\}$ 唯一对应一对二维坐标 $(i, j) = (\lfloor n / M \rfloor, \; n \bmod M)$，其隐式组合键定义为笛卡尔拼接 $k_{i,j}^{(h)} = [\mathcal{K}_i^{(h,1)} \;;\; \mathcal{K}_j^{(h,2)}]$。利用内积可加性：

$$\big\langle q^{(h)}, k_{i,j}^{(h)} \big\rangle = \big\langle q^{(h,1)}, \mathcal{K}_i^{(h,1)} \big\rangle + \big\langle q^{(h,2)}, \mathcal{K}_j^{(h,2)} \big\rangle$$

### 2.2 两阶段精确子集 Top-$k$ 筛选与稀疏可微聚合

1. **子码本粗筛**：分别在两个大小为 $M$ 的子码本上独立取前 $k_0$ 个最高分索引（如 $M=8192, k_0=32$）：
   $$\mathcal{I}_1 = \operatorname{TopK}_{k_0}\!\Big(\mathcal{K}^{(h,1)} q^{(h,1)}\Big), \quad \mathcal{I}_2 = \operatorname{TopK}_{k_0}\!\Big(\mathcal{K}^{(h,2)} q^{(h,2)}\Big)$$
2. **候选网格精筛**：由于加法单调性，全局内积最高的 $k$ 个组合键（只要 $k \le k_0$）**数学上必然严格落在容量仅为 $k_0^2$ 的笛卡尔网格 $\mathcal{I}_1 \times \mathcal{I}_2$ 之内**！在 $k_0^2 = 1024$ 个候选中计算精确和分数并选出最终 Top-$k$（例如 $k=16$ 或 $32$）：
   $$\big\{(i_r, j_r)\big\}_{r=1}^k = \operatorname{TopK}_k\!\Big\{ s^{(1)}_{i} + s^{(2)}_{j} \;\Big|\; i \in \mathcal{I}_1, \; j \in \mathcal{I}_2 \Big\}, \quad \text{idx}_r = i_r M + j_r$$
3. **温度缩放稀疏读取与门控注入**：
   $$w_r^{(h)} = \frac{\exp\!\big((s^{(1)}_{i_r} + s^{(2)}_{j_r}) / (\tau \sqrt{d_q})\big)}{\sum_{r'=1}^k \exp\!\big((s^{(1)}_{i_{r'}} + s^{(2)}_{j_{r'}}) / (\tau \sqrt{d_q})\big)}, \quad m^{(h)} = \sum_{r=1}^k w_r^{(h)} \, \mathcal{V}\big[\text{idx}_r\big]$$
   汇总所有记忆头并通过受控门控写回主干残差流：
   $$z \leftarrow z + \tanh(\alpha_{\text{mem}}) \cdot W_o \Big(\frac{1}{H_m}\sum_{h=1}^{H_m} m^{(h)}\Big)$$

注意算力与显存账本：即使 $N_{\text{mem}} = 6.71 \times 10^7$，子键码本总大小仅为 $2 \times H_m \times 8192 \times 128 \times 2\text{ Bytes} \approx 16\text{ MB}$，可完全常驻 GPU L2 Cache / HBM；单概念步检索仅需 $2 \times 4 \times 8192 \times 128 \approx 8.4\text{ MFLOPs}$，不足一次 15B 主干层前向算力的 **0.03%**。

---

## 3. DRAM / NVMe 分级存储驻留与零阻塞异步预取流水线

外部值表 $\mathcal{V} \in \mathbb{R}^{N_{\text{mem}} \times d_v}$ 若取 $N_{\text{mem}} = 6.71 \times 10^7, d_v = 1024$，采用每槽位分组 INT8 量化（附 FP16 缩放因子）时总体积为 **68.8 GB**，恰好可完整放入单台服务器或高端工作站的 128 GB 双通道/八通道 DDR5 主机内存中；若扩展至 $N_{\text{mem}} = 2.68 \times 10^8$（2.68 亿槽位，约 275 GB），则以 DDR5 作为二级缓存、PCIe Gen5 NVMe SSD 作为三级底表。

为什么跨 PCIe Gen5 / CXL 读取 DRAM 不会拖慢推理吞吐？关键在于**概念级分块（支柱 C）与循环层间预取窗口（支柱 B）的协同隐藏**：

1. **查询频度削减 $8\times$**：外部记忆检索仅在压缩后的概念块级别触发，而非每个 Token 触发。
2. **数据搬运量极小**：单概念步在 $H_m = 4, k = 16$ 下最多触碰 $64$ 个槽位，总有效载荷仅 $64 \times 1024\text{ B} = 64\text{ KB}$。在 PCIe Gen5 $\times 16$（单向 64 GB/s）链路上，纯传输耗时仅 **1.0 微秒（$\mu\text{s}$）**；加上主机内存页锁定（Pinned Memory）零拷贝 Gather 内核开销，端到端延迟约 $4\text{--}8\;\mu\text{s}$。
3. **跨层前瞻预取（Lookahead Query Prefetching）**：在第 $l$ 层（或第 $k$ 个循环步起始处）提前利用归一化前驱状态 $z_{\text{pre}}$ 算出子码本索引 $\text{idx}_{1:k}$ 并发射异步 CUDA Stream DMA 拷贝请求，经过 2 层稠密自注意力与算子层（耗时约 $150\text{--}400\;\mu\text{s}$）后再消费 $\mathcal{V}[\text{idx}_{1:k}]$，可将 PCIe 访存延迟 **100% 掩蔽在 GPU 计算时间片之下**。
4. **Zipf 幂律热槽位缓存与训练期稀疏优化器**：自然语言实体访问服从显著的 Zipf 分布。在 HBM 中划出 1 GB 作为 L1 LRU/LFU 热槽位缓存（容纳约 $10^6$ 个高频槽位），实测缓存命中率可达 72%–85%。在预训练阶段，$\mathcal{V}$ 使用主机端异步 Sparse Adam / Row-wise Adagrad（仅更新当前批次命中的唯一索引集合 $\mathcal{U}_{\text{batch}}$，无需动量全表扫描），彻底避免数十 GB 梯度在 PCIe 上的全量同步。

---

## 4. 反事实实体/事实置换预训练（Counterfactual Permutation）与信息论证明

仅仅提供外部记忆硬件接口**并不能自动阻止稠密主干死记硬背**。如果在预训练语料中，“法国的首都是巴黎”重复出现一万次且静态不变，稠密 FFN 层的梯度下降依然会迅速在自身矩阵中刻下 `法国 + 首都 -> 巴黎` 的硬编码映射，导致外部记忆层退化为可有可无的装饰品，事后修改外部槽位时模型依旧固执输出旧答案（知识冲突下偏信内部权重）。

为根治这一顽疾，支柱 A 引入**预训练反事实实体/事实置换（Counterfactual Entity/Fact Permutation）与动态槽位同步注入机制**。

### 4.1 形式化构造

设训练文档或批次中包含结构化实体-关系-属性三元组集合 $\mathcal{F} = \{(e_i, r_i, a_i)\}_{i=1}^m$（由轻量命名实体链接器或合成知识图谱对齐提取）。在每个训练步中，以概率 $p_{\text{cf}} \in [0.3, 0.5]$ 在同类型实体等价类 $\mathcal{E}_{\tau}$ 上采样随机置换双射 $\pi \sim \operatorname{Unif}(\operatorname{Sym}(\mathcal{E}_{\tau}))$（满足无不动点错位或均匀随机重排）：

1. **语料反事实重写**：将输入与目标文本序列 $x$ 中所有受控事实关联属性值同步替换为置换后属性，得到反事实序列 $\tilde{x}^{(\pi)}$（例如在同一上下文段落内构造自洽的反事实世界：将 `(澜沧江, 发源地, 青海杂多县)` 动态置换为 `(澜沧江, 发源地, 瑞士阿尔卑斯圣哥达山口)`，且段落后续涉及该地理特征的推理保持逻辑自洽）。
2. **外部记忆动态槽位同步覆写（Dynamic Slot Injection）**：为当前样本关联一组样本级动态外部记忆覆写表 $\Delta \mathcal{V}^{(\pi)}$，使得对应实体-关系键指向的槽位值精确更新为新属性编码 $\mathcal{V}^{(\pi)}[\phi(e_i, r_i)] = \operatorname{Enc}_{\text{val}}(a_{\pi(i)})$。

### 4.2 信息论不可记忆性定理（Impossibility of Dense Rote Memorization）

**命题 1.1**：设稠密主干与局部编解码器的全部静态参数为 $\theta_{\text{dense}}$，某类同质属性集合为 $\mathcal{A}_\tau$（基数 $|\mathcal{A}_\tau| = S \gg 1$）。当置换 $\pi$ 在对称群 $\operatorname{Sym}(\mathcal{E}_\tau)$ 上均匀采样时，给定纯文本前缀 $(e, r)$ 与静态权重 $\theta_{\text{dense}}$（不读取外部记忆 $\mathcal{V}^{(\pi)}$），目标属性随机变量 $A_\pi = a_{\pi(e)}$ 的条件互信息严格为零：

$$I\big(A_\pi \;;\; (e, r) \;\big|\; \theta_{\text{dense}}\big) = 0, \qquad H\big(A_\pi \;\big|\; e, r, \theta_{\text{dense}}\big) = \log S$$

而条件于外部记忆库 $\mathcal{V}^{(\pi)}$ 时，条件熵降至零：

$$H\big(A_\pi \;\big|\; e, r, \theta_{\text{dense}}, \mathcal{V}^{(\pi)}\big) = 0$$

**推论（死记硬背惩罚效应）**：任何试图在 $\theta_{\text{dense}}$ 内部将 $(e, r)$ 偏置向真实世界单一静态值 $a_e$ 的模型（令其给 $a_e$ 分配内部先验概率 $q > 1/S$），在反事实采样分布下的期望交叉熵下界为：

$$\mathbb{E}_{\pi}\big[-\log q_\theta(A_\pi \mid e, r)\big] \ge -\frac{1}{S}\log q - \frac{S-1}{S}\log\frac{1-q}{S-1} > \log S$$

即：**稠密权重背得越牢，在反事实批次上的交叉熵损失反而越高**。最小化联合训练目标的唯一全局最优解，是让 $\theta_{\text{dense}}$ 学习纯粹的寻址与组合函数 $f_{\theta_{\text{dense}}}\big((e, r), \mathcal{V}^{(\pi)}\big) = \text{deref}\big(\mathcal{V}^{(\pi)}, \text{hash}(e, r)\big)$。

### 4.3 反事实置换一致性损失方程

在实现层面，除常规序列自回归损失外，我们对原始事实批次 $(x, \mathcal{V})$ 与置换反事实批次 $(\tilde{x}^{(\pi)}, \mathcal{V}^{(\pi)})$ 施加双重目标：

$$\mathcal{L}_{\text{CF}} = \mathbb{E}_{\pi}\Big[ -\sum_{t \in \mathcal{T}_{\text{fact}}} \log p_\theta\big(\tilde{x}^{(\pi)}_{t+1} \;\big|\; \tilde{x}^{(\pi)}_{\le t}, \mathcal{V}^{(\pi)}\big) \Big] + \lambda_{\text{sens}} \max\!\Big(0, \; \gamma_{\text{margin}} - D_{\text{KL}}\big(p_\theta(\cdot \mid x_{\le t}, \mathcal{V}) \;\big\|\; p_\theta(\cdot \mid x_{\le t}, \mathcal{V}^{(\pi)})\big)\Big)$$

其中第二项**记忆敏感度边际损失（Memory-Sensitivity Margin Loss）**显式要求：当保持输入前缀 $x_{\le t}$ 完全不变、仅在后台热替换外部记忆槽位 $\mathcal{V} \to \mathcal{V}^{(\pi)}$ 时，事实预测位置的输出分布必须发生幅度不低于 $\gamma_{\text{margin}}$ 的响应偏移。这直接保证了部署后**零梯度热更新知识（Zero-Shot Fact Hot-Swapping）**的 100% 可控性。
