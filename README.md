# GPU 物理仿真：从零基础数学力学到前沿 SOTA 求解器完整学习路径

本仓库是一套**自洽、循序渐进、数学推导完备、配有大量直觉类比与手算小例子**的 GPU 物理仿真专题学习资料与前沿研究文档库（共 **25 篇深度文档**）。内容覆盖从**零基础符号速成、线性代数、优化理论、计算力学、三维刚体运动学、稀疏矩阵与 GPU 原语、碰撞检测与 CCD、IEEE-754 浮点数稳定性、强化学习与 PD 控制**等完备地基，到 **PCG/Lanczos、Schwarz/Chebyshev、摩擦接触 NCP/ADMM、Anderson 加速与混合精度精修** 等核心数值方法，最终直达当前 GPU 物理仿真三大前沿方向（高刚度无穿透可变形体 IPC、闭环多刚体硬接触 NCP、GPU 原生强化学习物理引擎）的**原创 SOTA 算法原理、逐步公式推导与跨 33 个真实数据集的实机引擎验证报告**。

> **编写定位**：真正面向**零基础读者**，但**绝不牺牲数学严谨性**——每个重要基础概念都设有独立文档从定义出发讲透；每章穿插 **“💡 一句话生活直觉”** 与 **“🧮 30 秒纸笔可验算的 $2\times 2$ / $3\times 3$ 手算小例子”**；所有前沿算法均给出**逐步数学证明与真实硬件 Roofline 剖析**，拒绝“只丢结论不讲为什么”的浅层科普。

---

## 🧭 新手第一站（强烈建议先花 15 分钟读完！）

- **[0.0 零基础总导读：物理引擎 1 帧全流程、数学记号速成与全书术语速查手册](00-start-here-guide-and-glossary.md)**
  - 先用一张流程图看清“物理引擎 1 帧画面里到底干了哪 5 件事”；
  - 5 张卡片 10 分钟速通向量/矩阵、梯度/雅可比/Hessian、$\arg\min / \perp / \Pi_{\mathcal{K}}$ 等核心记号；
  - 随身全书术语与缩写速查词典（读到任何章节卡壳随时翻回查表！）。

---

## 🗺️ 全局学习路线图（推荐按模块循序阅读）

```mermaid
flowchart TD
    G0["0.0 零基础总导读与术语速查手册<br/>1 帧全流程 / 数学记号速成 / 术语词典"]

    subgraph M1["第一模块：完备零基础地基 (01-foundations, 共 9 篇)"]
        F1["01 线性代数与病态<br/>SPD / κ(A) / Cholesky / Schur 补"]
        F2["02 数值优化与 KKT<br/>牛顿法 / 拉格朗日 / 凸投影"]
        F3["03 计算力学与 FEM<br/>隐式欧拉变分 / 变形梯度 F / 坐标体系"]
        F4["04 GPU 微架构与 Roofline<br/>SM / Warp / L2 缓存 / CUDA Graph"]
        F5["05 三维刚体与雅可比 J<br/>SO(3) / 四元数 / 惯量张量 / 手推 J"]
        F6["06 稀疏矩阵与 GPU 原语<br/>COO/CSR/BSR / RCM 重排 / Shuffle"]
        F7["07 碰撞检测与 CCD<br/>AABB / Morton LBVH / GJK / ACCD"]
        F8["08 IEEE-754 浮点数稳定性<br/>FP64/32/BF16 / 灾难性相消 / 非结合律"]
        F9["09 RL、PPO 与 PD 控制<br/>MDP / GAE / 隐式 PD / Decimation"]
        F1 --> F2 --> F3 --> F5
        F1 --> F4 --> F6
        F3 --> F7
        F1 --> F8
        F3 --> F9
    end

    subgraph M2["第二模块：核心数值求解器推导 (02-core-solvers, 共 4 篇)"]
        S1["01 共轭梯度 PCG、Lanczos 与谱消元"]
        S2["02 区域分解 Schwarz 与 Chebyshev 平滑"]
        S3["03 摩擦接触 NCP、De Saxcé 双势与 PADMM"]
        S4["04 Anderson 加速、Ruiz 平衡与混合精度精修"]
    end

    subgraph M3["第三至五模块：三大前沿方向与原创 SOTA (共 6 篇)"]
        DA["方向 A：高刚度可变形体 IPC<br/>Stiff-GIPC → Ritz-Cheb-IPC & Zero-Sync PCG"]
        DB["方向 B：闭环多刚体硬接触<br/>Kamino → Warp-Parallel SRA-MP-NCP & Sparse P-BIR"]
        DC["方向 C：GPU 原生 RL 物理引擎<br/>MuJoCo Warp / InstantMimic → WC-Mimic v2"]
    end

    subgraph M6["第六模块：完整研究与实证总报告 (06-research-reports, 共 4 篇)"]
        R1["01 前沿论文全景深度调研报告"]
        R2["02 阶段一瓶颈剖析与基准实验报告"]
        R3["03 阶段二三大方向原创 SOTA 原型报告"]
        R4["04 阶段三跨 33 数据集实机引擎 SOTA 总报告"]
    end

    G0 --> F1 & F4
    F1 & F2 & F6 --> S1 & S2
    F2 & F3 & F5 --> S3
    F1 & F2 & F4 & F8 --> S4

    S1 & S2 & F3 & F6 & F7 & F8 --> DA
    S3 & S4 & F4 & F5 & F6 & F8 --> DB
    F2 & F3 & F4 & F6 & F9 --> DC

    DA & DB & DC --> R1 & R2 & R3 & R4
```

---

## 📚 全书 25 篇文档完整目录与学习指南

### 第零模块：入门导读与随身词典
| 序号 | 文档 | 核心内容 |
| :---: | :--- | :--- |
| 0.0 | [零基础总导读、数学记号速成与术语速查手册](00-start-here-guide-and-glossary.md) | 物理引擎 1 帧五段式流水线、5 张核心数学记号卡片、全书专有名词/缩写速查表 |

---

### 第一模块：完备零基础核心数学、力学、碰撞、硬件与 RL 地基（`01-foundations/`）
> **目标**：彻底打通理解现代 GPU 物理仿真论文的**全部前置知识壁垒**。所有文档均配直觉类比与手算数值小例子，即使此前只学过基础微积分和矩阵乘法也能独立读通。

| 序号 | 文档 | 核心主题与数学推导重点 | 前置依赖 |
| :---: | :--- | :--- | :---: |
| 1.1 | [线性代数与数值病态分析](01-foundations/01-linear-algebra-and-conditioning.md) | SPD 能量碗、特征分解、条件数 $\kappa(A)$ 误差放大（配 $2\times 2$ 手算）、Cholesky（配 $3\times 3$ 手算）、**Schur 补降维** | 0.0 |
| 1.2 | [数值优化与约束 KKT 理论](01-foundations/02-optimization-and-kkt-theory.md) | 梯度/Hessian、牛顿法二次收敛（配 $\sqrt{2}$ 手算）、拉格朗日对偶与 **KKT 条件**（配砖块落地手算）、凸集投影与 VI | 1.1 |
| 1.3 | [计算力学与离散时间积分基础](01-foundations/03-computational-mechanics-basics.md) | 显式爆炸 vs 隐式稳定（配 1D 弹簧手算）、**隐式欧拉变分等价证明**、FEM 变形梯度 $\mathbf{F}$（配 2D 三角形手算）、最大 vs 约简坐标 | 1.1, 1.2 |
| 1.4 | [GPU 硬件微架构、Roofline 与 CUDA Graph](01-foundations/04-gpu-architecture-and-roofline.md) | 48 间教室类比与四级存储延迟表、SM/Warp/L2、**Roofline 带宽墙定量计算**、CUDA Graph 铁律与尾波效应 | 无 |
| 1.5 | [三维刚体运动学与约束雅可比 $\mathbf{J}$ 手推实战](01-foundations/05-3d-rotations-rigid-body-and-jacobians.md) | 旋转矩阵 $SO(3)$ 与 $[\boldsymbol{\omega}]_\times$、为何弃用欧拉角改用单位四元数、惯量张量 $\mathbf{R}\mathbf{I}^b\mathbf{R}^\top$、**手推球窝关节与 3D 接触雅可比 $\mathbf{J}$** | 1.1, 1.3 |
| 1.6 | [稀疏矩阵存储（COO/CSR/BSR）、RCM 与 GPU 原语](01-foundations/06-sparse-matrices-and-gpu-data-structures.md) | 4×4 矩阵手算 COO/CSR/BSR、GPU `SpMV`、**5×5 箭头矩阵演示 Cholesky 填充与 RCM 重排**、图着色、`atomicAdd` / Warp Shuffle / $O(W)$ 桶散射 | 1.1, 1.4 |
| 1.7 | [碰撞检测全链路：AABB、LBVH、GJK 与 CCD](01-foundations/07-collision-detection-bvh-and-ccd.md) | 宽相/窄相分治、**Morton Z 序码手算**与 GPU LBVH、点-面/边-边距离与 GJK 闵可夫斯基差、**离散穿墙 vs 三次共面方程与 ACCD** | 1.2, 1.3 |
| 1.8 | [计算机浮点数（IEEE-754）与数值稳定性直觉](01-foundations/08-floating-point-and-numerical-stability.md) | FP64/FP32/FP16/BF16 位结构图、**手算三大陷阱（大数吃小数 / 灾难性相消 / 加法非结合律）**、混合精度选型决策表 | 1.1, 1.4 |
| 1.9 | [物理强化学习与机器人控制入门（PPO & 隐式 PD）](01-foundations/09-rl-ppo-and-pd-control-basics.md) | RL-物理引擎闭环、MDP/GAE、**PPO 裁剪手算验证**、显式 PD 爆炸 vs **隐式 PD 质量吸收推导**、`decimation = 4` 与 `Substep 0` 跳变 | 1.2, 1.3 |

---

### 第二模块：核心数值求解器完整推导（`02-core-solvers/`）
> **目标**：把论文中最频繁出现、最容易“看公式发懵”的四大类数值算法逐行推导清楚，并全部配以可手算验算的迷你数值例子。

| 序号 | 文档 | 核心主题与数学推导重点 | 前置依赖 |
| :---: | :--- | :--- | :---: |
| 2.1 | [共轭梯度 PCG、Lanczos 三对角化与谱消元](02-core-solvers/01-pcg-lanczos-and-deflation.md) | 最速下降锯齿、$\mathbf{A}$-共轭与 PCG（配 $2\times 2$ 2 步直达手算）、**零额外 SpMV 还原 Lanczos $\mathbf{T}_m$ 精确特征值**、Galerkin 谱消元证明 | 1.1, 1.2, 1.6 |
| 2.2 | [区域分解 Schwarz 与 Chebyshev 多项式平滑](02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) | 1D 5 节点弹簧链演示高频/低频误差分治、MAS 短板、**乘性对称 V-Cycle SPD 严格证明**、Chebyshev 极小极大最优平滑根推导 | 1.1, 1.6, 2.1 |
| 2.3 | [摩擦接触 NCP、De Saxcé 双势与 Proximal-ADMM](02-core-solvers/03-contact-ncp-coulomb-and-admm.md) | Signorini-Coulomb 定律、**凸化关联“滑行起飞”bug 与 De Saxcé 修复**、Schur 导出 Delassus、**3D 库仑锥投影 KKT 推导（含 3 分支手算）**、PADMM | 1.2, 1.5 |
| 2.4 | [Anderson 加速、Ruiz 平衡与混合精度迭代精修](02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md) | Type-II Anderson($m$) Gram 方程（配 1D 2 步直达手算）、Ruiz 对称平衡（配 $2\times 2$ 手算）、**FP32 分解 + FP64 残差精修收敛证明（配 2 位→6 位手算）** | 1.1, 1.8, 2.3 |

---

### 第三至五模块：三大前沿方向与原创 SOTA 算法精讲

#### 第三模块：方向 A — 极高刚度可变形体与无穿透接触（`03-domain-a-deformable-ipc/`）
- **[3.1 IPC 与 Stiff-GIPC 核心算法推导](03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)**：对数屏障 $b(d)$ 与 ACCD 无穿透证明、12-DOF 仿射体动力学（ABD）、CE-MAS、**$C^2$ 三次应变限制解析特征值与天然全局凸性完整证明**、对称 SRBK SpMV。
- **[3.2 原创 SOTA：Ritz-Cheb-IPC 与零同步 GPU-IPC 推导](03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md)**：跨牛顿 Lanczos-Ritz 谱消元、`Cheb-V-MAS`、接触拓扑感知 EW、**Ghysels–Vanroose 单归约流水线 PCG 代数重排证明**、Blackwell L2 驻留 vs DRAM 带宽墙剖析，以及实机编译 `Stiff-GIPC` 零同步原子乒乓 PCG 延伸。

#### 第四模块：方向 B — 闭环多刚体与硬接触 NCP（`04-domain-b-closed-loop-rigid-body/`）
- **[4.1 Kamino 闭环刚体动力学与并行架构解析](04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md)**：为何闭环机构会击穿树状约简坐标、最大坐标与 Moreau-Jean 中点格式推导、300 约束维相变、异构世界与 `wp.capture_while` CUDA Graph。
- **[4.2 原创 SOTA：Warp-Parallel SRA-MP-NCP 与 Sparse P-BIR](04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md)**：真实 6 闭环机器人 41 万倍对角病态剖析、精确双边 Schur 凝聚（$252\to 24$，FLOP 降 $110\times$）、**逐行 Ruiz 破坏 3D 库仑锥反例与保锥块各向同性 Ruiz 不变性证明**、32-Lane Warp 寄存器 `Anderson(4)`、复用 FP32 $L_b$ 的按需 FP64 精修，以及实机 `Newton 1.10` `Sparse P-BIR(3)` 延伸。

#### 第五模块：方向 C — GPU 原生 RL 物理引擎协同优化（`05-domain-c-gpu-rl-physics/`）
- **[5.1 MuJoCo Warp 与 InstantMimic 系统剖析](05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)**：PPO 与仿真吞吐瓶颈、**MuJoCo 凸化接触原始空间无约束高斯-牛顿公式推导**（$H = M + J_a^\top D_a J_a$）、Kernel 碎片化与同步停顿模型、Warp 融合内核与无条件掩码重置。
- **[5.2 原创 SOTA：WC-Mimic（BA-WarmStart / TriGuard + LPT WC-Newton）](05-domain-c-gpu-rl-physics/02-innovation-wc-mimic.md)**：源码定位 MuJoCo Warp 缺失热启动代价守卫的数学机理、`BA-WarmStart / Sub0-TriGuard`、**$O(W)$ 4/8 桶 LPT 持久工作窃取 Newton（100% IEEE-754 位精确！）** 与 Amdahl 单核极限。

---

### 第六模块：完整研究与实证实验总报告（`06-research-reports/`）
> 经过全面隐私与本地环境脱敏的完整研究归档，覆盖从文献调研、瓶颈剖析、原型验证到跨 33 个真实数据集实机引擎 SOTA 验收的完整闭环。

1. [6.1 前沿论文全景深度调研报告（Stiff-GIPC / Kamino / InstantMimic 及相关谱系）](06-research-reports/01-frontier-papers-survey.md)
2. [6.2 阶段一：GPU 物理仿真前沿优化思路剖析与基准实证报告](06-research-reports/02-phase1-bottleneck-experiments.md)
3. [6.3 阶段二：GPU 物理仿真三大方向原创 SOTA 原型与实测报告](06-research-reports/03-phase2-three-sota-innovations.md)
4. [6.4 阶段三：三大方向跨 33 个真实数据集实机引擎 SOTA 突破与推导总报告](06-research-reports/04-phase3-live-engine-33-dataset-sota.md)

---

## 💡 按背景定制学习路线（建议 4–5 周）

- **路线 A：纯零基础系统通关（推荐 5 周）**
  - **第 1 周**：通读 [0.0 导读与词典](00-start-here-guide-and-glossary.md) + `01-foundations/01~04`（亲手算完每个手算小例子！）；
  - **第 2 周**：精读 `01-foundations/05~09`（补齐 3D 刚体雅可比、稀疏矩阵/RCM、LBVH/CCD、IEEE-754 浮点数与 PPO/PD 控制五块拼图）；
  - **第 3 周**：攻克 `02-core-solvers/01~04`（彻底打通 PCG/Lanczos、V-Cycle/Chebyshev、NCP/ADMM、Anderson/Ruiz/MP-IR 四大求解器）；
  - **第 4–5 周**：依次精读方向 A、B、C（每方向先读基线再读原创 SOTA），最后用 `06-research-reports/` 串联全部 33 个数据集的全局工程规律。
- **路线 B：有图形学/力学/数值基础的进阶速通**
  - 快速浏览 [0.0 术语表](00-start-here-guide-and-glossary.md) 与 `1.4 / 1.6 / 1.8`（GPU 硬件与数值稳定性核心），随后直奔 `02-core-solvers/` 与感兴趣的前沿方向（A / B / C）及 [阶段三 33 数据集实机报告](06-research-reports/04-phase3-live-engine-33-dataset-sota.md)。
