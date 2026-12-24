# GPU 物理仿真：从零基础数学力学到前沿 SOTA 求解器完整学习路径

本仓库是一套**自洽、循序渐进、数学推导完备**的 GPU 物理仿真专题学习资料与前沿研究文档库。内容覆盖从**线性代数、优化理论、计算力学、GPU 微架构**等零基础必备地基，到 **PCG/Lanczos、Schwarz/Chebyshev、摩擦接触 NCP/ADMM、Anderson 加速与混合精度迭代精修** 等核心数值方法，最终直达当前 GPU 物理仿真三大前沿方向（高刚度无穿透可变形体 IPC、闭环多刚体硬接触 NCP、GPU 原生强化学习物理引擎）的**原创 SOTA 算法原理、逐步公式推导与实证研究报告**。

> **编写定位**：面向零基础入门读者，但**不牺牲数学严谨性**——每个重要概念都设有独立文档从定义出发讲透，所有关键公式均给出**逐步推导过程与几何/物理直觉**，拒绝“只给结论不讲为什么”的浅层科普。

---

## 🗺️ 全局学习路线图（推荐按顺序阅读）

```mermaid
flowchart TD
    subgraph M1["第一模块：零基础核心地基 (01-foundations)"]
        F1["01 线性代数与病态系统<br/>SPD / 特征值 / 条件数 / Cholesky / Schur 补"]
        F2["02 数值优化与 KKT 理论<br/>梯度 / Hessian / 牛顿法 / 拉格朗日 / 凸投影"]
        F3["03 计算力学基础<br/>隐式欧拉变分等价 / FEM 弹性 / 最大与约简坐标"]
        F4["04 GPU 微架构与 Roofline<br/>SM / Warp / L2 缓存 / CUDA Graph / 混合精度"]
        F1 --> F2 --> F3
        F1 --> F4
    end

    subgraph M2["第二模块：核心数值求解器推导 (02-core-solvers)"]
        S1["01 共轭梯度 PCG、Lanczos 与谱消元"]
        S2["02 区域分解 Schwarz 与 Chebyshev 平滑"]
        S3["03 摩擦接触 NCP、De Saxcé 双势与 PADMM"]
        S4["04 Anderson 加速、Ruiz 平衡与混合精度精修"]
    end

    subgraph M3["第三至五模块：三大前沿方向与原创 SOTA"]
        DA["方向 A：高刚度可变形体 IPC<br/>Stiff-GIPC → Ritz-Cheb-IPC"]
        DB["方向 B：闭环多刚体硬接触<br/>Kamino → Warp-Parallel SRA-MP-NCP"]
        DC["方向 C：GPU 原生 RL 物理引擎<br/>MuJoCo Warp / InstantMimic → WC-Mimic"]
    end

    subgraph M6["第六模块：完整研究与实验总报告 (06-research-reports)"]
        R1["01 前沿论文全景深度调研报告"]
        R2["02 阶段一瓶颈剖析与基准实验报告"]
        R3["03 阶段二三大方向原创 SOTA 实测报告"]
    end

    F1 & F2 --> S1 & S2
    F2 & F3 --> S3
    F1 & F2 & F4 --> S4

    S1 & S2 & F3 & F4 --> DA
    S3 & S4 & F4 --> DB
    F2 & F3 & F4 --> DC

    DA & DB & DC --> R1 & R2 & R3
```

---

## 📚 文档目录与分阶段学习指南

### 第一模块：零基础核心数学、力学与 GPU 架构地基（`01-foundations/`）
> **目标**：打通理解现代物理仿真论文的全部前置知识壁垒。即使此前只学过基础微积分和矩阵乘法，也可独立读通本模块。

| 序号 | 文档 | 核心主题与数学推导重点 | 前置依赖 |
| :---: | :--- | :--- | :---: |
| 1.1 | [线性代数与数值病态分析](01-foundations/01-linear-algebra-and-conditioning.md) | 对称正定矩阵（SPD）、特征分解与能量范数、条件数 $\kappa(A)$ 与误差放大证明、Cholesky 分解（$LL^\top$）递推推导、**块矩阵 Schur 补精确推导** | 基础矩阵运算 |
| 1.2 | [数值优化与约束 KKT 理论](01-foundations/02-optimization-and-kkt-theory.md) | 梯度/Hessian 与泰勒展开、牛顿法局部二次收敛性证明、无约束到等式/不等式约束的拉格朗日对偶、**KKT 最优性条件推导**、凸集欧氏投影与变分不等式 | 1.1 |
| 1.3 | [计算力学与离散时间积分基础](01-foundations/03-computational-mechanics-basics.md) | 牛顿-欧拉方程与广义坐标、**隐式欧拉时间积分等价于极小化增量势（Incremental Potential）的严格证明**、有限元（FEM）变形梯度 $\mathbf{F}$ 与弹性势能、树状约简坐标 vs 最大坐标对比 | 1.1, 1.2 |
| 1.4 | [GPU 硬件微架构、Roofline 与 CUDA Graph](01-foundations/04-gpu-architecture-and-roofline.md) | SM / Warp / SIMT 执行模型、全局显存 vs L2 Cache vs 寄存器层级、**Roofline 算术强度与内存带宽墙定量计算**、Kernel 启动开销与 CUDA Graph 原理、FP32/FP64/BF16 精度与吞吐差异 | 无 |

---

### 第二模块：核心数值求解器完整推导（`02-core-solvers/`）
> **目标**：把论文中最频繁出现、最容易“看公式发懵”的四大类数值算法逐行推导清楚。

| 序号 | 文档 | 核心主题与数学推导重点 | 前置依赖 |
| :---: | :--- | :--- | :---: |
| 2.1 | [共轭梯度 PCG、Lanczos 三对角化与谱消元](02-core-solvers/01-pcg-lanczos-and-deflation.md) | 最速下降为何“锯齿”、$A$-共轭正交性与 PCG 每步标量 $(\alpha_k,\beta_k)$ 推导、条件数收敛界 $(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1})^k$、**由 PCG 标量零成本导出 Lanczos 三对角阵 $T_m$**、$A$-正交 Galerkin 谱消元证明 | 1.1, 1.2 |
| 2.2 | [区域分解 Schwarz 与 Chebyshev 多项式平滑](02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) | 为什么高频误差与低频误差必须分治、加性 Schwarz（MAS）与乘性 V-Cycle 误差传播算子推导、粗网格 Galerkin 算子 $A_c = P^\top A P$、**Chebyshev 多项式极小极大性质与最优阻尼根推导** | 1.1, 2.1 |
| 2.3 | [摩擦接触 NCP、De Saxcé 双势与 Proximal-ADMM](02-core-solvers/03-contact-ncp-coulomb-and-admm.md) | Signorini 单边接触与库仑摩擦锥 $\mathcal{K}_\mu$、**为何经典摩擦非关联（导致虚假抬升）及 De Saxcé 偏移算子推导**、Schur 补导出 Delassus 矩阵 $D = JM^{-1}J^\top$、**3D 库仑锥闭式欧氏投影完整 KKT 推导**、PADMM 与 Nesterov 重启推导 | 1.2, 1.3 |
| 2.4 | [Anderson 加速、Ruiz 平衡与混合精度迭代精修](02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md) | 不动点迭代与 Type-II Anderson($m$) 最小二乘 Gram 方程推导（为何高阶 `m=4` 胜过 `m=1`）、Ruiz 对称对角平衡收敛机制、**FP32 分解 + FP64 迭代精修误差逐阶压缩证明（$\kappa u_{32} < 1$ 条件）** | 1.1, 1.4, 2.3 |

---

### 第三至五模块：三大前沿方向与原创 SOTA 算法精讲

#### 第三模块：方向 A — 极高刚度可变形体与无穿透接触（`03-domain-a-deformable-ipc/`）
- **[3.1 IPC 与 Stiff-GIPC 核心算法推导](03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)**：对数屏障 $b(d)$ 与 CCD 无穿透证明、12-DOF 仿射体动力学（ABD）、连通性增强多级 Schwarz（CE-MAS）、**$C^2$ 三次应变限制解析特征值与天然全局凸性完整证明**、两层哈希规约与对称 SRBK SpMV。
- **[3.2 原创 SOTA：Ritz-Cheb-IPC 原理与推导](03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md)**：跨牛顿 Lanczos-Ritz 谱消元在动态接触集剧烈跳变下的鲁棒性分析、`Cheb-V-MAS`、接触拓扑感知 Eisenstat-Walker、**Ghysels–Vanroose 单归约流水线 PCG 代数重排证明**、FP32 L2 驻留 vs FP64 带宽墙 Roofline 剖析与混合精度协同实测。

#### 第四模块：方向 B — 闭环多刚体与硬接触 NCP（`04-domain-b-closed-loop-rigid-body/`）
- **[4.1 Kamino 闭环刚体动力学与并行架构解析](04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md)**：为何闭环机构会击穿树状约简坐标、最大坐标与 Moreau-Jean 中点格式推导、300 约束维相变（Block-LLT vs Matrix-Free 共轭残差 CR）、异构世界与 `wp.capture_while` CUDA Graph。
- **[4.2 原创 SOTA：Warp-Parallel SRA-MP-NCP 原理与推导](04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md)**：真实 6 闭环机器人 41 万倍对角病态剖析、精确双边 Schur 凝聚（$252\to 24$，FLOP 降 $110\times$）、**逐行 Ruiz 破坏 3D 库仑锥的反例与保锥块各向同性 Ruiz 不变性严格证明**、32-Lane Warp 协同单核寄存器 `Anderson(4)` 与复用 FP32 $L_b$ 的按需 FP64 双边精修。

#### 第五模块：方向 C — GPU 原生 RL 物理引擎协同优化（`05-domain-c-gpu-rl-physics/`）
- **[5.1 MuJoCo Warp 与 InstantMimic 系统剖析](05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)**：强化学习 PPO 目标函数与仿真吞吐瓶颈、**MuJoCo 凸化接触原始空间无约束高斯-牛顿公式推导**（$H = M + J_a^\top D_a J_a$）、Kernel 碎片化与隐式同步停顿定量模型、Warp 融合内核与无条件掩码重置。
- **[5.2 原创 SOTA：WC-Mimic（BA-WarmStart + LPT WC-Newton）](05-domain-c-gpu-rl-physics/02-innovation-wc-mimic.md)**：从 `AD-WarmStart` 负向实验定位 MuJoCo Warp 缺失热启动代价守卫的数学机理、控制边界动作跳变门控 `BA-WarmStart`、**$O(W)$ 4 桶 LPT 持久工作窃取 Newton（`WC-Newton`）的波次排布分析与 Amdahl 单核极限**。

---

### 第六模块：完整研究与实证实验总报告（`06-research-reports/`）
> 经过全面隐私与环境脱敏的完整研究归档，适合在读完前五模块后作为系统复习与论文写作参考。

1. [前沿论文全景深度研究报告（StiffGIPC / Kamino / InstantMimic 及相关谱系）](06-research-reports/01-frontier-papers-survey.md)
2. [阶段一：GPU 物理仿真前沿优化思路剖析与基准实证实验报告](06-research-reports/02-phase1-bottleneck-experiments.md)
3. [阶段二：GPU 物理仿真三大方向原创 SOTA 创新研究与实测报告](06-research-reports/03-phase2-three-sota-innovations.md)

---

## 💡 建议学习节奏

- **第 1 周（打牢地基）**：精读 `01-foundations/` 全部 4 篇文档，务必亲手在草稿纸上推一遍 **Schur 补**、**KKT 条件**、**隐式欧拉变分等价** 与 **Roofline 算术强度**。
- **第 2 周（攻克求解器）**：精读 `02-core-solvers/` 全部 4 篇文档，建立“线性求解（PCG/Schwarz）↔ 非光滑接触（NCP/ADMM）↔ 加速精修（Anderson/Ruiz/MP-IR）”的完整数值方法论地图。
- **第 3–4 周（直达前沿 SOTA）**：按兴趣依次攻读方向 A、B、C（每方向两篇文档：先读基线论文拆解，再读原创 SOTA 改进推导），最后通读 `06-research-reports/` 串联全局视角与实验规律。
