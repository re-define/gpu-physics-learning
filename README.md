# GPU 物理仿真与并行计算

物理仿真的基本任务是根据当前状态、外力和约束，求出下一时刻的位置与速度。以弹簧网络为例，单条弹簧的内力只取决于两个端点的位置，多个弹簧却可能同时作用于同一质点。采用隐式积分后，各点的新位置还需满足同一组耦合方程。这两类依赖分别决定了力的累加方式和求解器的并行结构。

本讲义从两质点系统出发，依次讨论时间离散、数值求解及其在 GPU 上的实现。入门部分以四则运算和一元一次方程为先修基础，随推导引入微积分、矩阵运算和线程索引。例题与习题均可用纸笔完成，无需配置 CUDA 环境。

[导论与符号表](00-start-here-guide-and-glossary.md) · [第一节　位移、力与势能](00-primer/01-from-motion-to-derivatives.md) · [专题报告　GPU 物理仿真中的并行求解与训练调度](06-research-reports/00-three-paper-brief.md)

## 0　两质点模型与并行实现

| 章节 | 主要内容 |
|---|---|
| [0.1 位移、力与势能](00-primer/01-from-motion-to-derivatives.md) | 由差商定义速度和加速度，由势能的一阶、二阶导数得到内力和刚度 |
| [0.2 两质点系统的时间离散](00-primer/02-two-particles-one-step.md) | 推导后向欧拉方程 $Ay=b$，比较直接消元与 Jacobi 迭代，分析动量守恒与能量耗散 |
| [0.3 弹簧链的并行计算](00-primer/03-from-equations-to-gpu.md) | 由离散方程确定线程索引、数组边界、写入权限和同步范围 |
| [0.4 综合习题与参考解答](00-primer/04-exercises.md) | 八道习题，涵盖力学建模、离散误差、迭代收敛与并行实现 |

[两质点系统的 Jacobi 迭代图解](00-primer/pair.html)与 0.2 节采用相同的初值和记号。下载后可用浏览器离线查看各轮迭代的输入、逐行计算与残差。

## 1–2　基础理论与数值求解

线性弹性问题的先修顺序为 1.1 → 1.3 → 1.4 → 1.6 → 1.8 → 2.1，分别对应矩阵性质、时间离散、线程组织、稀疏存储、舍入误差与迭代求解。非线性问题涉及 1.2 节的最优性条件，刚体接触还需 1.5 节的运动学与 1.7 节的碰撞检测。

### 1　数学、力学与计算基础

| 编号 | 章节 | 理论与方法 |
|---|---|---|
| 1.1 | [线性代数与条件数](01-foundations/01-linear-algebra-and-conditioning.md) | 正定性、谱分解、误差界、Cholesky 分解与 Schur 补 |
| 1.2 | [数值优化与 KKT 条件](01-foundations/02-optimization-and-kkt-theory.md) | Taylor 展开、Newton 方向、局部收敛、互补条件、凸投影 |
| 1.3 | [时间积分与有限元](01-foundations/03-computational-mechanics-basics.md) | 振子稳定性、增量势、变形梯度与单元力 |
| 1.4 | [GPU 执行模型与 Roofline](01-foundations/04-gpu-architecture-and-roofline.md) | 线程束与块、访存和同步、性能上界、CUDA Graph 与尾部负载 |
| 1.5 | [刚体运动与约束雅可比](01-foundations/05-3d-rotations-rigid-body-and-jacobians.md) | 旋转、角速度、惯量与速度雅可比矩阵的构造 |
| 1.6 | [稀疏矩阵与并行原语](01-foundations/06-sparse-matrices-and-gpu-data-structures.md) | COO、CSR、BSR、重排、着色、原子操作与归约 |
| 1.7 | [碰撞检测与 CCD](01-foundations/07-collision-detection-bvh-and-ccd.md) | 包围盒、空间排序、最近距离、连续轨迹上的保守步长 |
| 1.8 | [浮点运算与数值稳定性](01-foundations/08-floating-point-and-numerical-stability.md) | 数的间距、舍入单位、相消、非结合性、精度选择 |
| 1.9 | [强化学习与关节控制](01-foundations/09-rl-ppo-and-pd-control-basics.md) | 从控制周期到物理子步、隐式 PD、优势估计和 PPO |

### 2　数值求解方法

| 编号 | 章节 | 先修章节 | 主要并行依赖 |
|---|---|---|---|
| 2.1 | [PCG、Lanczos 与子空间校正](02-core-solvers/01-pcg-lanczos-and-deflation.md) | 1.1、1.6、1.8 | 稀疏乘法可以按行并行，步长依赖全局点积 |
| 2.2 | [Schwarz、粗网格与 Chebyshev](02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) | 2.1 | 子域独立求解、共享节点归并与粗空间通信 |
| 2.3 | [摩擦接触、NCP 与近端 ADMM](02-core-solvers/03-contact-ncp-coulomb-and-admm.md) | 1.2、1.5 | 接触锥可分块投影，刚体运动产生跨接触耦合 |
| 2.4 | [Anderson、Ruiz 与混合精度精修](02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md) | 1.1、1.8、2.3 | 小型最小二乘、缩放、三角求解和高精度残差 |

## 3–5　应用研究

| 研究对象 | 先修章节与主线专题 | 2025–2026 近期前沿专题 | 分析内容 |
|---|---|---|---|
| A  布料、软体和高刚度接触 | 1.3、1.7、2.1、2.2 → [3.1 IPC 与 StiffGIPC](03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) → [3.2 Ritz、Chebyshev 与 PCG](03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md) | [3.3 AGIPC](03-domain-a-deformable-ipc/03-agipc-algebraic-coarsening.md) · [3.4 无屏障弹性动力学](03-domain-a-deformable-ipc/04-barrier-free-elastodynamics.md) · [3.5 Divide and Truncate](03-domain-a-deformable-ipc/05-divide-and-truncate-multiphysics.md) · [3.6 DiffGIPC](03-domain-a-deformable-ipc/06-diffgipc-differentiable-contact.md) | 弹性与接触装配、代数粗化、无屏障增广拉格朗日、多物理半空间截断与混合坐标伴随求导 |
| B  机器人闭环、关节和摩擦 | 1.5、2.3、2.4 → [4.1 Kamino](04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md) → [4.2 双边凝聚与精修](04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md) | [4.3 ComFree-Sim](04-domain-b-closed-loop-rigid-body/03-comfree-sim-analytical-contact.md) · [4.4 CQDC-Warp](04-domain-b-closed-loop-rigid-body/04-cqdc-warp-differentiable-contact.md) · [4.5 FLASH](04-domain-b-closed-loop-rigid-body/05-flash-parallel-ncp-manipulation.md) | 闭环双边消元、无互补闭式接触、可微凸准静态操作与高分辨柔性体操作并行 NCP |
| C  多世界仿真与强化学习 | 1.4、1.5、1.9 → [5.1 MuJoCo Warp 与 InstantMimic](05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md) → [5.2 热启动与任务分桶](05-domain-c-gpu-rl-physics/02-innovation-wc-mimic.md) | [5.3 mjlab](05-domain-c-gpu-rl-physics/03-mjlab-mujoco-warp-framework.md) · [5.4 MimicNow](05-domain-c-gpu-rl-physics/04-mimicnow-world-model-curricula.md) · [5.5 GRASP](05-domain-c-gpu-rl-physics/05-grasp-gradient-guided-sampling.md) | 管理器式学习框架、世界模型课程与全覆盖模仿、归档样本代理梯度引导采样 |
| 扩展  粒子、流体、可微仿真 | 0.3、1.3、1.6 → [6.5 并行仿真方法比较](06-research-reports/05-parallel-methods-survey.md) | [6.7 近期前沿进展综述（2025–2026）](06-research-reports/07-recent-2025-2026-advances.md) | 粒子与网格双向传输、邻域读取、反向传播与近期十项代表工作的横向谱系对照 |

## 6　专题推导与文献综述

| 章节 | 研究内容 |
|---|---|
| [专题报告　GPU 物理仿真中的并行求解与训练调度](06-research-reports/00-three-paper-brief.md) | StiffGIPC、Kamino 与 InstantMimic 的研究背景、方法贡献与待验证假设 |
| [6.1 三项代表性工作的比较分析](06-research-reports/01-frontier-papers-survey.md) | 结合原文讨论预条件器的节点聚合、约束误差的判定和训练阶段的计算依赖 |
| [6.2 弹簧网络的无矩阵求解](06-research-reports/02-matrix-free-elasticity.md) | 从边的伸长量推导刚度矩阵 $K=B^TWB$，分析三维弹簧的轴向和横向曲率 |
| [6.3 单点接触的三种模型](06-research-reports/03-one-contact-three-models.md) | 在相同初始条件下比较硬约束、单侧弹簧与屏障模型 |
| [6.4 批量线性求解与停止准则](06-research-reports/04-batched-solves-and-stopping.md) | 比较各系统独立求解与共享步长下的共轭梯度迭代，讨论分段归约和独立停止 |
| [6.5 并行仿真方法比较](06-research-reports/05-parallel-methods-survey.md) | 对照约束法、顶点法、粒子网格法、流体仿真与可微物理中的局部运算和全局依赖 |
| [6.6 研究假设与适用条件](06-research-reports/06-research-questions.md) | 分析残差重算、粗空间复用、闭环精修、任务调度、粒子归并和接触梯度的适用范围 |
| [6.7 近期前沿进展综述（2025–2026）](06-research-reports/07-recent-2025-2026-advances.md) | 系统汇总并横向比较近一年十项前沿工作的数学模型、并行瓶颈、梯度范式与比较口径 |

[调研周报　2026 年 12 月 31 日](06-research-reports/weekly/2026-12-31.md) · [Word 版](06-research-reports/weekly/2026-12-31.docx?raw=true)

## 误差分析索引

| 现象 | 分析依据 | 对应章节 |
|---|---|---|
| 方程两侧的维度或单位不一致 | 映射的定义域、值域与乘子量纲 | [符号表](00-start-here-guide-and-glossary.md)、[0.1](00-primer/01-from-motion-to-derivatives.md) |
| 线性残差满足容差，轨迹仍有明显偏差 | 时间离散、条件数与重算残差 | [0.2](00-primer/02-two-particles-one-step.md)、[1.1](01-foundations/01-linear-algebra-and-conditioning.md)、[1.8](01-foundations/08-floating-point-and-numerical-stability.md) |
| 并行与串行结果存在差异 | 数据版本、世界边界、写入冲突与浮点求和顺序 | [0.3](00-primer/03-from-equations-to-gpu.md)、[1.6](01-foundations/06-sparse-matrices-and-gpu-data-structures.md) |
| 迭代次数减少，单步耗时未降低 | 预处理成本、访存量、归约和同步开销 | [1.4](01-foundations/04-gpu-architecture-and-roofline.md)、[6.6](06-research-reports/06-research-questions.md) |
