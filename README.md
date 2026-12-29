# GPU 物理仿真与并行计算

把两个质点用弹簧连接，给定这一刻的位置和速度，下一刻它们在哪里？如果把一根弹簧换成一张网格，再让 GPU 同时计算几千个互不相连的场景，**哪些量能同时算，哪些量必须等，怎样知道答案算对了？**

这套中文讲义从这个问题出发，依次学习力学建模、时间离散、数值求解和 GPU 实现。入门只需要四则运算和一元一次方程。导数、矩阵乘法和线程索引会在首次使用时推导。阅读和纸笔练习无需安装 CUDA。

**从 [0.1 位移、力与导数](00-primer/01-from-motion-to-derivatives.md) 开始。** 想先了解一整个物理步，读 [0.0 导读与术语表](00-start-here-guide-and-glossary.md)。仓库使用 Markdown 数学公式，可直接在 GitHub 阅读。

**专题报告** · [GPU 物理仿真中的并行求解与训练调度](06-research-reports/00-three-paper-brief.md)对照 StiffGIPC、Kamino 与 InstantMimic 及其前期工作，分析接触装配、闭环约束求解和训练同步中的并行依赖。

## 第一轮，算清楚一个物理步

| 次序 | 章节 | 读完后能独立完成 |
|---|---|---|
| 1 | [0.1 从位移到力](00-primer/01-from-motion-to-derivatives.md) | 从差商得到速度，从弹簧势能求两端力和刚度矩阵 |
| 2 | [0.2 两个质点的一步](00-primer/02-two-particles-one-step.md) | 从牛顿定律推出 $Ay=b$，直接消元，再手算四轮 Jacobi，用动量和能量检查结果 |
| 3 | [0.3 从方程到 GPU](00-primer/03-from-equations-to-gpu.md) | 写出一行更新公式，映射到线程，找出跨世界读错、原地覆盖和共享写入 |
| 4 | [0.4 八道纸笔自测与解答](00-primer/04-exercises.md) | 区分模型、时间离散、求解误差与并行实现问题 |

[两质点图解](00-primer/pair.html)与 0.2 使用同一组符号。下载该文件后可用浏览器离线打开，逐轮查看旧值、两个线程的计算和新值。Markdown 正文包含全部推导和手算表。

**第一个检查点**是能解释下面三件事。为什么同一个弹簧的两端受力相反？为什么隐式欧拉的方程已解准，机械能仍有损失？为什么每个线程只写自己的下标，仍可能读到错误的邻居值？若有一项说不清，回到对应小节即可。

## 第二轮，把基础连起来

先读 **1.1 → 1.3 → 1.4 → 1.6 → 1.8 → 2.1**，把同一个线性系统从纸上推到 GPU。遇到极小化或约束时插入 1.2。刚体、碰撞和强化学习按方向选读。每章的公式可先追踪维度和单位，再推导一次，最后对照章节末尾的自测。

### 基础

| 编号 | 章节 | 应掌握的推导或判断 |
|---|---|---|
| 1.1 | [线性代数与条件数](01-foundations/01-linear-algebra-and-conditioning.md) | 正定性、谱分解、误差界、Cholesky 分解与 Schur 补 |
| 1.2 | [数值优化与 KKT 条件](01-foundations/02-optimization-and-kkt-theory.md) | Taylor 展开、Newton 方向、局部收敛、互补条件、凸投影 |
| 1.3 | [时间积分与有限元](01-foundations/03-computational-mechanics-basics.md) | 振子稳定性、增量势、变形梯度与单元力 |
| 1.4 | [GPU 执行模型与 Roofline](01-foundations/04-gpu-architecture-and-roofline.md) | 线程束与块、访存和同步、性能上界、CUDA Graph 与尾部负载 |
| 1.5 | [刚体运动与约束雅可比](01-foundations/05-3d-rotations-rigid-body-and-jacobians.md) | 旋转、角速度、惯量、如何从点速度构造 $J$ |
| 1.6 | [稀疏矩阵与并行原语](01-foundations/06-sparse-matrices-and-gpu-data-structures.md) | COO、CSR、BSR、重排、着色、原子操作与归约 |
| 1.7 | [碰撞检测与 CCD](01-foundations/07-collision-detection-bvh-and-ccd.md) | 包围盒、空间排序、最近距离、连续轨迹上的保守步长 |
| 1.8 | [浮点运算与数值稳定性](01-foundations/08-floating-point-and-numerical-stability.md) | 数的间距、舍入单位、相消、非结合性、精度选择 |
| 1.9 | [强化学习与关节控制](01-foundations/09-rl-ppo-and-pd-control-basics.md) | 从控制周期到物理子步、隐式 PD、优势估计和 PPO |

### 求解器

| 编号 | 章节 | 先读 | 阅读时追踪的 GPU 依赖 |
|---|---|---|---|
| 2.1 | [PCG、Lanczos 与子空间校正](02-core-solvers/01-pcg-lanczos-and-deflation.md) | 1.1、1.6、1.8 | 稀疏乘法可以按行并行，步长依赖全局点积 |
| 2.2 | [Schwarz、粗网格与 Chebyshev](02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) | 2.1 | 子域独立求解、共享节点归并与粗空间通信 |
| 2.3 | [摩擦接触、NCP 与近端 ADMM](02-core-solvers/03-contact-ncp-coulomb-and-admm.md) | 1.2、1.5 | 接触锥可分块投影，刚体运动产生跨接触耦合 |
| 2.4 | [Anderson、Ruiz 与混合精度精修](02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md) | 1.1、1.8、2.3 | 小型最小二乘、缩放、三角求解和高精度残差 |

## 第三轮，选一条应用路线

| 你关心的问题 | 推荐顺序 | 读完尝试画出的数据流 |
|---|---|---|
| A  布料、软体和高刚度接触 | 1.3、1.7、2.1、2.2 → [3.1 IPC 与 StiffGIPC](03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) → [3.2 Ritz、Chebyshev 与 PCG](03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md) | 单元与接触对如何写入顶点、矩阵块和搜索方向 |
| B  机器人闭环、关节和摩擦 | 1.5、2.3、2.4 → [4.1 Kamino](04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md) → [4.2 双边凝聚与精修](04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md) | 刚体速度如何映射到接触点，冲量又如何传回刚体 |
| C  多世界仿真与强化学习 | 1.4、1.5、1.9 → [5.1 MuJoCo Warp 与 InstantMimic](05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md) → [5.2 热启动与任务分桶](05-domain-c-gpu-rl-physics/02-innovation-wc-mimic.md) | 同一世界的子步依赖、独立世界的调度与训练同步 |
| 扩展  粒子、流体、可微仿真 | 0.3、1.3、1.6 → [6.5 多种并行方法对读](06-research-reports/05-parallel-methods-survey.md) | 粒子与网格的双向传输、邻域读取和反向传播 |

## 第四轮，用三个问题检验理解

这三篇可以独立阅读。刚读完入门部分，先做第一个问题的一维算例即可。若走多世界路线，也可以读完 2.1 后直接看第三个问题。

| 问题 | 先用纸笔推出 | 再看 GPU 上的实现 |
|---|---|---|
| [6.2 弹簧网能否不存刚度矩阵](06-research-reports/02-matrix-free-elasticity.md) | 从边的伸长推出 $K=B^TWB$，再推三维弹簧的轴向和横向曲率 | 按边散射、按节点收集、无矩阵乘法 |
| [6.3 同一次落地，哪种接触才算正确](06-research-reports/03-one-contact-three-models.md) | 从同一惯性项推出硬约束、单侧弹簧与屏障的不同解 | 独立投影、共享刚体上的耦合、可行步长归约 |
| [6.4 互不接触的世界为什么会互相影响](06-research-reports/04-batched-solves-and-stopping.md) | 两个标量方程的独立与共用 CG 步长，整体与局部误差的关系 | 按世界分段归约、独立停止、冻结状态 |

## 论文阅读与改进方向

- [6.1 主线论文怎么读](06-research-reports/01-frontier-papers-survey.md)从 StiffGIPC、Kamino、InstantMimic 区分建模、求解和执行顺序的改动。
- [6.5 其他工作如何并行](06-research-reports/05-parallel-methods-survey.md)对照 XPBD、Projective Dynamics、VBD、MPM、SPH、刚体接触和可微物理，比较未知量、局部计算和全局依赖。
- [6.6 六个待验证的改进方向](06-research-reports/06-research-questions.md)讨论真实残差检查、粗空间复用、闭环精修、任务调度、粒子归并和接触梯度。每个问题都区分可推导的结论与仍需验证的假设。

## 遇到困难时如何定位

| 现象 | 先检查 | 回到 |
|---|---|---|
| 看不懂一串矩阵乘法 | 每个量的输入、输出、形状和单位 | [符号表](00-start-here-guide-and-glossary.md)、[0.1](00-primer/01-from-motion-to-derivatives.md) |
| 残差达标但轨迹仍不合理 | 模型、步长、单位、条件数与真实残差 | [0.2](00-primer/02-two-particles-one-step.md)、[1.8](01-foundations/08-floating-point-and-numerical-stability.md) |
| 改为并行后结果改变 | 数组版本、边界、写者个数、求和顺序 | [0.3](00-primer/03-from-equations-to-gpu.md)、[1.6](01-foundations/06-sparse-matrices-and-gpu-data-structures.md) |
| 迭代次数少了却没有更快 | 预处理、访存、归约和整个物理步的耗时 | [1.4](01-foundations/04-gpu-architecture-and-roofline.md)、[6.6](06-research-reports/06-research-questions.md) |
