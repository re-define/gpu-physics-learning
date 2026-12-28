# 0.0 导读：一个物理步、三类并行与常用记号

[全书目录](README.md) · [开始第一个推导](00-primer/01-from-motion-to-derivatives.md) · [按步骤手算一遍](00-primer/02-two-particles-one-step.md)

如果第一次接触导数和矩阵，先读第 1 节，然后转到 [0.1](00-primer/01-from-motion-to-derivatives.md)。其余部分是一份查阅用的索引，遇到新符号再回来查即可。

## 1. 一个物理步到底算什么

已知时刻 $t_n$ 的状态，求 $t_n+h$ 的状态。最简单的质点状态由位置 $x^n$ 和速度 $v^n$ 组成， $h$ 是物理时间步长。渲染一帧画面可能经历几个物理步。机器人控制器也可以隔几个物理步才更新一次指令。**物理步、渲染帧、控制周期和求解器的一次迭代分别计数。**

例如，控制周期是 $0.02$ 秒，物理步长是 $0.005$ 秒，一次动作覆盖 $4$ 个物理步。若每个物理步内部做 $8$ 轮迭代，累计 $32$ 轮求解后，物理时间只过去 $0.02$ 秒。

### 一种常见的隐式时间步

| 阶段 | 已知量与输出 | GPU 可以怎样分工 | 什么必须等 |
|---|---|---|---|
| 自由预测 | 由 $x^n,v^n$ 和已知外力得到预测状态 | 每质点或每刚体一个任务 | 所需的旧状态和控制量准备好 |
| 接触检测 | 从几何和运动范围得到候选对、距离、法向 | 按包围盒、图元对并行 | 生成候选、计数和分配存储 |
| 计算力或方程 | 单元势能、关节、接触形成梯度、矩阵或算子 | 每条弹簧、单元、接触对各算一份 | 合并写向同一自由度的贡献 |
| 求解 | 解出新位置、速度或接触冲量 | 行乘法、局部投影、独立世界 | 邻域迭代、全局点积或线搜索 |
| 提交状态 | 由接受的结果更新位置、速度、姿态 | 分量或刚体并行写入 | 下一步需要的量全部有效 |

有些模型不需要碰撞检测，显式方法也可能没有全局求解。采用 Newton 法时，接触、组装和求解会随当前近似反复更新。算法的耗时分布取决于场景，不能事先认定哪个阶段最慢。

### 三个并行尺度

1. **世界之间**。两个独立机器人场景可以分别推进。若把多个世界排在一段数组中，要保留世界边界。
2. **同一世界内**。不同单元可以同时计算局部贡献。若都要写一个顶点，需要分组、原子累加或按顶点收集。
3. **同一算子内**。一个点积可由多个线程分别相乘，再经过树形归约得到一个标量。使用该标量的下一步必须等待归约完成。

学习时先给每个量标注“哪个世界、哪个时间步、哪轮迭代、哪个元素”。[0.3 逐线程走读](00-primer/03-from-equations-to-gpu.md)会把这四个问题具体化。

## 2. 符号、维度和单位

正文常用粗体表示向量和矩阵，部分推导为简洁省略粗体。形状和本节的定义比字母大小写更可靠。默认向量为列向量。教学代码从 0 编号，部分数学求和从 1 开始，以求和上下限为准。

| 记号 | 定义与读法 |
|---|---|
| $a\in\mathbb R$， $x\in\mathbb R^n$， $A\in\mathbb R^{m\times n}$ | 实数、含 $n$ 个分量的列向量、 $m$ 行 $n$ 列的矩阵 |
| $x_i^n$， $y_i^{(j)}$ | 第 $n$ 个物理时刻的分量 $i$，或当前方程第 $j$ 轮近似的分量 $i$。 $h^2$ 则是步长的平方 |
| $\dot x,\ddot x$ | 位置对时间的一阶、二阶导数，即速度和加速度 |
| $A^T$ 或 $A^\top$ | 转置，$`(A^T)_{ij}=A_{ji}`$。 $(AB)^T=B^TA^T$ |
| $I,A^{-1},\operatorname{diag}(a,b)$ | 单位矩阵、可逆方阵的逆、对角线为 $a,b$ 的对角矩阵。 $A^{-1}b$ 在算法里通常意为解 $Ax=b$ |
| $u^Tv=\sum_i u_iv_i$ | 内积，输出标量。力与速度的内积是瞬时功率，单位瓦特 |
| $uv^T$， $u\times v$ | 前者是元素为 $u_iv_j$ 的矩阵，后者是三维向量叉积，常见于力矩 |
| $x^TAx$ | 二次型，先算 $Ax$，再与 $x$ 做内积。动能为 $\tfrac12v^TMv$ |
| $\lVert x\rVert_2,\lVert x\rVert_\infty$ | 欧氏长度 $\sqrt{\sum_i x_i^2}$ 与最大绝对分量 $\max_i\lvert x_i\rvert$ |
| $\lVert A\rVert_F,\lVert A\rVert_2$ | 元素平方和开根号，以及最大长度放大倍数 $\max_{x\ne0}\lVert Ax\rVert_2/\lVert x\rVert_2$ |
| $A\succ0,A\succeq0$ | 对称正定、对称半正定。前者对任意 $x\ne0$ 有 $x^TAx\gt 0$，后者允许等于零 |
| $\lVert x\rVert_A$ | 当 $A\succ0$ 时为 $\sqrt{x^TAx}$，称能量范数 |
| $\det A,\operatorname{tr}A$ | 方阵的行列式与迹。行列式表示有向体积缩放，迹为对角线元素之和 |
| $\arg\min_x f(x)$， $\min_x f(x)$ | 取最小值的自变量集合与最小值。解唯一时常直接写那个点 |
| $\text{s.t.}$， $0\le a\perp b\ge0$ | “满足约束”。互补条件表示 $a,b\ge0$ 且 $ab=0$，允许两者都为零 |
| $\Pi_{\mathcal K}(z)$ | 对非空闭凸集 $\mathcal K$，到 $z$ 的欧氏距离最小的点 |
| $O(n^2)$， $o(h^2)$ | 前者是渐近上界，后者表示除以 $h^2$ 后在 $h\to0$ 时趋于零。二者都不直接给出运行时间 |

### 怎样读梯度、雅可比与 Hessian

对标量函数 $f:\mathbb R^n\to\mathbb R$ 和向量函数 $c:\mathbb R^n\to\mathbb R^m$，

$$
(\nabla f)_i=\frac{\partial f}{\partial x_i},\qquad
J_{ij}=\frac{\partial c_i}{\partial x_j},\qquad
H_{ij}=\frac{\partial^2 f}{\partial x_i\partial x_j}.
$$

梯度有 $n$ 个分量，雅可比有 $m$ 行 $n$ 列，Hessian 为 $n\times n$。对小位移 $p$， $Jp$ 近似约束变化， $Hp$ 近似梯度变化。若 $A$ 对称，取 $f(x)=\tfrac12x^TAx-b^Tx$，则

```math
\begin{aligned}
f(x+p)-f(x)
&=\tfrac12(x^TAp+p^TAx)+\tfrac12 p^TAp-b^Tp\\[2pt]
&=(Ax-b)^Tp+\tfrac12p^TAp .
\end{aligned}
```

一次项系数是梯度 $Ax-b$，二次项矩阵是 Hessian $A$。若 $A$ 不对称，二次型只保留 $\tfrac12(A+A^T)$。详细演算见 [0.1](00-primer/01-from-motion-to-derivatives.md)。

### 怎样读 $JM^{-1}J^T$

设速度 $u\in\mathbb R^n$，约束空间冲量 $\lambda\in\mathbb R^m$， $J$ 为 $m\times n$，质量矩阵 $M$ 为 $n\times n$。从右向左做三步。

1. $J^T\lambda$ 得到作用于系统的广义冲量，维度 $n$。转置来自内积恒等式 $\lambda^T(Ju)=(J^T\lambda)^Tu$。
2. 解 $M\Delta u=J^T\lambda$，得到速度改变量，维度 $n$。
3. $J\Delta u$ 得到约束点相对速度的改变量，维度 $m$。因此映射 $D=JM^{-1}J^T$ 是 $m\times m$ 的 Delassus 算子。

例如两个单位质量， $J=[-1,\ 1]$， $M=I$，则 $D=2$。施加 $`1\ \mathrm{N\,s}`$ 的相对冲量，左点速度减 $1$、右点速度增 $1$，相对速度共增 $2\ \mathrm{m/s}$。

### 读到同名字母时先看所在方程

| 字母 | 常见的几种含义 | 如何区分 |
|---|---|---|
| $M$ | 质量矩阵或预条件矩阵 | $M\dot v=f$ 描述动力学， $Mz=r$ 出现在 PCG 迭代中 |
| $J$ | 雅可比或形变的体积比 | $Ju$ 输出速度， $\det F=J$ 输出一个标量 |
| $\lambda$ | 特征值、约束乘子、冲量或材料常数 | $Aq=\lambda q$ 与接触互补方程有不同定义 |
| $r$ | 线性残差、接触残差、从质心到接触点的向量或奖励 | 先找到定义式，切勿跨章节比较绝对值 |
| PD | 比例微分控制或投影动力学 | 一个产生控制力矩，一个交替做局部投影与全局求解 |
| warp / Warp | GPU 线程束或 NVIDIA Warp 编程框架 | 前者描述硬件执行，后者用于编写内核 |

**乘子单位随离散方程改变。** 在 $M\Delta v=J^T\lambda$ 中，平移接触的 $\lambda$ 是冲量。在 $M\Delta v=hJ^T\lambda$ 中则是平均力。若用 $M\Delta x=J^T\lambda$ 表示一步位置修正，对同一个平移接触， $\lambda$ 的单位是 $`\mathrm{kg\,m}`$，需除以 $h$ 才能与冲量比较。

## 3. 术语索引

### 数学与求解器

| 词 | 第一次遇到时抓住什么 | 详见 |
|---|---|---|
| SPD / PSD， $\kappa_2$ | 对称正定或半正定。对正定矩阵，二范数条件数等于最大与最小特征值之比 | [1.1](01-foundations/01-linear-algebra-and-conditioning.md) |
| Cholesky，Schur 补 | 正定矩阵可分解为 $LL^T$。消去一组未知量后，剩余方程含 Schur 补 | [1.1](01-foundations/01-linear-algebra-and-conditioning.md) |
| KKT，VI | Karush–Kuhn–Tucker 最优性条件和变分不等式。先核对可行性、约束资格及凸性 | [1.2](01-foundations/02-optimization-and-kkt-theory.md) |
| Newton，EW | Newton 用局部线性系统求方向，Eisenstat–Walker 按外层进展调整内层求解精度 | [1.2](01-foundations/02-optimization-and-kkt-theory.md)、[3.2](03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md) |
| PCG | Preconditioned Conjugate Gradient，预条件共轭梯度。标准形式要求系统和固定的预条件算子对称正定 | [2.1](02-core-solvers/01-pcg-lanczos-and-deflation.md) |
| Lanczos，Ritz，Deflation | 把大算子投到低维空间，以投影特征对近似谱信息。可用选出的子空间校正难消除的误差 | [2.1](02-core-solvers/01-pcg-lanczos-and-deflation.md) |
| MAS，V-cycle，Chebyshev | 多级加性 Schwarz、粗细层依次校正和多项式平滑。需分别检查对称性与收缩性 | [2.2](02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) |
| NCP，De Saxcé，PADMM | 非线性互补问题、非关联摩擦的速度修正、带近端项的交替方向乘子法 | [2.3](02-core-solvers/03-contact-ncp-coulomb-and-admm.md) |
| AA，Ruiz，MP-IR | Anderson 利用残差历史，Ruiz 做行列缩放，混合精度迭代精修用较准的残差改进近似解 | [2.4](02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md) |

### 力学、碰撞与控制

| 词 | 第一次遇到时抓住什么 | 详见 |
|---|---|---|
| DOF，FEM | 自由度表示独立运动分量。有限元法在网格单元上近似连续体，局部量要组装成全局量 | [1.3](01-foundations/03-computational-mechanics-basics.md) |
| 约简坐标，最大坐标 | 前者利用关节结构减少未知速度，后者给每个刚体独立速度，再列关节约束 | [1.3](01-foundations/03-computational-mechanics-basics.md) |
| $SO(3)$，四元数， $J$ | 三维旋转可用矩阵或单位四元数表示。速度雅可比把刚体速度映射到点或约束 | [1.5](01-foundations/05-3d-rotations-rigid-body-and-jacobians.md) |
| AABB，LBVH，GJK | 轴对齐包围盒、线性包围体层次结构、凸形状相交或距离查询 | [1.7](01-foundations/07-collision-detection-bvh-and-ccd.md) |
| CCD，ACCD | 连续碰撞检测关注一整段运动。加性 CCD 可给出保守推进步长 | [1.7](01-foundations/07-collision-detection-bvh-and-ccd.md) |
| IPC，ABD | Incremental Potential Contact 以屏障和可行步长处理接触。Affine Body Dynamics 用仿射映射描述近刚性部件 | [3.1](03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) |
| Delassus，P-BIR | 前者描述冲量与相对速度变化。后者是研究笔记中复用近端分解修正双边残差的方案 | [2.3](02-core-solvers/03-contact-ncp-coulomb-and-admm.md)、[4.2](04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md) |
| PD，Decimation | 比例微分控制把位置与速度误差转为力矩。控制分频规定每次动作覆盖几个物理步 | [1.9](01-foundations/09-rl-ppo-and-pd-control-basics.md) |
| MDP，GAE，PPO | 马尔可夫决策过程定义任务，广义优势估计从轨迹估计相对收益，近端策略优化更新策略 | [1.9](01-foundations/09-rl-ppo-and-pd-control-basics.md) |
| XPBD，VBD，MPM，SPH | 依次从约束、顶点、粒子与网格、粒子邻域组织计算 | [6.5](06-research-reports/05-parallel-methods-survey.md) |

### GPU 和并行计算

| 词 | 第一次遇到时抓住什么 | 详见 |
|---|---|---|
| Kernel，grid，block，warp，SM | 内核启动一个线程网格，网格分块，块内线程组成线程束。流式多处理器执行这些线程块 | [0.3](00-primer/03-from-equations-to-gpu.md)、[1.4](01-foundations/04-gpu-architecture-and-roofline.md) |
| Gather，scatter，atomic，reduction | 从多处读取、向多处写入、原子更新、把许多输入合成少数结果 | [0.3](00-primer/03-from-equations-to-gpu.md) |
| Stream，CUDA Graph | 流给命令规定次序，执行图记录工作和依赖，适合重复提交 | [1.4](01-foundations/04-gpu-architecture-and-roofline.md) |
| Roofline，LPT | 前者用算术强度估算性能上界，后者优先调度预计耗时长的任务 | [1.4](01-foundations/04-gpu-architecture-and-roofline.md)、[5.2](05-domain-c-gpu-rl-physics/02-innovation-wc-mimic.md) |
| COO，CSR，BSR，SpMV，RCM | 坐标、压缩行和压缩块行存储，稀疏矩阵乘向量，以及以减小带宽为目标的图重排 | [1.6](01-foundations/06-sparse-matrices-and-gpu-data-structures.md) |
| FP64，FP32，FP16，BF16 | 存储位数、有效精度和指数范围不同，选取时还要看误差放大和累加精度 | [1.8](01-foundations/08-floating-point-and-numerical-stability.md) |

[开始 0.1](00-primer/01-from-motion-to-derivatives.md) · [直接进入 1.1](01-foundations/01-linear-algebra-and-conditioning.md) · [返回目录](README.md)
