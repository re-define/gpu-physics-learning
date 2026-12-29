# 0.0 物理时间步、并行层次与符号约定

[全书目录](README.md) · [0.1 位移、力与势能](00-primer/01-from-motion-to-derivatives.md) · [0.2 时间离散](00-primer/02-two-particles-one-step.md)

## 1. 物理时间与求解过程

对质点系统，位置 $x^n$ 与速度 $v^n$ 给出时刻 $t_n$ 的状态。一个物理时间步将该状态推进到 $t_{n+1}=t_n+h$，其中 $h$ 为物理步长。求解隐式方程通常需要多次迭代。第 $j$ 次迭代所得的近似值与第 $j+1$ 次近似值对应同一个物理时刻。

控制周期、渲染周期和物理步长可以不同。例如，若控制周期为 $0.02$ 秒、物理步长为 $0.005$ 秒，则每条控制指令作用于四个物理步。即使每步需迭代八次，三十二次迭代合计推进的物理时间仍为 $0.02$ 秒。

### 1.1 隐式积分的计算阶段

| 阶段 | 输入与输出 | 并行单元 | 数据依赖 |
|---|---|---|---|
| 自由预测 | 由 $x^n,v^n$ 和外力计算预测状态 | 质点或刚体 | 旧状态和当前控制量 |
| 接触检测 | 由几何与运动范围确定候选对、距离及法向 | 包围盒或图元对 | 候选对的生成、计数与存储分配 |
| 方程装配 | 由单元势能、关节与接触条件构造梯度、矩阵或算子 | 弹簧、单元或接触对 | 同一自由度上的局部贡献需累加 |
| 方程求解 | 计算新位置、速度或接触冲量 | 矩阵行、局部投影或独立系统 | 邻域迭代、全局点积或线搜索 |
| 状态更新 | 由接受的解更新位置、速度和姿态 | 分量或刚体 | 下一时间步读取更新后的状态 |

上述划分以含接触的隐式积分为例。若采用 Newton 法，接触检测、方程装配与线性求解可能在同一物理步内重复进行。无接触的显式质点模型通常只需计算内外力并更新状态。

### 1.2 并行层次

**独立系统之间。** 每个具有独立状态、边界条件和外力的仿真实例称为一个世界。多个世界可在同一批次推进。连续的存储地址可能跨越世界边界，因此邻接关系须依据世界内的局部编号确定。

**单个系统内部。** 单元对内力和刚度的贡献可以独立计算。若两个单元共享顶点，则装配时须按顶点收集、分色处理或原子累加。

**单个算子内部。** 点积可分解为逐项乘法与树形归约。前者得到一组局部乘积，后者按层合并为标量。凡依赖该标量的计算，都须等到相应系统的归约完成。

[0.3 节](00-primer/03-from-equations-to-gpu.md)以弹簧链为例，分别用 $w,n,j,i$ 表示世界、时间步、迭代轮次和质点编号。四个下标共同确定一次运算所需的数据。

## 2. 符号、维度与量纲

本文默认向量为列向量。向量和矩阵的维度以定义式为准，部分推导省略粗体。代码中的数组从 0 开始编号，数学求和的范围以各式上下限为准。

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
| $\lVert A\rVert_F,\lVert A\rVert_2$ | Frobenius 范数为各元素平方和的平方根，谱范数为最大长度放大倍数 $\max_{x\ne0}\lVert Ax\rVert_2/\lVert x\rVert_2$ |
| $A\succ0,A\succeq0$ | 对称正定、对称半正定。前者对任意 $x\ne0$ 有 $x^TAx\gt 0$，后者允许等于零 |
| $\lVert x\rVert_A$ | 当 $A\succ0$ 时为 $\sqrt{x^TAx}$，称能量范数 |
| $\det A,\operatorname{tr}A$ | 方阵的行列式与迹。行列式表示有向体积缩放，迹为对角线元素之和 |
| $\arg\min_x f(x)$， $\min_x f(x)$ | 取最小值的自变量集合与最小值。解唯一时常直接写那个点 |
| $\text{s.t.}$， $0\le a\perp b\ge0$ | “满足约束”。互补条件表示 $a,b\ge0$ 且 $ab=0$，允许两者都为零 |
| $\Pi_{\mathcal K}(z)$ | 对非空闭凸集 $\mathcal K$，到 $z$ 的欧氏距离最小的点 |
| $O(n^2)$， $o(h^2)$ | 前者是渐近上界，后者表示除以 $h^2$ 后在 $h\to0$ 时趋于零。二者都不直接给出运行时间 |

### 2.1 梯度、雅可比矩阵与 Hessian 矩阵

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

由一次项和二次项可分别识别梯度 $Ax-b$ 与 Hessian 矩阵 $A$。一般矩阵可分解为对称部分 $S=(A+A^T)/2$ 与反对称部分 $W=(A-A^T)/2$。标量 $x^TWx$ 等于自身的转置，又有 $W^T=-W$，故 $x^TWx=-x^TWx=0$。因此 $x^TAx=x^TSx$。弹性势能的具体求导过程见 [0.1](00-primer/01-from-motion-to-derivatives.md)。

### 2.2 约束冲量与相对速度

设速度 $u\in\mathbb R^n$，约束空间冲量 $\lambda\in\mathbb R^m$， $J$ 为 $m\times n$，质量矩阵 $M$ 为 $n\times n$ 且正定。在构型固定时，冲量到相对速度增量的映射可分解为三步。

1. $J^T\lambda$ 得到作用于系统的广义冲量，维度 $n$。转置来自内积恒等式 $\lambda^T(Ju)=(J^T\lambda)^Tu$。
2. 解 $M\Delta u=J^T\lambda$，得到速度改变量，维度 $n$。
3. $J\Delta u$ 得到约束点相对速度的改变量，维度 $m$。因此映射 $D=JM^{-1}J^T$ 是 $m\times m$ 的 Delassus 算子。

例如两个质量均为 1 千克的质点，取 $J=[-1,\ 1]$， $M=I$，则 $D=2$。施加 $`1\ \mathrm{N\,s}`$ 的约束冲量后，左、右两点的速度增量分别为 $-1$ 和 $1$ 米每秒，相对速度增量为 $2\ \mathrm{m/s}$。

### 2.3 不同方程中的同名符号

| 符号 | 常见含义 | 所在方程与物理含义 |
|---|---|---|
| $M$ | 质量矩阵或预条件矩阵 | $M\dot v=f$ 描述动力学， $Mz=r$ 出现在 PCG 迭代中 |
| $J$ | 雅可比或形变的体积比 | $Ju$ 输出速度， $\det F=J$ 输出一个标量 |
| $\lambda$ | 特征值、约束乘子、冲量或材料常数 | $Aq=\lambda q$ 与接触互补方程有不同定义 |
| $r$ | 线性残差、接触残差、从质心到接触点的向量或奖励 | 例如 $b-Ax$ 与方程右端同量纲，力臂向量则具有长度量纲 |
| PD | 比例微分控制或投影动力学 | 前者产生控制力矩，后者交替执行局部投影与全局求解 |
| warp / Warp | GPU 线程束或 NVIDIA Warp 编程框架 | 前者描述硬件执行，后者用于编写内核 |

**乘子单位随离散方程改变。** 在 $M\Delta v=J^T\lambda$ 中，平移接触的 $\lambda$ 是冲量。在 $M\Delta v=hJ^T\lambda$ 中则是平均力。若用 $M\Delta x=J^T\lambda$ 表示一步位置修正，对同一个平移接触， $\lambda$ 的单位是 $`\mathrm{kg\,m}`$，需除以 $h$ 才能与冲量比较。

## 3. 术语索引

### 数学与求解器

| 术语 | 定义与适用范围 | 章节 |
|---|---|---|
| SPD / PSD， $\kappa_2$ | 对称正定或半正定。对正定矩阵，二范数条件数等于最大与最小特征值之比 | [1.1](01-foundations/01-linear-algebra-and-conditioning.md) |
| Cholesky，Schur 补 | 正定矩阵可分解为 $LL^T$。消去一组未知量后，剩余方程含 Schur 补 | [1.1](01-foundations/01-linear-algebra-and-conditioning.md) |
| KKT，VI | Karush–Kuhn–Tucker 最优性条件和变分不等式。KKT 条件的必要性涉及约束资格，充分性可由凸性保证 | [1.2](01-foundations/02-optimization-and-kkt-theory.md) |
| Newton，EW | Newton 用局部线性系统求方向，Eisenstat–Walker 按外层进展调整内层求解精度 | [1.2](01-foundations/02-optimization-and-kkt-theory.md)、[3.2](03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md) |
| PCG | Preconditioned Conjugate Gradient，预条件共轭梯度。标准形式要求系统和固定的预条件算子对称正定 | [2.1](02-core-solvers/01-pcg-lanczos-and-deflation.md) |
| Lanczos，Ritz，Deflation | 将算子投影到低维子空间，由投影特征对近似原算子的部分谱信息。选定子空间可用于误差校正 | [2.1](02-core-solvers/01-pcg-lanczos-and-deflation.md) |
| MAS，V-cycle，Chebyshev | 多级加性 Schwarz、粗细层依次校正和多项式平滑。需分别检查对称性与收缩性 | [2.2](02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) |
| NCP，De Saxcé，PADMM | 非线性互补问题、非关联摩擦的速度修正、带近端项的交替方向乘子法 | [2.3](02-core-solvers/03-contact-ncp-coulomb-and-admm.md) |
| AA，Ruiz，MP-IR | Anderson 利用残差历史，Ruiz 做行列缩放，混合精度迭代精修以较高精度计算残差，再求解校正方程 | [2.4](02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md) |

### 力学、碰撞与控制

| 术语 | 定义与适用范围 | 章节 |
|---|---|---|
| DOF，FEM | 自由度表示独立运动分量。有限元法在网格单元上近似连续体，局部量要组装成全局量 | [1.3](01-foundations/03-computational-mechanics-basics.md) |
| 约简坐标，最大坐标 | 前者利用关节结构减少未知速度，后者给每个刚体独立速度，再列关节约束 | [1.3](01-foundations/03-computational-mechanics-basics.md) |
| $SO(3)$，四元数， $J$ | 三维旋转可用矩阵或单位四元数表示。速度雅可比把刚体速度映射到点或约束 | [1.5](01-foundations/05-3d-rotations-rigid-body-and-jacobians.md) |
| AABB，LBVH，GJK | 轴对齐包围盒、线性包围体层次结构、凸形状相交或距离查询 | [1.7](01-foundations/07-collision-detection-bvh-and-ccd.md) |
| CCD，ACCD | 连续碰撞检测关注一整段运动。加性 CCD 可给出保守推进步长 | [1.7](01-foundations/07-collision-detection-bvh-and-ccd.md) |
| IPC，ABD | Incremental Potential Contact 以屏障和可行步长处理接触。Affine Body Dynamics 用仿射映射描述近刚性部件 | [3.1](03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) |
| Delassus，P-BIR | 前者描述冲量与相对速度变化。后者为第 4.2 节讨论的双边约束精修方案，复用近端线性系统的分解 | [2.3](02-core-solvers/03-contact-ncp-coulomb-and-admm.md)、[4.2](04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md) |
| PD，Decimation | 比例微分控制把位置与速度误差转为力矩。控制分频规定每次动作覆盖几个物理步 | [1.9](01-foundations/09-rl-ppo-and-pd-control-basics.md) |
| MDP，GAE，PPO | 马尔可夫决策过程定义任务，广义优势估计从轨迹估计相对收益，近端策略优化更新策略 | [1.9](01-foundations/09-rl-ppo-and-pd-control-basics.md) |
| XPBD，VBD，MPM，SPH | 依次从约束、顶点、粒子与网格、粒子邻域组织计算 | [6.5](06-research-reports/05-parallel-methods-survey.md) |
| AGIPC，Planar-DAT，DiffGIPC | 依次对应求解期动态代数粗化、分离超平面法向截断防穿透/防翻转、混合坐标 GPU 隐式伴随求导 | [3.3](03-domain-a-deformable-ipc/03-agipc-algebraic-coarsening.md)、[3.5](03-domain-a-deformable-ipc/05-divide-and-truncate-multiphysics.md)、[3.6](03-domain-a-deformable-ipc/06-diffgipc-differentiable-contact.md) |
| 无屏障增广拉格朗日接触 | 以双态解耦与有限罚系数对偶更新替代对数屏障，缓解间隙病态与 TOI 步长锁死 | [3.4](03-domain-a-deformable-ipc/04-barrier-free-elastodynamics.md) |
| ComFree-Sim，CQDC，FLASH | 依次对应无互补对偶锥闭式接触、可微凸准静态接触、稀疏逆局部—全局与轻量级并行 NCP | [4.3](04-domain-b-closed-loop-rigid-body/03-comfree-sim-analytical-contact.md)、[4.4](04-domain-b-closed-loop-rigid-body/04-cqdc-warp-differentiable-contact.md)、[4.5](04-domain-b-closed-loop-rigid-body/05-flash-parallel-ncp-manipulation.md) |
| mjlab，MimicNow，GRASP / TSMC | 依次对应 MuJoCo Warp 管理器式学习框架、世界模型课程与全覆盖模仿、归档样本代理梯度引导退火蒙特卡洛 | [5.3](05-domain-c-gpu-rl-physics/03-mjlab-mujoco-warp-framework.md)、[5.4](05-domain-c-gpu-rl-physics/04-mimicnow-world-model-curricula.md)、[5.5](05-domain-c-gpu-rl-physics/05-grasp-gradient-guided-sampling.md) |

### GPU 和并行计算

| 术语 | 定义与适用范围 | 章节 |
|---|---|---|
| Kernel，grid，block，warp，SM | 内核启动一个线程网格，网格分块，块内线程组成线程束。流式多处理器执行这些线程块 | [0.3](00-primer/03-from-equations-to-gpu.md)、[1.4](01-foundations/04-gpu-architecture-and-roofline.md) |
| Gather，scatter，atomic，reduction | 从多处读取、向多处写入、原子更新、把许多输入合成少数结果 | [0.3](00-primer/03-from-equations-to-gpu.md) |
| Stream，CUDA Graph | 流给命令规定次序，执行图记录工作和依赖，适合重复提交 | [1.4](01-foundations/04-gpu-architecture-and-roofline.md) |
| Roofline，LPT | 前者用算术强度估算性能上界，后者优先调度预计耗时长的任务 | [1.4](01-foundations/04-gpu-architecture-and-roofline.md)、[5.2](05-domain-c-gpu-rl-physics/02-innovation-wc-mimic.md) |
| COO，CSR，BSR，SpMV，RCM | 坐标、压缩行和压缩块行存储，稀疏矩阵乘向量，以及以减小带宽为目标的图重排 | [1.6](01-foundations/06-sparse-matrices-and-gpu-data-structures.md) |
| FP64，FP32，FP16，BF16 | 存储位数、有效精度和指数范围不同，选取时还要看误差放大和累加精度 | [1.8](01-foundations/08-floating-point-and-numerical-stability.md) |

[0.1 位移、力与势能](00-primer/01-from-motion-to-derivatives.md) · [1.1 线性代数与条件数](01-foundations/01-linear-algebra-and-conditioning.md) · [返回目录](README.md)
