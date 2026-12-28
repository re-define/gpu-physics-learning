# 6.5 从并行单元读论文：约束、顶点、粒子、网格与多世界

[返回目录](../README.md) · [先修：从方程到线程](../00-primer/03-from-equations-to-gpu.md) · [下一篇：可检验的改进方向](06-research-questions.md)

读一篇 GPU 仿真论文，先在纸上画出**谁读谁、谁写谁、下一步在等谁**。例如，弹簧两端都要受力，按弹簧分配线程会让相邻弹簧同时写同一顶点。按顶点分配线程则可让每个位置只有一个写者。同一个方程已经有两种性能特征。

本文是按问题选取的专题调研。每节先给一个能手推的简化模型，再指明论文实际改变的环节。推导统一了记号，省略的材料、摩擦或边界项会单独说明。**文献中的测量属于原作者，本文没有新增实验。** 标记为“预印本”的条目按所引版本阅读。

| 你要解释的现象 | 建议先读 | 一次并行工作的单位 | 耦合在哪里重新出现 |
|---|---|---|---|
| 布料子步变多，伸长误差为何改变 | §1 XPBD、Small Steps | 一条约束 | 共享端点及下一子步 |
| 局部修正很快，整块软体却收敛慢 | §2 Projective Dynamics、VBD、AVBD、JGS2、AGIPC | 投影、顶点或粗节点 | 全局解、颜色或粗细空间传递 |
| 许多粒子穿过同一网格单元 | §3 APIC、MLS-MPM、多 GPU MPM | 粒子或网格块 | 粒子到网格的求和与分区边界 |
| 流体当前密度正确，下一步仍压缩 | §4 PBF、DFSPH | 一个粒子及其邻域 | 邻域重读、密度与散度迭代 |
| 两个刚体引擎的接触结果不同 | §5 SAP、近端 NCP、ComFree-Sim、FLASH | 接触对、约束块或物体 | 共享物体上的冲量和接触模型 |
| 单步算得很快，反向求导或训练仍慢 | §6–7 DiffTaichi、DiffPD、DiffGIPC、Madrona、MJX | 反向算子、环境或跨环境的同类任务 | 时间历史、转置求解或最慢环境 |

## 1. 从一根弹簧看 XPBD 的柔度与子步

### 1.1 为什么柔度除以步长平方

令 $x$ 收集位置， $\hat x$ 是自由预测， $M$ 是正定质量矩阵， $h\gt 0$ 是时间步。把标量约束 $C(x)=0$ 允许的弹性形变写为势能 $C(x)^2/(2\alpha)$，柔度 $\alpha\gt 0$。例如线性弹簧的 $\alpha=1/k$。用 [1.3 的增量势](../01-foundations/03-computational-mechanics-basics.md) 得

$$
E(x)=\frac12(x-\hat x)^TM(x-\hat x)+\frac{h^2}{2\alpha}C(x)^2.
$$

设 $g=\nabla C(x)$ 为列向量， $\tilde\alpha=\alpha/h^2$， $\lambda=-C(x)/\tilde\alpha$。驻点满足

$$
M(x-\hat x)=g\lambda,\qquad C(x)+\tilde\alpha\lambda=0.
$$

在一次局部修正中冻结 $g$，取 $\Delta x=M^{-1}g\Delta\lambda$。代入第二式的一阶近似 $C(x+\Delta x)\approx C(x)+g^T\Delta x$，解得

$$
\Delta\lambda=-\frac{C(x)+\tilde\alpha\lambda}{g^TM^{-1}g+\tilde\alpha},
\qquad
x\leftarrow x+M^{-1}g\Delta\lambda,\qquad
\lambda\leftarrow\lambda+\Delta\lambda.
$$

这一式是单约束、无阻尼的局部更新。多个非线性约束相互影响，有限次扫过后通常仍有误差。 $\lambda$ 在同一子步内累计，不能随每次局部更新清零。[XPBD，2016](https://mmacklin.com/xpbd.pdf)

**与导读核对。** 两个单位质量， $C=x_1-x_0$， $g=(-1,1)^T$， $\hat x=(1,0)^T$， $k=4$， $h=1/4$，初始 $\lambda=0$。此时 $\tilde\alpha=4$， $\Delta\lambda=1/(2+4)=1/6$，所以 $x=(5/6,1/6)^T$。它恰好等于[两质点隐式欧拉的直接解](../00-primer/02-two-particles-one-step.md)，原因是此处只有一条线性约束且无其他耦合。

### 1.2 同样更新四次，依赖关系不同

把总时间 $H$ 拆成 $s$ 个子步， $h=H/s$，于是 $\tilde\alpha=s^2\alpha/H^2$。在同一个 $H$ 上迭代 $s$ 次共享同一预测点。做 $s$ 个子步时，每次重算速度、预测点，通常还要更新约束几何。两种方案连所解的离散方程都不同。[Small Steps in Physics Simulation，2019](https://mmacklin.com/smallsteps.pdf)

**并行含义。** 不共享顶点的约束可以同批执行。对共享顶点，可以按冲突图着色后分色更新，也可以从旧位置计算全部修正、再归并到顶点。后者改变了迭代次序，必要时需加权。比较两种方案时，固定模拟的物理时长，记录约束误差、阻尼、碰撞检测频率和同步次数。不要把“同样四次”当作等成本假设。

## 2. 隐式弹性中的三条路线

### 2.1 Projective Dynamics 使哪一部分可以复用

选一类可写成投影距离的能量。 $A_e$ 是固定的局部差分算子， $p_e$ 是集合 $\mathcal C_e$ 上的辅助变量， $w_e\gt 0$ 是权重。考虑

```math
\min_{x,\;p_e\in\mathcal C_e}
\frac{1}{2h^2}\Vert x-\hat x\Vert_M^2+\sum_e\frac{w_e}{2}\Vert A_ex-p_e\Vert_2^2 .
```

固定 $x$，各项独立，取 $p_e\in\arg\min_{p\in\mathcal C_e}\Vert A_ex-p\Vert^2$。集合可非凸，最近点未必唯一。固定 $p_e$ 后对 $x$ 求导，令梯度为零，

$$
\frac{M}{h^2}(x-\hat x)+\sum_e w_e A_e^T(A_ex-p_e)=0,
$$

$$
\underbrace{\left(\frac{M}{h^2}+\sum_e w_e A_e^TA_e\right)}_{Q}x
=\frac{M}{h^2}\hat x+\sum_e w_e A_e^Tp_e .
$$

**并行含义。** 局部投影能按单元并行。 $A_e^Tp_e$ 会回写共享顶点，全局步骤还需解 $Qx=b$。若质量、步长、权重、算子和边界处理固定，分解可以复用。即使约束条数相同，连接端点变化也可能改变 $Q$。这里的 PD 是 Projective Dynamics，和 [1.9 的比例微分控制](../01-foundations/09-rl-ppo-and-pd-control-basics.md) 同名缩写、含义不同。[Projective Dynamics，2014](https://users.cs.utah.edu/~ladislav/bouaziz14projective/bouaziz14projective.html)

### 2.2 VBD、AVBD 与 JGS2 的局部更新

只移动一个三维顶点 $x_i$，把它附近的能量项记为 $\mathcal E(i)$。用 $g_i,H_{ii}$ 表示全局目标在该顶点上的一阶与二阶导数，

$$
g_i=\frac{m_i}{h^2}(x_i-\hat x_i)+\sum_{e\in\mathcal E(i)}\nabla_i\Psi_e,
\qquad
H_{ii}=\frac{m_i}{h^2}I_3+\sum_{e\in\mathcal E(i)}\nabla^2_{ii}\Psi_e.
$$

局部二次近似给出 $H_{ii}\Delta x_i=-g_i$。这一小系统只有 $3\times3$，若局部 Hessian 不定，仍需选择有下降性的更新。并行时有个容易忽略的项。对两个同时移动的顶点，二阶能量增量还包含 $\Delta x_i^TH_{ij}\Delta x_j$。两个局部步各自下降，无法仅凭这一点断言合起来也下降。

- [Vertex Block Descent，2024](https://arxiv.org/abs/2403.06321) 在隐式欧拉变分目标上按顶点做块 Gauss–Seidel。阅读时追踪同色顶点能否共享同一个能量项，以及动态接触如何改变邻域。
- [Augmented Vertex Block Descent，2025](https://graphics.cs.utah.edu/research/projects/avbd/) 引入增广拉格朗日机制处理硬约束。除位置以外，乘子和罚参数的读写也要纳入分析。
- [JGS2，2025 预印本](https://arxiv.org/abs/2506.06494) 研究局部更新过冲及预计算近似。论文讨论的近二阶行为有模型和预计算条件，不能据此推断任意 Jacobi 更新都具有二次收敛性。

**可手算的反例。** 取 $H$ 的对角为 $1$，其余元素均为 $0.8$，大小为 $3\times3$。特征值为 $2.6,0.2,0.2$，所以 $H$ 正定。对 $\tfrac12x^THx$ 从 $x=(1,1,1)^T$ 开始，单独最小化任一坐标可把它改为 $-1.6$。三个线程都读旧值并同时提交后， $x^+=-1.6x$，能量反而变为原来的 $2.56$ 倍。写入地址互不冲突仍可能数值发散。

### 2.3 粗化和预条件解决的是哪一层问题

设 $P$ 把粗位移 $z$ 插回细网格。把 $d=Pz$ 代入 Newton 局部模型 $g^Td+\tfrac12d^THd$ 并对 $z$ 求导，

$$
P^THPz=-P^Tg,\qquad P^T(g+Hd)=0.
$$

第二式只消除了可表示方向上的残差。**一个辨析题**是检查算法随后还会不会在全空间迭代。只在粗空间求解改变了可取的搜索方向。将粗解作为预条件器的一部分并继续检查全空间残差，仍可瞄准原方程。

[StiffGIPC](https://arxiv.org/abs/2411.06224v4) 的 CE-MAS 用多层局部解构造预条件器。[AGIPC，2026 预印本](https://arxiv.org/abs/2605.04773) 在求解内部根据边标记做代数聚合，保护需要细节的区域，并把细尺度梯度和 Hessian 归并到粗节点。注意 $P^THP$ 形成时的多对一写入。进一步推导见 [2.2](../02-core-solvers/02-schwarz-multigrid-and-chebyshev.md)。

## 3. MPM 中的粒子与网格传输

### 3.1 一次传输为何能保持线动量

物质点法（Material Point Method, MPM）用粒子携带质量、速度和材料状态，用背景网格处理节点上的相互作用。先只看传输，忽略应力、外力、碰撞与边界条件。粒子 $p$ 质量为 $m_p$，位置为 $x_p$，网格节点 $i$ 位于 $x_i$。令 $w_{ip}$ 为粒子到节点的插值权重，满足

$$
\sum_i w_{ip}=1,\qquad \sum_i w_{ip}(x_i-x_p)=0 .
$$

第一式保证常量可再现，第二式来自线性坐标可再现。仿射粒子传输用矩阵 $C_p$ 描述速度在粒子附近的一阶变化，以 $q_i$ 表示节点动量，

$$
m_i=\sum_p w_{ip}m_p,\qquad
q_i=\sum_p w_{ip}m_p\left(v_p+C_p(x_i-x_p)\right).
$$

交换有限求和次序可得

$$
\sum_i q_i=\sum_p m_p\left[v_p\sum_iw_{ip}+C_p\sum_iw_{ip}(x_i-x_p)\right]=\sum_p m_pv_p .
$$

因此这次传输保持线动量。边界截断导致权重条件失效时要重新审查。网格上只对有质量的节点取 $v_i=q_i/m_i$。网格更新后，常见的速度回传为 $v_p^+=\sum_iw_{ip}v_i^+$。完整 APIC 还需回传仿射项，完整 MPM 还需更新形变与应力。[APIC 技术报告](https://media.disneyanimation.com/uploads/production/publication_asset/105/asset/apic-tec.pdf) · [MLS-MPM，2018](https://yuanming.taichi.graphics/publication/2018-mlsmpm/)

### 3.2 同一组权重，两种访问方向

| 阶段 | 输入和输出 | 直接并行时要处理的依赖 |
|---|---|---|
| P2G，粒子到网格 | 读粒子，累加 $m_i,q_i$ | 相邻粒子可能写同一节点。原子累加、分块局部归并、按节点收集均可考虑 |
| Grid，网格更新 | 读完整节点质量与动量，施加力和边界条件 | 必须等相关贡献齐全。隐式更新还可能要解跨节点的方程 |
| G2P，网格到粒子 | 从周围节点插值到粒子 | 每个粒子可拥有独立输出，读取却取决于粒子的空间排列 |

例如两个单位质量粒子，速度 $1,3$，左右节点上的权重分别为 $(3/4,1/4)$ 和 $(1/4,3/4)$，令 $C_p=0$。两个节点质量都是 $1$，动量分别为 $1.5,2.5$。总动量为 $4$，但网格动能从粒子侧的 $5$ 变成 $4.25$。这说明**守恒线动量不等于守恒动能**。

[多 GPU MPM，2020](https://sites.google.com/view/siggraph2020-multigpu) 结合粒子布局和跨步 G2P2G 融合，减少中间状态的存储与发射开销。理解融合的关键是画出上一网格更新、粒子回传、下一轮网格累加的顺序。跨块或跨设备边界的依赖仍然存在。

## 4. 粒子流体中的密度与速度散度

光滑粒子流体动力学（SPH）用邻域加权近似连续场。令 $W(r,\ell)$ 为核函数， $\ell$ 为固定的平滑长度， $x_i,v_i$ 为粒子位置、速度。对固定质量粒子，

$$
\rho_i=\sum_j m_j W(x_i-x_j,\ell),\qquad
\dot\rho_i=\sum_j m_j\nabla W(x_i-x_j,\ell)^T(v_i-v_j).
$$

第二式由第一式沿粒子运动求时间导数得到。在连续介质中，质量守恒给出材料导数 $D\rho/Dt=-\rho\nabla\cdot v$。若已满足 $\rho_i=\rho_0$，但 $\dot\rho_i\gt 0$，则一阶预测 $\rho_i(t+h)=\rho_0+h\dot\rho_i+O(h^2)$ 仍会出现压缩。

- [Position Based Fluids，2013](https://mmacklin.com/pbf_sig_preprint.pdf) 把 $C_i=\rho_i/\rho_0-1$ 当作位置约束，迭代修正粒子位置。相邻粒子同时出现在多条约束中。
- [Divergence-Free SPH，2015](https://animation.rwth-aachen.de/publication/054/) 组合处理密度误差和速度散度的压力求解。检查误差时应区分当前的密度偏差与变化率。

**GPU 上读什么。** 若先为每个粒子计算乘子，再按粒子收集邻居贡献，下一阶段必须读到完整的乘子数组。邻居数差异会使同一线程束中循环的退出时间不同。邻居表能否复用取决于搜索半径余量、粒子移动距离以及是否重建了排序。高密度区域的最长邻居表往往比平均邻居数更值得检查。

## 5. 先辨认接触模型，再比较求解器

### 5.1 从一个法向接触区分两类问题

令 $w\gt 0$ 是法向有效逆质量， $b$ 是未施加冲量时的预测法向速度， $\lambda$ 为法向冲量。只考虑一个已接触、无摩擦、无恢复的点。刚性速度互补条件为

$$
0\le\lambda\ \perp\ w\lambda+b\ge0
\quad\Longrightarrow\quad
\lambda_{\mathrm{rigid}}=\max(0,-b/w).
$$

作为数学对照，加入与 $w$ 同量纲的柔顺项 $r\gt 0$，将右侧换成 $(w+r)\lambda+b$。当 $b\lt 0$ 时，

$$
\lambda_r=-\frac{b}{w+r},\qquad
v_{\mathrm{physical}}=w\lambda_r+b=\frac{rb}{w+r}.
$$

取 $w=1,b=-2,r=1$，两个问题的精确解分别为 $2$ 和 $1$。第二个解在自己的方程里已收敛，在刚性方程里仍有负速度。这个标量模型只用于说明“方程变了”，不代表下列任一引擎的完整接触律。更多辨析见 [Contact Models in Robotics](https://arxiv.org/abs/2304.06372)。

### 5.2 四种值得对读的工作

| 工作 | 作者改变了什么 | 阅读时应核对 |
|---|---|---|
| [SAP，2022](https://arxiv.org/abs/2110.10107) | 从柔顺摩擦接触出发，解析消去约束变量，构造无约束凸优化问题 | 接触柔度、正则化及其物理影响。比较时需说明容许的穿透与滑移 |
| [From Compliant to Rigid Contact Simulation，2024](https://arxiv.org/abs/2405.17020) 与 [Kamino，2026](https://arxiv.org/abs/2603.16536v2) | 研究近端方法求解接触 NCP。后者支持闭环机构与异构多世界 | 每个接触的锥投影可以独立，约束间的动力学耦合由线性求解承担。区分迭代近端项与永久柔度 |
| [ComFree-Sim，2026 预印本](https://arxiv.org/abs/2603.12185v3) | 用基于阻抗的预测修正解耦接触对，采用包含滚动和扭转的接触模型 | 接触对级并行来自建模选择。逐对修正后还需把力或冲量合并到物体，密集堆叠应另查误差 |
| [FLASH，2026 预印本](https://arxiv.org/abs/2604.17513) | 将细粒度并行的 NCP、碰撞处理和数据布局用于可变形体操作学习 | 一并考察顶点数、活跃接触数、形变约束误差和下游任务，不宜只看每秒步数 |

接触点 $i,j$ 通过 $D_{ij}=J_iM^{-1}J_j^T$ 耦合。最大坐标下，若质量矩阵按刚体分块且两条约束不共享刚体，则这一个直接块为零。消去关节后，间接耦合仍可能通过 Schur 补出现。[2.3 接触方程](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) · [4.2 双边凝聚](../04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md)

## 6. 可微物理：反向传播需要什么数据

### 6.1 两条求导路径

用 $\theta$ 表示材料或控制参数， $z$ 表示一步的未知量。若把迭代写成 $z_{k+1}=G(z_k,\theta)$，对固定的 $K$ 次迭代展开求导，会得到

$$
\frac{dz_{k+1}}{d\theta}
=G_z(z_k,\theta)\frac{dz_k}{d\theta}+G_\theta(z_k,\theta).
$$

反向传播须保留或重建中间量，得到的是有限次程序执行所定义映射的导数。若关注收敛后满足 $F(z,\theta)=0$ 的隐式解，且局部可微、 $F_z$ 可逆，则

$$
F_z\frac{dz}{d\theta}+F_\theta=0 .
$$

令标量损失为 $L(z,\theta)$，所有梯度写成列向量。用 $F_z^Ta=\nabla_z L$ 定义伴随向量 $a$，代入链式法则后

$$
\frac{dL}{d\theta}\ \text{（列向量）}
=\nabla_\theta L+\left(\frac{dz}{d\theta}\right)^T\nabla_zL
=\nabla_\theta L-F_\theta^Ta .
$$

每个标量损失需解一个转置系统，参数多时尤其有价值。若 $F_z$ 对称，前向求解结构可能复用。若它不对称或前向只用了近似 Hessian，需要重新检查。反向遍历多个时间步仍要访问历史状态。

**与弹簧对照。** 两质点、质量均为 $m$、初始相对位移为 $1$、速度为零时，隐式欧拉给出相对位移 $d=1/(1+2h^2 k/m)$。求导得

$$
\frac{\partial d}{\partial k}=-\frac{2h^2/m}{(1+2h^2 k/m)^2}.
$$

取 $m=1,h=1/4,k=4$，得 $d=2/3$，导数 $-1/18$。也可对 $F=(1+2h^2k/m)d-1$ 直接套用上式。这个光滑例子可以校对符号。切换接触集时，要另外检查导数是否存在。

### 6.2 对照阅读

- [DiffTaichi](https://arxiv.org/abs/1910.00935) 通过程序变换生成梯度内核，并记录计算顺序供反向重放。读它时画出哪个前向写入会成为反向累加。
- [DiffPD](https://arxiv.org/abs/2101.05917) 利用 Projective Dynamics 前向计算里的预分解加快反向计算。联系 §2.1，区分固定分解与当前完整导数矩阵。
- [Improving Gradient Computation for Differentiable Physics Simulation with Contacts](https://arxiv.org/abs/2305.00092) 指出运动物体接触法向变化会引入梯度问题，并讨论连续碰撞检测与撞击时刻。前向位置足够接近，尚不足以证明梯度正确。
- [DiffGIPC，2026 预印本](https://arxiv.org/abs/2610.19091v2) 将仿射体导数与可变形体接触结合。对照 [3.1 的 12 个仿射自由度](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)，思考减少运动变量后哪些静止几何参数仍出现在梯度里。

## 7. 从单场景到多世界

若 $W$ 个世界在一个物理步内没有相互作用，方程可写成

```math
F(z)=
\begin{bmatrix} F_0(z_0)\\ \vdots\\ F_{W-1}(z_{W-1})\end{bmatrix},
\qquad
J_F=\operatorname{diag}(J_0,\ldots,J_{W-1}).
```

可以重排整块任务，但每个世界内部的约束、时间步和随机数状态仍需正确对应。训练时跨世界的策略网络更新、观测归一化和样本归约又会形成新的依赖。

- [Madrona，2023](https://madrona-engine.github.io/) 从数据组织和任务调度支持许多并发世界。读论文时区分“每个世界运行完所有阶段”和“所有世界一起运行某一阶段”。
- [MuJoCo Playground，2025](https://arxiv.org/abs/2502.08844) 以 MJX、批量渲染和训练环境组合机器人学习流程。物理步、观测、渲染和策略推理各自有不同的批次与内存成本。
- [InstantMimic，2026](https://arxiv.org/abs/2609.09821) 讨论物理解算之外的短内核与 CPU 访问。对应[方向 C](../05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)，应把单个内核时间、每个环境步的时间、达到任务质量所需的总时间分开。

## 8. 复习题

1. 如果把 XPBD 的步长减半且保持材料不变， $\tilde\alpha$ 应如何改变？
2. 给定辅助投影的返回值发生变化，Projective Dynamics 的全局分解一定需要重算吗？
3. 用原子加解决 P2G 写入冲突，就能保证不同运行逐位一致吗？
4. 对有限次迭代求导和对收敛方程求导在什么情况下可能差异很大？

<details>
<summary>核对答案</summary>

1. 乘以四。材料柔度保持不变，离散化后的系数随 $1/h^2$ 变化。
2. 只变 $p_e$ 时只改变右端。若步长、权重、算子、质量或边界处理也变了，需要重新审查左端。
3. 不能。原子操作避免丢失更新，浮点累加次序可能变化。可固定归并顺序或以误差界检查守恒量。
4. 例如迭代远未收敛、雅可比近奇异、接触集合切换，或前向搜索和停止条件改变。应明确要对哪一个映射求导。

</details>

[继续阅读 6.6：如何把这些观察变成研究问题](06-research-questions.md)
