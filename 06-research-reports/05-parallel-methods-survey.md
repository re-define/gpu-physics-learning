# 6.5 并行仿真方法比较

[目录](../README.md) · [0.3 弹簧链的并行计算](../00-primer/03-from-equations-to-gpu.md) · [6.6 研究假设与适用条件](06-research-questions.md) · [6.7 近期前沿进展综述（2025–2026）](07-recent-2025-2026-advances.md)

物理方程中的局部作用决定了计算所需的数据范围，线程的划分方式决定了数据在何处汇合。以弹簧网络为例，按边计算可以复用两个端点大小相等、方向相反的内力，但多条边需要同时向同一顶点累加。按顶点计算可以独占输出位置，代价是重复求取部分边力。

本节按计算单元比较约束法、顶点法、粒子与网格传输以及多世界仿真，并考察反向求导引入的额外依赖。推导采用简化模型，预印本以所引版本为准。

| 研究对象 | 代表性方法 | 并行单元 | 耦合来源 |
|---|---|---|---|
| 约束形变与时间离散 | XPBD、Small Steps | 单条约束 | 共享顶点及相邻子步的状态传递 |
| 隐式弹性 | Projective Dynamics、VBD、AVBD、JGS2、AGIPC | 局部投影、顶点或粗节点 | 全局线性求解、颜色间的依赖或粗细空间传递 |
| 粒子与网格传输 | APIC、MLS-MPM、多 GPU MPM | 粒子或网格块 | 节点累加与跨分区通信 |
| 流体不可压缩性 | PBF、DFSPH | 粒子邻域 | 密度与散度修正中的邻点依赖 |
| 刚柔接触 | SAP、近端 NCP、ComFree-Sim、FLASH | 接触对、约束块或物体 | 共享物体上的力与冲量 |
| 可微仿真与训练 | DiffTaichi、DiffPD、DiffGIPC、Madrona、MJX | 反向算子或独立环境 | 历史状态、转置求解与批量同步 |

## 1. XPBD 的约束柔度与时间离散

### 1.1 柔度的步长缩放

令 $x$ 为位置向量， $\hat x$ 为自由预测位置， $M$ 为正定质量矩阵， $h\gt 0$ 为时间步长。以 $C(x)=0$ 表示标量约束的无形变状态。若允许弹性形变，可取势能 $C(x)^2/(2\alpha)$，其中 $\alpha\gt 0$ 为柔度。线性弹簧的柔度为 $\alpha=1/k$。将上述弹性势能代入 [1.3 节的增量势](../01-foundations/03-computational-mechanics-basics.md)，得到

$$
E(x)=\frac12(x-\hat x)^TM(x-\hat x)+\frac{h^2}{2\alpha}C(x)^2.
$$

记 $g=\nabla C(x)$ 为列向量， $\tilde\alpha=\alpha/h^2$。由 $\nabla E(x)=M(x-\hat x)+g C(x)/\tilde\alpha$，引入乘子 $\lambda$ 后，驻点条件可等价地写成

$$
M(x-\hat x)=g\lambda,\qquad C(x)+\tilde\alpha\lambda=0.
$$

迭代过程中， $x$ 与 $\lambda$ 是独立的近似量，未必同时满足两式。一次局部修正冻结 $g$，忽略第一式已有的残差及 $g$ 的变化，仅保留增量关系 $\Delta x=M^{-1}g\Delta\lambda$。代入第二式的一阶近似 $C(x+\Delta x)\approx C(x)+g^T\Delta x$，解得

$$
\Delta\lambda=-\frac{C(x)+\tilde\alpha\lambda}{g^TM^{-1}g+\tilde\alpha},
\qquad
x\leftarrow x+M^{-1}g\Delta\lambda,\qquad
\lambda\leftarrow\lambda+\Delta\lambda.
$$

这就是 [XPBD（2016）](https://mmacklin.com/xpbd.pdf) 在单约束、无阻尼条件下的局部更新。乘子 $\lambda$ 在同一子步内逐次累积，若每轮清零，分子中的柔度项便会丢失。存在多个相互耦合的非线性约束时，有限轮更新一般仍有残差。

以 [0.2 节的两质点系统](../00-primer/02-two-particles-one-step.md) 为例，在平衡位置附近用位移作坐标。取单位质量， $C=x_1-x_0$， $g=(-1,1)^T$， $\hat x=(1,0)^T$， $k=4$， $h=1/4$。从 $x=\hat x,\lambda=0$ 出发，得到 $\tilde\alpha=4$， $\Delta\lambda=1/(2+4)=1/6$，从而 $x=(5/6,1/6)^T$。此例只有一条线性约束，线性化没有截断误差，故一次更新即得到后向欧拉方程的精确解。

### 1.2 步内迭代与时间细分

在总时长 $H$ 上迭代 $s$ 次时，所有迭代共享同一预测位置。[Small Steps in Physics Simulation（2019）](https://mmacklin.com/smallsteps.pdf) 考察将同一时长划分为 $s$ 个子步的方案。此时 $h=H/s$， $\tilde\alpha=s^2\alpha/H^2$。每个子步重新计算速度和预测位置，约束几何也可能随之变化。即使局部更新总次数相等，两种方案求解的离散方程仍有差别。

采用按顶点分块对角的质量矩阵时，无共享顶点的约束可以同时执行。若存在共享顶点，按冲突图着色可使同色约束并行更新。另一种做法是所有约束读取旧位置，再将修正量按顶点归并。后一种方法改变了迭代次序，可能需要引入松弛因子。时间细分还会影响碰撞检测频率和同步次数，因此局部更新次数不能单独代表计算成本。

## 2. 隐式弹性中的局部与全局求解

### 2.1 Projective Dynamics 的局部投影与全局分解

对可表示为投影距离的能量，设 $A_e$ 为固定的局部差分算子， $p_e$ 为集合 $\mathcal C_e$ 上的辅助变量， $w_e\gt 0$ 为权重。记 $\Vert u\Vert_M^2=u^TMu$，考虑变分问题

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

[Projective Dynamics（2014）](https://users.cs.utah.edu/~ladislav/bouaziz14projective/bouaziz14projective.html) 的局部投影可按单元并行。组装右端时，多个 $A_e^Tp_e$ 可能作用于同一顶点。若质量、步长、权重、算子和边界处理固定，矩阵 $Q$ 与投影结果无关，其分解可以复用。改变连接端点会改变 $A_e$，即使约束数目保持不变也可能需要重新分解。此处 PD 指 Projective Dynamics，[1.9 节](../01-foundations/09-rl-ppo-and-pd-control-basics.md) 中的同一缩写指比例微分控制。

### 2.2 VBD、AVBD 与 JGS2 的局部更新

固定其余自由度，只允许三维顶点 $x_i$ 移动。设 $\mathcal E(i)$ 为依赖该顶点的能量项集合，则目标函数对 $x_i$ 的梯度与 Hessian 对角块分别为

$$
g_i=\frac{m_i}{h^2}(x_i-\hat x_i)+\sum_{e\in\mathcal E(i)}\nabla_i\Psi_e,
\qquad
H_{ii}=\frac{m_i}{h^2}I_3+\sum_{e\in\mathcal E(i)}\nabla^2_{ii}\Psi_e.
$$

局部二次近似给出 $3\times3$ 线性系统 $H_{ii}\Delta x_i=-g_i$。若 $H_{ii}$ 不定，求解所得方向未必下降。即使各局部方向均下降，两个顶点同时移动还会在二次模型中产生交叉项 $\Delta x_i^TH_{ij}\Delta x_j$。该项决定了独立计算的修正能否同时采用。

- [Vertex Block Descent，2024](https://arxiv.org/abs/2403.06321) 在后向欧拉变分目标上按顶点作块 Gauss–Seidel 迭代。同色顶点若不共享能量项，即可并行更新。动态接触可能使原有的着色失效。
- [Augmented Vertex Block Descent，2025](https://graphics.cs.utah.edu/research/projects/avbd/) 引入增广拉格朗日方法处理硬约束。位置更新之外，乘子和罚参数也参与迭代。
- [JGS2，2025 预印本](https://arxiv.org/abs/2506.06494) 研究局部更新的过冲与预计算近似。文中近二阶的收敛表现依赖具体模型与预计算条件。

一个正定二次型即可说明同步更新的局限。设 $H$ 为三阶矩阵，对角元为 1，其余元素为 $0.8$，特征值为 $2.6,0.2,0.2$。取 $\phi(x)=\tfrac12x^THx$，初值 $x=(1,1,1)^T$。固定其余两项，任一坐标的一阶条件均为 $x_i+0.8(1+1)=0$。同时写回三个局部极小点后， $x^+=-1.6x$，故 $\phi(x^+)=2.56\phi(x)$。整个过程没有写入冲突，目标值仍然上升。

### 2.3 粗空间校正与预条件

设满列秩矩阵 $P$ 将粗位移 $z$ 延拓至细网格，并假设 $P^THP$ 正定。把 $d=Pz$ 代入 Newton 局部模型 $g^Td+\tfrac12d^THd$ 并对 $z$ 求导，

$$
P^THPz=-P^Tg,\qquad P^T(g+Hd)=0.
$$

第二式表明修正后的残差与 $P$ 的列空间正交。只在粗空间求解时，搜索方向受限于该空间。若将粗空间校正与细网格松弛组合为预条件器，继续求解并检查全空间方程，仍可逼近原方程的解。

[StiffGIPC](https://arxiv.org/abs/2411.06224v4) 的 CE-MAS 用多层局部解构造预条件器。[AGIPC，2026 预印本](https://arxiv.org/abs/2605.04773) 根据边标记进行代数聚合，在需要保留细节的区域限制粗化，将细尺度梯度和 Hessian 归并到粗节点。形成 $P^THP$ 时，多条细网格边可能对应同一对粗节点，因此需要按输出块累加。详见 [2.2 节](../02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) 与 [3.3 节](../03-domain-a-deformable-ipc/03-agipc-algebraic-coarsening.md)。

## 3. MPM 中的粒子与网格传输

### 3.1 仿射速度传输的线动量守恒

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

权重满足上述两个矩条件时，从粒子到网格的传输保持总线动量。若边界截断破坏其中一个条件，结论便不再直接成立。对 $m_i\gt 0$ 的节点，速度为 $v_i=q_i/m_i$。网格更新后的速度按 $v_p^+=\sum_iw_{ip}v_i^+$ 回传。完整的 [APIC](https://media.disneyanimation.com/uploads/production/publication_asset/105/asset/apic-tec.pdf) 还需回传仿射项，物质点法还需更新形变与应力，参见 [MLS-MPM（2018）](https://yuanming.taichi.graphics/publication/2018-mlsmpm/)。

### 3.2 节点累加与粒子插值

| 阶段 | 输入和输出 | 数据依赖 |
|---|---|---|
| P2G，粒子到网格 | 读粒子，累加 $m_i,q_i$ | 相邻粒子可能写同一节点。原子累加、分块局部归并、按节点收集均可考虑 |
| Grid，网格更新 | 读完整节点质量与动量，施加力和边界条件 | 必须等相关贡献齐全。隐式更新还可能要解跨节点的方程 |
| G2P，网格到粒子 | 从周围节点插值到粒子 | 每个粒子可拥有独立输出，读取却取决于粒子的空间排列 |

考虑两个单位质量粒子，速度为 $1,3$，对左右节点的权重分别为 $(3/4,1/4)$ 和 $(1/4,3/4)$，取 $C_p=0$。节点质量均为 1，动量分别为 $1.5,2.5$。总动量保持为 4，但粒子动能为 $(1^2+3^2)/2=5$，网格动能为 $(1.5^2+2.5^2)/2=4.25$。

这种动能差可写成局部速度方差。若 $w_{ip}\ge 0$ 且 $C_p=0$，由 $m_iv_i=\sum_p w_{ip}m_pv_p$ 配方得

$$
\sum_p \frac{m_p}{2}\Vert v_p\Vert^2-\sum_i\frac{m_i}{2}\Vert v_i\Vert^2
=\frac12\sum_{i,p}w_{ip}m_p\Vert v_p-v_i\Vert^2\ge 0.
$$

等号要求每个节点收到的所有正权重速度相同。该推导只涉及粒子向网格的平动速度传输。

[多 GPU MPM（2020）](https://sites.google.com/view/siggraph2020-multigpu) 结合粒子布局与跨步 G2P2G 融合，将当前网格的速度回传与下一步的网格累加接续执行，由此减少中间状态的存储与内核启动。相邻分区共享的节点仍需在网格更新前合并贡献。

## 4. 粒子流体中的密度与速度散度

光滑粒子流体动力学（SPH）用邻域加权近似连续场。令 $W(r,\ell)$ 为核函数， $\ell$ 为固定的平滑长度， $x_i,v_i$ 为粒子位置、速度。对固定质量粒子，

$$
\rho_i=\sum_j m_j W(x_i-x_j,\ell),\qquad
\dot\rho_i=\sum_j m_j\nabla W(x_i-x_j,\ell)^T(v_i-v_j).
$$

第二式由第一式沿粒子运动求时间导数得到。在连续介质中，质量守恒给出材料导数 $D\rho/Dt=-\rho\nabla\cdot v$。若已满足 $\rho_i=\rho_0$，但 $\dot\rho_i\gt 0$，则一阶预测 $\rho_i(t+h)=\rho_0+h\dot\rho_i+O(h^2)$ 仍会出现压缩。

- [Position Based Fluids，2013](https://mmacklin.com/pbf_sig_preprint.pdf) 把 $C_i=\rho_i/\rho_0-1$ 当作位置约束，迭代修正粒子位置。相邻粒子同时出现在多条约束中。
- [Divergence-Free SPH，2015](https://animation.rwth-aachen.de/publication/054/) 结合密度修正与速度散度修正，分别限制已累积的密度偏差及其继续增长的趋势。

若先按粒子计算约束乘子，再收集邻点贡献，第二阶段须读取所有相关邻点的最新乘子。线程束内各线程的邻点数不同时，最长邻接表决定这一轮循环何时全部结束。邻接表的复用还受搜索半径余量和相对位移限制。重新排序粒子后，旧下标需随之更新。

## 5. 接触模型与动力学耦合

### 5.1 刚性与柔顺接触的标量解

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

取 $w=1,b=-2,r=1$，刚性与柔顺模型的法向冲量分别为 2 和 1。柔顺模型的精确解对应物理速度 $-1$，代回刚性模型仍违反非负速度条件。该差异来自本构假设，增加求解迭代次数无法消除。此标量例仅分离柔顺项的影响，完整接触律的比较见 [Contact Models in Robotics](https://arxiv.org/abs/2304.06372)。

### 5.2 接触变量的消元、分裂与局部近似

| 工作 | 模型与求解方法 | 物理含义及并行依赖 |
|---|---|---|
| [SAP，2022](https://arxiv.org/abs/2110.10107) | 从柔顺摩擦接触出发，解析消去约束变量，构造无约束凸优化问题 | 接触柔度及正则化参数影响允许的穿透与滑移 |
| [From Compliant to Rigid Contact Simulation，2024](https://arxiv.org/abs/2405.17020) 与 [Kamino，2026](https://arxiv.org/abs/2603.16536v2) | 以近端方法求解接触 NCP，后者支持闭环机构与异构多世界 | 锥投影按接触点独立进行，动力学耦合由线性求解承担。随迭代收敛而消失的近端项有别于永久柔度 |
| [ComFree-Sim，2026 预印本](https://arxiv.org/abs/2603.12185v3)（详述见 [4.3 节](../04-domain-b-closed-loop-rigid-body/03-comfree-sim-analytical-contact.md)） | 用基于阻抗的预测修正解耦接触对，采用包含滚动和扭转的接触模型 | 不同接触对可独立求值，所得力或冲量仍需归并到共享物体 |
| [FLASH，2026 预印本](https://arxiv.org/abs/2604.17513)（详述见 [4.5 节](../04-domain-b-closed-loop-rigid-body/05-flash-parallel-ncp-manipulation.md)） | 将细粒度并行 NCP、碰撞处理和数据布局用于可变形体操作学习 | 顶点与接触点的数量决定局部工作量，形变约束与接触仍须共同满足 |

接触点 $i,j$ 通过 $D_{ij}=J_iM^{-1}J_j^T$ 耦合。最大坐标下，若质量矩阵按刚体分块且两条约束不共享刚体，则这一个直接块为零。消去关节后，间接耦合仍可能通过 Schur 补出现。[2.3 接触方程](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) · [4.2 双边凝聚](../04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md)

## 6. 可微仿真的反向计算

### 6.1 展开迭代与隐式求导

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

一次伴随求解给出一个标量损失对全部参数的导数，因而适用于参数维数较高的问题。若 $F_z$ 对称且前向求解使用了同一矩阵，可复用分解。若前向只用了近似 Hessian，直接将其作为 $F_z$ 可能改变所得梯度。多步反向传播还需要保留或重建历史状态。

以两质点模型为例，设两个质点质量均为 $m$，初始相对位移 $d^0=x_0^0-x_1^0=1$，速度为零。后向欧拉法给出 $d=1/(1+2h^2 k/m)$，从而

$$
\frac{\partial d}{\partial k}=-\frac{2h^2/m}{(1+2h^2 k/m)^2}.
$$

取 $m=1,h=1/4,k=4$，得 $d=2/3$，导数为 $-1/18$。若从隐式方程 $F=(1+2h^2k/m)d-1=0$ 出发，取 $L=d$，则 $a=1/(1+2h^2k/m)$，代入 $-F_k^Ta$ 得到相同结果。此例中 $F_d$ 始终为正。接触状态发生切换时，局部可微性本身便可能失效。

### 6.2 反向算子与接触几何

- [DiffTaichi](https://arxiv.org/abs/1910.00935) 通过程序变换生成梯度内核，并记录前向计算顺序供反向重放。前向中多处读取同一变量，对应反向中向该变量累加多项梯度。
- [DiffPD](https://arxiv.org/abs/2101.05917) 利用 Projective Dynamics 的前向预分解加快反向计算。本节 2.1 小节中的固定矩阵 $Q$ 可供复用，完整导数仍包含局部投影对状态的依赖。
- [Improving Gradient Computation for Differentiable Physics Simulation with Contacts](https://arxiv.org/abs/2305.00092) 分析了运动物体的接触法向及撞击时刻对梯度的影响。前向位置相近的两条轨迹可能具有不同的接触事件导数。
- [DiffGIPC，2026 预印本](https://arxiv.org/abs/2610.19091v2)（详述见 [3.6 节](../03-domain-a-deformable-ipc/06-diffgipc-differentiable-contact.md)）结合仿射体导数与可变形体接触。采用 [3.1 节的 12 个仿射自由度](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) 后，静止构型的几何参数仍会通过接触点位置影响梯度。

## 7. 独立物理世界与跨环境归约

若 $W$ 个世界在一个物理步内没有相互作用，方程可写成

```math
F(z)=
\begin{bmatrix} F_0(z_0)\\ \vdots\\ F_{W-1}(z_{W-1})\end{bmatrix},
\qquad
J_F=\operatorname{diag}(J_0,\ldots,J_{W-1}).
```

可以重排整块任务，但每个世界内部的约束、时间步和随机数状态仍需正确对应。训练时跨世界的策略网络更新、观测归一化和样本归约又会形成新的依赖。

- [Madrona，2023](https://madrona-engine.github.io/) 通过数据组织与任务调度支持大量并发世界，使不同世界中的同类任务可以批量执行。
- [MuJoCo Playground，2025](https://arxiv.org/abs/2502.08844) 以 MJX、批量渲染和训练环境组合机器人学习流程。物理步、观测、渲染和策略推理各自有不同的批次与内存成本。
- [InstantMimic，2026](https://arxiv.org/abs/2609.09821) 分析了物理求解之外的短内核与主机访存。单个内核耗时、环境步耗时及达到指定任务表现所需的总时间对应不同的优化目标，详见 [5.1 节](../05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)。

## 8. 习题

1. 材料柔度固定，求 XPBD 步长减半后 $\tilde\alpha$ 的变化倍数。
2. 由全局矩阵 $Q$ 的表达式说明 Projective Dynamics 在局部投影改变后复用分解的条件。
3. 分析 P2G 中原子加对更新完整性和浮点可重复性的影响。
4. 举例说明有限次迭代的导数与隐式方程解的导数产生差异的原因。

<details>
<summary>参考解答</summary>

1. 乘以四。材料柔度保持不变，离散化后的系数随 $1/h^2$ 变化。
2. $p_e$ 只出现在右端。若质量、步长、权重、差分算子及边界处理保持不变， $Q$ 的分解可以复用。
3. 原子加保证贡献不会因并发读改写而丢失。浮点加法不满足结合律，累加次序变化时结果可能有差异。
4. 取 $z_{k+1}=az_k+\theta$， $z_0=0$， $0\lt a\lt1$。迭代 $K$ 次后的导数为 $(1-a^K)/(1-a)$，而不动点的导数为 $1/(1-a)$。相对差为 $a^K$，当 $a$ 接近 1 时，固定迭代预算下该差异可能很大。

</details>

[6.6 研究假设与适用条件](06-research-questions.md) · [6.7 近期前沿进展综述（2025–2026）](07-recent-2025-2026-advances.md)
