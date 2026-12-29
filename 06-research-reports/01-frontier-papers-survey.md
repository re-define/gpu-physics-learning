# 6.1 读三篇论文，分别追踪矩阵、约束和执行顺序

[总目录](../README.md) · [专题报告 · 并行求解与训练调度](00-three-paper-brief.md) · [扩展调研](05-parallel-methods-survey.md) · [研究问题](06-research-questions.md)

先看一篇论文改动了哪一层。物理模型决定什么样的运动是允许的。离散化把连续运动写成一步方程。求解算法决定怎样逼近这一步的解。GPU 实现决定哪些运算能同时进行、何时要交换结果。以下三篇各选一个问题来读。

| 读哪篇 | 一步中求什么 | 定位原文 | 需要追问 |
|---|---|---|---|
| Huang 等，[StiffGIPC v4](https://arxiv.org/abs/2411.06224v4) | 可变形顶点与仿射体的增量 | 第 4 至 6 节的分区、局部能量与装配 | 改了表示、迭代次数还是每步成本 |
| Tsounis 等，[Kamino v2](https://arxiv.org/abs/2603.16536v2) | 约束冲量与刚体速度 | 附录 A.1 的运动方程和约束度量 | 指标是在同一输入上算的，还是沿各自轨迹累积的 |
| Choi 等，[InstantMimic v1](https://arxiv.org/abs/2609.09821v1) | 每世界的物理状态与跨世界的策略参数 | 图 2 的时间线、图 5 的奖励计算 | 怎样保持观察、重置和数据采集的次序 |

## 1. StiffGIPC，分离单步成本、迭代数和建模变化

### 先定位技术来源

| 问题 | 适合对读的论文 | 带着什么问题读 |
|---|---|---|
| 接触可行性 | [IPC](https://ipc-sim.github.io/) 与 [C-IPC](https://ipc-sim.github.io/C-IPC/) | 体单元翻转、薄壳厚度、应变限制分别由什么条件约束 |
| 刚体与柔体耦合 | [Rigid-IPC](https://ipc-sim.github.io/rigid-ipc/)、[ABD](https://research.adobe.com/publication/affine-body-dynamics-fast-stable-and-intersection-free-simulation-of-stiff-materials/)、[统一 Newton 屏障方法](https://cseweb.ucsd.edu/~haosu/Other_Doc/papers_212s4-yaml25_finalppr.pdf) | 刚性旋转的非线性轨迹与仿射点的直线轨迹分别要求什么碰撞检测 |
| 搜索矩阵 | [GIPC](https://arxiv.org/abs/2308.09400) 与 [多级加性 Schwarz 预条件器](https://wanghmin.github.io/publication/wu-2022-gbm/Wu-2022-GBM.pdf) | 局部接触曲率近似与全局线性系统预处理作用在哪两层 |
| 接触几何与步长 | [Offset Geometric Contact](https://graphics.cs.utah.edu/research/projects/ogc/) | 在其偏移几何和能量定义下，逐顶点位移界如何限制局部更新 |

[StiffGIPC 第 4 至 6 节](https://arxiv.org/html/2411.06224v4)将重点放在网格连通性、布料应变限制和全局矩阵操作上。与 IPC 的**接触**屏障分开看，三次惩罚的是**纤维拉伸**。两者对极限行为的要求不同。推导见 [3.1](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)。

### 用一个分区算例读图 6 和图 7

同样是七个网格点，若拓扑划分给出两个分区，大小分别为 3 和 4，而 GPU 子域每组有 4 个槽，直接连续排列时第一个子域会装入下一区的一个点。让空位显式保留，映射就可以写成

```text
紧密排列     [a b c d] [e f g ·]
分区对齐     [a b c ·] [d e f g]
```

总槽位数相同，子域包含的图边却可能不同。论文先用 $M=\lceil V/(N-N_o)\rceil$ 估计分区数， $V$ 为节点数， $N$ 为槽数， $N_o$ 是留出的裕量。若某组过大，再调整划分。代价是空位、重映射和预处理。接触对可以动态变化，分区依赖的材料网格若发生断裂或重网格化，则要重新评估复用条件。[StiffGIPC 第 4、8 节](https://arxiv.org/html/2411.06224v4)

### 算法到底改动了哪个量

在 [StiffGIPC 表 3 的软硬双兔算例](https://arxiv.org/html/2411.06224v4) 中，先只看两个物体均用有限元的几行。SRBK 利用对称性改变一次矩阵乘法怎样访问数据。CE-MAS 改变的是预条件作用，目标是让 Krylov 迭代更快地传播修正。最后再看换用仿射体的行，此时允许的变形集合也变了。

如何从公式判断三者的差异？若原节点位移 $x$ 被限制为 $x=Jq$，对二次目标 $\phi(x)=\tfrac12x^TAx-b^Tx$ 代入再求导，得到

$$
J^TAJq=J^Tb,\qquad J^T(b-AJq)=0 .
$$

后式只要求残差正交于 $J$ 的列空间。若原解不在该空间内，约化后的解即使求得很准，也不等于原解。真实 ABD 还包含近刚性惩罚项，这里只隔离自由度约化的影响。对照 [6.2 无矩阵乘法](02-matrix-free-elasticity.md)，改变存储和改变允许的运动在数学上有何不同？

**延伸。** 想看统一实现可读 [libuipc](https://github.com/spiriMirror/libuipc)。想比较局部更新和全局求解，可转到 [6.5 的 VBD、AVBD、JGS2 与 AGIPC](05-parallel-methods-survey.md)。跨步 Ritz 基、流水线 PCG 和容差门控属于[另一组算法设计](../03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md)。

## 2. Kamino，先分清拓扑、接触律和数值算法

### 从约束图到线性系统

双边关节要求两条路径算出的连接点重合。用最大坐标表示时，连接两刚体的一条约束行只访问两个速度块，但消去速度后 $D_{ij}=J_iM^{-1}J_j^T$ 可把同一刚体上的不同约束耦合起来。稀疏 $J$ 与显式 $D$ 可以同时存在。阅读时应分别记录雅可比怎样存、Delassus 算子怎样用、线性子问题解多准。[Kamino v2 附录 A.1、A.2](https://arxiv.org/html/2603.16536v2)

[早期版本](https://arxiv.org/html/2603.16536v1)与 [v2](https://arxiv.org/html/2603.16536v2) 的题名、部分机构配置及求解预算有变化。比较两条路线时应固定模型拓扑和接触维度，文中的求解器切换点不宜作为通用阈值。

### 为什么一个误差指标不够

[表 1 与附录 A.1.4](https://arxiv.org/html/2603.16536v2)区分构型违反与单步误差。前者可沿各求解器的独立轨迹计算，反映累积漂移。后者可固定相同输入，检查这一时间步是否满足接触律。对锥互补，至少有三项条件，

$$
\lambda\in\mathcal K,\qquad
\hat v\in\mathcal K^\ast ,\qquad
\lambda^T\hat v=0 .
$$

例如无摩擦法向下 $\lambda_n=0,v_n=-1$，互补内积为零，速度却不可行。论文中的对偶可行性残差 $\Vert\hat v-\Pi_{\mathcal K^\ast }(\hat v)\Vert_\infty$ 会发现这一点。它与 ADMM 内部按相邻迭代差计算的对偶残差含义不同。详见 [6.3 同一次落地的三种模型](03-one-contact-three-models.md)。

### 读完以后能否说出三条路线的区别

- [非光滑 Newton 方法](https://arxiv.org/abs/1907.04587)直接处理互补方程，重点是非光滑残差的线性化与子问题。
- [约束动力学的近端与稀疏求解](https://roboticsproceedings.org/rss17/p017.html)和[刚柔接触的统一处理](https://arxiv.org/abs/2405.17020)分别提供约束消元、近端计算与摩擦接触建模的参照。[闭环动力学技术报告](https://arxiv.org/abs/2504.19771)可与 [4.1](../04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md) 对读。
- [MuJoCo 的约化原始问题](https://mujoco.readthedocs.io/en/stable/computation/index.html#reduced-primal-problem)和 [SAP](https://arxiv.org/abs/2110.10107)从柔顺模型构造凸优化。若建模目标、接触维度或容许滑移不同，仅比较迭代次数没有解释力。

[Kamino v2 第 4 节](https://arxiv.org/html/2603.16536v2)还指出其论文版本在吞吐和摩擦类型上的局限。评价闭环方法应同时看闭合误差、接触适用范围和吞吐。用稀疏移位因子精修双边块的思路在 [4.2](../04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md) 单独分析。

## 3. InstantMimic，哪些计算可以融合

### 先分清学什么和如何执行

[DeepMimic](https://arxiv.org/abs/1804.02717)用参考动作指定目标技能。[AMP](https://arxiv.org/abs/2104.02180)用对抗式运动先验学习风格，[ASE](https://arxiv.org/abs/2205.01906)进一步关注可复用的技能表示。这些变化会改变目标或策略表示。需要固定任务定义，才能单独讨论执行系统的收益。

另一条路线关注数据流。[Isaac Gym](https://arxiv.org/abs/2108.10470)让仿真与策略学习共享 GPU 上的数据，[大规模并行行走训练](https://arxiv.org/abs/2109.11978)研究并发规模与训练设置，[mjlab](https://arxiv.org/abs/2601.22074)将可组合的环境接口与 MuJoCo Warp 结合。[InstantMimic](https://arxiv.org/html/2609.09821v1)则把动作施加、奖励、重置、观测和更新一起放在时间线上分析。

以论文采用的乘性模仿奖励为例，若第 $k$ 项误差为 $e_k\ge0$、权重为 $w_k\ge0$，则

$$
r=\prod_k\exp(-w_ke_k)=\exp\left(-\sum_k w_ke_k\right).
$$

实数下两式等价。后一种形式可以先在每个世界归约加权误差，最后只算一次指数。浮点舍入、下溢与求和次序会影响结果。这是由定义得到的实现思考题，不能把论文测得的融合收益归因于这一项改写。[论文第 6.1 节](https://arxiv.org/html/2609.09821v1)

### 为什么重置可以不用主机读取一个布尔值

设世界 $w$ 的结束标志为 $d_w$，刚完成物理步的状态为 $s_w^-$，重置初态为 $s_w^0$。下一次推理读到的状态应为

```math
s_w^+=\begin{cases}
s_w^0,&d_w=1,\\[2pt]
s_w^-,&d_w=0 .
\end{cases}
```

只要每个线程能读到自己的标志、初态与原世界编号，设备端就能决定是否写回。主机无需先查询“是否有任意世界结束”。但奖励应基于 $s_w^-$，截断自举也可能用到末端状态。若融合后的代码先覆盖旧值，训练样本含义就变了。参见 [InstantMimic 第 3、4 节](https://arxiv.org/html/2609.09821v1)和 [6.4 分段归约](04-batched-solves-and-stopping.md)。

### 训练目标与执行效率要分别解释

采集时间取决于一次环境步的工作，达到任务阈值的总时间还取决于所需样本数、更新频率与搜索预算。[论文第 5 节](https://arxiv.org/html/2609.09821v1)把自动调参分为计划、提出候选和评估。这条循环在单次训练之外。可与[种群训练 PBT](https://arxiv.org/abs/1711.09846)对读，区分训练过程中调整超参数与挑选下一次训练的配置。

## 4. 一页论文阅读记录

再读一篇工作时，可以直接复制这张空表。对论文没有报告的量写“未报告”，避免从图表之外补出结论。

| 要记的内容 | 需要回答的问题 |
|---|---|
| 版本和对象 | 哪一版论文、哪个场景、哪组控制目标？ |
| 物理假设 | 软接触还是硬接触，是否考虑厚度、滑动、冲击、翻转？ |
| 离散与维度 | 步长、子步、自由度、约束行和非零块各是多少？ |
| 计算路径 | 哪些可预计算，哪些每步更新，哪些每次迭代都要算？ |
| 并行依赖 | 一个线程或线程块负责什么，谁会同时写同一地址，哪里需要归约？ |
| 数值验收 | 对哪一组原始方程算残差，什么单位，停止阈值和未达标比例是多少？ |
| 对照与归因 | 固定了哪些量，计时起止点是什么，改变了几个因素？ |
| 适用边界 | 最坏帧、失败案例、内存容量、不同规模和换任务后的结果是否报告？ |

**小练习。** 如果将稀疏矩阵改为只存上三角、将布料改为刚性板、将世界领取顺序改为按桶领取，哪一项改变了可行运动？刚性板限制了相对形变。其余两项在正确处理转置、共享写入、归约和随机流的前提下可以保持原数学问题。

[继续读 6.2 · 无矩阵弹性算子](02-matrix-free-elasticity.md) · [跳到 6.5 · 其他并行方法](05-parallel-methods-survey.md) · [6.6 · 改进方向](06-research-questions.md)
