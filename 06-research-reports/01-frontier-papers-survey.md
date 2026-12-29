# 6.1 三项代表性工作的比较分析

[目录](../README.md) · [专题报告](00-three-paper-brief.md) · [6.5 并行仿真方法比较](05-parallel-methods-survey.md) · [6.6 研究假设与适用条件](06-research-questions.md) · [6.7 近期前沿进展综述](07-recent-2025-2026-advances.md)

同一项仿真任务的计算量可能因三种原因下降。减少自由度会缩小允许的运动集合，改进预条件器会改变达到给定精度所需的迭代次数，重排数据访问则可能在保持原方程和迭代次序的条件下减少访存。区分这些因素，是比较下列三项工作的前提。

| 研究工作 | 主要未知量或状态 | 主要依据 | 比较条件 |
|---|---|---|---|
| Huang 等，[StiffGIPC v4](https://arxiv.org/abs/2411.06224v4) | 可变形顶点与仿射体的增量 | 第 4 至 6 节的分区、局部能量与装配 | 固定运动表示，区分单次迭代开销和迭代次数 |
| Tsounis 等，[Kamino v2](https://arxiv.org/abs/2603.16536v2) | 约束冲量与刚体速度 | 附录 A.1 的运动方程与约束度量 | 区分同一输入下的单步误差与独立轨迹上的漂移 |
| Choi 等，[InstantMimic v1](https://arxiv.org/abs/2609.09821v1) | 各环境的物理状态与共享策略参数 | 图 2 的执行时间线、图 5 的奖励计算 | 保持动作、终止观测、重置与采样的语义一致 |

## 1. StiffGIPC 的空间划分与运动表示

### 1.1 接触几何、材料模型与线性求解

| 研究问题 | 相关工作 | 方法及其适用范围 |
|---|---|---|
| 接触可行性 | [IPC](https://ipc-sim.github.io/) 与 [C-IPC](https://ipc-sim.github.io/C-IPC/) | IPC 在增量势中引入接触屏障，C-IPC 将厚度与应变限制纳入降维结构的仿真 |
| 刚柔耦合 | [Rigid-IPC](https://ipc-sim.github.io/rigid-ipc/)、[ABD](https://research.adobe.com/publication/affine-body-dynamics-fast-stable-and-intersection-free-simulation-of-stiff-materials/)、[统一 Newton 屏障方法](https://cseweb.ucsd.edu/~haosu/Other_Doc/papers_212s4-yaml25_finalppr.pdf) | 旋转刚体的点一般沿曲线运动。若仿射坐标沿搜索方向线性插值，所附着点的轨迹为直线段 |
| 搜索方向 | [GIPC](https://arxiv.org/abs/2308.09400) 与 [多级加性 Schwarz 预条件器](https://wanghmin.github.io/publication/wu-2022-gbm/Wu-2022-GBM.pdf) | 前者近似接触能量的局部曲率，后者利用子域与粗层校正加速全局线性求解 |
| 接触几何与步长 | [Offset Geometric Contact](https://graphics.cs.utah.edu/research/projects/ogc/) | 在偏移几何的接触模型下，以逐顶点位移界约束局部更新 |

[StiffGIPC](https://arxiv.org/html/2411.06224v4) 对布料纤维的拉伸采用三次惩罚，允许有限的超伸。接触屏障在间距趋于零时发散，仍承担防止穿透的作用。两者的差别在于达到界限时能量是否有界，具体推导见 [3.1 节](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)。

### 1.2 网格连通性与子域对齐

设七个节点按网格连通性分为两组，第一组含 a、b、c，第二组含 d、e、f、g。若每个 GPU 子域固定容纳四个节点，紧密排列会将 d 移入第一个子域。下图以圆点表示空位。

```text
紧密排列     [a b c d] [e f g ·]
分区对齐     [a b c ·] [d e f g]
```

两种排列的空位数相同。若网格中存在边 $(d,e)$，紧密排列把该边切为跨子域连接，分区对齐则将它保留在局部求解中。这个例子说明，槽位利用率相同的划分可能具有不同的预条件效果。

[StiffGIPC 第 4、8 节](https://arxiv.org/html/2411.06224v4) 先以 $M=\lceil V/(N-N_o)\rceil$ 估计分区数，其中 $V$ 为节点数， $N$ 为每组槽位数， $N_o$ 是预留裕量。分区过大时还需调整。接触对随时间变化时，材料网格的连通性仍可能保持不变，因而可以复用分区。断裂或重网格化改变了这一前提。

### 1.3 算子实现、预条件与自由度约化

[StiffGIPC 表 3](https://arxiv.org/html/2411.06224v4) 的双物体算例包含两类对照。在两个物体均用有限元表示时，SRBK 利用矩阵对称性减少重复访问，CE-MAS 则改变预条件器，使修正量能通过粗层跨子域传播。当其中一个物体改用仿射坐标时，允许的运动集合也发生变化。

为单独考察表示的影响，设 $A$ 对称正定，原节点位移受限于 $x=Jq$，且 $J$ 列满秩。将其代入 $\phi(x)=\tfrac12 x^TAx-b^Tx$，由链式法则得 $\nabla_q\phi(Jq)=J^T(AJq-b)$。一阶最优性条件为

$$
J^TAJq=J^Tb,\qquad J^T(b-AJq)=0 .
$$

设原系统的精确解为 $x^\ast=A^{-1}b$。上式等价于 $J^TA(x^\ast-Jq)=0$，即误差在 $A$ 内积下与所有允许的位移正交。因此 $Jq$ 是 $x^\ast$ 在 $J$ 的列空间中的正交投影。原解若不在该空间内，提高约化系统的求解精度也不能消除表示误差。实际的 ABD 模型还引入近刚性惩罚项。

作为对照，[6.2 节](02-matrix-free-elasticity.md) 从同一弹簧能量推导装配与无矩阵两种计算方式。只要边贡献相同，两者在精确算术下给出同一个 $Ap$。

相关实现见 [libuipc](https://github.com/spiriMirror/libuipc)。局部顶点更新与全局求解的比较见 [6.5 节](05-parallel-methods-survey.md)，跨步利用谱信息的条件见 [3.2 节](../03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md)。

## 2. Kamino 的闭环约束与误差度量

### 2.1 约束图与 Delassus 算子

在最大坐标下，双边关节约束要求两条支链在连接点处给出一致的运动。连接两个刚体的一行约束只访问两个速度块。消去刚体速度后，约束间的耦合由 $D_{ij}=J_iM^{-1}J_j^T$ 给出。质量矩阵按刚体分块对角时，不共享刚体的两行约束有 $D_{ij}=0$。共享刚体时，即使 $J$ 很稀疏， $D$ 的相应子块也可能稠密。

[Kamino v2 附录 A.1、A.2](https://arxiv.org/html/2603.16536v2) 给出两种计算途径。显式构造移位系统并分解，可在系数不变时复用因子。迭代求解则可依次作用 $J^T$、 $M^{-1}$ 和 $J$，避免形成完整的 $D$。

[早期版本](https://arxiv.org/html/2603.16536v1)与 [v2](https://arxiv.org/html/2603.16536v2) 的题名、部分机构配置及求解预算有变化。求解方法的选择还取决于约束拓扑、接触维度及可复用的次数，文中具体的切换点只适用于相应配置。

### 2.2 构型漂移与单步可行性

[Kamino 表 1 与附录 A.1.4](https://arxiv.org/html/2603.16536v2) 所用的两类误差对应不同的问题。沿各求解器独立生成的轨迹考察关节闭合误差，可以观察多步累积的漂移。固定相同的初态与外力后比较单步解，才可排除以往轨迹差异的影响。令 $\mathcal K$ 为允许的接触冲量锥， $\mathcal K^\ast$ 为其对偶锥， $\hat v$ 为接触律所用的修正相对速度。锥互补要求

$$
\lambda\in\mathcal K,\qquad
\hat v\in\mathcal K^\ast ,\qquad
\lambda^T\hat v=0 .
$$

在无摩擦法向接触中，取 $\lambda_n=0,v_n=-1$。此时互补内积为零，速度却指向障碍物。将 $-1$ 投影到非负半轴得到 0，故速度的对偶可行性残差 $\Vert\hat v-\Pi_{\mathcal K^\ast}(\hat v)\Vert_\infty$ 为 1。该量给出修正速度到对偶锥的投影偏差，冲量可行性及互补条件还需分别检验。ADMM 内部的对偶残差则取决于相邻迭代的变量差，两者不能互相替代。另见 [6.3 节](03-one-contact-three-models.md)。

### 2.3 不同接触模型下的求解途径

[非光滑 Newton 方法](https://arxiv.org/abs/1907.04587)对互补残差作局部线性化，迭代方向取决于当前接触状态。[约束动力学的近端与稀疏求解](https://roboticsproceedings.org/rss17/p017.html)和[刚柔接触的统一处理](https://arxiv.org/abs/2405.17020)发展了约束消元与近端分裂方法。Kamino 采用后一类思路，将关节和接触引起的速度耦合保留在全局子问题中，各接触块可以分别投影。闭环机构的方程推导见[闭环动力学技术报告](https://arxiv.org/abs/2504.19771)和 [4.1 节](../04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md)。

[MuJoCo 的约化原始问题](https://mujoco.readthedocs.io/en/stable/computation/index.html#reduced-primal-problem)和 [SAP](https://arxiv.org/abs/2110.10107) 从柔顺接触模型构造凸优化问题。柔顺性与允许的滑移会影响所求的接触响应。不同接触律下，即使迭代次数相同，对原始力学条件的满足程度也可能不同。

[Kamino v2 第 4 节](https://arxiv.org/html/2603.16536v2) 讨论了吞吐量与摩擦类型方面的局限。[4.2 节](../04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md) 进一步讨论利用稀疏移位因子精修双边约束块的条件。

## 3. InstantMimic 的训练依赖与内核融合

### 3.1 运动模仿目标与训练实现

[DeepMimic](https://arxiv.org/abs/1804.02717) 以参考动作指定目标技能。[AMP](https://arxiv.org/abs/2104.02180) 通过对抗式运动先验学习动作风格，[ASE](https://arxiv.org/abs/2205.01906) 进一步学习可复用的技能表示。三者改变了学习目标或策略表示，因而训练时间的差别同时包含任务难度与执行效率的影响。

在执行系统方面，[Isaac Gym](https://arxiv.org/abs/2108.10470) 使仿真与策略学习共享 GPU 上的数据，[大规模并行行走训练](https://arxiv.org/abs/2109.11978) 研究并发规模与训练设置的关系，[mjlab](https://arxiv.org/abs/2601.22074) 将可组合的环境接口与 MuJoCo Warp 结合。[InstantMimic](https://arxiv.org/html/2609.09821v1) 进一步分析动作施加、奖励、重置、观测和策略更新的执行顺序。

以论文采用的乘性模仿奖励为例，若第 $k$ 项误差为 $e_k\ge0$、权重为 $w_k\ge0$，则

$$
r=\prod_k\exp(-w_ke_k)=\exp\left(-\sum_k w_ke_k\right).
$$

上式在实数算术下成立，允许每个世界先归约加权误差，再求一次指数。浮点运算的求和顺序和下溢行为可能随之改变。这一等式给出一种可行的计算方式。[论文第 6.1 节](https://arxiv.org/html/2609.09821v1) 讨论的是整体融合方案，未将其收益单独归因于这一代数变换。

### 3.2 终止状态与设备端重置

设世界 $w$ 的结束标志为 $d_w$，刚完成物理步的状态为 $s_w^-$，重置初态为 $s_w^0$。下一次推理读到的状态应为

```math
s_w^+=\begin{cases}
s_w^0,&d_w=1,\\[2pt]
s_w^-,&d_w=0 .
\end{cases}
```

给定终止标志、初态及原环境编号，设备端即可独立完成各世界的状态选择，无需主机先读回全批标志。奖励仍须基于 $s_w^-$ 计算。若回合因时间限制而截断，价值估计还可能需要末端观测。提前覆盖 $s_w^-$ 会把下一个回合的初态引入当前样本。此处的先后关系见 [InstantMimic 第 3、4 节](https://arxiv.org/html/2609.09821v1)，批内各系统独立判定的条件见 [6.4 节](04-batched-solves-and-stopping.md)。

### 3.3 轨迹采集与达到训练目标的总时间

若采集与策略更新串行交替进行，达到任务阈值需要 $L$ 轮训练，则总时间可写为

$$
T=\sum_{\ell=1}^{L}\left(T_{\mathrm{collect},\ell}+T_{\mathrm{update},\ell}\right).
$$

融合主要影响单轮耗时，超参数还可能改变 $L$。若比较包含调参的完整过程，还应计入其他候选配置的评估成本。[InstantMimic 第 5 节](https://arxiv.org/html/2609.09821v1) 在训练之外安排计划、候选生成和评估。[种群训练（PBT）](https://arxiv.org/abs/1711.09846) 则在训练过程中动态调整配置。

## 4. 比较结论

三项工作的共同点是利用问题中已有的独立性。StiffGIPC 按网格连通性组织局部求解，Kamino 将可分的接触投影从全局动力学中分离，InstantMimic 使各环境独立决定是否重置。判断这些改动保留了哪些性质，需要在不同层次上给出依据。

对于 StiffGIPC，检验装配等价性可比较同一向量上的矩阵作用，约化运动空间时还须考察被排除的位移分量。对于 Kamino，单步接触可行性与长期闭合误差各有独立含义。对于 InstantMimic，只有终止观测、随机数流和样本归属保持一致，执行顺序的改变才可单独归因于调度。

[6.2 弹簧网络的无矩阵求解](02-matrix-free-elasticity.md) · [6.5 并行仿真方法比较](05-parallel-methods-survey.md) · [6.6 研究假设与适用条件](06-research-questions.md) · [6.7 近期前沿进展综述](07-recent-2025-2026-advances.md)
