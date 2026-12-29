# 6.7 近期前沿进展综述（2025–2026）

[目录](../README.md) · [6.1 三项代表性工作的比较分析](01-frontier-papers-survey.md) · [6.5 并行仿真方法比较](05-parallel-methods-survey.md) · [6.6 研究假设与适用条件](06-research-questions.md)

在 [专题报告](00-three-paper-brief.md) 和 [6.1 节](01-frontier-papers-survey.md) 中，全书以 StiffGIPC、Kamino 与 InstantMimic 为主线，分别讨论了高刚度可变形接触、闭环多刚体硬接触和大规模强化学习训练调度。2025 年末至 2026 年末，这三个方向又出现了一批围绕核心瓶颈展开的新工作，涵盖求解期代数粗化、无屏障无穿透优化、求解器无关多物理截断、混合坐标可微接触、无互补解析接触、可微凸准静态操作、百万自由度可变形操作 NCP，以及基于 MuJoCo Warp 的轻量级学习框架、世界模型课程与归档梯度采样。

本节对照这十项近期工作（分述于 [3.3](../03-domain-a-deformable-ipc/03-agipc-algebraic-coarsening.md)–[3.6](../03-domain-a-deformable-ipc/06-diffgipc-differentiable-contact.md)、[4.3](../04-domain-b-closed-loop-rigid-body/03-comfree-sim-analytical-contact.md)–[4.5](../04-domain-b-closed-loop-rigid-body/05-flash-parallel-ncp-manipulation.md) 与 [5.3](../05-domain-c-gpu-rl-physics/03-mjlab-mujoco-warp-framework.md)–[5.5](../05-domain-c-gpu-rl-physics/05-grasp-gradient-guided-sampling.md)），梳理各自的数学机制、GPU 并行依赖与公平比较前提。所有实验结论均以原预印本或论文所述配置为准，不同硬件、容差与物理保真度下的数字不可直接横向换算。

## 1. 十项近期工作全景对照

| 方向 | 章节与工作 | 作者与时间 | 核心数学机制 | 主要并行单元与瓶颈 | 与主线基线的关系 |
|---|---|---|---|---|---|
| A | [3.3 AGIPC](../03-domain-a-deformable-ipc/03-agipc-algebraic-coarsening.md)（[arXiv:2605.04773](https://arxiv.org/abs/2605.04773)） | Wang 等，SIGGRAPH 2026 | 按应变增量动态边聚合，对大超节点赋 12 DoF 仿射嵌入，构造 Galerkin 粗系统并辅以细空间后粗化 CG | Warp 位哈希传播、粗块分段归约；细网格碰撞与非求解阶段保留全分辨率 | 直接继承 StiffGIPC，在 Newton 求解期内动态压缩可变形体活跃自由度 |
| A | [3.4 无屏障弹性动力学](../03-domain-a-deformable-ipc/04-barrier-free-elastodynamics.md)（[arXiv:2512.12151](https://arxiv.org/abs/2512.12151)） | Zheng 等，SIGGRAPH 2026 | 双态解耦（允许穿透的优化态 + 无穿透 ACCD 路径）、线性化距离的光滑增广拉格朗日与活跃集过滤衰减 | 固定活跃集内免重建 BVH；线性求解加快后，未剪枝宽相 CCD 成为主要耗时 | 直接绕开 IPC 对数屏障的间隙病态与 TOI 步长锁死，但对偶更新仍为一阶收敛 |
| A | [3.5 Divide and Truncate](../03-domain-a-deformable-ipc/05-divide-and-truncate-multiphysics.md)（[arXiv:2604.15513](https://arxiv.org/abs/2604.15513)） | Chen 等，SIGGRAPH 2026 | 将 OGC 球形界推广为分离超平面半空间法向截断（Planar-DAT），统一纳入四面体防翻转与刚体曲线轨迹 | 按接触对并行 + `atomic_min`、固定频率重检以捕获 CUDA Graph；宽相检测占主要耗时 | 求解器无关的无穿透无翻转后处理层，消除球形截断的切向人工阻尼与死锁 |
| A | [3.6 DiffGIPC](../03-domain-a-deformable-ipc/06-diffgipc-differentiable-contact.md)（[arXiv:2610.19091](https://arxiv.org/abs/2610.19091)） | Huang 等，2026-10 | 耦合全空间 FEM 与 12 DoF ABD 的隐式伴随线性系统，显式处理静止构型 $\bar x$ 的四条接触与惯量导数通道 | 复用设备端 PCG + MAS 与条件 CUDA Graph；反向须用精确切线 Hessian 以免伴随偏差 | 将 StiffGIPC 的混合坐标无穿透前向能力扩展为可微逆问题与控制框架 |
| B | [4.3 ComFree-Sim](../04-domain-b-closed-loop-rigid-body/03-comfree-sim-analytical-contact.md)（[arXiv:2603.12185](https://arxiv.org/abs/2603.12185)） | Borse 等，2026-03/12 | 对角阻抗近似逆 Delassus，在对偶多面体锥上给出含滚动与扭转摩擦的闭式预测—修正冲量 | 接触对与面片解耦求值，$O(N+mF)$ 线性缩放；高接触度刚体归并存在原子竞争 | 以放弃跨接触精确耦合和长时域硬静平衡为代价，换取高密度接触下的高吞吐 |
| B | [4.4 CQDC-Warp](../04-domain-b-closed-loop-rigid-body/04-cqdc-warp-differentiable-contact.md)（[arXiv:2610.21349](https://arxiv.org/abs/2610.21349)） | Ding 等，2026-10 | 保留完整广义质量矩阵的准静态柔顺摩擦无约束凸重构 + 复用前向 Cholesky 的隐式微分与代理几何梯度 | NVIDIA Warp 批量多世界并行前向与 $O(1)$ 步态显存反向，面向批量 GPU MPC | 针对低速接触丰富操作放弃惯性动量效应，提供光滑可微模型与批量规划吞吐 |
| B | [4.5 FLASH](../04-domain-b-closed-loop-rigid-body/05-flash-parallel-ncp-manipulation.md)（[arXiv:2604.17513](https://arxiv.org/abs/2604.17513)） | Luo 等，2026-04 | Projective Dynamics 局部—全局常系数矩阵稀疏逆因子 $S=L^{-1}$ 配合惯性主导轻量级非光滑 NCP Schur 补 | 两次并行 SpMV 替代前后代、跨环境块对角统一原语；高刚度强全局接触下欠松弛变慢 | 介于 StiffGIPC（严格无穿透重型屏障）与 Kamino（刚体闭环 PADMM）之间的织物操作求解路线 |
| C | [5.3 mjlab](../05-domain-c-gpu-rl-physics/03-mjlab-mujoco-warp-framework.md)（[arXiv:2601.22074](https://arxiv.org/abs/2601.22074)） | Zakka 等，2026-01 | 将管理器式环境抽象与 MuJoCo Warp 后端、零拷贝 `TorchArray` 视图及物理步 CUDA Graph 结合 | 物理步入图后，上层管理器碎片核与重置同步在单步时间中的占比上升 | 补齐 MuJoCo Warp 的工程抽象层，也构成 InstantMimic 进一步跨项内核融合的对照基线 |
| C | [5.4 MimicNow](../05-domain-c-gpu-rl-physics/04-mimicnow-world-model-curricula.md)（[arXiv:2612.39768](https://arxiv.org/abs/2612.39768)） | Wang 等，2026-12 | 在线可微世界模型短时域 BPTT + 周期性全库初筛与 Beta–Bernoulli Thompson 难例课程 + 可靠区域几何屏障 | 内环编译与静态 CUDA Graph 高频迭代，外环周期全库筛选位于图外 | 从 InstantMimic 的单技能极速采集转向十万级动作库的零失败全覆盖训练 |
| C | [5.5 GRASP](../05-domain-c-gpu-rl-physics/05-grasp-gradient-guided-sampling.md)（[arXiv:2611.05754](https://arxiv.org/abs/2611.05754)） | Liu 等，2026-11 | 退火序列蒙特卡洛（TSMC）+ 从历史归档样本（含被拒绝提议）局部加权岭回归恢复高斯平滑代理梯度与 MALA 提议 | 黑盒 GPU 物理批量滚动（如 MuJoCo Warp）+ 归档矩阵 SYRK/Cholesky 拟合 | 无需可微物理引擎，在接触非光滑高维重定向任务中弥补纯采样与纯局部梯度的各自短板 |

## 2. 方向 A：无穿透弹性接触的求解与松弛分化

2020 年 IPC 提出后，对数屏障加全局 CCD 线搜索长期主导高精度无穿透仿真。2025–2026 年的四项代表性工作从四个正交维度推进了这一框架。

1. **保持屏障与 CCD，压缩线性求解维数（AGIPC，3.3 节）。** 不改动接触势能与无穿透证明，而是在每次 Newton 步内依据应变增量动态聚合刚性或相干区域，并用细空间短程后粗化 CG 修复高频截断误差。
2. **替换对数屏障，改为光滑增广拉格朗日与双态解耦（3.4 节）。** 用有限罚系数加对偶乘子迭代替代在 $d\to 0^+$ 发散的对数屏障曲率，同时并行维护优化态与无穿透 ACCD 路径，解除单点早碰造成的全局 TOI 锁死。
3. **脱离具体求解器，以局部互斥半空间截断保障可行性（Planar-DAT，3.5 节）。** 把无穿透与四面体防翻转封装为独立于底层求解器的截断层，只约束法向逼近分量而保留切向自由滑移，规避球形信赖域的人工阻尼。
4. **由前向求解迈向混合坐标隐式伴随求导（DiffGIPC，3.6 节）。** 利用 ABD 降维大幅缩小刚性部件伴随系统规模，并明确刻画静止构型几何参数与精确切线 Hessian 对梯度正确性的要求。

四项工作也共同暴露出一个结构性转移：一旦线性求解耗时被大幅压缩，**细粒度宽相与窄相碰撞检测（BVH 重建/遍历与保守 CCD）**便迅速上升为新的主要瓶颈（如 3.4 节叠层布料中 CCD 耗时达 PCG 的 $2.69\times$，3.5 节中碰撞检测占单步 $63.5\%$）。

## 3. 方向 B：接触模型在“耦合精度”与“并行可分性”间的谱系

从 [Kamino](01-frontier-papers-survey.md)（最大坐标闭环硬 NCP）出发，结合 [4.3](../04-domain-b-closed-loop-rigid-body/03-comfree-sim-analytical-contact.md)–[4.5](../04-domain-b-closed-loop-rigid-body/05-flash-parallel-ncp-manipulation.md)，可以看到刚体与柔性操作接触求解器沿“跨接触耦合保真度”形成了一条连续谱系：

```text
强耦合硬约束                                                    完全解耦闭式近似
├─────────────────────┼─────────────────────┼─────────────────────┼─────────────────────┤
Kamino (PADMM)        FLASH (稀疏逆+轻量NCP)  CQDC-Warp (准静态凸)   ComFree-Sim (无互补)
精确闭环与耦合Delassus  保留隐式弹性逆与干摩擦  保留全惯性耦合但舍动量  舍跨接触非对角项换线性缩放
适合闭环机构与堆叠      适合高分辨织物操作      适合低速灵巧操作MPC    适合高密多指接触实时采样
```

- **不可混淆迭代误差与建模误差。** 如 [6.5 节第 5.1 小节](05-parallel-methods-survey.md) 和 [4.3 节第 3 节](../04-domain-b-closed-loop-rigid-body/03-comfree-sim-analytical-contact.md) 所示，ComFree-Sim 的多点过冲或长时域积木漂移、CQDC-Warp 对高速惯性撞击的舍弃、以及 FLASH 的渗透驱动假设，均源于方程本身的模型近似，而非求解迭代不足。
- **反过来，精确模型的代价也有清晰边界。** Kamino 的 Delassus 组装与全局线性求解在高密度多指接触下成本上升显著；当下游任务是高频闭环 MPPI（ComFree-Sim）或低速准静态手内旋转（CQDC-Warp）时，有针对性地弱化非关键耦合能够换取数量级吞吐收益。

## 4. 方向 C：面向策略学习与规划的系统演进

在方向 C 中，近期工作沿着三条不同层次的路径突破训练与规划瓶颈：

1. **工程抽象与图捕获边界（mjlab，5.3 节）。** 证明了围绕 MuJoCo Warp 的轻量管理器架构足以取代重型多模态仿真栈完成足式、人形与操作任务，同时定量说明物理步入图之后，上层零散的奖励、观测与重置内核及主机同步会成为下一阶段的主要开销（直接衔接 [5.1 节 InstantMimic](../05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md) 的全链路内核融合）。
2. **数据分布与课程瓶颈（MimicNow，5.4 节）。** 当动作库扩大至十万级片段时，瓶颈从单步仿真微秒数转移到“大量简单片段反复消耗精确物理算力”以及“长尾自碰撞片段反复失败”。世界模型短时域 BPTT + 周期性全库初筛 + Beta–Bernoulli Thompson 采样 + 可靠区域几何屏障将物理算力集中于真正的难例。
3. **非光滑接触下的优化范式融合（GRASP，5.5 节）。** 针对接触丰富重定向问题，对比了四条获取优化方向的路线：

| 获取优化方向的途径 | 代表工作 | 优点 | 主要受限场景 |
|---|---|---|---|
| 精确隐式伴随求导 | [DiffGIPC（3.6）](../03-domain-a-deformable-ipc/06-diffgipc-differentiable-contact.md) | 梯度精度可达 $10^{-11}$，参数维数无关 | 接触激活距离外零梯度、接触切换尖点与局部极小 |
| 平滑柔顺接触隐式求导 | [CQDC-Warp（4.4）](../04-domain-b-closed-loop-rigid-body/04-cqdc-warp-differentiable-contact.md) | 凸问题全域有定义、可复用前向分解 | 限于准静态或可容忍接触柔顺/穿透的任务 |
| 在线学习世界模型 BPTT | [MimicNow（5.4）](../05-domain-c-gpu-rl-physics/04-mimicnow-world-model-curricula.md) | 初筛快于物理引擎一个量级、短时域可微 | 依赖可靠区域屏障压制自碰撞与模型复合误差 |
| 归档黑盒样本恢复平滑代理梯度 | [GRASP（5.5）](../05-domain-c-gpu-rl-physics/05-grasp-gradient-guided-sampling.md) | 兼容任意黑盒 GPU 引擎、越过样本凸包且平滑跃迁 | 高维动作空间受归档局部样本密度与特征维数限制 |

## 5. 横向比较的方法论提醒

综合这十项工作与 [6.6 节](06-research-questions.md) 的误差边界分析，评估任何新提出的 GPU 物理求解器或学习系统时，建议固定并核查以下四项口径：

1. **是否改变了物理可行域或本构方程。** 自由度约化（ABD、AGIPC 粗化）、柔顺松弛（CQDC-Warp、MuJoCo）、解耦近似（ComFree-Sim）与无穿透保障（IPC、无屏障 AL、Planar-DAT）对应不同的离散方程，单纯比较毫秒耗时不含物理等价性结论。
2. **是否计入非求解器外围开销。** 随着线性求解和局部投影加速，BVH/CCD 碰撞检测、张量视图转换、奖励/终止计算、深度渲染与跨流同步往往成为端到端主导项。
3. **停止准则与精度度量的口径是否一致。** 递推残差与真实残差、相对步长容差与物理互补残差、以及单步精度与长时域漂移（如闭环误差或堆叠倒塌）必须分开报告。
4. **硬件与批次规模是否可比。** 相同算法在单场景高分辨网格（方向 A）、百千级异构世界（方向 B）与数千级同构强化学习世界（方向 C）上的 Roofline 算术强度与 L2 驻留状态截然不同。

[目录](../README.md) · [6.1 三项代表性工作的比较分析](01-frontier-papers-survey.md) · [6.5 并行仿真方法比较](05-parallel-methods-survey.md) · [6.6 研究假设与适用条件](06-research-questions.md)
