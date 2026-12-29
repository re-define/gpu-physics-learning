# 4.5 FLASH：面向高保真可变形体操作的细粒度并行 NCP 接触求解

[目录](../README.md) · [4.4 CQDC-Warp](04-cqdc-warp-differentiable-contact.md) · [2.3 摩擦接触与 NCP](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) · [6.5 并行仿真方法比较](../06-research-reports/05-parallel-methods-survey.md)

机器人折叠毛巾、T 恤或抓取柔性物体时，夹爪与桌面在织物表面持续产生大面积、随构型变化的干摩擦接触，而织物内部同时存在高拉伸刚度与柔顺弯曲的耦合响应。若仅满足其中一类要求，策略训练便会受限：纯刚体求解器难以承载万级以上的可变形顶点耦合，重型全牛顿屏障法又因每步多次全局矩阵重装配与连续碰撞线搜索而难以支撑大规模并发策略采样。

[FLASH（arXiv:2604.17513，2026）](https://arxiv.org/abs/2604.17513) 延续了前作 [Fast But Accurate（SIGGRAPH 2025，arXiv:2503.15078）](https://arxiv.org/abs/2503.15078) 的稀疏系统逆局部-全局框架与非光滑牛顿互补接触求解器，并针对接触密集型多环境可变形操作提出轻量级惯性主导 Schur 补近似与块对角多世界并行流水线。以下先界定问题瓶颈与符号约定，再逐步推导局部-全局超弹性与非光滑摩擦接触（NCP）的耦合方程，通过两节点弹性杆算例逐行验证静动摩擦切换，最后分析 GPU 细粒度并行布局、实验定位与适用边界。

## 1. 问题背景：可变形操作中的自由度、接触耦合与吞吐瓶颈

面向强化学习或大规模模仿蒸馏的可变形操作仿真，需在单步计算内同时满足三项相互制约的条件：一是表达大变形下的高拉伸抗性与合理弯曲刚度（连续介质有限元或投影动力学），二是在大面积接触面上分辨静摩擦粘着与动摩擦滑移的库仑非光滑边界，三是支持数十至数百个环境在单张消费级 GPU 上并发推进。现有两类高精度路线在此场景下各自遇到结构性瓶颈。

1. **纯刚体闭环 NCP 求解器（如 [Kamino](https://arxiv.org/html/2603.16536v2)）受限于自由度规模与弹性耦合结构。** 刚体多体系统通常含数十个刚体（如 [4.1 节](01-kamino-closed-loop-explained.md) 中 31 个刚体、至多 186 维广义速度），质量矩阵呈低维分块对角，约束空间维数相对有限，可将关节与摩擦接触统一装配到 Delassus 矩阵 $D = JM^{-1}J^T + R$ 上通过 Cholesky 分解或无矩阵迭代求解。然而，单件高分辨布料网格即可达 $5\times 10^3$ 至 $2\times 10^4$ 顶点（$1.5\times 10^4$ 至 $6\times 10^4$ 自由度），且内部单元之间存在强稀疏弹性刚度耦合，无法仅凭刚体质量矩阵完成隐式步进。
2. **重型全牛顿屏障法（如 [IPC](https://ipc-sim.github.io/) 与 [StiffGIPC](https://arxiv.org/abs/2411.06224v4)）受限于单步吞吐与接触重装配代价。** 如 [3.1 节](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) 所示，对数屏障势与保守 CCD 线搜索能够提供严格无穿透与抗翻转保证，但每次外层牛顿迭代都必须重新计算非恒定弹性与屏障 Hessian、更新多级 Schwarz 预条件器并执行高条件数 PCG 求解。当机器人学习需要数百个并发环境在分钟至小时量级内生成海量轨迹时，全牛顿管线的步长吞吐显著受限。
3. **传统显式或纯位置法（PBD / XPBD / 柔顺接触）受限于刚度-摩擦耦合保真度。** PBD 类或顶点块下降（VBD）等局部松弛方法易于并行，但局部修正沿长网格传播缓慢；在布料折叠中，面内拉伸刚度远高于面外弯曲刚度，局部松弛不足易导致弹性回弹、过硬翘起或异常滑移。

从前作 [Fast But Accurate（arXiv:2503.15078）](https://arxiv.org/abs/2503.15078) 到 [FLASH（arXiv:2604.17513）](https://arxiv.org/abs/2604.17513) 的核心思路，是在**常系数局部-全局隐式弹性**与**非光滑牛顿 NCP 摩擦接触**之间建立统一接口：利用常系数全局矩阵 $A$ 的稀疏 Cholesky 逆因子 $S = L^{-1}$ 将全局求解转化为高度并行的稀疏矩阵向量乘（SpMV），同时在多环境密集接触场景下进一步压缩 Schur 补的稠密化开销。

### 符号与量纲约定

本章沿用 [0.0 节](../00-start-here-guide-and-glossary.md) 与 [2.3 节](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) 的列向量记法，但须特别区分约束乘子的物理量纲。

| 符号 | 含义与维度 | 量纲（平移自由度） | 与 2.3 / 4.1 节的对照 |
|---|---|---|---|
| $q, \tilde q \in \mathbb R^n$ | 步末位置与自由预测位置 | $\mathrm m$ | 位置级未知量，步初状态记为 $q_t, v_t$ |
| $h \gt 0$ | 物理时间步长 | $\mathrm s$ | 与前文一致；下文约束右端记为 $c$，避免与步长 $h$ 混淆 |
| $M, A \in \mathbb R^{n\times n}$ | 质量矩阵与投影动力学常系数系统矩阵 | $\mathrm{kg}$ | $A = M + h^2 \sum_i w_i G_i^T G_i \succeq M \succ 0$ |
| $\lambda \in \mathbb R^m$ | 拉格朗日接触力乘子 | $\mathrm N$ | 2.3 / 4.1 节为冲量（$\mathrm{N\,s}$）；本章接触冲量为 $h\lambda$ |
| $H, J \in \mathbb R^{m\times n}$ | 几何接触雅可比与非光滑 NCP 雅可比 | 无量纲 | 满足非光滑指示器分裂 $J = \Omega H$ |
| $W, Z \in \mathbb R^{m\times m}$ | 精确 Delassus 算子与非光滑 Schur 补 | $\mathrm{kg^{-1}}$ | $W = H A^{-1} H^T$，$Z = J A^{-1} J^T + E$ |

## 2. 核心数学模型与逐步推导

### 2.1 隐式欧拉与 Projective Dynamics 局部-全局分裂

给定时刻 $t$ 的网格节点位置 $q_t$、速度 $v_t$ 与外力 $f_{\mathrm{ext}}$，定义不含隐式内力与接触力的自由预测位置

$$
\tilde q = q_t + h v_t + h^2 M^{-1} f_{\mathrm{ext}}.
$$

在后向欧拉离散下，无接触超弹性体的步末位置 $q$ 极小化增量势（对应 [FLASH 式 (1)](https://arxiv.org/html/2604.17513v1)）

$$
q = \arg\min_{q'} \left( \frac{1}{2h^2} \Vert M^{1/2}(q' - \tilde q) \Vert_2^2 + \sum_i \psi_i(q') \right).
$$

其中 $\psi_i$ 为第 $i$ 个有限元单元（如三角形膜单元、四面体体单元或弯曲约束）的弹性能。为避免每次迭代重算并分解变系数 Hessian，Projective Dynamics（及广义 ADMM-PD）引入辅助投影变量 $p_i$、固定线性差分映射 $G_i$ 与刚度权重 $w_i \ge 0$，将每个单元的本构响应改写为局部邻近问题（[FLASH 式 (3a)–(3b)](https://arxiv.org/html/2604.17513v1)）

```math
\begin{aligned}
p_i &= \arg\min_{p_i'} \left( \frac{w_i}{2} \Vert p_i' - G_i q \Vert_F^2 + \zeta_i(p_i') \right), \\[2pt]
f_{\mathrm{int}}(q) &= \sum_i w_i G_i^T (p_i - G_i q).
\end{aligned}
```

对于经典 ARAP（As-Rigid-As-Possible）材料，$\zeta_i$ 为旋转流形 $SO(3)$ 上的指示函数，局部步等价于对变形梯度作极分解或奇异值分解（SVD）；对于 Neo-Hookean 等一般超弹性模型，$\zeta_i$ 为真实应变能密度，可在每个单元上独立以极小规模拟牛顿法求解。在局部步固定 $p_i$ 后，将上式内力代入含接触力乘子 $\lambda$ 的拉格朗日平衡方程 $M(q - \tilde q) - h^2 f_{\mathrm{int}}(q) - h^2 H^T \lambda = 0$，合并线性项得约束全局方程（[FLASH 式 (4a)–(4b)](https://arxiv.org/html/2604.17513v1)）

```math
\begin{aligned}
A q - b - h^2 H^T \lambda &= 0, \\[2pt]
\phi(q, \lambda) &= 0,
\end{aligned}
```

其中全局系统矩阵 $A$ 与右端项 $b$ 分别为

$$
A = M + h^2 \sum_i w_i G_i^T G_i, \qquad b = M\tilde q + h^2 \sum_i w_i G_i^T p_i .
$$

与 [6.5 节第 2.1 小节](../06-research-reports/05-parallel-methods-survey.md) 相同，只要网格拓扑、质量、时间步长与权重 $w_i$ 不变，$A$ 在整个仿真过程中恒定且对称正定；所有非线性弹性变化都只进入局部投影向量 $p_i$ 与右端 $b$。需要强调的是，与罚函数法不同，采用拉格朗日乘子引入接触约束不会修改系统矩阵 $A$ 的结构，从而使 $A$ 的预分解在接触频繁切换时依然有效。

### 2.2 非光滑摩擦接触 NCP 与线性化鞍点系统

在多体与可变形操作场景中，拉格朗日约束集 $\mathcal L = \mathcal B \cup \mathcal C$ 包含两类约束（[Fast But Accurate 第 3.2 节与附录 A](https://arxiv.org/html/2503.15078)）：

1. **双边约束 $j \in \mathcal B$**（如绳索驱动或机械夹爪抓取布料顶点）：位置偏差 $\delta_{b,j} = H_{b,j} q - d_{b,j}$ 满足等式 $\delta_{b,j} + e_{b,j}\lambda_{b,j} = 0$，其中柔度 $e_{b,j} = 0$ 对应严格刚性绑定。例如 FLASH 在虚拟夹爪抓取布料时对被抓取顶点集 $\mathcal S_{\mathrm{grip}}$ 施加零长度刚性约束 $x_i - p_{\mathrm{grip}}(t) = 0$（[FLASH 式 (13)](https://arxiv.org/html/2604.17513v1)）。
2. **单边法向与库仑摩擦约束 $j \in \mathcal C$**：在接触法向 $\vec n_j$ 与切平面基 $\vec f_j$ 上，法向间隙 $\delta_{n,j} = H_{n,j} q - d_{n,j}$ 与切向相对速度 $\dot\delta_{f,j} = H_{f,j} v - d_{f,j} = \frac{1}{h} H_{f,j}(q - q_t) - d_{f,j}$（其中 $d_{f,j}$ 为运动障碍物的切向速度投影）须满足 Signorini–Coulomb 条件：

```math
\begin{aligned}
&\forall j \in \mathcal C:\quad 0 \le \delta_{n,j} \perp \lambda_{n,j} \ge 0, \\[2pt]
&\forall j \in \mathcal A:\quad \dot\delta_{f,j} + \frac{\Vert \dot\delta_{f,j} \Vert_2}{\Vert \lambda_{f,j} \Vert_2}\lambda_{f,j} = 0,
\quad 0 \le \Vert \dot\delta_{f,j} \Vert_2 \perp \big(\mu_j \lambda_{n,j} - \Vert \lambda_{f,j} \Vert_2\big) \ge 0, \\[2pt]
&\forall j \in \mathcal I:\quad \lambda_{f,j} = 0 .
\end{aligned}
```

这里 $\mathcal A = \{ j \in \mathcal C : \lambda_{n,j} \gt 0 \}$ 为活跃接触集，$\mathcal I = \mathcal C \setminus \mathcal A$ 为非活跃集。与 [2.3 节](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) 借助 De Saxcé 修正将问题转为锥投影不同，非光滑牛顿路线直接通过 NCP 函数 $\phi(a, b) = 0 \iff 0 \le a \perp b \ge 0$ 将不等式互补条件转化为等价的求根方程。常见的两种选择为最小值映射（Minimum-Map）与 Fischer–Burmeister（FB）函数：

$$
\phi_{\mathrm{min}}(a, b) = \min(a, b), \qquad \phi_{\mathrm{FB}}(a, b) = a + b - \sqrt{a^2 + b^2} .
$$

为统一间隙（或速度）与接触力的物理量纲并改善非线性迭代斜率，引入正缩放预条件参数 $r_j \gt 0$，令单边法向方程为 $\phi_n(\delta_n, r_n\lambda_n) = 0$。以 Minimum-Map 为例（[Fast But Accurate 附录 B.1](https://arxiv.org/html/2503.15078)），其关于位置与乘子的广义导数分别为

```math
J_n = \frac{\partial \phi_n}{\partial q} = \begin{cases} H_n, & \delta_n \le r_n \lambda_n, \\ 0, & \delta_n \gt r_n \lambda_n, \end{cases}
\qquad
E_n = \frac{\partial \phi_n}{\partial \lambda_n} = \begin{cases} 0, & \delta_n \le r_n \lambda_n, \\ r_n, & \delta_n \gt r_n \lambda_n. \end{cases}
```

对切向摩擦，当 $\lambda_n \le 0$ 时置 $J_f = 0, E_f = I$（强制 $\lambda_f = 0$）；当 $\lambda_n \gt 0$ 时，将库仑最大耗散条件写为 $\phi_f = J_f v + E_f \lambda_f = 0$，其中 $J_f = H_f$，而切向非光滑柔度 $E_f$ 按粘着与滑动状态分段定义：

```math
E_f = \begin{cases}
0, & \Vert \dot\delta_f \Vert_2 \le r_f(\mu\lambda_n - \Vert \lambda_f \Vert_2) \quad \text{（粘着支）}, \\[4pt]
\dfrac{\Vert \dot\delta_f \Vert_2 - r_f(\mu\lambda_n - \Vert \lambda_f \Vert_2)}{\mu\lambda_n}\,I, & \Vert \dot\delta_f \Vert_2 \gt r_f(\mu\lambda_n - \Vert \lambda_f \Vert_2) \quad \text{（滑动支）}.
\end{cases}
```

可以验证量纲与收敛极限：$r_f$ 的量纲为 $\mathrm{(m/s)/N} = \mathrm{s/kg}$，故 $E_f$ 与 $r_f$ 同量纲；当滑动收敛至库仑边界 $\Vert \lambda_f \Vert_2 = \mu\lambda_n$ 时，$E_f = \frac{\Vert \dot\delta_f \Vert_2}{\mu\lambda_n} I$，于是 $\phi_f = \dot\delta_f + \frac{\Vert \dot\delta_f \Vert_2}{\mu\lambda_n}\lambda_f = 0$，严格等价于 $\lambda_f = -\mu\lambda_n \frac{\dot\delta_f}{\Vert \dot\delta_f \Vert_2}$。Fischer–Burmeister 版本给出光滑过渡的 $J_n, E_n, E_f$，具体表达式见 [Fast But Accurate 附录 B.2](https://arxiv.org/html/2503.15078)。

在第 $k$ 轮局部-全局迭代中，利用 $\Delta q = q^k - q^{k-1}$、$\Delta v = \frac{1}{h}(q^k - q^{k-1})$ 与 $\Delta\lambda = \lambda^k - \lambda^{k-1}$ 对三类约束在 $(q^{k-1}, \lambda^{k-1})$ 处做一阶展开，合并记号

```math
J = \begin{bmatrix} J_b \\ J_n \\ J_f \end{bmatrix}, \quad
E = \operatorname{diag}\left(\frac{1}{h^2}E_b,\; \frac{1}{h^2}E_n,\; \frac{1}{h}E_f\right), \quad
g = b + h^2 J^T \lambda^{k-1}, \quad
c = \begin{bmatrix} d_b - E_b \lambda_b^{k-1} \\ -\phi_n^{k-1} + J_n q^{k-1} \\ -h\phi_f^{k-1} + J_f q^{k-1} \end{bmatrix},
```

即可得到对称不定鞍点线性系统（对应 [FLASH 式 (6)](https://arxiv.org/html/2604.17513v1)，此处以 $c$ 记约束右端项以避免与步长 $h$ 同名）：

```math
\begin{bmatrix}
A & -J^T \\
J & E
\end{bmatrix}
\begin{bmatrix}
q^k \\
h^2 \Delta\lambda
\end{bmatrix}
=
\begin{bmatrix}
g \\
c
\end{bmatrix}.
```

将第一行改写为 $q^k = A^{-1} g + h^2 A^{-1} J^T \Delta\lambda$ 并代入第二行 $J q^k + h^2 E\Delta\lambda = c$，消去网格节点位置 $q^k$，即得约束空间 Schur 补系统：

```math
\begin{aligned}
Z &= J A^{-1} J^T + E, \\[2pt]
\Delta\lambda &= \frac{1}{h^2} Z^{-1}\big(c - J A^{-1} g\big), \\[2pt]
\lambda^k &= \lambda^{k-1} + \Delta\lambda, \\[2pt]
q^k &= A^{-1}\big(b + h^2 J^T \lambda^k\big).
\end{aligned}
```

> 注记：核对原论文可知，[FLASH 式 (8)](https://arxiv.org/html/2604.17513v1) 与前作 [Fast But Accurate 式 (22)](https://arxiv.org/html/2503.15078) 的正文行内公式将括号内两项次序误印为 $JA^{-1}g - c$，而两篇论文的算法伪代码（FLASH Algorithm 1 第 10 行、前作 Algorithm 3 与 Algorithm 4）均采用正确的符号 $c - J A^{-1} g$。此外，将平衡方程中的 $H^T$ 替换为非光滑雅可比 $J^T$ 使非活跃分支自动屏蔽乘子贡献，并保证 Schur 补 $Z = J A^{-1} J^T + E$ 对称，从而可直接使用共轭残差法（CR）或共轭梯度法（PCG）求解。

### 2.3 稀疏系统逆因子、非光滑指示器分裂与互补预条件器

直接执行上述四步面临两个 GPU 并行障碍：其一，若仅预存 $A = LL^T$ 的 Cholesky 因子，则每次求 $A^{-1} g$ 和 $A^{-1}(b + h^2 J^T \lambda^k)$ 都需执行前后代三角求解（STS），其强串行数据依赖难以吃满 GPU 算力；其二，若显式存储稠密逆 $A^{-1}$，一个 $10^4$ 顶点的网格便需逾 $3.5\ \mathrm{GB}$ 显存（双精度），无法扩展至多环境。

前作 [Fast But Accurate（arXiv:2503.15078 第 4–5 节）](https://arxiv.org/html/2503.15078) 通过两项代数变换化解了上述瓶颈：

**稀疏 Cholesky 逆因子 $A^{-1} = S^T S$。** 令 $S = L^{-1}$ 为下三角因子 $L$ 的精确逆矩阵。由稀疏消元树理论，$S = L^{-1}$ 的非零结构仅包含消元树 $\mathcal T(A)$ 中满足“$i$ 为 $j$ 的祖先”的条目 $(i, j)$。对有限元网格先执行嵌套剖分（Nested Dissection）减少填充，再显式预计算稀疏矩阵 $S = L^{-1} I$，即可把原本串行的前后代求解转化为两次高度并行的稀疏矩阵向量乘：

$$
A^{-1} v = S^T (S v) .
$$

相比仅用一步 Jacobi 或着色 Gauss–Seidel 近似全局步的“不完全局部-全局法”，$S^T S$ 保持了**完全全局求解**的瞬时信息传播特性，在高刚度（如 $E = 10^7\sim 10^9\ \mathrm{Pa}$）下仅需 $5$ 轮局部-全局迭代即可达到较低能量残差。

**非光滑指示器分裂与每帧一次 Delassus 计算。** 观察 Minimum-Map 与 Fischer–Burmeister 两种 NCP 函数的导数表达式，均可写成对角指示矩阵 $\Omega$ 与步内静态几何接触雅可比 $H$ 的乘积（[Fast But Accurate 式 (25)–(27)](https://arxiv.org/html/2503.15078)）：

$$
J = \Omega H, \qquad J A^{-1} J^T = \Omega \underbrace{\big(H S^T S H^T\big)}_{W} \Omega^T .
$$

由于碰撞检测在步初执行一次，几何雅可比 $H$ 在同一时间步内的多轮局部-全局迭代中保持不变。因此，昂贵的稀疏矩阵乘积 $W = H S^T S H^T$ 每帧只需计算一次，每轮迭代仅需代价极低的对角放缩 $\Omega W \Omega^T$。

**刚度感知互补预条件器。** 显式获得 Delassus 算子 $W$ 的对角元后，可按 [Fast But Accurate 式 (28)](https://arxiv.org/html/2503.15078) 定义互补预条件器：

$$
r_{n,j} = h^2 W_{jj} \quad \text{（单边法向）}, \qquad r_{f,j} = h W_{jj} \quad \text{（切向摩擦）}.
$$

由于 $W = H A^{-1} H^T$ 已包含弹性刚度矩阵的贡献，而非仅使用质量逆 $[HM^{-1}H^T]_{jj}$，不仅消除了 $r$ 依赖 $J$、$J$ 又依赖 $r$ 的循环定义，还能在高刚度软体上准确匹配位移/速度与接触力的物理斜率。论文在 $10^\circ$ 斜面（临界摩擦系数 $\mu^\star = \tan 10^\circ \approx 0.1763$）上的高刚度滑块测试（$E = 10^8\ \mathrm{Pa}$）表明，系统逆预条件器能以 $0.001$ 的分辨率区分粘滑临界，而质量逆预条件器在高刚度下会过分放宽粘着判据 $|\dot\delta_f| \le r_f(\mu\lambda_n - |\lambda_f|)$，产生非物理粘滞并使分辨精度退化至 $0.1$。

### 2.4 轻量级惯性主导 Schur 补近似与收敛性分析

尽管稀疏逆 $S$ 保持稀疏，乘积 $A^{-1} = S^T S$ 作为全局格林函数实质上是稠密的。当进入机器人叠衣等接触密集型操作，且并发数十至数百个环境时，活跃接触数 $m$ 急剧增大。此时精确 Schur 补 $W = H S^T S H^T$ 将迅速趋于稠密：如前作 [Fast But Accurate 表 3](https://arxiv.org/html/2503.15078) 的 Sharp Corner 场景所示，单环境 $10.2\mathrm{k}$ 顶点布料产生 $8.62\mathrm{k}$ 条接触约束时，仅构造一次精确 Schur 补就耗时 $200.08\ \mathrm{ms}$，约束线性求解另耗 $9.13\ \mathrm{ms}$/轮，彻底阻塞实时与多环境吞吐。

为此，[FLASH（第 IV-B1 节，式 (10)）](https://arxiv.org/html/2604.17513v1) 提出**轻量级惯性主导近似（LiteNonSmoothNewton）**：仅在接触空间 Schur 补算子中用对角（或块对角）质量逆 $M^{-1}$ 替代 $A^{-1}$，而在右端自由预测与位置更新中**完整保留隐式弹性逆** $A^{-1} = S^T S$：

```math
\begin{aligned}
Z_{\mathrm{lite}} &= J M^{-1} J^T + E, \\[2pt]
\Delta\lambda &= \frac{1}{h^2} Z_{\mathrm{lite}}^{-1}\big(c - J S^T S g\big), \\[2pt]
\lambda^k &= \lambda^{k-1} + \Delta\lambda, \\[2pt]
q^k &= S^T S \big(b + h^2 J^T \lambda^k\big).
\end{aligned}
```

这一混合分裂具有两项关键的代数与收敛性质，可直接由矩阵序推导得出：

**不动点完全保持。** 若上述迭代收敛至不动点 $(q^\star, \lambda^\star, p^\star)$ 且 $\Delta\lambda = 0$，则由最后两式得 $q^\star = S^T S(b^\star + h^2 J^T \lambda^\star) = A^{-1} g^\star$；代入 $\Delta\lambda = 0$ 所要求的 $c^\star - J S^T S g^\star = 0$，即得 $c^\star - J q^\star = 0$，回代 $c^\star$ 定义恰为 $\phi(q^\star, \lambda^\star) = 0$。这说明 $Z_{\mathrm{lite}}$ 仅改变牛顿迭代步的度量矩阵，**不改变原隐式弹性-NCP 耦合系统的精确不动点**，也不会像柔顺罚项那样在收敛极限中引入永久穿透误差。

**Loewner 序上界与单调欠松弛稳定性。** 因弹性刚度矩阵 $K_{\mathrm{PD}} = h^2 \sum_i w_i G_i^T G_i \succeq 0$ 且质量矩阵 $M \succ 0$，故有矩阵不等式

$$
A = M + K_{\mathrm{PD}} \succeq M \succ 0 \;\Longrightarrow\; 0 \prec A^{-1} \preceq M^{-1} \;\Longrightarrow\; Z_{\mathrm{exact}} = J A^{-1} J^T + E \preceq J M^{-1} J^T + E = Z_{\mathrm{lite}} .
$$

在固定活跃分支且 $Z_{\mathrm{exact}} \succ 0$ 的局部线性化下，误差递推矩阵为 $I - Z_{\mathrm{lite}}^{-1} Z_{\mathrm{exact}}$，其与对称矩阵 $I - Z_{\mathrm{lite}}^{-1/2} Z_{\mathrm{exact}} Z_{\mathrm{lite}}^{-1/2}$ 相似。由 $0 \prec Z_{\mathrm{exact}} \preceq Z_{\mathrm{lite}}$ 可知，$Z_{\mathrm{lite}}^{-1/2} Z_{\mathrm{exact}} Z_{\mathrm{lite}}^{-1/2}$ 的全部特征值落于 $(0, 1]$，从而迭代矩阵的谱半径严格满足

$$
\rho\left(I - Z_{\mathrm{lite}}^{-1} Z_{\mathrm{exact}}\right) \in [0, 1).
$$

这在数学上解释了 FLASH 轻量级求解器的双重特性：一方面，用 $M^{-1}$ 近似 $A^{-1}$ 相当于天然的欠松弛阻尼，不会因低估有效刚度而触发振荡发散，即使在极少迭代次数下仍保持数值稳健；另一方面，当局部网格刚度极高（$K_{\mathrm{PD}} \gg M$）且强全局接触耦合主导时，$Z_{\mathrm{exact}}$ 的特征值远小于 $Z_{\mathrm{lite}}$，收缩比趋近 $1$，收敛速度会相应下降。因此，FLASH 允许按任务在稀疏轻量级模式与原精确隐式 Schur 补模式之间切换。

## 3. 极简手算例题：两节点弹性杆的局部-全局与摩擦接触耦合

为直观检验“局部-全局超弹性 + 精确/轻量级 Schur 补 + 库仑静/动摩擦切换”的耦合机制，构造一个两节点二维弹性杆微缩模型，对应机械夹爪在桌面高度水平拖拉一段柔性布条的物理原型。

### 3.1 模型设定、自由预测与系统矩阵

```text
               y (法向)
               ^
   压载 f0y=-6 |         弹性杆 (原长 L0=1, 刚度 k=2)
               v   o===================================o ----> 水平拉力 F
   ===============(0)=================================(1)=======  刚性桌面 y=0
                 (0,0)       静/动摩擦力 lam_f        (1,0)
               受地面摩擦接触                       夹爪托持 y1=0
```

设两节点质量均为 $m_0 = m_1 = 1\ \mathrm{kg}$，弹性杆自然原长 $L_0 = 1\ \mathrm{m}$，拉伸刚度 $w_e = k = 2\ \mathrm{N/m}$，时间步长 $h = 1\ \mathrm{s}$，地面摩擦系数 $\mu = 0.5$。步初时刻 $t$，系统静止：$q_0^t = (0, 0)^T$，$q_1^t = (1, 0)^T$，$v_0^t = v_1^t = (0, 0)^T$。外力为节点 0 受向下压载 $f_{\mathrm{ext},0} = (0, -6)^T\ \mathrm{N}$，节点 1 由夹爪在高度 $y_1 = 0$ 处水平托持并受向右拉力 $f_{\mathrm{ext},1x} = F\ \mathrm{N}$。因此，本步仅节点 0 与刚性地面 $y \ge 0$ 产生单边法向与切向摩擦接触（接触点处于步末力/冲量数值相等的 $h = 1\ \mathrm{s}$ 尺度下，接触冲量 $h\lambda$ 与力 $\lambda$ 数值相同）。

**自由预测位置。** 按 $\tilde q = q_t + h v_t + h^2 M^{-1} f_{\mathrm{ext}}$ 计算两节点的自由预测位置：

```math
\tilde q_0 = \begin{bmatrix} 0 \\ -6 \end{bmatrix}, \qquad
\tilde q_1 = \begin{bmatrix} 1 + F \\ 0 \end{bmatrix}.
```

**局部投影步。** 从 $q^0 = q_t$ 出发，弹性杆差分算子为 $G q = q_1 - q_0$，约束集合为 $\mathcal C_e = \{ p \in \mathbb R^2 : \Vert p \Vert_2 = 1 \}$。步初 $G q^0 = (1, 0)^T$，投影直接得 $p^1 = (1, 0)^T$，竖直分量为 $0$。

**全局常系数矩阵及其稀疏逆因子。** 因 $p^1$ 严格沿 $x$ 轴，$x$ 与 $y$ 方向在全局矩阵中按坐标解耦。在 $y$ 方向，由于夹爪保持 $y_1 = 0$，仅节点 0 的法向坐标 $y_0$ 为自由未知量，一维全局系数为 $A_y = m_0 + h^2 k = 1 + 2 = 3$。在 $x$ 方向，节点 $(x_0, x_1)$ 通过 $G_x = [-1,\ 1]$ 强弹性耦合，有

```math
A_x = M_x + h^2 k G_x^T G_x = \begin{bmatrix} 3 & -2 \\ -2 & 3 \end{bmatrix}, \qquad
L_x = \begin{bmatrix} \sqrt 3 & 0 \\ -2/\sqrt 3 & \sqrt{5/3} \end{bmatrix}, \qquad
S_x = L_x^{-1} = \begin{bmatrix} 1/\sqrt 3 & 0 \\ 2/\sqrt{15} & \sqrt{3/5} \end{bmatrix}.
```

验证 $A_x^{-1} = S_x^T S_x$：

```math
S_x^T S_x = \begin{bmatrix} 1/3 + 4/15 & 2/5 \\ 2/5 & 3/5 \end{bmatrix}
= \begin{bmatrix} 0.6 & 0.4 \\ 0.4 & 0.6 \end{bmatrix} = A_x^{-1}.
```

由此可直接读出节点 0（$H_n = 1$，$H_f = [1,\ 0]$）的两组有效逆质量（顺应度）：

| 方向 | 精确系统逆顺应度 $w_{\mathrm{exact}} = H A^{-1} H^T$ | 轻量级质量逆顺应度 $w_{\mathrm{lite}} = H M^{-1} H^T$ | 理论收缩比 $1 - w_{\mathrm{exact}}/w_{\mathrm{lite}}$ |
|---|---|---|---|
| 法向 $y_0$ | $1/3 \approx 0.3333\ \mathrm{kg^{-1}}$ | $1.0\ \mathrm{kg^{-1}}$ | $2/3 \approx 0.6667$ |
| 切向 $x_0$ | $0.6\ \mathrm{kg^{-1}}$ | $1.0\ \mathrm{kg^{-1}}$ | $0.4$ |

### 3.2 法向接触求解与精确/轻量级顺应度对照

在 $y$ 方向，因 $p_y^1 = 0$，右端为 $b_y = m_0 \tilde y_0 = -6$。无接触时的弹性预测位置为 $y_{0,\mathrm{free}} = A_y^{-1} b_y = -6/3 = -2\ \mathrm{m} \lt 0$，表明节点 0 趋向穿入地面。在步初 $(y_0^0, \lambda_n^0) = (0, 0)$ 处，$\delta_n^0 = 0 \le r_n \lambda_n^0 = 0$，Minimum-Map 处于活跃支（$J_n = 1, E_n = 0, c_n = 0, g_y = -6$）：

**精确 Schur 补（$Z_{n,\mathrm{exact}} = 1/3$）：**

$$
\Delta\lambda_n = \frac{0 - (-2)}{1/3} = +6.0\ \mathrm{N}, \qquad \lambda_n = 6.0\ \mathrm{N}, \qquad y_0 = A_y^{-1}(-6 + 6) = 0\ \mathrm{m}.
$$

一轮即精确满足 $0 \le \delta_n \perp \lambda_n \ge 0$。此时步末 $y_0 = y_1 = 0$，弹性杆严格保持水平，下一轮局部投影仍为 $p^2 = (1, 0)^T$，无任何倾角漂移。地面最大静摩擦上限为 $\mu\lambda_n = 0.5 \times 6.0 = 3.0\ \mathrm{N}$。

**FLASH 轻量级 Schur 补（$Z_{n,\mathrm{lite}} = 1.0$）：**
- 第 1 轮：$\Delta\lambda_n^{(1)} = (0 - (-2))/1.0 = 2.0\ \mathrm{N}$，$\lambda_n^{(1)} = 2.0\ \mathrm{N}$，$y_0^{(1)} = (-6 + 2)/3 = -4/3\ \mathrm{m}$；
- 第 2 轮：$g_y^{(1)} = -6 + 2 = -4$，$A_y^{-1} g_y^{(1)} = -4/3$，$\Delta\lambda_n^{(2)} = (4/3)/1.0 = 4/3\ \mathrm{N}$，$\lambda_n^{(2)} = 10/3 \approx 3.3333\ \mathrm{N}$，$y_0^{(2)} = -8/9\ \mathrm{m}$。

每轮穿透误差与乘子残差精确乘以 $2/3$ 单调收敛至 $(\lambda_n^\star, y_0^\star) = (6, 0)$。

### 3.3 切向静摩擦粘着与动摩擦滑动耦合验算

在法向接触激活（$\lambda_n = 6.0\ \mathrm{N}$，库仑锥界 $\mu\lambda_n = 3.0\ \mathrm{N}$）且杆保持水平的构型下，考察水平 $x$ 方向。组装右端项 $b_x = M_x \tilde q_x + h^2 k G_x^T p_x^1$：

```math
b_x = \begin{bmatrix} 0 \\ 1 + F \end{bmatrix} + 2 \begin{bmatrix} -1 \\ 1 \end{bmatrix} = \begin{bmatrix} -2 \\ 3 + F \end{bmatrix},
\qquad
q_{x,\mathrm{free}} = A_x^{-1} b_x = \begin{bmatrix} 0.6 & 0.4 \\ 0.4 & 0.6 \end{bmatrix} \begin{bmatrix} -2 \\ 3 + F \end{bmatrix}
= \begin{bmatrix} 0.4 F \\ 1 + 0.6 F \end{bmatrix}.
```

当无地面摩擦时，右端拉力 $F$ 通过弹性杆的非对角耦合 $A_{x,01}^{-1} = 0.4$ 带动节点 0 向右移动 $0.4 F$。若要维持节点 0 粘着不动（$x_0 = 0$），所需试探静摩擦力满足 $x_{0,\mathrm{free}} + w_{f,\mathrm{exact}} \lambda_{f,\mathrm{stick}} = 0$，即

$$
\lambda_{f,\mathrm{stick}} = -\frac{0.4 F}{0.6} = -\frac{2}{3} F .
$$

令 $|\lambda_{f,\mathrm{stick}}| = \mu\lambda_n = 3.0\ \mathrm{N}$，解得静/动摩擦切换的临界拉力为 $F^\star = 4.5\ \mathrm{N}$。以下分别取 $F = 3.0\ \mathrm{N}$ 与 $F = 9.0\ \mathrm{N}$，从初值 $q_x^0 = (0, 1)^T$、$\lambda_f^0 = 0$ 起步，逐轮验算 Minimum-Map 非光滑牛顿更新（$c_f = -h\phi_f + J_f q_x = -E_f \lambda_f$，且 $\dot\delta_f = x_0$）。

#### 情形 A：静摩擦粘着（$F = 3.0\ \mathrm{N} \lt F^\star$）

此时 $b_x = (-2, 6)^T$，无摩擦预测 $q_{x,\mathrm{free}} = (1.2, 2.8)^T$。步初 $|\dot\delta_f^0| = 0 \le r_f(3.0 - 0)$，进入粘着支（$E_f = 0, c_f = 0$）：

**精确 Schur 补（$w_{f,\mathrm{exact}} = 0.6$）：** 第 1 轮算得 $\Delta\lambda_f^{(1)} = (0 - 1.2)/0.6 = -2.0\ \mathrm{N}$，故 $\lambda_f^{(1)} = -2.0\ \mathrm{N}$，随后位置更新为

```math
q_x^{(1)} = A_x^{-1}\begin{bmatrix} -2 - 2 \\ 6 \end{bmatrix}
= \begin{bmatrix} 0.6 & 0.4 \\ 0.4 & 0.6 \end{bmatrix}\begin{bmatrix} -4 \\ 6 \end{bmatrix}
= \begin{bmatrix} 0.0 \\ 2.0 \end{bmatrix}.
```

检验知 $|\lambda_f| = 2.0\ \mathrm{N} \le 3.0\ \mathrm{N}$ 且 $\dot\delta_f = 0$，一轮精确收敛。杆伸长量 $\Delta L = 2.0 - 0 - 1.0 = 1.0\ \mathrm{m}$，内部弹性张力 $f_{\mathrm{el}} = k\Delta L = 2.0\ \mathrm{N}$ 恰好与地面静摩擦力 $-2.0\ \mathrm{N}$ 在节点 0 处平衡；节点 1 受净力 $3.0 - 2.0 = 1.0\ \mathrm{N}$，与加速度位移 $2.0 - 1.0 = 1.0\ \mathrm{m}$ 完全一致。

**FLASH 轻量级 Schur 补（$w_{f,\mathrm{lite}} = 1.0$）：**
- 第 1 轮：$\Delta\lambda_f^{(1)} = (0 - 1.2)/1.0 = -1.2\ \mathrm{N}$，$\lambda_f^{(1)} = -1.2\ \mathrm{N}$，$q_x^{(1)} = A_x^{-1}(-3.2, 6)^T = (0.48, 2.32)^T$；
- 第 2 轮：判据 $|\dot\delta_f^{(1)}| = 0.48 \le 1.0\times(3.0 - 1.2) = 1.8$（仍处粘着支，$E_f = 0$），$g_x^{(1)} = (-3.2, 6)^T$，$H_f A_x^{-1} g_x^{(1)} = 0.48$，故 $\Delta\lambda_f^{(2)} = (0 - 0.48)/1.0 = -0.48\ \mathrm{N}$，$\lambda_f^{(2)} = -1.68\ \mathrm{N}$，$q_x^{(2)} = (0.192, 2.128)^T$；
- 第 3 轮：$\Delta\lambda_f^{(3)} = -0.192\ \mathrm{N}$，$\lambda_f^{(3)} = -1.872\ \mathrm{N}$，$q_x^{(3)} = (0.0768, 2.0512)^T$。

残差每轮严格缩小为上一轮的 $0.4$ 倍，单调趋向精确静摩擦解 $(-2.0, 0, 2.0)$。

#### 情形 B：动摩擦滑动（$F = 9.0\ \mathrm{N} \gt F^\star$）

此时 $b_x = (-2, 12)^T$，无摩擦预测 $q_{x,\mathrm{free}} = (3.6, 6.4)^T$。

**精确 Schur 补（$w_{f,\mathrm{exact}} = 0.6$，取 $r_f = 0.6$）：** 第 1 轮在粘着试探支（$E_f = 0, c_f = 0$）算得 $\Delta\lambda_f^{(1)} = (0 - 3.6)/0.6 = -6.0\ \mathrm{N}$，故 $\lambda_f^{(1)} = -6.0\ \mathrm{N}$（超出库仑极限 $3.0\ \mathrm{N}$），位置 $q_x^{(1)} = A_x^{-1}(-8, 12)^T = (0.0, 4.0)^T$。第 2 轮检验粘滑判据 $|\dot\delta_f^{(1)}| = 0 \gt r_f(\mu\lambda_n - |\lambda_f^{(1)}|) = 0.6\times(3.0 - 6.0) = -1.8$，自动转入滑动分支，计算非光滑柔度、右端项与约束更新：

```math
\begin{aligned}
E_f &= \frac{0 - (-1.8)}{3.0} = 0.6\ \mathrm{s/kg}, \qquad
c_f = -E_f \lambda_f^{(1)} = 3.6, \qquad
H_f A_x^{-1} g_x^{(1)} = x_0^{(1)} = 0.0, \\[2pt]
\Delta\lambda_f^{(2)} &= \frac{3.6 - 0.0}{0.6 + 0.6} = +3.0\ \mathrm{N}, \qquad
\lambda_f^{(2)} = -6.0 + 3.0 = -3.0\ \mathrm{N}, \qquad
q_x^{(2)} = A_x^{-1}\begin{bmatrix} -5 \\ 12 \end{bmatrix} = \begin{bmatrix} 1.8 \\ 5.2 \end{bmatrix}.
\end{aligned}
```

可见 $\lambda_f^{(2)} = -3.0\ \mathrm{N}$ 与直接库仑锥投影 $\Pi_{[-3, 3]}(-6.0) = -3.0\ \mathrm{N}$ 完全一致；第 3 轮校验得 $E_f = 1.8/3.0 = 0.6$、$c_f = 1.8$、$H_f A_x^{-1} g_x^{(2)} = 1.8$，故 $\Delta\lambda_f^{(3)} = 0$，**2 轮即精确收敛**。

**FLASH 轻量级 Schur 补（$w_{f,\mathrm{lite}} = 1.0$，取 $r_f = 1.0$）：** 第 1 轮在粘着支（$E_f = 0$）得 $\Delta\lambda_f^{(1)} = -3.6/1.0 = -3.6\ \mathrm{N}$，从而 $\lambda_f^{(1)} = -3.6\ \mathrm{N}$，$q_x^{(1)} = A_x^{-1}(-5.6, 12)^T = (1.44, 4.96)^T$。第 2 轮检验 $|\dot\delta_f^{(1)}| = 1.44 \gt 1.0\times(3.0 - 3.6) = -0.6$，切入滑动分支：

```math
\begin{aligned}
E_f &= \frac{1.44 - (-0.6)}{3.0} = 0.68\ \mathrm{s/kg}, \qquad
c_f = -0.68 \times (-3.6) = 2.448, \qquad
H_f A_x^{-1} g_x^{(1)} = x_0^{(1)} = 1.44, \\[2pt]
\Delta\lambda_f^{(2)} &= \frac{2.448 - 1.44}{1.0 + 0.68} = \frac{1.008}{1.68} = +0.6\ \mathrm{N}, \qquad
\lambda_f^{(2)} = -3.6 + 0.6 = -3.0\ \mathrm{N}, \qquad
q_x^{(2)} = \begin{bmatrix} 1.8 \\ 5.2 \end{bmatrix}.
\end{aligned}
```

同样在 2 轮内精确命中滑动解。

| 物理量（情形 B，$F = 9.0\ \mathrm{N}$） | 精确滑动解 | 无摩擦自由拖动（$\mu = 0$） | 节点 0 刚性钉死（$\mu \to \infty$） |
|---|---|---|---|
| 步末位置 $(x_0, x_1)$ | $(1.8,\ 5.2)\ \mathrm{m}$ | $(3.6,\ 6.4)\ \mathrm{m}$ | $(0.0,\ 4.0)\ \mathrm{m}$ |
| 杆伸长量 $\Delta L = x_1 - x_0 - 1$ | $2.4\ \mathrm{m}$ | $1.8\ \mathrm{m}$ | $3.0\ \mathrm{m}$ |
| 内部弹性张力 $f_{\mathrm{el}} = k\Delta L$ | $4.8\ \mathrm{N}$ | $3.6\ \mathrm{N}$ | $6.0\ \mathrm{N}$ |
| 地面切向摩擦力 $\lambda_f$ | $-3.0\ \mathrm{N}$ | $0.0\ \mathrm{N}$ | $-6.0\ \mathrm{N}$ |

最后逐项验算情形 B 精确解的动力学与最大耗散条件：节点 0 合力 $f_{\mathrm{el}} + \lambda_f = 4.8 - 3.0 = 1.8\ \mathrm{N} = m_0(x_0 - 0)/h^2$；节点 1 合力 $F - f_{\mathrm{el}} = 9.0 - 4.8 = 4.2\ \mathrm{N} = m_1(x_1 - 1)/h^2$；总动量增量 $(1.8 + 4.2) = 6.0\ \mathrm{N\,s}$ 严格等于总外冲量 $(9.0 - 3.0)\times 1 = 6.0\ \mathrm{N\,s}$；滑动速度 $\dot\delta_f = +1.8\ \mathrm{m/s} \gt 0$ 与摩擦力 $\lambda_f = -3.0\ \mathrm{N}$ 严格反向，满足 $\dot\delta_f \lambda_f + \mu\lambda_n |\dot\delta_f| = -5.4 + 5.4 = 0$。弹性伸长量 $2.4\ \mathrm{m}$ 介于无摩擦（$1.8\ \mathrm{m}$）与完全钉死（$3.0\ \mathrm{m}$）之间，定量刻画了可变形拉伸与地面库仑滑动的耦合平衡。

## 4. GPU 细粒度并行结构、碰撞检测与内存布局

### 4.1 多环境块对角组装与细粒度 GPU 流水线

前作 [Fast But Accurate（arXiv:2503.15078 第 6 节）](https://arxiv.org/html/2503.15078) 仍采用混合实现：局部投影步在 CPU 多线程执行，而全局步（cuSPARSE SpMV）、Schur 补（SpGEMM）与约束空间共轭残差（cuBLAS CR）在 GPU 执行。面向机器人大规模并行学习时，跨设备同步与 CPU 局部步会迅速成为瓶颈。

[FLASH（arXiv:2604.17513 第 IV-B2、IV-B3 节与附录 VIII）](https://arxiv.org/html/2604.17513v1) 以 C++/CUDA 从底层重构核心仿真引擎（并通过 pybind11 暴露 Python 接口，核心配置为 `SPARSE_INVERSE_CUDA` 与 `LiteNonSmoothNewton_CUDA`），将 $n$ 个并发独立环境显式组装为单一块对角稀疏系统：

```math
\bar A = \operatorname{diag}(A_1, \dots, A_n), \qquad
\bar J = \operatorname{diag}(J_1, \dots, J_n), \qquad
\bar q = \begin{bmatrix} q_1 \\ \vdots \\ q_n \end{bmatrix}, \qquad
\bar\lambda = \begin{bmatrix} \lambda_1 \\ \vdots \\ \lambda_n \end{bmatrix}.
```

由于 $\bar A$ 呈严格块对角，其 Cholesky 因子 $\bar L$ 与稀疏逆因子 $\bar S = \bar L^{-1}$ 亦呈严格块对角，各环境之间不引入任何跨环境非零耦合。借助轻量级近似 $\bar Z = \bar J \bar M^{-1} \bar J^T + \bar E$，系统在每轮迭代中保持高度稀疏，因而整条多环境管线可直接通过标准 GPU 稀疏矩阵与向量原语完成自动负载均衡，无须手工编写复杂的跨环境调度器。其单时间步执行流水线如下：

```text
[初始化阶段 (仅一次)]
  组装块对角全局矩阵 A_bar  --->  嵌套剖分重排与 Cholesky 分解 L_bar  --->  预计算稀疏逆 S_bar = L_bar^{-1}

[单物理步循环 (所有 n 个环境合并为统一批量张量/稀疏算子)]
  +-----------------------------------------------------------------------------------+
  | 1. 并行碰撞检测 (按环境/图元并行)  -->  生成接触雅可比 H_bar 与夹持双边集 S_grip   |
  +-----------------------------------------------------------------------------------+
                                            |
                                            v
  +-----------------------------------------------------------------------------------+
  | 2. 自由预测 (按顶点细粒度并行): q_tilde = q_t + h*v_t + h^2 * M_bar^{-1} * f_ext   |
  +-----------------------------------------------------------------------------------+
                                            |
                                            v
  +==================== 局部-全局 + 非光滑牛顿循环 (k = 1 .. k_max) ====================+
  |  (a) 局部弹性投影 (按单元/三角形/四面体并行): p_bar = project(G_bar * q^{k-1})      |
  |  (b) 右端与非光滑算子装配 (按顶点/接触对并行): b_bar, J_bar, E_bar, g_bar, c_bar    |
  |  (c) 稀疏 Schur 补构造 (保持稀疏): Z_bar = J_bar * M_bar^{-1} * J_bar^T + E_bar     |
  |  (d) 约束增量求解 (GPU CR / PCG): d_lam = (1/h^2) * Z_bar^{-1}(c_bar - J S^T S g)  |
  |  (e) 乘子与全局位置更新 (两次 GPU SpMV): q^k = S_bar^T * (S_bar * (b + h^2 J^T lam))|
  +===================================================================================+
                                            |
                                            v
  +-----------------------------------------------------------------------------------+
  | 3. 速度更新 (按顶点并行): v_{t+h} = (q^{k_max} - q_t) / h                          |
  | 4. 耦合深度渲染 (OptiX GPU / Embree CPU): 输出对齐深度图与机械臂自遮挡掩码          |
  +-----------------------------------------------------------------------------------+
```

按并行粒度划分，整个步进过程不存在单一粗粒度串行瓶颈：

| 计算阶段 | 并行映射单元 | 关键算子与访存特征 |
|---|---|---|
| 局部弹性投影与 `b_bar` 组装 | 单个有限元单元（三角形/四面体） | 各单元独立求 SVD / 投影；向共享顶点累加 $G_i^T p_i$ 时做归约或原子加 |
| 非光滑算子与 `Z_bar` 构造 | 单个活跃接触对 | 因采用对角 $M^{-1}$，每条接触行仅涉及极少数碰撞顶点，矩阵乘保持极高稀疏度 |
| 约束空间迭代求解 | 稀疏行与向量分量 | 支持 GPU 共轭残差法（CR）与 Jacobi-PCG（[FLASH 附录 XIII](https://arxiv.org/html/2604.17513v1)），默认约 10 轮内迭代 |
| 全局弹性传播 `S^T S (...)` | 稀疏矩阵行（SpMV） | 取代串行三角前后代，直接调用高吞吐 GPU 稀疏库原语，访存连续规则 |

### 4.2 碰撞检测、双边夹持约束与渲染协同

1. **解耦的碰撞检测接口。** 与 IPC 将碰撞几何强耦合在每步牛顿线搜索内不同，FLASH 的非光滑牛顿求解器与碰撞检测阶段解耦：每步步初并行执行临近查询（proximity queries）及静态平面碰撞（如桌面 `planecollisions`），生成当前步的法向与切向接触雅可比 $H$，步内多轮局部-全局迭代复用该几何映射。需要指出，该路线在理论上支持通过同体接触雅可比建模自碰撞，但在跨仿真器公平对照实验中默认关闭了布料自碰撞（[FLASH 第 V 节](https://arxiv.org/html/2604.17513v1)）。
2. **基于双边约束的机械臂夹持建模。** 刚性夹爪与薄布料之间的抓取若用柔顺罚力建模，容易在高张力下发生滑脱或高频抖动。FLASH 在 [附录 XIII](https://arxiv.org/html/2604.17513v1) 中将虚拟夹爪的闭合动作建模为动态激活的位置级双边等式约束：闭合时将夹爪邻域内的布料顶点加入集合 $\mathcal S_{\mathrm{grip}}$，施加 $C(x_i, t) = x_i - p_{\mathrm{grip}}(t) = 0$ 并并入同一非光滑鞍点系统求解；释放时将顶点移出 $\mathcal S_{\mathrm{grip}}$ 恢复自由弹性动力学。
3. **仿真与深度渲染协同。** 面向视觉策略训练，FLASH 将基于光线投射的深度图、实例掩码与点云生成直接耦合到仿真状态中，支持 NVIDIA OptiX（GPU）与 Intel Embree（CPU）双后端，并直接渲染包含机械臂自遮挡的深度观测，在训练阶段叠加随机遮挡块、边界抖动与相机位姿噪声以缩小实虚感知差距。在 $32\mathrm{k}$ 顶点、$13\mathrm{k}$ 面片的 AdamU 折毛巾场景下，1、8、32、64、128 个并发环境的深度渲染总耗时分别为 $0.75$、$2.23$、$7.20$、$14.18$ 与 $27.31\ \mathrm{ms}$（[FLASH 表 III](https://arxiv.org/html/2604.17513v1)），呈可控线性扩展。

### 4.3 稀疏逆因子内存布局与大规模策略数据生成

在 GPU 显存带宽与容量受限的条件下，决定多环境可承载规模的首要因素是全局弹性逆算子的存储占用。前作 [Fast But Accurate 表 1 与表 2](https://arxiv.org/html/2503.15078) 对比了双精度稠密逆 $A^{-1}$ 与嵌套剖分重排后的稀疏 Cholesky 逆因子 $S$ 的显存开销：

| 网格类型与规模 | 稠密系统逆 $A^{-1}$（双精度） | 稀疏逆因子 $S = L^{-1}$（双精度） | 存储压缩比 |
|---|---|---|---|
| 方形布料（$5.1\mathrm{k}$ 顶点 / $10.0\mathrm{k}$ 三角形，含等距弯曲） | $893.33\ \mathrm{MB}$ | $62.37\ \mathrm{MB}$ | $14.3\times$ |
| 方形布料（$10.2\mathrm{k}$ 顶点 / $20.2\mathrm{k}$ 三角形，无弯曲） | $3589.46\ \mathrm{MB}$ | $102.51\ \mathrm{MB}$ | $35.0\times$ |
| 方形布料（$10.2\mathrm{k}$ 顶点 / $20.2\mathrm{k}$ 三角形，含等距弯曲） | $3589.46\ \mathrm{MB}$ | $183.82\ \mathrm{MB}$ | $19.5\times$ |
| 方形布料（$20.2\mathrm{k}$ 顶点 / $40.0\mathrm{k}$ 三角形，含等距弯曲） | $14010.30\ \mathrm{MB}$ | $523.36\ \mathrm{MB}$ | $26.8\times$ |
| 四面体软体（Raptor，$10.0\mathrm{k}$ 顶点 / $33.9\mathrm{k}$ 四面体） | $3661.43\ \mathrm{MB}$ | $120.00\ \mathrm{MB}$ | $30.5\times$ |

由此可见，利用消元树稀疏性存储 $S$ 将单个精细网格的显存需求从吉字节级压低至百兆字节级，且布料表面网格连通度低于体网格，填充率更低（添加弯曲约束会引入二环邻接边，使 $S$ 占用略增但仍保持高度稀疏）。在多环境场景中，结合 $Z_{\mathrm{lite}}$ 消除稠密接触耦合，计算开销与显存占用均随环境数与活跃接触数近线性增长，使得单张 RTX 5090 可同时驱动超过 $300$ 万自由度并维持 $30\ \mathrm{FPS}$ 实时步进，从而在数十分钟量级内通过教师-学生 DAgger 蒸馏与系统化物理/视觉域随机化生成足够覆盖恢复行为的策略训练数据。

## 5. 实验定位、代表性方法对照与局限性

### 5.1 仿真吞吐、摩擦精度与真机零样本迁移

根据 [FLASH（arXiv:2604.17513 第 V–VI 节）](https://arxiv.org/html/2604.17513v1) 的实验报告，其核心实测定位如下：

1. **多环境吞吐与物理保真度权衡。** 在单张 RTX 4090 上对单层 T 恤双袖折叠基准（$\Delta t = 0.01\ \mathrm{s}$，桌面库仑摩擦 $\mu = 1.0$，统一采用达到准静态合理折叠效果的求解参数：FLASH 为 $5$ 轮局部-全局、$10$ 轮线性求解；Isaac Sim 为 $100\text{--}255$ 轮 PGS；Newton 为 $100$ 轮 VBD），每步耗时（$\mathrm{ms/step}$）随并发环境数变化如下（[FLASH 表 II](https://arxiv.org/html/2604.17513v1)）：

| 仿真平台（求解路线） | 1 环境 | 8 环境 | 32 环境 | 64 环境 | 128 环境 | 256 环境 | 定性物理保真表现 |
|---|---:|---:|---:|---:|---:|---:|---|
| **FLASH（FEM/PD + 轻量级 NCP）** | $5.68$ | $9.67$ | $24.79$ | $50.43$ | $90.41$ | $185.10$ | 折痕平滑对称，释放后稳定粘着静止，最接近真机 |
| **Genesis（PBD）** | $5.97$ | $6.07$ | 发散 | 发散 | 发散 | 发散 | 明显弹性弹跳与摩擦失稳，32 环境以上数值发散 |
| **Isaac Sim（FEM + PGS）** | $18.02$ | $18.46$ | $19.88$ | $22.62$ | $29.04$ | $47.81$ | 扩展效率高，但面内拉伸与弯曲耦合失真、过度褶皱 |
| **Newton（VBD）** | $9.57$ | $12.23$ | $24.47$ | $52.79$ | $143.76$ | $480.64$ | 稳定但高环境数更慢，且弯曲偏硬导致袖口释放后展开 |

2. **大规模自由度与物理参数可解释性。** 在单张 RTX 5090 上，FLASH 可在 $30\ \mathrm{FPS}$ 下仿真超过 $300$ 万自由度的接触密集型可变形场景。在参数消融中，提高夹爪速度 $10\times$ 会呈现预期的惯性牵引效应，提高弯曲刚度会平滑抬升肩部折角，即使将局部-全局迭代与线性求解迭代同时压低至极端的 $2$ 轮，仅削弱远端弹性传递而依然维持数值稳定与合理摩擦响应。在单环境摩擦精度测试中，结合精确系统逆预条件器可分辨 $0.001$ 量级的摩擦系数变化。
3. **纯仿真分钟级训练与零样本真机迁移。** 基于状态机特权教师与 DAgger 视觉学生蒸馏（输入 5 步本体位姿与经 YOLOv8 + SAM 2 分割的深度图历史，物理参数域随机化范围 $0.5\times\sim 1.5\times$），在单张 RTX 5090 上完成仿真数据生成与策略训练的总墙钟时间分别为：单臂桌面机械臂（Airbot Play）折毛巾 $50\ \mathrm{min}$、人形机器人（AdamU）单臂折毛巾 $50\ \mathrm{min}$、双臂折毛巾 $150\ \mathrm{min}$、双臂折 T 恤 $600\ \mathrm{min}$、双臂折短裤 $600\ \mathrm{min}$。无需任何真实世界演示数据，零样本部署至真机的实测表现包括：AdamU 连续 1 小时 106 次毛巾折叠成功率 $85.8\%$（$91/106$，目标角点误差 $5\ \mathrm{cm}$ 内、时长 $40\ \mathrm{s}$ 内），双臂 T 恤折叠成功率 $70\%$（$35/50$），双臂短裤折叠成功率 $60\%$（$12/20$），并在抓取失败或人为拖拽干扰下表现出闭环自适应恢复能力。

### 5.2 与 StiffGIPC 及 Kamino 的结构化对照

将 FLASH 与本讲义前文深入分析的两类代表性 GPU 高保真求解器——[3.1 节 StiffGIPC](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)（增量势屏障法）与 [4.1 节 Kamino](01-kamino-closed-loop-explained.md)（最大坐标刚体闭环 PADMM）——置于同一框架下对照：

| 比较维度 | FLASH（[arXiv:2604.17513](https://arxiv.org/abs/2604.17513)） | StiffGIPC（[arXiv:2411.06224v4](https://arxiv.org/abs/2411.06224v4)） | Kamino（[arXiv:2603.16536v2](https://arxiv.org/html/2603.16536v2)） |
|---|---|---|---|
| **核心研究对象** | 高分辨布料、软体及机械夹爪可变形操作 | 高刚度布料、软体与仿射体（ABD）大变形接触 | 闭环铰接刚体多体动力学与机器人运动控制 |
| **弹性与动力学离散** | 隐式欧拉 + 局部-全局（PD / ADMM-PD），常系数全局矩阵 $A$ | 隐式欧拉全牛顿增量势，每轮重装配变系数 Hessian | 最大坐标 6D 刚体动力学，分块对角质量矩阵 $M$ |
| **接触数学模型** | 渗透驱动 Signorini–Coulomb NCP（Minimum-Map / FB 非光滑求根） | 对数屏障势 $b(d)$ + 变分平滑摩擦 + 保守 CCD 线搜索 | 速度级锥互补 NCP + De Saxcé 修正 + 欧氏摩擦锥投影 |
| **全局/接触求解机制** | 稀疏 Cholesky 逆 $S^T S$（SpMV）+ 惯性主导稀疏 Schur 补 $Z_{\mathrm{lite}}$（CR / PCG） | 连通性增强多级加性 Schwarz（CE-MAS）预条件 PCG + 回溯线搜索 | 近端 ADMM（PADMM）分块 Cholesky 或无矩阵 CR 求解移位系统 $D+(\rho+\eta)I$ |
| **无穿透与抗翻转保证** | 依赖数值收敛容差，**无**严格几何无穿透保证 | 在保守 CCD 与 $\det F \gt 0$ 步长上界下**严格保证**无穿透与无翻转 | 依赖速度级互补与 Baumgarte 稳定化，允许有限数值漂移 |
| **自由度与多环境扩展** | 单卡 $300$ 万+ 自由度 $30\ \mathrm{FPS}$，块对角统一稀疏流水线 | 单场景高分辨率极佳，但重装配与 CCD 限制百级并发环境吞吐 | 适合单世界数十刚体、数百至数千异构多世界批量推进 |
| **典型适用任务** | 叠衣、柔性体操控策略的分钟至小时级纯仿真强化/模仿学习 | 极高刚度碰撞、强自碰撞穿插敏感场景与高精度工程验证 | 足式/人形机器人、闭环连杆机构与硬摩擦多接触控制学习 |

### 5.3 适用条件与局限性

综合 [FLASH 第 VI-C、VII 节](https://arxiv.org/html/2604.17513v1) 与前作 [Fast But Accurate 第 8 节](https://arxiv.org/html/2503.15078) 的讨论，使用该方法时须明确以下适用条件与边界：

1. **非严格无穿透保证与强自碰撞场景受限。** FLASH 的接触检测与响应属于渗透驱动的拉格朗日乘子路线，受限于离散碰撞查询精度、有限次局部-全局与线性迭代容差，无法像 IPC / StiffGIPC 那样在几何上严格杜绝薄壳穿透或高速穿越；此外，标准跨仿真器对比中未开启布料自碰撞，在极多层紧压折叠或高速锐利自穿插任务中仍需审慎验证。
2. **静态拓扑前提与预计算依赖。** 稀疏 Cholesky 逆因子 $S = L^{-1}$ 依赖全局矩阵 $A$ 在整个仿真过程中恒定。若任务涉及切割、撕裂或动态重划分网格等拓扑改变，预计算的 $S$ 会失效，需引入增量 Cholesky 因子更新机制，目前尚未内建于主干管线。
3. **高刚度强全局接触下的轻量级近似权衡。** 轻量级 Schur 补 $Z_{\mathrm{lite}} = J M^{-1} J^T + E$ 用质量逆代替系统逆，在布料等柔顺多接触场景中兼具稀疏性与稳健性；但在极高刚度且少量关键接触主导全局平衡的场景下，不仅收敛收缩比恶化，若直接用质量逆替代系统逆构造互补预条件器，还会降低高刚度粘滑临界点的分辨精度。此时须切回原精确隐式 Schur 补 $W = H S^T S H^T$。
4. **系统管线工程开销。** 原文在结论中明确指出，当前实现的部分环节仍存在 CPU–GPU 数据传输开销；同时深度渲染耗时随环境数线性增长（主要受限于动态顶点几何更新方式），尚未完全实现全批量零拷贝几何更新。
5. **真机迁移中的感知与硬件抽象鸿沟。** 真机评估揭示的两类主要失效模式并不直接源自核心物理求解器：一是**深度感知瓶颈**，消费级深度相机在薄织物边缘噪声较大且存在机械臂自遮挡，容易导致抓取点偏位与折痕几何偏差；二是**硬件抽象误差**，将不同机器人（Airbot Play 与 AdamU）统一抽象为无动力学延迟的二值刚性夹持模型，忽略了电机伺服延迟、传动齿隙与触觉反馈，从而限制了长时序精细服装整理的成功率上限。

## 6. 习题

1. 在本文第 3 节的两节点弹性杆模型中，保持 $m_0 = m_1 = 1\ \mathrm{kg}$、$h = 1\ \mathrm{s}$，将拉伸刚度由 $k = 2\ \mathrm{N/m}$ 提高至 $k = 20\ \mathrm{N/m}$。分别计算节点 0 在 $x$ 方向（节点 1 自由）和 $y$ 方向（节点 1 固定 $y_1 = 0$）上的精确顺应度 $w_{\mathrm{exact}}$ 与轻量级顺应度 $w_{\mathrm{lite}}$，并求各自的迭代误差收缩比 $1 - w_{\mathrm{exact}}/w_{\mathrm{lite}}$。结合结果解释：为何在边界受限的高刚度网格上，轻量级近似需要更多轮迭代才能收敛？
2. 结合第 2.3 节与 [Fast But Accurate 第 7.5 节](https://arxiv.org/html/2503.15078) 中的粘滑判据 $\Vert \dot\delta_f \Vert_2 \le r_f(\mu\lambda_n - \Vert \lambda_f \Vert_2)$，分析当软体杨氏模量很高（使得 $[HA^{-1}H^T]_{jj} \ll [HM^{-1}H^T]_{jj}$）时，若采用质量逆预条件器 $r_f = h[HM^{-1}H^T]_{jj}$ 而非系统逆预条件器 $r_f = h[HA^{-1}H^T]_{jj}$，在有限迭代步数内会产生何种偏向性的物理伪影？
3. 根据第 4.3 节给出的双精度存储数据，单个 $10.2\mathrm{k}$ 顶点含等距弯曲的布料网格，稠密逆 $A^{-1}$ 占用 $3589.46\ \mathrm{MB}$，稀疏逆因子 $S$ 占用 $183.82\ \mathrm{MB}$。现将 $n = 64$ 个独立环境组装为块对角系统 $\bar A = \operatorname{diag}(A_1,\dots,A_{64})$。（a）计算独立存储全部 $64$ 个环境的稠密块逆与稀疏块逆 $\bar S$ 各自的显存总量（以 GB 计，按 $1\ \mathrm{GB} = 1024\ \mathrm{MB}$ 换算）；（b）若 $64$ 个环境共享同一套网格拓扑与物理参数，如何进一步降低显存占用？该优化会对策略训练中的物理域随机化（如随机化杨氏模量与质量）产生什么制约？

<details>
<summary>参考解答</summary>

1. 当 $k = 20\ \mathrm{N/m}$、$m = 1\ \mathrm{kg}$、$h = 1\ \mathrm{s}$ 时：
   - **$x$ 方向（节点 1 自由）**：矩阵 $A_x$ 主对角元为 $1 + 20 = 21$、非对角元为 $-20$，行列式 $\det A_x = 21^2 - 20^2 = 41$，故 $w_{f,\mathrm{exact}} = [A_x^{-1}]_{00} = 21/41 \approx 0.5122\ \mathrm{kg^{-1}}$，而 $w_{f,\mathrm{lite}} = 1.0\ \mathrm{kg^{-1}}$，收缩比为 $1 - 21/41 = 20/41 \approx 0.4878$（随着 $k \to \infty$，两节点刚化为总质量 $2\ \mathrm{kg}$ 的整体，收缩比趋近 $1/2$；若扩展为 $N$ 个串联自由节点，则趋近 $1 - 1/N$）。
   - **$y$ 方向（节点 1 固定 $y_1 = 0$）**：$A_y = 1 + 20 = 21$，故 $w_{n,\mathrm{exact}} = 1/21 \approx 0.0476\ \mathrm{kg^{-1}}$，$w_{n,\mathrm{lite}} = 1.0\ \mathrm{kg^{-1}}$，收缩比飙升至 $1 - 1/21 = 20/21 \approx 0.9524$。
   - 物理与代数原因：轻量级近似仅看到单个接触顶点的局部质量 $m_0$，忽略了通过高刚度弹性边连接到的相邻节点惯性或固定边界支撑。在边界受限或大面积刚性耦合区域，真实有效刚度远高于局部惯性（$Z_{\mathrm{exact}} \ll Z_{\mathrm{lite}}$），导致每轮增量 $\Delta\lambda$ 严重欠松弛（如 $y$ 方向 10 轮迭代后残差仍保留 $(20/21)^{10} \approx 61\%$），必须增加迭代次数或改用精确 Schur 补。
2. 当杨氏模量很高时，弹性刚度主导系统对角项，故 $A^{-1}$ 的对角元远小于 $M^{-1}$ 的对角元，即质量逆预条件器 $r_f^{(\mathrm{mass})} \gg r_f^{(\mathrm{sys})}$。在粘滑判据 $\Vert \dot\delta_f \Vert_2 \le r_f(\mu\lambda_n - \Vert \lambda_f \Vert_2)$ 中，过大的 $r_f$ 会将右侧阈值异常放大，使本应处于滑动状态的接触点在迭代初期反复落入粘着分支（$E_f = 0$），强迫线性求解器将切向相对速度压向零。因此，在有限牛顿迭代次数内会表现为**非物理过度粘滞（应滑未滑）**，降低临界摩擦系数的分辨精度。
3. （a）独立存储 64 个环境时：稠密块逆总显存为 $64 \times 3589.46 / 1024 \approx 224.34\ \mathrm{GB}$（远超单卡显存容量）；稀疏逆因子 $\bar S$ 总显存为 $64 \times 183.82 / 1024 \approx 11.49\ \mathrm{GB}$（单张消费级 GPU 即可容纳，压缩比约 $19.5\times$）。
   （b）若所有环境共享完全相同的网格、时间步长与物理参数（质量、刚度权重），各块 $A_1 = \dots = A_{64}$ 完全一致，只需在显存中保存**单份**稀疏因子 $S$（约 $183.82\ \mathrm{MB}$），在全局步对 $64$ 列向量执行批量稀疏矩阵-稠密矩阵乘（SpMM）即可，显存占用再降 $64\times$。然而，一旦在策略训练中对每个环境独立实施物理域随机化（如随机化不同环境的杨氏模量、弯曲刚度或质量密度），各环境的系统矩阵 $A_i = M_i + h^2 \sum w_{e,i} G_e^T G_e$ 将互不相同，无法直接复用单份 $S$；工程上通常需按离散参数桶分组共享，或为各环境保留独立块对角稀疏因子（必要时转用单精度存储）。

</details>

[4.4 CQDC-Warp](04-cqdc-warp-differentiable-contact.md) · [6.5 并行仿真方法比较](../06-research-reports/05-parallel-methods-survey.md) · [总目录](../README.md)
