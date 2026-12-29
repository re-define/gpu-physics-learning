# 3.6 DiffGIPC：GPU 混合坐标接触力学的隐式伴随求导

[目录](../README.md) · [3.1 IPC 与 StiffGIPC](01-ipc-and-stiff-gipc-explained.md) · [3.5 Divide and Truncate](05-divide-and-truncate-multiphysics.md) · [6.5 并行仿真方法比较](../06-research-reports/05-parallel-methods-survey.md)

在 [3.1 节](01-ipc-and-stiff-gipc-explained.md) 中，StiffGIPC 通过混合广义坐标与增量势接触（IPC）解决了高刚度可变形体与近刚性体之间的无穿透前向仿真问题。将同一力学系统用于静止构型设计、材料与摩擦参数辨识、初始摆放优化或机器人关节操作控制等逆问题时，需要在保持严格无穿透轨迹的前提下，高效计算标量任务损失对物理与控制参数的精确解析梯度。

[DiffGIPC（arXiv:2610.19091，2026）](https://arxiv.org/abs/2610.19091) 在 GPU 上构建了混合坐标接触力学的隐式伴随求导框架，将全空间有限元（FEM）可变形体与每体 12 自由度的仿射体动力学（ABD）统一于单帧耦合伴随线性系统中。本节依次分析展开迭代与隐式求导的差异、混合坐标多步伴随方程与静止构型偏导结构、一维仿射杆接触手算验证、GPU 反向并行与归并冲突机制，以及方法对照与非光滑性局限。

## 1. 问题背景：从前向接触仿真到接触丰富的逆问题

### 1.1 逆问题对无穿透与可微性的双重约束

设物理系统在离散时间步 $n = 0, 1, \dots, T-1$ 上由参数向量 $\theta$（涵盖材料模量、摩擦系数、静止构型顶点坐标 $\bar x$、初始位姿与速度或关节驱动目标）演化出状态序列 $\{q^1, \dots, q^T\}$。逆问题旨在最小化轨迹损失函数

$$
\min_{\theta}\; L\bigl(q^0(\theta), q^1(\theta), \dots, q^T(\theta); \theta\bigr).
$$

在抓取规划、物体堆叠或布料操作等接触密集型任务中，基于罚函数或速度级互补约束的可微仿真器往往允许有限穿透或位置漂移；在梯度优化的中间迭代步中，微小穿透可能被优化器利用以降低表面损失，导致所得参数在真实物理中失效。基于几何屏障与连续碰撞检测（CCD）的 [IPC](https://ipc-sim.github.io/) 能在每步迭代中维持无穿透与无翻转轨迹。

然而，全空间 FEM 形式的可微 IPC（如 [DiffIPC，2024](https://arxiv.org/abs/2205.13643)）为场景中的近刚性部件同样保留全部体网格或表面顶点自由度。当近刚性物体含数千至数万顶点时，前向 Newton 求解与反向伴随线性求解均需处理庞大的全局系统，使反复执行“前向仿真—反向求导—参数更新”的外层优化难以扩展。

### 1.2 展开迭代在长步数接触仿真中的瓶颈

在自动微分中，对隐式时间积分求导主要有两条路径：展开求解器迭代（unrolling）与隐式函数求导（伴随法）。对于单步内执行 $K$ 次带线搜索的投影 Newton 迭代的接触求解器，展开迭代存在三方面根本限制：

1. **显存与计算图随迭代步数线性膨胀。** 反向模式自动微分需保留或重建全部 $T$ 个时间步内每一次 Newton 迭代、PCG 迭代与 CCD 线搜索的中间状态。若自由度为 $N_{\rm dof}$，仅状态缓存即达 $O(T K N_{\rm dof})$ 甚至更高，长时域接触仿真极易超出 GPU 显存容量。
2. **求导对象受限且易受非光滑控制流干扰。** 展开迭代计算的是有限次截断迭代映射的导数，而非离散平衡方程精确根的导数（见 [6.5 节第 6.1 小节](../06-research-reports/05-parallel-methods-survey.md)）。此外，前向投影 Newton 中对局部 Hessian 负特征值的截断、CCD 步长上限 $\alpha_{\rm col}$ 与 Armijo 回溯次数均引入分段常数分支，直接展开可能导致梯度失真或随迭代深度发生梯度爆炸与消失。
3. **跨步误差放大与计算冗余。** 无论每步前向耗时多少次 Newton 迭代才收敛，隐式伴随法在反向传播时每帧仅需解**一次**线性伴随系统，且只需存储收敛后的帧状态与必要的滞后接触量，将显存需求由 $O(T K N_{\rm dof})$ 降至 $O(T N_{\rm dof})$。

## 2. 核心数学模型与逐步推导

### 2.1 混合广义坐标与单步增量势驻点条件

按照 [3.1 节](01-ipc-and-stiff-gipc-explained.md) 与 [Affine Body Dynamics（ABD）](https://research.adobe.com/publication/affine-body-dynamics-fast-stable-and-intersection-free-simulation-of-stiff-materials/) 的约定，将系统广义坐标组织为可变形体自由顶点与仿射体广义坐标的拼接向量

```math
q = \begin{bmatrix} x_{\rm fem} \\ q_{\rm abd} \end{bmatrix} \in \mathbb R^{N_{\rm dof}},
\qquad
N_{\rm dof} = 3 N_{\rm fem} + 12 N_{\rm body}.
```

其中每个仿射体 $b$ 的 12 维坐标为 $q_b = (p_b^T, a_{b1}^T, a_{b2}^T, a_{b3}^T)^T$，对应平移 $p_b \in \mathbb R^3$ 与仿射矩阵 $A_b = [a_{b1}, a_{b2}, a_{b3}] \in \mathbb R^{3\times 3}$。该物体上参考坐标为 $\bar x_i \in \mathbb R^3$ 的任意表面节点 $i$ 的世界坐标为

$$
x_i(q_b, \bar x_i) = p_b + A_b \bar x_i = J_i(\bar x_i)\, q_b,
\qquad
J_i(\bar x_i) = \begin{bmatrix} I_3 & \bar x_{i1} I_3 & \bar x_{i2} I_3 & \bar x_{i3} I_3 \end{bmatrix} \in \mathbb R^{3\times 12}.
$$

在后向欧拉时间离散下，令步长为 $h\gt 0$，由前两步位置定义自由预测状态 $\hat q^{n+1} = 2q^n - q^{n-1} + h^2 \tilde g_{\rm ext}$（初始两步满足 $q^{-1} = q^0 - h v^0$）。系统质量矩阵呈块对角结构 $M(\theta) = \operatorname{diag}(M_{\rm fem}, M_{\rm abd}(\bar x))$，其中 $M_{\rm abd}(\bar x)$ 为各仿射体的 $12\times 12$ 广义质量矩阵块。记 $x(q, \bar x)$ 为由混合坐标映射得到的全部接触表面点坐标，单步增量势写作

```math
\begin{aligned}
E^{n+1}\bigl(q^{n+1}; q^n, q^{n-1}, \theta\bigr)
&= \frac{1}{2}\bigl(q^{n+1}-\hat q^{n+1}\bigr)^T M(\theta)\bigl(q^{n+1}-\hat q^{n+1}\bigr) \\[3pt]
&\quad + h^2\Bigl[
\Psi_{\rm el}\bigl(x_{\rm fem}^{n+1}, \theta\bigr)
+ \Psi_{\rm ortho}\bigl(q_{\rm abd}^{n+1}, \theta\bigr)
+ \Psi_{\rm joint}\bigl(q^{n+1}, \theta\bigr) \\[2pt]
&\quad\qquad + \kappa \sum_{a \in \mathcal C} b\bigl(d_a(x(q^{n+1}, \bar x))\bigr)
+ D_f\bigl(x(q^{n+1}, \bar x); x(q^n, \bar x), \lambda_\perp^n, T^n, \theta\bigr)
\Bigr].
\end{aligned}
```

各项物理含义如下：$\Psi_{\rm el}$ 为 FEM 弹性应变能；$\Psi_{\rm ortho}$ 为仿射体正交惩罚能（抑制伸缩与剪切，系数可与参考体积 $V_b(\bar x)$ 成正比）；$\Psi_{\rm joint}$ 为关节约束或驱动势能；$\kappa \sum b(d_a)$ 为 IPC 无穿透屏障能；$D_f$ 为光滑滞后摩擦势，其切向滑移位移依赖相邻两帧点位差 $x_a^{n+1} - x_a^n$，且切平面局部基 $T^n$ 与法向接触力幅值 $\lambda_\perp^n$ 滞后取自上一帧状态 $q^n$（若步内采用外层摩擦滞后迭代，每一子阶段具有相同的隐式结构）。

前向求解收敛于局部极小点时，一阶必要驻点条件给出第 $n+1$ 步的非线性隐式方程

$$
g^{n+1}\bigl(q^{n+1}, q^n, q^{n-1}, \theta\bigr)
\triangleq \nabla_{q^{n+1}} E^{n+1}\bigl(q^{n+1}; q^n, q^{n-1}, \theta\bigr) = 0,
\qquad n = 0, 1, \dots, T-1.
$$

该方程将 FEM 自由度与 ABD 12 维广义坐标通过接触屏障、滞后摩擦与关节势能耦合在同一系统之中。

### 2.2 跨多时间步的反向伴随方程推导

假设轨迹在参数 $\theta$ 的某一邻域内不发生接触激活集切换或摩擦分支退化，且各帧精确切线矩阵 $H_k = \frac{\partial g^k}{\partial q^k} = \nabla_{q^k}^2 E^k$ 均非奇异。为求总损失 $L(q^0, q^1, \dots, q^T; \theta)$ 对 $\theta$ 的全导数，对每一时间步 $k = 1, \dots, T$ 引入伴随向量（Lagrange 乘子）$a^k \in \mathbb R^{N_{\rm dof}}$，构造离散时间增广拉格朗日函数

$$
\mathcal L\bigl(\{q^k\}_{k=0}^T, \{a^k\}_{k=1}^T; \theta\bigr)
= L\bigl(q^0, \dots, q^T; \theta\bigr)
- \sum_{k=1}^{T} (a^k)^T g^k\bigl(q^k, q^{k-1}, q^{k-2}, \theta\bigr).
$$

在满足全部前向方程 $g^k = 0$ 的轨迹上，对任意 $\{a^k\}$ 均有 $\mathcal L \equiv L$，故全导数满足 $\frac{\mathrm d L}{\mathrm d \theta} = \frac{\mathrm d \mathcal L}{\mathrm d \theta}$。按链式法则展开

```math
\begin{aligned}
\frac{\mathrm d \mathcal L}{\mathrm d \theta}
&= \nabla_\theta L
- \sum_{k=1}^{T} \left(\frac{\partial g^k}{\partial \theta}\right)^T a^k
+ \sum_{k=1}^{T} \left(\frac{\mathrm d q^k}{\mathrm d \theta}\right)^T \nabla_{q^k}\mathcal L \\[3pt]
&\quad + \left(\frac{\partial q^0}{\partial \theta}\right)^T \nabla_{q^0}\mathcal L
+ \left(\frac{\partial q^{-1}}{\partial \theta}\right)^T \nabla_{q^{-1}}\mathcal L.
\end{aligned}
```

为消去昂贵的轨迹雅可比 $\frac{\mathrm d q^k}{\mathrm d \theta}$（其维度为 $N_{\rm dof} \times N_\theta$），令 $\nabla_{q^k} \mathcal L = 0$（$k = 1, \dots, T$）。观察 $q^k$ 在增广拉格朗日函数中仅出现于 $L$ 以及 $g^k, g^{k+1}, g^{k+2}$ 三项方程中，由此得到从末帧向首帧递推的伴随线性系统。记边界条件 $a^{T+1} = 0, a^{T+2} = 0$，由于 $g^k = \nabla_{q^k} E^k$，其对 $q^k$ 的雅可比对称（$H_k^T = H_k$），故对 $k = T, T-1, \dots, 1$ 依次求解

```math
H_k a^k = r^k,
\qquad
r^k = \nabla_{q^k} L
- \left(\frac{\partial g^{k+1}}{\partial q^k}\right)^T a^{k+1}
- \left(\frac{\partial g^{k+2}}{\partial q^k}\right)^T a^{k+2}.
```

右端项中两类跨帧耦合物理来源清晰：
- $\frac{\partial g^{k+2}}{\partial q^k}$ 仅由惯性加速度项 $M(q^{k+2} - 2q^{k+1} + q^k)$ 贡献，等于 $M$；
- $\frac{\partial g^{k+1}}{\partial q^k}$ 由惯性项 $-2M$ 与滞后摩擦跨步导数 $h^2 \frac{\partial}{\partial q^k}\nabla_{q^{k+1}} D_f$ 两部分组成，后者捕捉第 $k$ 帧构型如何通过相对切向滑移、滞后切平面基 $T^k$ 及滞后法向力 $\lambda_\perp^k$ 影响第 $k+1$ 帧的摩擦力。

求得全部伴随向量 $\{a^k\}_{k=1}^T$ 后，损失函数对任意参数 $\theta$ 的总梯度（列向量）一次汇总给出：

```math
\begin{aligned}
\frac{\mathrm d L}{\mathrm d \theta}
&= \nabla_\theta L
- \sum_{k=1}^{T} \left(\frac{\partial g^k}{\partial \theta}\right)^T a^k \\[3pt]
&\quad + \left(\frac{\partial q^0}{\partial \theta}\right)^T
\left[\nabla_{q^0} L - \left(\frac{\partial g^1}{\partial q^0}\right)^T a^1 - \left(\frac{\partial g^2}{\partial q^0}\right)^T a^2\right]
- \left(\frac{\partial q^{-1}}{\partial \theta}\right)^T
\left(\frac{\partial g^1}{\partial q^{-1}}\right)^T a^1.
\end{aligned}
```

对于初始速度参数 $v^0$，因 $q^{-1} = q^0 - h v^0$，有 $\frac{\partial q^{-1}}{\partial v^0} = -h I$，末项直接化为 $+h \left(\frac{\partial g^1}{\partial q^{-1}}\right)^T a^1 = +h M a^1$。整个反向过程在每一时间步仅求解一个维度为 $N_{\rm dof} = 3 N_{\rm fem} + 12 N_{\rm body}$ 的耦合线性系统，就能同时得到标量损失对所有设计、材料与控制参数的梯度。

### 2.3 静止构型 $\bar x$ 经仿射映射传入接触与惯性项的偏导数结构

在混合坐标下，仿射体仅保留 12 个运动自由度 $q_b$，但其静止构型由表面网格顶点 $\bar x = \{\bar x_j\}_{j \in \mathcal V_b}$ 描述。优化仿射体的形状设计参数时，不能将 $M_{\rm abd}$ 或接触映射矩阵 $J_j(\bar x_j)$ 视为常量。[DiffGIPC](https://arxiv.org/abs/2610.19091) 明确分化了改变仿射体静止表面 $\bar x_j$ 所触发的四条依赖通道，并在计算 $-\left(\frac{\partial g^k}{\partial \bar x_j}\right)^T a^k$ 时全部计入：

| 依赖通道 | 物理项 | 数学机制 | 收缩至 $-\nabla_{\bar x_j} L$ 的核心形式 |
|---|---|---|---|
| 通道 1：质量与惯量变化 | 惯性项 $M_{\rm abd}(\bar x)(q_b - \hat q_b)$ 与正交体积权重 $V_b(\bar x)$ | 由散度定理将体质量、一阶矩、二阶矩转化为封闭表面网格积分，无需内部四面体划分 | $-\left[\frac{\partial M_{\rm abd}}{\partial \bar x_j}(q_b^k - \hat q_b^k)\right]^T a_b^k$（及体积权重导数） |
| 通道 2：当前帧接触点位移动 | 接触势与关节势中的 $x_j^k = p_b^k + A_b^k \bar x_j$ | $\frac{\partial x_j^k}{\partial \bar x_j} = A_b^k$，经接触 Hessian 块 $C_{mj}^k$ 耦合到本物体及**其他** FEM/仿射体 | $-(A_b^k)^T \sum_{m} C_{jm}^k \tilde a_m^k$ |
| 通道 3：力映射转置矩阵变化 | 广义力 $g_{{\rm contact}, b}^k = \sum_i J_i(\bar x_i)^T f_i^k$ | 固定点空间力梯度 $f_j^k$，对 $J_j(\bar x_j)^T$ 直接求导 | $-(A_{{\rm adj}, b}^k)^T f_j^k$ |
| 通道 4：滞后摩擦历史点位移动 | 摩擦势 $D_f(x^k; x^{k-1}, \lambda_\perp^{k-1}, T^{k-1})$ | 同一 $\bar x_j$ 同步改变上一帧表面点 $x_j^{k-1} = p_b^{k-1} + A_b^{k-1}\bar x_j$，影响切向滑移、局部基 $T^{k-1}$ 与滞后法向力 $\lambda_\perp^{k-1}$ | 经 $A_b^{k-1}$ 与滞后摩擦偏导收缩至 $\bar x_j$ |

为看清通道 2 与通道 3 的代数结构，记点空间势能梯度 $f_i = \nabla_{x_i} \Psi_{\rm contact}$ 及接触 Hessian 块 $C_{ij} = \frac{\partial f_i}{\partial x_j} = C_{ji}^T \in \mathbb R^{3\times 3}$。对仿射体广义接触梯度 $g_{{\rm contact}, b} = \sum_{i\in \mathcal V_b} J_i(\bar x_i)^T f_i(x(q, \bar x))$ 固定 $q$ 关于 $\bar x_j$ 求偏导，由乘积法则与链式法则得

```math
\frac{\partial g_{{\rm contact}, b}}{\partial \bar x_j}
= \underbrace{\begin{bmatrix} 0_{3\times 3} \\ f_j e_1^T \\ f_j e_2^T \\ f_j e_3^T \end{bmatrix}}_{\text{通道 3（}12\times 3\text{）}}
+ \underbrace{\sum_{i \in \mathcal V_b} J_i(\bar x_i)^T C_{ij} A_b}_{\text{通道 2（本物体部分）}}.
```

同时，与节点 $j$ 存在接触耦合的可变形体顶点 $m \in \mathcal V_{\rm fem}$ 或其他仿射体 $c$ 的表面节点 $l \in \mathcal V_c$ 的方程中，亦包含交叉偏导 $C_{mj} A_b$ 或 $J_l(\bar x_l)^T C_{lj} A_b$。将仿射体伴随向量按块写为 $a_b = (a_{bp}^T, a_{b1}^T, a_{b2}^T, a_{b3}^T)^T$，记其线性部分为 $3\times 3$ 矩阵 $A_{{\rm adj}, b} = [a_{b1}, a_{b2}, a_{b3}]$，并定义各表面点的伴随位移投影 $\tilde a_i = J_i(\bar x_i) a_b$（对 FEM 顶点直接取 $\tilde a_m = a_{{\rm fem}, m}$）。将全系统所有含 $\bar x_j$ 的接触项与伴随向量 $a$ 收缩，即得紧凑的几何梯度表达式：

$$
-\left(\frac{\partial g_{\rm contact}}{\partial \bar x_j}\right)^T a
= - A_{{\rm adj}, b}^T f_j - A_b^T \sum_{m} C_{jm} \tilde a_m.
$$

该式表明，即使仿射体在伴随求解中仅占 12 个自由度，改变其表面某顶点的参考几何位置仍可通过 $C_{jm} \tilde a_m$ 将跨物体的碰撞与摩擦灵敏度精确回传至表面网格顶点。

### 2.4 精确 Hessian 与 SPD 投影近似对梯度的影响

在 [3.1 节第 1.1 小节](01-ipc-and-stiff-gipc-explained.md) 中已经证明，点对接触屏障的精确局部 Hessian 为

$$
H_b = b''(d)\, n n^T + \frac{b'(d)}{d}(I - n n^T),
$$

其中激活区内 $b'(d)\lt 0$，导致切平面方向的特征值 $b'(d)/d$ 为负；大变形弹性单元的精确 Hessian 同样可能出现局部负特征值。在前向投影 Newton 迭代中，将局部负特征值截断为零得到对称正定矩阵 $H_{\rm spd}$ 仅用于生成下降搜索方向，线搜索仍以原始势能 $E$ 与精确梯度 $g = \nabla E$ 为准，因此只要迭代收敛至 $g(q^*) = 0$，前向投影不改变最终平衡点 $q^*$。

反向伴随求导的情形则截然不同。隐式函数定理对 $g(q^*, \theta) = 0$ 微分得到的是精确一阶导数矩阵 $H = \frac{\partial g}{\partial q}$，**而非**投影矩阵 $H_{\rm spd}$。若在伴随方程中图方便直接用 $H_{\rm spd}$ 替代 $H$ 求解 $H_{\rm spd} a_{\rm spd} = r$，对比精确方程 $H a = r$，两式相减立得伴随解偏差

$$
H_{\rm spd}(a_{\rm spd} - a) = (H - H_{\rm spd}) a
\quad\Longrightarrow\quad
\Delta a \triangleq a_{\rm spd} - a = H_{\rm spd}^{-1}(H - H_{\rm spd}) a.
$$

该偏差即使在前向方程收敛至机器精度时依然存在，并会逐帧向前累积至所有历史时间步的参数梯度中。因此，[DiffGIPC](https://arxiv.org/abs/2610.19091) 在反向伴随系统中装配**精确的耦合帧 Hessian** $H_k$（包含所有单元、仿射体、接触屏障、摩擦与关节的精确二阶导数及 FEM–仿射体交叉块），而非丢弃切向负曲率项的近似矩阵。

需要区分的是，单个接触对局部存在负特征值，并不必然导致全局精确矩阵 $H_k$ 不定：在无约束或内点严格的局部极小点 $q^{k*}$ 处，二阶充分条件要求全局 Hessian $H_k = \nabla^2 E^k(q^{k*}) \succ 0$（质量项 $M$ 与弹性刚度通常足以压制接触切向负曲率）。在此条件下，全局精确 $H_k$ 仍对称正定，可直接用预条件共轭梯度法（PCG）求解，且可用前向构造的 SPD 预条件器（如 MAS）加速收敛；若因前向收敛不足导致 $H_k$ 停留在鞍点附近而出现全局不定，则标准 PCG 可能出现曲率 $p^T H_k p \le 0$ 而失效，此时须提高前向收敛精度，或退回适用于对称不定系统的 Krylov 方法（如 MINRES）。

## 3. 极简手算例题：一维仿射杆接触的直接求导与隐式伴随验证

构造一个可用纸笔完整验证的单步一维仿射杆接触问题，同时采用“闭式解析解直接求导”与“隐式伴随法”计算总梯度 $\frac{\mathrm d L}{\mathrm d \bar x}$ 和 $\frac{\mathrm d L}{\mathrm d \kappa}$，检验两者完全一致，并拆解静止构型导数的三条独立来源。

### 3.1 问题设定

考虑参考构型为对称区间 $[-\bar x, \bar x]$（$\bar x\gt 0$）、线密度 $\rho = 3/2$ 的均匀一维仿射杆，取步长 $h = 1$。杆的广义坐标为 $q = (p, a)^T \in \mathbb R^2$（一维平移 $p$ 与仿射伸缩 $a$），右端点世界坐标为

$$
x_1(q, \bar x) = p + a\bar x = J(\bar x) q,
\qquad
J(\bar x) = \begin{bmatrix} 1 & \bar x \end{bmatrix}.
$$

由质量积分 $\int_{-\bar x}^{\bar x} \rho [1, \xi]^T [1, \xi]\,\mathrm d\xi$ 得到形变相关的广义质量矩阵

```math
M(\bar x) = \begin{bmatrix} 3\bar x & 0 \\ 0 & \bar x^3 \end{bmatrix}.
```

设刚性正交惩罚能为 $\Psi_{\rm ortho}(a) = \frac{1}{2}k_r(a-1)^2$，取 $k_r = 5$。刚性墙位于 $W = 2$，杆在墙左侧运动，间隙为 $d(q, \bar x) = W - x_1 = 2 - p - a\bar x \gt 0$。为使平衡方程具备闭式代数解以便对照验证，采用在 $d\to 0^+$ 发散且在 $d=D$ 处一阶连续截断的简化对数屏障（激活距离 $D = 2$）：

```math
b(d) =
\begin{cases}
-\ln(d/D) + \dfrac{d}{D} - 1, & 0 \lt d \lt D, \\[6pt]
0, & d \ge D,
\end{cases}
\qquad
b'(d) = -\frac{1}{d} + \frac{1}{D} \lt 0,
\qquad
b''(d) = \frac{1}{d^2} \gt 0.
```

给定预测状态 $\hat q = (\hat p, \hat a)^T = (1/2, 1)^T$，单步增量势为

$$
E(q; \bar x, \kappa)
= \frac{1}{2}(q - \hat q)^T M(\bar x)(q - \hat q)
+ \frac{1}{2}k_r(a - 1)^2
+ \kappa\, b\bigl(2 - p - a\bar x\bigr).
$$

定义标量损失为杆中心平衡位置 $L(q^*) = p^*$。以下在名义参数 $\bar x = 1, \kappa = 2$ 处计算 $\frac{\mathrm d L}{\mathrm d \bar x}$ 与 $\frac{\mathrm d L}{\mathrm d \kappa}$。

### 3.2 前向平衡点求解

令驻点残差 $g(q; \bar x, \kappa) = \nabla_q E = 0$，记 $\tilde k_a(\bar x) = \bar x^3 + k_r = \bar x^3 + 5$：

```math
g(q; \bar x, \kappa) =
\begin{bmatrix}
3\bar x\left(p - \tfrac{1}{2}\right) - \kappa b'(d) \\[4pt]
(\bar x^3 + 5)(a - 1) - \kappa b'(d)\bar x
\end{bmatrix}
= \begin{bmatrix} 0 \\ 0 \end{bmatrix}.
```

由此立得 $p - \frac{1}{2} = \frac{\kappa b'(d)}{3\bar x}$ 与 $a - 1 = \frac{\kappa b'(d)\bar x}{\tilde k_a(\bar x)}$。代入间隙定义 $d = 2 - p - a\bar x$，并记无约束预测间隙 $\hat d(\bar x) = 2 - \frac{1}{2} - \bar x = \frac{3}{2} - \bar x$ 及接触点有效逆刚度

$$
c(\bar x) = \frac{1}{3\bar x} + \frac{\bar x^2}{\bar x^3 + 5},
$$

化简得 $d = \hat d - c\kappa b'(d) = \hat d - c\kappa\left(\frac{1}{D} - \frac{1}{d}\right)$，整理为关于 $d$ 的一元二次方程：

$$
d^2 + \left(\frac{c\kappa}{D} - \hat d\right) d - c\kappa = 0.
$$

记 $u(\bar x, \kappa) = \hat d(\bar x) - \frac{c(\bar x)\kappa}{D}$，该方程唯一正根（严格保持无穿透 $d^* \gt 0$）为

$$
d^*(\bar x, \kappa) = \frac{1}{2}\left(u + \sqrt{u^2 + 4 c\kappa}\right).
$$

代入名义值 $\bar x = 1, \kappa = 2, D = 2$：
- $m_p(1) = 3$，$\tilde k_a(1) = 6$，$c(1) = \frac{1}{3} + \frac{1}{6} = \frac{1}{2}$；
- $\hat d(1) = \frac{1}{2}$，$c\kappa = 1$，$u = \frac{1}{2} - \frac{1}{2} = 0$；
- 唯一正根 $d^* = \frac{1}{2}(0 + \sqrt{0 + 4}) = 1 \in (0, 2)$，处于屏障激活区。

此时 $b'(1) = -\frac{1}{2}$，$b''(1) = 1$，接触排斥力幅值 $-\kappa b'(1) = 1$，前向平衡坐标为

$$
p^* = \frac{1}{2} + \frac{-1}{3} = \frac{1}{6},
\qquad
a^* = 1 + \frac{-1 \cdot 1}{6} = \frac{5}{6}.
$$

校核端点位置 $x_1^* = \frac{1}{6} + \frac{5}{6}\cdot 1 = 1$，间隙 $d^* = 2 - 1 = 1$，满足驻点条件且 $a^* = 5/6$ 体现了近刚性仿射体的微弱弹性压缩。

### 3.3 方法一：对闭式解直接求导

在 $\bar x = 1, \kappa = 2$ 处先求辅助函数导数：

```math
c'(\bar x)\Big|_{\bar x=1}
= -\frac{1}{3\bar x^2} + \frac{2\bar x(\bar x^3 + 5) - 3\bar x^4}{(\bar x^3 + 5)^2}\Bigg|_{\bar x=1}
= -\frac{1}{3} + \frac{12 - 3}{36} = -\frac{1}{12},
\qquad
\hat d'(1) = -1.
```

固定 $\kappa = 2$，因 $\kappa/D = 1$，有 $u(\bar x) = \hat d(\bar x) - c(\bar x)$，故 $u'(1) = -1 - (-\frac{1}{12}) = -\frac{11}{12}$ 且 $\sqrt{u^2 + 8c}\big|_{\bar x=1} = 2$。对 $d^*(\bar x)$ 直接求导：

$$
\frac{\mathrm d d^*}{\mathrm d \bar x}\Bigg|_{\bar x=1}
= \frac{1}{2}\left(u' + \frac{2u u' + 8 c'}{2\sqrt{u^2 + 8c}}\right)\Bigg|_{\bar x=1}
= \frac{1}{2}\left(-\frac{11}{12} + \frac{8(-1/12)}{4}\right)
= -\frac{13}{24}.
$$

由 $p^*(\bar x) = \frac{1}{2} + \frac{2}{3\bar x}\left(\frac{1}{2} - \frac{1}{d^*}\right)$ 直接求导得

$$
\frac{\mathrm d p^*}{\mathrm d \bar x}\Bigg|_{\bar x=1}
= -\frac{2}{3\bar x^2}\left(\frac{1}{2} - \frac{1}{d^*}\right)
+ \frac{2}{3\bar x}\frac{1}{(d^*)^2}\frac{\mathrm d d^*}{\mathrm d \bar x}\Bigg|_{\bar x=1}
= -\frac{2}{3}\left(-\frac{1}{2}\right) + \frac{2}{3}\left(-\frac{13}{24}\right)
= \frac{1}{3} - \frac{13}{36} = -\frac{1}{36}.
$$

同理固定 $\bar x = 1$ 对 $\kappa$ 直接求导：因 $u(\kappa) = \frac{1}{2} - \frac{\kappa}{4}$、$4c\kappa = 2\kappa$，有

$$
\frac{\mathrm d d^*}{\mathrm d \kappa}\Bigg|_{\kappa=2}
= \frac{1}{2}\left(-\frac{1}{4} + \frac{2}{4}\right) = \frac{1}{8},
\qquad
\frac{\mathrm d p^*}{\mathrm d \kappa}\Bigg|_{\kappa=2}
= \frac{1}{3}\left(-\frac{1}{2}\right) + \frac{2}{3}\cdot\frac{1}{8} = -\frac{1}{12}.
$$

### 3.4 方法二：隐式伴随法与三通道拆解

按照第 2 节的伴随流程，无需闭式解，仅在平衡点 $q^* = (1/6, 5/6)^T$ 处计算。为避免与仿射伸缩分量 $a$ 重名，本例将单步伴随向量记作 $\lambda = (\lambda_p, \lambda_a)^T$：

1. **装配精确 Hessian** $H = \frac{\partial g}{\partial q} = M(1) + \operatorname{diag}(0, k_r) + \kappa b''(1) J(1)^T J(1)$：

```math
H = \begin{bmatrix} 3 & 0 \\ 0 & 6 \end{bmatrix}
+ 2 \begin{bmatrix} 1 \\ 1 \end{bmatrix}\begin{bmatrix} 1 & 1 \end{bmatrix}
= \begin{bmatrix} 5 & 2 \\ 2 & 8 \end{bmatrix},
\qquad \det H = 36 \gt 0.
```

2. **求解伴随线性系统** $H \lambda = \nabla_q L = (1, 0)^T$：

```math
\lambda = H^{-1}\begin{bmatrix} 1 \\ 0 \end{bmatrix}
= \frac{1}{36}\begin{bmatrix} 8 & -2 \\ -2 & 5 \end{bmatrix}\begin{bmatrix} 1 \\ 0 \end{bmatrix}
= \frac{1}{18}\begin{bmatrix} 4 \\ -1 \end{bmatrix}.
```

3. **按三条通道计算** $\frac{\partial g}{\partial \bar x}$ 与 $\frac{\partial g}{\partial \kappa}$（固定 $q = q^*$，注意 $\frac{\partial d}{\partial \bar x} = -a^* = -\frac{5}{6}$）：

```math
\begin{aligned}
\frac{\partial g}{\partial \bar x}
&= \underbrace{\begin{bmatrix} 3(p^* - \tfrac{1}{2}) \\ 3\bar x^2(a^* - 1) \end{bmatrix}}_{\text{通道 1：质量矩阵 } M(\bar x)}
+ \underbrace{\kappa b''(1) a^* \begin{bmatrix} 1 \\ \bar x \end{bmatrix}}_{\text{通道 2：接触点位 } x_1 = Jq}
+ \underbrace{\bigl(-\kappa b'(1)\bigr)\begin{bmatrix} 0 \\ 1 \end{bmatrix}}_{\text{通道 3：力映射转置 } J^T} \\[4pt]
&= \begin{bmatrix} -1 \\ -1/2 \end{bmatrix}
+ \begin{bmatrix} 5/3 \\ 5/3 \end{bmatrix}
+ \begin{bmatrix} 0 \\ 1 \end{bmatrix}
= \begin{bmatrix} 2/3 \\ 13/6 \end{bmatrix}.
\end{aligned}
```

此外，$\frac{\partial g}{\partial \kappa} = -b'(1) J(1)^T = (1/2, 1/2)^T$。

4. **伴随收缩求全部参数梯度**（$\frac{\partial L}{\partial \bar x} = 0, \frac{\partial L}{\partial \kappa} = 0$）：

```math
\begin{aligned}
\frac{\mathrm d L}{\mathrm d \bar x}
&= - \lambda^T \frac{\partial g}{\partial \bar x}
= \underbrace{+\frac{7}{36}}_{\text{通道 1}}
\underbrace{-\frac{10}{36}}_{\text{通道 2}}
\underbrace{+\frac{2}{36}}_{\text{通道 3}}
= -\frac{1}{36}, \\[4pt]
\frac{\mathrm d L}{\mathrm d \kappa}
&= - \lambda^T \frac{\partial g}{\partial \kappa}
= -\frac{1}{18}\begin{bmatrix} 4 & -1 \end{bmatrix}\begin{bmatrix} 1/2 \\ 1/2 \end{bmatrix}
= -\frac{1}{12}.
\end{aligned}
```

两个导数与闭式解直接求导所得 $-\frac{1}{36}$ 和 $-\frac{1}{12}$ 完全一致。拆解结果还直观呈现了物理竞争机制：增大 $\bar x$ 一方面使杆质量增加从而减小向左反弹幅度（$+7/36$），另一方面使接触端点右移压缩屏障从而增大向左排斥力（$-10/36$），同时力臂映射变化带来 $+2/36$ 的耦合修正；三者合力才给出真实灵敏度 $-1/36$。此外，求解一次伴随向量 $\lambda$ 后，计算第二个参数 $\kappa$ 的梯度只需一次向量点积，无需再解线性系统。

## 4. GPU 反向传播并行结构

在 GPU 端高效实现上述多步隐式伴随算法，需同时处理显存占用、稀疏求解器复用、主机启动延迟与参数梯度并行写入冲突。前向与反向的数据流组织如下图所示：

```text
[前向仿真: n = 0 -> T-1]
  状态演化 (q^n, v^n) --(投影 Newton + PCG/MAS + CCD)--> 收敛平衡状态 q^{n+1}
       |
       +--> 逐帧缓存/检查点: 收敛坐标 q^{n+1}、滞后接触对、切向基 T^n、法向力 \lambda_\perp^n
                                            |
                                            v
[反向伴随: k = T -> 1]  (图外恢复帧状态 & 装配精确耦合系统)
  +-------------------------------------------------------------------+
  | 1. 恢复第 k 帧状态与接触对; 累加跨帧右端项 r^k (惯性 + 滞后摩擦)    |
  | 2. 并行装配精确混合 Hessian H_k (3x3 / 12x12 / 3x12 / 12x3 块)     |
  | 3. 更新 MAS 预条件器 P_k (复用网格静态分区与块稀疏结构)             |
  +-------------------------------------------------------------------+
                                            |
                                            v
  +-------------------------------------------------------------------+
  | 4. 条件 CUDA Graph 设备端 PCG 循环: 求解 H_k a^k = r^k             |
  |    [ SpMV (SRBK) -> MAS 预条件 -> 设备端归约点积 -> 条件节点判定 ]  |
  |    (全程设备端控制迭代次数, 消除每轮 PCG 的 CPU-GPU 同步延迟)       |
  +-------------------------------------------------------------------+
                                            |
                                            v
  +-------------------------------------------------------------------+
  | 5. 并行局部偏导与梯度归并: 累加 -(dg^k/d\theta)^T a^k              |
  |    FEM 单元/接触对/摩擦/关节/表面惯量积分 --> 原子加或分段归约       |
  +-------------------------------------------------------------------+
```

### 4.1 前向状态存储与检查点策略

隐式伴随法只要求第 $k$ 帧的平衡态 $q^k$ 与滞后接触信息，无需保存前向 Newton 迭代轨迹和 PCG 中间向量。对于每帧，只需缓存收敛后的广义坐标 $q^k$（对仿射体仅 12 个标量）以及重构精确 Hessian 和跨帧滞后摩擦导数所需的接触/摩擦状态。

当总步数 $T$ 极大、即便逐帧缓存仍受显存约束时，可采用标准分段检查点策略：前向每隔 $S$ 步保存一次完整检查点，反向扫描至对应分段时从检查点重放该段前向仿真以恢复帧状态，以 $O(T)$ 级别额外前向计算换取显存由 $O(T)$ 降至 $O(T/S + S)$。由于状态恢复、动态接触表重建与显存池更新涉及可变缓冲尺寸，这些操作需保留在静态 CUDA Graph 捕获边界之外。

### 4.2 伴随线性求解对 PCG、MAS 与条件 CUDA Graph 的复用

反向第 $k$ 帧线性系统 $H_k a^k = r^k$ 与前向最后一轮 Newton 系统共享完全相同的混合坐标块稀疏拓扑：
- FEM–FEM 耦合对应 $3\times 3$ 块；
- ABD–ABD 耦合对应 $12\times 12$ 块；
- FEM–ABD 跨坐标接触与关节耦合对应 $3\times 12$ 与 $12\times 3$ 块。

由此可直接复用 StiffGIPC（[3.1 节第 4 节](01-ipc-and-stiff-gipc-explained.md)）的核心 GPU 求解组件：
1. **对称稀疏矩阵向量乘（SRBK）与两级归约**：将接触对与单元导数按节点对与物体对归并后再执行仿射坐标变换，避免对同一物体对重复构造 $12\times 12$ 矩阵块；
2. **多级加性 Schwarz（MAS / CE-MAS）预条件器**：复用静态网格分区与粗化拓扑，仅按当前帧精确 Hessian $H_k$ 的数值刷新各层子域块矩阵；
3. **条件 CUDA Graph（Conditional CUDA Graphs）**：不同时间步的接触刚度差异使 PCG 迭代次数动态变化。传统逐轮启动内核并将残差拷回主机判定收敛的方式，在中小规模混合坐标系统（特别是仿射体占主导、自由度大幅缩减后）中会被内核启动与主机同步延迟主导。[DiffGIPC](https://arxiv.org/abs/2610.19091) 将整个 PCG 迭代体及设备端收敛判据封装进条件 CUDA Graph，由 GPU 设备端控制循环终止，并辅以块重放回退机制处理动态状态，显著降低每帧伴随求解的调度开销。

### 4.3 混合导数并行归并的写入冲突分析

在反向阶段第 5 步中，局部能量项对系统参数的偏导收缩 $-\left(\frac{\partial g^k}{\partial \theta}\right)^T a^k$ 呈现出典型的多对一写入冲突模式，需按参数粒度分别处理：

| 梯度目标参数 | 并行计算单元 | 写入冲突形态 | 典型 GPU 归并方式 |
|---|---|---|---|
| FEM 顶点静止坐标 $\bar x_{\rm fem}$ | 四面体/三角形单元、接触对 | 相邻有限元共享顶点；多接触对命中同一表面顶点 | 逐单元/接触对独立求局部向量，经原子累加或按键分段归约写回 |
| 仿射体表面静止顶点 $\bar x_{\rm abd}$ | 表面三角形（惯量积分）、接触对、摩擦对 | 多个接触对与相邻表面三角形同时写入同一表面顶点 $\bar x_j$ | 先在点空间局部求通道 2/3/4 贡献，再按表面顶点索引归并 |
| 仿射体 12 维伴随右端项 $r_b^k$ | 该仿射体上的全部接触对与摩擦对 | 数百至数千个表面接触对并发汇总至同一物体的 12 维向量 | 块内共享内存局部归约或两级键归约，避免全局热点原子竞争 |
| 全局或逐物体标量参数（模量、$\mu$、$\kappa$、关节控制量） | 全部单元、接触对或物体 | 极高扇入（大量线程写同一标量或低维向量） | 块内 warp/block 归约后再做一次跨块原子加或设备级归约 |

与 [0.3 节](../00-primer/03-from-equations-to-gpu.md) 及 [6.5 节](../06-research-reports/05-parallel-methods-survey.md) 讨论的并行累加机制一致，全局原子加保证无贡献丢失，但因浮点加法不满足结合律，不同调度次序可能引入舍入级微弱差异；在梯度检验（尤其是与 $10^{-11}$ 量级中心差分比对）时，采用双精度运算及确定性分段归约有助于稳定数值精度。

## 5. 实验定位、方法对照、适用条件与局限性

### 5.1 实验任务定位与定量表现

[DiffGIPC（arXiv:2610.19091）](https://arxiv.org/abs/2610.19091) 提供了可复用的 PyTorch 接口，将受支持的物理参数映射至用户自定义参数化模型与损失函数，覆盖静止构型设计、材料与摩擦参数辨识、初始位姿/摆放优化（如堆叠任务）以及机器人关节操作控制（如抓取角度控制、接杯任务与双臂布料/毛巾操作）。

在精度验证方面，原文采用方向导数相对误差指标将解析伴随梯度 $\mathbf g_{\rm ana}$ 与中心有限差分 $D_{\rm FD} L$ 沿归一化方向 $\mathbf d$ 进行对照：

$$
\varepsilon_{\rm rel} = \frac{\left|\mathbf g_{\rm ana}^T \mathbf d - D_{\rm FD} L\right|}{\max\bigl(\left|\mathbf g_{\rm ana}^T \mathbf d\right|, 1\bigr)},
$$

在光滑接触分支上的共享基准与混合坐标算例中，解析梯度与中心差分保持高精度一致（相对误差可低至 $10^{-11}$ 量级）。在性能方面，原文报告在联合前向仿真与反向求导测试中，相对于 CPU 全空间 [DiffIPC](https://arxiv.org/abs/2205.13643) 的峰值加速比在全空间 FEM 配置下约为 $150.0\times$，在引入仿射体表示的配置下可达 $4{,}133.3\times$。需要说明的是，该加速比同时综合了 GPU 并行计算、条件 CUDA Graph 降低调度开销以及 ABD 将近刚性体自由度缩减至 12 维的坐标约化收益，具体倍数随场景中近刚性体顶点比例与接触密度而变化。

### 5.2 DiffGIPC、DiffIPC 与 DiffPD 的方法对照

| 比较维度 | DiffGIPC（[arXiv:2610.19091](https://arxiv.org/abs/2610.19091)） | DiffIPC（[arXiv:2205.13643](https://arxiv.org/abs/2205.13643)） | DiffPD（[arXiv:2101.05917](https://arxiv.org/abs/2101.05917)） |
|---|---|---|---|
| 坐标表示 | 混合坐标：FEM（可变形体）+ 12 维 ABD（近刚性体） | 全空间 FEM 顶点坐标 | 全空间 FEM 顶点坐标（Projective Dynamics 能量形式） |
| 接触与摩擦模型 | IPC 几何屏障 + CCD + 光滑滞后摩擦，严格无穿透 | IPC 几何屏障 + CCD + 光滑摩擦，严格无穿透 | 软罚函数或简化互补/黏着接触模型，不具备 IPC 严格无穿透屏障保障 |
| 反向求解机制 | 逐帧单次精确耦合伴随系统；GPU PCG + MAS 预条件 + 条件 CUDA Graph | 逐帧隐式伴随线性系统；主要基于 CPU 稀疏直接/迭代求解 | 利用前向固定全局矩阵 $Q$ 的预计算 Cholesky 分解加速隐式反向迭代 |
| 矩阵复用特性 | 复用前向块稀疏拓扑、MAS 分区与 SRBK，每帧须装配精确 Hessian $H_k$ | 前向收敛后可复用同构稀疏矩阵结构求解伴随系统 | $Q$ 在拓扑与权重固定时跨步不变；完整梯度仍需迭代处理局部投影对状态的导数 |
| 刚柔耦合与形状求导 | 显式处理仿射体表面质量积分、接触映射、力转置与滞后摩擦历史点导数 | 支持全空间网格形状与摩擦求导，但近刚性体自由度开销高 | 侧重软体材料与控制优化；高刚度干摩擦滑移与复杂自碰撞能力受限 |
| 典型适用场景 | 含刚柔交互、复杂摩擦与防穿透要求的 GPU 逆向设计与操作控制 | 精度基准验证与中小规模全空间弹性体接触逆问题 | 接触拓扑相对简单、以软体形变为主的快速可微控制 |

### 5.3 适用条件与局限性

1. **接触分支切换与单侧导数风险。** 隐式函数定理依赖局部光滑性。当参数微扰导致新接触对进入或离开屏障激活区、最近点在三角形内部与边界间跃迁，或库仑摩擦发生黏着—滑移（stick-slip）切换时，轨迹函数仅存在单侧导数或出现梯度剧变。正如 [6.6 节第 6 节](../06-research-reports/06-research-questions.md) 所分析，此时有限差分与解析伴随的比较须区分两侧分支，且单纯的局部解析梯度可能使梯度下降在切换边界附近震荡。
2. **屏障梯度支撑的局部性。** IPC 屏障在 $d \ge D$ 处恒为零，因此未进入激活包络 $D$ 的两物体之间不存在接触梯度信号。若初始猜测使机械爪或堆叠物体尚未触及目标，一阶局部梯度无法直接引导参数“主动建立接触”。针对这一局限，原文与相关研究指出可探索长程接触势（long-range contact potentials）或随机平滑（randomized smoothing）等机制。
3. **表面离散化引起的几何噪声。** 接触距离与法向定义于离散三角网格之上，较粗的表面网格可能产生伪接触力或法向不连续，进而降低反向传播梯度的平滑性。
4. **仿射体运动学假设的边界。** 每体 12 自由度仅能描述刚体运动与全局均匀仿射形变。若名义上较硬的构件在局部受力处出现不可忽略的局部弯曲、压痕或塑性变形，仍须将其转为全空间 FEM 建模，相应失去 ABD 的维数缩减优势。
5. **前向收敛精度对伴随准确性的耦合要求。** 隐式伴随推导以 $g^k(q^{k*}) = 0$ 为前提。若前向 Newton 提前截断留有较大残差，伴随梯度不仅会偏离真实离散解导数，还可能因平衡点未达局部极小而触发精确 Hessian 的不定性问题。

## 6. 习题

1. 沿用第 3 节的一维仿射杆例题（同一参数 $\bar x = 1, \kappa = 2$ 与平衡点 $p^* = 1/6, a^* = 5/6, d^* = 1$）：
   - (a) 将损失函数改为杆右端点的世界坐标 $L_2(q^*, \bar x) = x_1^* = p^* + a^*\bar x$。用隐式伴随法求 $\frac{\mathrm d L_2}{\mathrm d \bar x}$（注意区分显式偏导 $\frac{\partial L_2}{\partial \bar x}$ 与隐式伴随项），并与第 3.3 节的 $\frac{\mathrm d d^*}{\mathrm d \bar x} = -\frac{13}{24}$ 核对。
   - (b) 回到原损失 $L(q^*) = p^*$，若在构造 $\frac{\partial g}{\partial \bar x}$ 时错误地将质量矩阵 $M(\bar x)$ 视为常量（遗漏通道 1），求所得错误梯度及其相对误差。
2. 考虑平面二维质点 $q = (x_1, x_2)^T \in \mathbb R^2$ 与固定原点障碍之间的单步无摩擦接触平衡。设平衡点处距离 $d^* = 1$、径向单位向量 $n = (1, 0)^T$、切向单位向量 $t = (0, 1)^T$，单步势能为 $E(q) = \frac{1}{2}(q - \hat q)^T M (q - \hat q) + \kappa b(d)$，其中 $M = 4 I_2$、$\kappa = 1$，且在 $d^* = 1$ 处 $b'(1) = -2$、$b''(1) = 6$。
   - (a) 写出平衡点处的精确 Hessian $H$ 与对接触项做负特征值零截断后的投影矩阵 $H_{\rm spd}$，检验两者的正定性。
   - (b) 设损失 $L(q) = x_2$，参数 $\theta$ 通过预测位置 $\hat q(\theta) = (\hat q_1, \theta)^T$ 进入系统（故 $\frac{\partial g}{\partial \theta} = (0, -4)^T$）。分别使用 $H$ 与 $H_{\rm spd}$ 求解伴随方程，计算真实梯度、近似梯度，并验证偏差公式 $\Delta a = H_{\rm spd}^{-1}(H - H_{\rm spd}) a$。
3. 某仿真场景包含 $B = 10$ 个近刚性物体、不含可变形体，总时长 $T = 100$ 步，每步前向平均需 $K = 15$ 次 Newton 迭代。假设全空间 FEM 离散下每个物体含 $V = 2{,}000$ 个顶点（$3V = 6{,}000$ 自由度），而 ABD 表示下每个物体仅占 12 自由度。
   - (a) 写出多步滞后摩擦模型下第 $k$ 帧伴随方程右端项 $r^k$ 所包含的两项跨步贡献，说明为何滞后摩擦使 $\frac{\partial g^{k+1}}{\partial q^k}$ 偏离纯惯性块 $-2M$。
   - (b) 以双精度浮点（每数 8 字节）仅估算状态向量存储量，比较“全空间 FEM 展开全部 Newton 迭代（每轮存 $q$）”、“全空间 FEM 隐式伴随（每帧存 $q^k, v^k$）”与“ABD 隐式伴随（每帧存 $q^k, v^k$）”三者的显存占用量级。

<details>
<summary>参考解答</summary>

1. (a) 对于 $L_2(q, \bar x) = p + a\bar x$，在 $\bar x = 1, q^* = (1/6, 5/6)^T$ 处有显式偏导 $\frac{\partial L_2}{\partial \bar x} = a^* = \frac{5}{6}$ 与状态梯度 $\nabla_q L_2 = (1, 1)^T$。求解伴随方程 $H \lambda_2 = (1, 1)^T$，利用第 3.4 节给出的 $H^{-1}$ 得

   ```math
   \lambda_2 = \frac{1}{36}\begin{bmatrix} 8 & -2 \\ -2 & 5 \end{bmatrix}\begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 1/6 \\ 1/12 \end{bmatrix}.
   ```

   代入第 3.4 节已得的 $\frac{\partial g}{\partial \bar x} = (2/3, 13/6)^T$，总导数为

   $$
   \frac{\mathrm d L_2}{\mathrm d \bar x} = \frac{\partial L_2}{\partial \bar x} - \lambda_2^T \frac{\partial g}{\partial \bar x} = \frac{5}{6} - \left(\frac{1}{6}\cdot\frac{2}{3} + \frac{1}{12}\cdot\frac{13}{6}\right) = \frac{60 - 8 - 13}{72} = \frac{39}{72} = \frac{13}{24}.
   $$

   因为 $x_1^* = W - d^* = 2 - d^*$，必有 $\frac{\mathrm d L_2}{\mathrm d \bar x} = -\frac{\mathrm d d^*}{\mathrm d \bar x} = \frac{13}{24}$，核对完全一致。
   (b) 遗漏通道 1 会丢弃 $+\frac{7}{36}$ 的质量导数贡献，仅剩通道 2 与通道 3 之和 $-\frac{10}{36} + \frac{2}{36} = -\frac{8}{36} = -\frac{2}{9}$。相较真实值 $-\frac{1}{36}$，绝对误差为 $\frac{7}{36}$，相对误差达 $700\%$（幅值放大为真实值的 8 倍）。

2. (a) 由 $H_b = b''(1)nn^T + \frac{b'(1)}{1}(I - nn^T) = \operatorname{diag}(6, -2)$，得精确全局 Hessian 与投影 Hessian 分别为
   $$H = M + H_b = \operatorname{diag}(10, 2), \qquad H_{\rm spd} = M + \operatorname{diag}(6, 0) = \operatorname{diag}(10, 4).$$
   两者特征值均严格为正，因此均对称正定（说明平衡点处于严格局部极小，但接触项仍含切向负曲率）。
   (b) 由 $\nabla_q L = (0, 1)^T$：
   - 精确伴随解 $a = H^{-1}(0, 1)^T = (0, 1/2)^T$，真实梯度 $\frac{\mathrm d L}{\mathrm d \theta} = -a^T (0, -4)^T = 2$。
   - 近似伴随解 $a_{\rm spd} = H_{\rm spd}^{-1}(0, 1)^T = (0, 1/4)^T$，近似梯度 $\left(\frac{\mathrm d L}{\mathrm d \theta}\right)_{\rm spd} = -a_{\rm spd}^T (0, -4)^T = 1$（相对误差 $50\%$）。
   - 检验偏差公式：$H - H_{\rm spd} = \operatorname{diag}(0, -2)$，故 $H_{\rm spd}^{-1}(H - H_{\rm spd}) a = \operatorname{diag}(1/10, 1/4)\operatorname{diag}(0, -2)(0, 1/2)^T = (0, -1/4)^T$，与 $a_{\rm spd} - a = (0, 1/4 - 1/2)^T = (0, -1/4)^T$ 完全一致。

3. (a) 第 $k$ 帧右端项中的两项跨步贡献为 $-\left(\frac{\partial g^{k+1}}{\partial q^k}\right)^T a^{k+1} - \left(\frac{\partial g^{k+2}}{\partial q^k}\right)^T a^{k+2}$。其中 $\frac{\partial g^{k+2}}{\partial q^k} = M$ 仅来自惯性项；而第 $k+1$ 步的滞后摩擦势 $D_f(x^{k+1}; x^k, \lambda_\perp^k, T^k)$ 同时通过切向相对位移 $x^{k+1} - x^k$、滞后法向接触力 $\lambda_\perp^k(q^k)$ 与切平面局部基 $T^k(q^k)$ 显式依赖 $q^k$，因此 $\frac{\partial g^{k+1}}{\partial q^k} = -2M + h^2 \frac{\partial}{\partial q^k}\nabla_{q^{k+1}} D_f$，包含非零摩擦交叉块。
   (b) 全空间 FEM 总自由度 $N_{\rm dof}^{\rm fem} = 10 \times 6{,}000 = 60{,}000$，ABD 总自由度 $N_{\rm dof}^{\rm abd} = 10 \times 12 = 120$（缩减 $500\times$）：
   - 全空间 FEM 展开全部 Newton 迭代（$T K = 1{,}500$ 组状态）：$1{,}500 \times 60{,}000 \times 8\text{ B} = 7.2 \times 10^8\text{ B} \approx 720\text{ MB}$；
   - 全空间 FEM 隐式伴随（每帧存 $q^k, v^k$ 共 $2T = 200$ 个向量）：$200 \times 60{,}000 \times 8\text{ B} = 9.6 \times 10^7\text{ B} = 96\text{ MB}$（较展开减少 $7.5\times$）；
   - ABD 隐式伴随（$2T = 200$ 个向量）：$200 \times 120 \times 8\text{ B} = 1.92 \times 10^5\text{ B} = 192\text{ KB}$（较全空间 FEM 展开减少 $3{,}750\times$）。

</details>

[目录](../README.md) · [3.1 IPC 与 StiffGIPC](01-ipc-and-stiff-gipc-explained.md) · [3.5 Divide and Truncate](05-divide-and-truncate-multiphysics.md) · [6.5 并行仿真方法比较](../06-research-reports/05-parallel-methods-survey.md) · [6.6 研究假设与适用条件](../06-research-reports/06-research-questions.md)
