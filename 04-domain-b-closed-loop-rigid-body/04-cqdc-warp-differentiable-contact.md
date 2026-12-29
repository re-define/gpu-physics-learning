# 4.4 CQDC-Warp：GPU 可微凸准静态接触仿真与批量操作规划

[目录](../README.md) · [4.3 ComFree-Sim](03-comfree-sim-analytical-contact.md) · [4.5 FLASH](05-flash-parallel-ncp-manipulation.md) · [6.5 并行仿真方法比较](../06-research-reports/05-parallel-methods-survey.md)

推动、抓取、桌面重排与多指手内旋转等接触丰富的灵巧操作通常处于低速、强摩擦与高阻尼状态。若采用全惯性刚体动力学求解器进行轨迹规划与模型预测控制（MPC），接触建立瞬间的高频速度跳变与小时间步限制会显著拉长前向推演视野，而非光滑互补条件则在接触分离区产生零梯度、在模式切换处产生梯度不连续。

[Pang 等（2023）](https://arxiv.org/abs/2206.10787) 提出的凸准静态接触模型（Convex Quasi-Dynamic Contact, CQDC）通过舍弃步间高频惯性瞬态，将单步接触动力学转化为严格凸的二阶锥规划（SOCP），并借助对数屏障平滑获得可微动力学。[CQDC-Warp（Ding 等，2026，arXiv:2610.21349）](https://arxiv.org/abs/2610.21349)（北京大学、Galbot 与清华大学）在此基础上进一步保留完整广义质量矩阵、引入柔顺摩擦接触的无约束重构，并在 NVIDIA Warp 与 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 的批量管线上实现了面向大规模并行世界的前向牛顿求解、隐式微分与代理几何梯度，以支撑接触引导的 GPU 批量 MPC。以下按物理建模、数学推导、一维手算例题、GPU 并行架构与对比边界展开分析。

## 1. 问题背景：准静态近似与梯度规划的障碍

### 1.1 低速强阻尼操作中的准静态假设

全刚体动力学以位置 $q$ 与广义速度 $v$ 为状态，在含摩擦硬接触时既要跟踪碰撞引起的高频速度振荡，又受显式控制刚度与微碰撞步长制约，通常需要 $h\sim 10^{-3}\ \mathrm s$ 量级的子步。但在准静态灵巧操作中，系统动能往往迅速被接触摩擦与关节阻抗阻尼耗散，被操作物体的运动主要由当前位姿下的外力、摩擦约束与机械手阻抗平衡决定，而非由跨步惯性滑行主导。

准静态（Quasi-Dynamic）近似在每个时间步初将上一步残余速度置零，仅通过单步位移增量 $\delta q=q^+-q$ 表达等效惯量与驱动刚度的准静态力平衡。该近似具有两项直接后果：

- 状态空间从相空间 $(q,v)$ 约化为构型空间 $q$，不再需要解析毫秒级撞击回弹瞬态，因而允许采用比全动力学大一个数量级左右的时间步长，缩短规划时域内的总步数。
- 与完全忽略质量的纯准静态（Quasi-Static）模型不同，准静态（Quasi-Dynamic）方程保留了按 $h^{-2}$ 缩放的惯性项，从而在无接触自由度上仍然给出良定、唯一的单步位移解，避免刚体在无支撑时方程奇异。

### 1.2 非光滑硬接触对梯度规划与 MPC 的阻碍

即使采用准静态近似，经典硬接触互补条件仍为基于梯度的轨迹优化与 MPC 带来三类核心困难：

| 困难来源 | 数学表现 | 对梯度优化与 MPC 的影响 |
|---|---|---|
| 接触模式组合爆炸 | 每个接触点存在分离、黏着、滑动三种分支 | $n_c$ 个候选接触对应 $3^{n_c}$ 种离散模式，混合整数规划难以在线求解 |
| 分离区零梯度 | 间隙 $g_i\gt 0$ 时接触力恒为零， $\partial q_u^+/\partial u=0$ | 当机械手尚未触碰物体时，目标函数对物体位姿的梯度无法传回控制输入 $u$ |
| 接触切换与几何非光滑 | 间隙由正转零或网格最近点跳变时，雅可比与法向不连续 | 一阶或二阶优化器在边界处步长震荡，易陷入局部极小或发散 |

传统思路或预先固定离散接触时序（限制了动作策略的多样性），或退回到无梯度的采样规划（在高维灵巧手动作空间中样本效率偏低）。CQDC 路线通过将接触求解铸造成凸优化问题消除了显式模式枚举，再通过平滑化、柔顺正则与代理几何梯度为端到端隐式微分提供连续导数信号。

## 2. 核心数学模型与逐步推导

沿用 [1.5 节](../01-foundations/05-3d-rotations-rigid-body-and-jacobians.md) 与 [4.1 节](01-kamino-closed-loop-explained.md) 的广义坐标约定。设系统广义坐标维数对应的切空间位移增量为 $\delta q\in\mathbb R^{n_v}$，步末构型记为 $q^+=q\oplus\delta q$（对平移自由度即 $q^+=q+\delta q$，对三维旋转由指数映射或四元数积分更新）。令 $u$ 为驱动关节的位置指令。

### 2.1 准静态运动方程与完整广义质量矩阵

从全动力学方程出发，设广义质量矩阵为 $M(q)\succ 0$，广义加速度为 $a$，驱动器采用隐式位置阻抗控制 $K_p(u-q-\delta q)$（对未驱动物体对应分块置零，若含关节黏性阻尼 $D_v$ 则增加隐式阻尼项 $-D_v\delta q/h$），重力与其他已知广义外力汇总为 $\tau$，接触广义力为 $J^Tf$：

$$
M(q)a = K_p(u-q-\delta q) + \tau + J^Tf .
$$

准静态近似在步初置 $v^-=0$，用单步位移增量近似步内平均加速度 $a\approx\delta q/h^2$。将其代入上式并移项整理，得到统一的准静态力平衡方程：

```math
Q(q)\,\delta q + b(q,u) = J^Tf ,
\qquad
Q(q)=\frac{M(q)}{h^2}+K_p ,
\qquad
b(q,u)=K_p(q-u)-\tau .
```

若显式计入关节黏性阻尼 $D_v\succeq 0$，等效矩阵变为 $Q(q)=M(q)/h^2+D_v/h+K_p$，不改变对称正定性。由于 $M(q)\succ 0$ 且 $K_p\succeq 0$，矩阵 $Q(q)$ 始终对称正定，其各项量纲统一为广义刚度（平移分量单位为 $\mathrm{N/m}$）。

在 [Pang 等（2023）](https://arxiv.org/abs/2206.10787) 的经典 CQDC 中，系统坐标常显式拆分为驱动坐标 $q_a$ 与未驱动物体坐标 $q_u$，并采用分块对角近似：驱动部分主要保留刚度 $K_a$ 而略去惯性项，未驱动部分保留 $M_u/h^2$。对固定基座机械臂该近似误差较小，但对四足、人形机器人或浮动基座移动操作平台，忽略非对角块会丢失关节运动与浮动基座之间的惯性反作用耦合。[CQDC-Warp（2026）](https://arxiv.org/abs/2610.21349) 修正了惯性模型，在 $Q(q)=M(q)/h^2+K_p$ 中完整保留驱动与未驱动自由度的广义质量矩阵 $M(q)$，从而在准静态框架下维持基座与连杆之间的惯性耦合。

### 2.2 凸准静态接触的二阶锥规划（SOCP）形式

设当前构型下检测到 $n_c$ 个候选接触点。对第 $i$ 个接触点，令 $J_i\in\mathbb R^{3\times n_v}$ 为其局部接触坐标系下的位移雅可比（首行为法向，后两行为正交切向）， $e_n=(1,0,0)^T$ 为局部法向单位基向量， $g_i$ 为有符号间隙距离（分离为正、穿透为负）， $\mu_i\gt 0$ 为库仑摩擦系数， $f_i=(f_{i,n},f_{i,t}^T)^T\in\mathbb R^3$ 为局部接触力。

库仑摩擦锥及其对偶锥分别定义为二阶锥：

```math
\mathcal K_{\mu_i}
=\left\{f_i=(f_{i,n},f_{i,t})\in\mathbb R\times\mathbb R^2:\ \Vert f_{i,t}\Vert_2\le \mu_i f_{i,n}\right\},
```

```math
\mathcal K_{\mu_i}^\ast
=\left\{v_i=(v_{i,n},v_{i,t})\in\mathbb R\times\mathbb R^2:\ \mu_i\Vert v_{i,t}\Vert_2\le v_{i,n}\right\}.
```

可验证对任意 $f_i\in\mathcal K_{\mu_i}$ 与 $v_i\in\mathcal K_{\mu_i}^\ast$，由 Cauchy–Schwarz 不等式有 $f_i^Tv_i\ge f_{i,n}v_{i,n}-\Vert f_{i,t}\Vert_2\Vert v_{i,t}\Vert_2\ge f_{i,n}(v_{i,n}-\mu_i\Vert v_{i,t}\Vert_2)\ge 0$。

采用 Anitescu 凸松弛，在准静态位移级引入接触运动学残差 $r_i(\delta q)=J_i\delta q+\eta g_i e_n$（其中 $\eta\in[0,1]$ 为间隙偏置缩放因子，经典 CQDC 取 $\eta=1$）。原始硬接触 CQDC 写作如下严格凸二阶锥规划（SOCP）：

```math
\min_{\delta q\in\mathbb R^{n_v}}
\ \frac12\delta q^T Q(q)\,\delta q + b(q,u)^T\delta q
\qquad\text{s.t.}\qquad
r_i(\delta q)=J_i\delta q+\eta g_i e_n\in\mathcal K_{\mu_i}^\ast,\quad i=1,\ldots,n_c .
```

引入对偶乘子 $f_i\in\mathcal K_{\mu_i}$，构造拉格朗日函数 $\mathcal L(\delta q,f)=\tfrac12\delta q^T Q\delta q+b^T\delta q-\sum_i f_i^T r_i(\delta q)$。由 [1.2 节](../01-foundations/02-optimization-and-kkt-theory.md) 的锥规划 KKT 条件可得：

```math
Q(q)\,\delta q + b(q,u) - \sum_{i=1}^{n_c} J_i^T f_i = 0 ,
\qquad
\mathcal K_{\mu_i}\ni f_i \ \perp\ r_i(\delta q)\in\mathcal K_{\mu_i}^\ast .
```

平稳性条件恰好还原了 2.1 节的准静态力平衡，乘子 $f_i$ 即物理接触力。当接触处于滑动边界（ $\Vert f_{i,t}\Vert_2=\mu_i f_{i,n}\gt 0$ ）时，锥互补条件给出 $f_{i,t}$ 与切向位移 $J_{i,t}\delta q$ 反向，且法向满足 $J_{i,n}\delta q+\eta g_i=\mu_i\Vert J_{i,t}\delta q\Vert_2$。这一二次项耦合保证了整体问题的严格凸性与解的唯一性，代价是在大位移滑动时产生 $O(\mu_i\Vert J_{i,t}\delta q\Vert_2)$ 的微弱法向抬升（与 [2.3 节](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) 讨论的 Anitescu 凸松弛机制相同）。

### 2.3 对数屏障平滑化与柔顺无约束重构

为消除硬接触锥边界的非光滑性并改善数值条件数，CQDC 体系演化出两条紧密相关的松弛路线：对数屏障平滑化（经典 CQDC）与柔顺接触无约束重构（CQDC-Warp）。

#### （1）对数屏障平滑化与光滑 KKT 条件

对二阶锥约束 $s_i=r_i(\delta q)\in\mathcal K_{\mu_i}^\ast$，其严格内部满足 $s_{i,n}\gt \mu_i\Vert s_{i,t}\Vert_2$。引入平滑参数 $\kappa\gt 0$ 与自协调对数屏障项，将硬约束 SOCP 转化为内点形式的无约束光滑凸优化：

```math
\min_{\delta q}
\ \Phi_\kappa(\delta q)
=\frac12\delta q^T Q\,\delta q + b^T\delta q
-\frac{1}{\kappa}\sum_{i=1}^{n_c}\ln\left(s_{i,n}^2-\mu_i^2\Vert s_{i,t}\Vert_2^2\right),
\qquad
s_i=J_i\delta q+\eta g_i e_n .
```

对纯法向一维接触（ $\mu_i=0,s_i\gt 0$ ），对数屏障化简为 $-\frac{1}{\kappa}\ln(s_i)$。在严格可行域内 $\Phi_\kappa$ 无限次可微且严格凸，其一阶最优性条件 $\nabla_{\delta q}\Phi_\kappa(\delta q)=0$ 定义了光滑残差映射 $F_\kappa(\delta q;q,u)=0$。当 $\kappa\to\infty$ 时，中心路径上的最优解收敛至原硬接触 SOCP 解；当 $\kappa$ 取有限值时，即使物体尚未物理接触，对数屏障仍在远距离产生非零排斥力与光滑梯度。

#### （2）CQDC-Warp 的柔顺摩擦接触与无约束牛顿重构

硬接触在接近锥边界时 Hessian 条件数急剧恶化，而对数屏障在求解大批量多接触问题时需维护严格内点可行性与中心路径回溯。[CQDC-Warp（2026）](https://arxiv.org/abs/2610.21349) 借鉴 [SAP（2022）](https://arxiv.org/abs/2110.10107) 与 [MuJoCo](https://mujoco.readthedocs.io/en/stable/computation/index.html) 的柔顺凸接触思想，将其表述到准静态位移层级：为每个接触引入松弛变量 $y_i\in\mathbb R^3$ 与对角接触柔度矩阵 $R_i=\rho I_3$（ $\rho\gt 0$ ），构造带二次柔顺罚项的凸优化问题：

```math
\min_{\delta q,\;y}
\ \frac12\delta q^T Q(q)\,\delta q + b(q,u)^T\delta q
+\frac{1}{2\rho}\sum_{i=1}^{n_c}\Vert y_i\Vert_2^2
\qquad\text{s.t.}\qquad
r_i(\delta q)+y_i\in\mathcal K_{\mu_i}^\ast,\quad \forall i .
```

固定 $\delta q$ 后，各接触点的松弛变量 $y_i$ 相互独立。约束 $r_i+y_i\in\mathcal K_{\mu_i}^\ast$ 表明最优的 $r_i+y_i$ 是 $r_i$ 在闭凸锥 $\mathcal K_{\mu_i}^\ast$ 上的欧氏投影 $\Pi_i(r_i)=\Pi_{\mathcal K_{\mu_i}^\ast}(r_i)$。由 Moreau 正交分解， $r_i=\Pi_{\mathcal K_{\mu_i}^\ast}(r_i)+\Pi_{-\mathcal K_{\mu_i}}(r_i)$，从而解析解出

$$
y_i^\ast =\Pi_i(r_i)-r_i = \Pi_{\mathcal K_{\mu_i}}(-r_i) .
$$

代回原目标消去全部接触松弛变量，得到仅关于 $\delta q$ 的无约束严格凸优化问题：

```math
\min_{\delta q\in\mathbb R^{n_v}}
\ \Phi_\rho(\delta q)
=\frac12\delta q^T Q(q)\,\delta q + b(q,u)^T\delta q
+\sum_{i=1}^{n_c}\psi_i\bigl(r_i(\delta q)\bigr),
\qquad
\psi_i(r_i)=\frac{1}{2\rho}\Vert r_i-\Pi_i(r_i)\Vert_2^2 .
```

由点到闭凸集平方距离的梯度性质 $\nabla_r\bigl(\tfrac12\operatorname{dist}^2(r,\mathcal C)\bigr)=r-\Pi_{\mathcal C}(r)$，直接得到一阶平稳性方程与解析接触力：

```math
F_\rho(\delta q;q,u)
=\nabla_{\delta q}\Phi_\rho(\delta q)
=Q(q)\,\delta q + b(q,u) - \sum_{i=1}^{n_c} J_i^T f_i(\delta q)=0,
```

$$
f_i(\delta q)=-\nabla_{r_i}\psi_i(r_i)=\frac{1}{\rho}\bigl(\Pi_i(r_i)-r_i\bigr)=\frac{1}{\rho}\Pi_{\mathcal K_{\mu_i}}(-r_i)\in\mathcal K_{\mu_i} .
$$

所得接触力自动满足三维圆形库仑摩擦锥约束。在黏着分支（ $-r_i\in\mathcal K_{\mu_i}$ ）内有 $\Pi_i(r_i)=0$，从而 $f_i=-r_i/\rho$，等价于刚度为 $1/\rho$ 的单侧线性弹簧。对 $F_\rho$ 再次求导得到牛顿迭代所需的广义 Hessian：

$$
H_\rho(\delta q)=Q(q)+\frac{1}{\rho}\sum_{i=1}^{n_c} J_i^T\bigl(I_3-\mathrm D\Pi_i(r_i)\bigr)J_i .
$$

因凸锥投影非扩张且单调，在可微处矩阵 $I_3-\mathrm D\Pi_i(r_i)$ 对称半正定（分离分支为零矩阵，黏着分支为 $I_3$，滑动分支为解析可得的对称半正定矩阵）。叠加 $Q(q)\succ 0$ 后， $H_\rho(\delta q)$ 在全域严格正定，因此前向可采用无需约束集维护的批量牛顿法快速收敛。

### 2.4 隐式微分与伴随灵敏度求解

无论前向采用对数屏障平稳方程 $F_\kappa(\delta q^\ast ;q,u)=0$ 还是柔顺接触平稳方程 $F_\rho(\delta q^\ast ;q,u)=0$，只要收敛解 $\delta q^\ast$ 位于局部可微区域，便可直接应用隐式函数定理对平稳残差全微分，从而避免沿前向牛顿迭代步骤展开计算图（参见 [6.5 节第 6.1 小节](../06-research-reports/05-parallel-methods-survey.md)）：

```math
H(\delta q^\ast )\frac{\partial (\delta q^\ast )}{\partial u} + \frac{\partial F}{\partial u} = 0,
\qquad
H(\delta q^\ast )\frac{\partial (\delta q^\ast )}{\partial q} + \frac{\partial F}{\partial q} = 0 .
```

注意到 $b(q,u)=K_p(q-u)-\tau$ 对控制输入 $u$ 为线性依赖且 $\partial b/\partial u=-K_p$，故 $\partial F/\partial u=-K_p$。对欧氏坐标 $q^+=q+\delta q^\ast$，状态转移对控制输入的雅可比为

$$
\frac{\partial q^+}{\partial u}=\frac{\partial (\delta q^\ast )}{\partial u}=H(\delta q^\ast )^{-1}K_p .
$$

在轨迹优化反向传播中，给定标量损失 $L$ 对步末位移增量的上游梯度 $\bar g_{\delta q}=\nabla_{\delta q}L\in\mathbb R^{n_v}$，不必显式求逆矩阵 $H^{-1}$，只需解一次对称正定线性方程求取伴随向量 $a$：

```math
H(\delta q^\ast )\,a = \bar g_{\delta q}
\quad\Longrightarrow\quad
\nabla_u L = -\left(\frac{\partial F}{\partial u}\right)^T a = K_p^T a ,
\qquad
\nabla_q L = \bar g_q - \left(\frac{\partial F}{\partial q}\right)^T a .
```

其中 $H(\delta q^\ast )$ 与前向牛顿法最后一步的系数矩阵一致，可直接复用其 Cholesky 分解因子 $L_H$（ $H=L_HL_H^T$ ），以 $O(n_v^2)$ 复杂度的前代与回代求得 $a$。

### 2.5 代理几何距离梯度（Surrogate Contact Geometry Gradients）

上述伴随表达式中的 $\partial F/\partial q$ 不仅包含质量矩阵与运动学雅可比对位姿 $q$ 的导数，还包含接触间隙 $g_i$、接触法向与接触点位置（决定 $J_i$）对 $q$ 的依赖。常规碰撞检测算法（如 GJK/EPA 或网格最近三角形搜索）在物体旋转或平动经过棱边、顶点切换时，最近见证点对（witness pair）会发生离散跳跃，导致几何导数剧烈震荡甚至缺失。

[CQDC-Warp（2026）](https://arxiv.org/abs/2610.21349) 在可微碰撞检测工作 DiffCollision 的基础上，对接触对表面采样一组候选见证点对（索引为 $k$，对应候选距离 $d_k$、候选接触中点 $c_k$ 与候选法向 $n_k$），引入温度参数 $\tau\gt 0$，利用单一共享的距离 soft-argmax 权重同步计算光滑代理几何特征：

```math
\alpha_k = \frac{\exp(-d_k/\tau)}{\sum_l \exp(-d_l/\tau)},
\qquad
e_c = \sum_k \alpha_k c_k,
\qquad
\tilde e_n = \sum_k \alpha_k n_k,\quad e_n=\frac{\tilde e_n}{\Vert \tilde e_n\Vert_2},
\qquad
e_g = \sum_k \alpha_k d_k .
```

与分别在两个物体表面独立平滑见证点的做法相比，共享权重 $\{\alpha_k\}$ 在一次加权归约中同时给出接触中点 $e_c$、单位法向 $e_n$ 与间隙 $e_g$ 的代理梯度，避免了重复追踪两组分布的显存与计算开销。温度 $\tau$ 控制几何平滑范围： $\tau$ 较大时跨多个候选面的距离与法向被混合平滑，有利于跨越尖角与网格切换； $\tau\to 0^+$ 时权重集中到最近点对，逼近精确几何边界。

## 3. 极简手算例题：一维准静态推块接触优化

构造如下一维水平推块问题，将硬接触凸优化、对数屏障平滑化（参数 $\kappa$）与柔顺接触正则（参数 $\rho$）置于同一模型下解析对比。

### 3.1 模型设定与原始硬接触解

沿一维 $x$ 轴放置两个刚体：左侧为受位置阻抗控制的机械手末端，初始位置 $q_a=0$，指令目标为 $u$，等效位置刚度 $k_a=1$；右侧为无驱动滑块，初始位置 $q_u=1$，由准静态惯量与黏性阻尼合成的等效单步阻力系数为 $k_u=m_u/h^2+c_u/h=1$（例如取 $m_u=0.01\ \mathrm{kg},\ c_u=0,\ h=0.1\ \mathrm s$）。忽略重力，初始间隙 $g_0=q_u-q_a=1$。

记步末位置为 $q^+=(q_a^+,q_u^+)^T$，步末间隙为 $s=q_u^+-q_a^+$。对应的准静态硬接触凸优化问题为

$$
\min_{q_a^+,\;q_u^+}\ \frac12 k_a(q_a^+-u)^2 + \frac12 k_u(q_u^+-1)^2 \qquad\text{s.t.}\qquad s=q_u^+-q_a^+\ge 0 .
$$

此处 $Q=\operatorname{diag}(1,1)$，接触雅可比 $J=[-1,1]$。引入非负接触力乘子 $f\ge 0$，KKT 条件给出 $q_a^+-u=-f$、 $q_u^+-1=f$ 及 $0\le f\perp s\ge 0$。按指令 $u$ 的大小分两种情形：

- 分离分支（ $u\le 1$ ）：无约束极小点 $(u,1)$ 满足 $s=1-u\ge 0$，故 $f=0$、 $q_a^+=u$、 $q_u^+=1$。此时滑块位移对指令的导数为 $\mathrm dq_u^+/\mathrm du=0$。
- 推动分支（ $u\gt 1$ ）：互补性要求 $s=0$ 即 $q_a^+=q_u^+$，解得

$$
f=\frac{u-1}{2},\qquad q_a^+=q_u^+=\frac{u+1}{2},\qquad \frac{\mathrm dq_u^+}{\mathrm du}=\frac12 .
$$

可见在 $u\lt 1$ 时梯度恒为零，处于分离状态的梯度规划器无法获知应当增大 $u$ 以推动滑块；而在临界点 $u=1$ 处，梯度从 $0$ 阶跃至 $1/2$。

### 3.2 对数屏障平滑化解析解与隐式微分验证

引入对数屏障参数 $\kappa\gt 0$，在可行域 $s=q_u^+-q_a^+\gt 0$ 上构造光滑目标：

$$
\Phi_\kappa(q_a^+,q_u^+)=\frac12(q_a^+-u)^2+\frac12(q_u^+-1)^2-\frac{1}{\kappa}\ln(q_u^+-q_a^+) .
$$

令一阶梯度 $F_\kappa=\nabla\Phi_\kappa=0$，得到

```math
q_a^+-u+\frac{1}{\kappa s}=0,
\qquad
q_u^+-1-\frac{1}{\kappa s}=0 .
```

记屏障接触力 $f_\kappa=1/(\kappa s)\gt 0$，则 $q_a^+=u-f_\kappa$、 $q_u^+=1+f_\kappa$。两式相减消去位置变量，得到关于间隙 $s$ 的一元二次方程：

$$
s=(1-u)+\frac{2}{\kappa s} \quad\Longleftrightarrow\quad s^2-(1-u)s-\frac{2}{\kappa}=0 .
$$

因常数项 $-2/\kappa\lt 0$，该方程对任意 $u\in\mathbb R$ 存在唯一正根：

$$
s_\kappa(u)=\frac{(1-u)+\sqrt{(1-u)^2+8/\kappa}}{2}\gt 0 .
$$

利用恒等式 $s_\kappa\bigl(s_\kappa-(1-u)\bigr)=2/\kappa$，解得屏障接触力与步末滑块位置的闭合表达式：

```math
f_\kappa(u)=\frac{1}{\kappa s_\kappa(u)}
=\frac{(u-1)+\sqrt{(u-1)^2+8/\kappa}}{4},
\qquad
q_u^+(u)=1+f_\kappa(u),
\qquad
q_a^+(u)=u-f_\kappa(u) .
```

直接对 $q_u^+(u)$ 关于 $u$ 求导得

$$
\frac{\mathrm dq_u^+}{\mathrm du}=\frac14\left(1+\frac{u-1}{\sqrt{(u-1)^2+8/\kappa}}\right)\gt 0 .
$$

下面用隐式微分交叉验证同一结果。记 $\alpha=1/(\kappa s_\kappa^2)\gt 0$，则光滑目标的 Hessian 与 $\partial F_\kappa/\partial u$ 分别为

```math
H_\kappa
=\begin{bmatrix}1+\alpha & -\alpha\\ -\alpha & 1+\alpha\end{bmatrix},
\qquad
\frac{\partial F_\kappa}{\partial u}
=\begin{bmatrix}-1\\0\end{bmatrix},
\qquad
\det H_\kappa = 1+2\alpha .
```

求解线性灵敏度系统 $H_\kappa(\mathrm dq^+/\mathrm du)=-\partial F_\kappa/\partial u$，得

```math
\frac{\mathrm dq^+}{\mathrm du}
=H_\kappa^{-1}\begin{bmatrix}1\\0\end{bmatrix}
=\frac{1}{1+2\alpha}\begin{bmatrix}1+\alpha\\ \alpha\end{bmatrix}
\quad\Longrightarrow\quad
\frac{\mathrm dq_u^+}{\mathrm du}=\frac{\alpha}{1+2\alpha} .
```

将 $r=\sqrt{(u-1)^2+8/\kappa}$ 与 $\alpha=\frac{1}{\kappa s_\kappa^2}=\frac{r+(u-1)}{2\bigl(r-(u-1)\bigr)}$ 代入 $\frac{\alpha}{1+2\alpha}$，化简即得 $\frac{r+(u-1)}{4r}$，与直接求导完全一致。

### 3.3 柔顺接触解对照与平滑参数权衡

作为对照，在同一一维问题上采用 CQDC-Warp 的柔顺接触目标（参数 $\rho\gt 0$）：

$$
\Phi_\rho(q_a^+,q_u^+)=\frac12(q_a^+-u)^2+\frac12(q_u^+-1)^2+\frac{1}{2\rho}\min(0,q_u^+-q_a^+)^2 .
$$

当 $u\le 1$ 时 $s=1-u\ge 0$、 $f_\rho=0$、 $\mathrm dq_u^+/\mathrm du=0$；当 $u\gt 1$ 时接触激活（ $s\lt 0$ ），由 $f_\rho=-s/\rho$ 与 $s=(1-u)+2f_\rho$ 解得

```math
f_\rho=\frac{u-1}{2+\rho},\qquad
s_\rho=-\frac{\rho(u-1)}{2+\rho}\lt 0,\qquad
q_u^+=1+\frac{u-1}{2+\rho},\qquad
\frac{\mathrm dq_u^+}{\mathrm du}=\frac{1}{2+\rho} .
```

此时激活分支的 Hessian 矩阵为

```math
H_\rho=\begin{bmatrix}1+1/\rho & -1/\rho\\ -1/\rho & 1+1/\rho\end{bmatrix},
```

其特征值为 $1$ 与 $1+2/\rho$，欧氏条件数 $\operatorname{cond}(H_\rho)=1+2/\rho$。

下表汇总不同平滑参数 $\kappa$ 在分离态（ $u=0$ ）、临界态（ $u=1$ ）与推动态（ $u=2$ ）下的数值结果，并与柔顺参数 $\rho$ 在推动态（ $u=2$ ）下的结果并列比较：

| 模型与参数 | 测试指令 $u$ | 步末间隙 $s$ | 滑块位置 $q_u^+$ | 位置偏差 $q_u^+-q_{u,\text{hard}}^+$ | 梯度 $\mathrm dq_u^+/\mathrm du$ | 关键权衡特征 |
|---|---:|---:|---:|---:|---:|---|
| 硬接触（ $\kappa\to\infty,\rho\to 0$ ） | $0$ | $1.0000$ | $1.0000$ | $0.0000$ | $0.0000$ | 无误差，但远距离零梯度 |
| 对数屏障 $\kappa=1$ | $0$ | $2.0000$ | $1.5000$ | $+0.5000$ | $0.1667$ | 强远距离梯度，伴随明显超距误推 |
| 对数屏障 $\kappa=10$ | $0$ | $1.1708$ | $1.0854$ | $+0.0854$ | $0.0637$ | 远距离梯度与超距偏差居中 |
| 对数屏障 $\kappa=100$ | $0$ | $1.0196$ | $1.0098$ | $+0.0098$ | $0.0094$ | 偏差按 $O(1/\kappa)$ 缩小，梯度同步衰减 |
| 对数屏障 $\kappa=10$ | $1$ | $0.4472$ | $1.2236$ | $+0.2236$ | $0.2500$ | 临界点误差按 $O(1/\sqrt{\kappa})$ 衰减 |
| 硬接触（ $\kappa\to\infty,\rho\to 0$ ） | $2$ | $0.0000$ | $1.5000$ | $0.0000$ | $0.5000$ | 精确贴合，无穿透无悬空 |
| 对数屏障 $\kappa=1$ | $2$ | $1.0000$ | $2.0000$ | $+0.5000$ | $0.3333$ | 无穿透，但产生大悬空间隙 |
| 对数屏障 $\kappa=10$ | $2$ | $0.1708$ | $1.5854$ | $+0.0854$ | $0.4363$ | 悬空间隙缩小，梯度逼近 $0.5$ |
| 对数屏障 $\kappa=100$ | $2$ | $0.0196$ | $1.5098$ | $+0.0098$ | $0.4906$ | 逼近硬接触解，边界曲率急剧增大 |
| 柔顺接触 $\rho=1.00$ | $2$ | $-0.3333$ | $1.3333$ | $-0.1667$ | $0.3333$ | 条件数 $3.0$，物理穿透 $0.3333$ |
| 柔顺接触 $\rho=0.10$ | $2$ | $-0.0476$ | $1.4762$ | $-0.0238$ | $0.4762$ | 条件数 $21.0$，物理穿透 $0.0476$ |
| 柔顺接触 $\rho=0.01$ | $2$ | $-0.0050$ | $1.4975$ | $-0.0025$ | $0.4975$ | 条件数 $201.0$，物理穿透 $0.0050$ |

这一对照揭示了两类参数的本质权衡：

1. **对数屏障（ $\kappa$ ）**：严格保持 $s\gt 0$（无穿透），通过“超距排斥力”在分离区（ $u=0$ ）直接提供非零梯度 $\mathrm dq_u^+/\mathrm du\approx 1/\kappa$；但调小 $\kappa$ 以增强远距离梯度信号时，会同步放大接触前的虚推位移与接触中的非物理悬空间隙。
2. **柔顺接触（ $\rho$ ）**：以可控的物理穿透深度 $|s_\rho|=\frac{\rho(u-1)}{2+\rho}$ 换取有限的 Hessian 条件数 $\operatorname{cond}(H_\rho)=1+2/\rho$，使牛顿求解迅速收敛；但它在分离区 $u\lt 1$ 仍保持零接触力与零梯度。因此，CQDC-Warp 将“远距离引导”与“接触内力学”解耦：前向动力学采用较小的 $\rho$ 控制物理穿透，而分离阶段的目标引导则交由外层**接触引导软代价**以及 2.5 节的 **soft-argmax 代理几何梯度**提供。

## 4. GPU 批量并行架构与接触引导 MPC

[CQDC-Warp（2026）](https://arxiv.org/abs/2610.21349) 基于 NVIDIA Warp 构建，并复用了 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 的多世界批量数据管线。其核心计算结构可概括为如下前向—反向—优化耦合流程：

```text
批量控制序列 U = {u_{w,t}} (W 个并行世界 / 候选轨迹, 视野 T 步)
  │
  ▼  [前向 rollout: 按时间步 t = 0, ..., T-1 顺序推进, 跨 W 个世界并行]
  ├─ 1. 运动学与质量矩阵组装: 并行计算各世界 M(q), Q(q)=M/h^2+K_p, b(q,u)
  ├─ 2. 批量碰撞检测 + 代理几何特征: 计算候选接触对 (g_i, J_i) 及 soft-argmax 权重 alpha_k
  ├─ 3. 无约束柔顺凸接触牛顿求解 (每世界独立, 线程/线程块级并行):
  │      重复直至残差收敛:
  │        a) 接触级并行: 计算 r_i -> 对偶锥投影 Pi_i(r_i) -> f_i 与局部曲率 I - D Pi_i
  │        b) 矩阵组装与 Cholesky 分解: 组装 H = Q + (1/rho) sum J_i^T (I - D Pi_i) J_i = L_H L_H^T
  │        c) 三角代换与线搜索: 解 H p = -F, 更新 delta_q
  │      保存收敛点状态 (delta_q*, L_H, 活跃接触与代理几何缓存)
  └─ 4. 构型积分 q_{t+1} = q_t (+) delta_q* 与阶段代价累计 (含接触引导软代价)
  │
  ▼  [反向隐式伴随传播: 按时间步 t = T-1, ..., 0 逆序推进, 跨 W 个世界并行]
  ├─ 1. 直接复用前向收敛点 Cholesky 因子 L_H: 单次三角代换解 H a_t = g_bar_{delta_q,t}
  ├─ 2. 参数梯度映射: grad_u L += K_p^T a_t
  └─ 3. 状态梯度传递: 通过隐式项 -(dF/dq)^T a_t 与代理几何 soft-argmax 导数回传至 q_t
  │
  ▼  [批量梯度更新与滚动时域 MPC]
  └─ 在 GPU 端并行更新多组初值/候选轨迹, 选取最低代价控制序列执行并滚动重规划
```

### 4.1 跨世界并行布局与 CUDA Graph 调度

当 $W$ 个世界（对应批量 MPC 中的多条候选轨迹、多组初始种子或并行评估任务）在同一物理步内无跨世界耦合时，联合线性系统呈块对角结构（见 [6.5 节第 7 小节](../06-research-reports/05-parallel-methods-survey.md)）。与将单步求解交由 CPU 凸优化库逐个调用的方式不同，CQDC-Warp 将动力学组装、碰撞检测、牛顿迭代、Cholesky 分解与反向伴随求解全部编译为 NVIDIA Warp 设备端内核，避免每步在主机与设备之间拷贝状态。对固定批次维数与视野的滚动规划循环，结合 CUDA Graph 捕获并重放内核序列，可进一步压缩 Python 与主机端内核发射延迟。

### 4.2 前向因子复用与显存常数量级特性

若对迭代型接触求解器采用常规自动微分展开，前向的 $K$ 轮牛顿迭代（含线搜索与中间矩阵）均需保存在显存中，反向计算量与显存占用均随 $K$ 线性增长，且容易受迭代路径病态性影响。CQDC-Warp 的隐式微分仅在收敛点 $\delta q^\ast$ 处构建线性灵敏度方程，具备两项关键工程优势：

- **显存复杂度与求解器迭代次数无关**：每步只需保存收敛状态及最终 Hessian 的分解因子（或重建所需的低维接触特征），不再缓存中间牛顿步历史。
- **反向算力低于前向**：前向单步需执行碰撞检测与多轮牛顿迭代（每轮均含矩阵组装、Cholesky 分解与线搜索）；而反向单步无需迭代与线搜索，复用 $L_H$ 仅执行一次前代和回代即可求得伴随向量 $a$，再叠加以接触对为单元并行的局部雅可比与代理几何向量-雅可比积（VJP）。这从计算量上解释了为何其单步反向吞吐可接近甚至超过前向吞吐。

### 4.3 接触引导轨迹优化与批量 MPC 耦合

纯接触隐式轨迹优化（contact-implicit trajectory optimization）要求优化器同时搜索离散接触位置与连续控制轨迹，在多指手内旋转等高维任务中极易陷入无接触或错误指面的局部极小。CQDC-Warp 面向**接触引导轨迹优化（contact-guided trajectory optimization）**：上层规划器或用户只需预先指定预期参与操作的机器人连杆（例如某几根手指末端），在 MPC 代价函数中加入鼓励这些连杆接近目标物体的**软接触引导代价**（连同物体位姿测地线跟踪代价与控制代价），而无需人工编写刚性的接触建立/脱离时刻表。

在每轮 MPC 迭代中，GPU 并发评估并微分大量轨迹候选（如不同初始化种子或扰动序列）：软引导代价与代理几何梯度负责将机械手从分离态拉向物体，柔顺 CQDC 引擎则自动解析精确接触点位置、局部法向与三维摩擦锥内的力分配，从而在滚动时域内实时迭代出物理一致的操作轨迹。

## 5. 实验定位、代表性求解器对照与适用边界

### 5.1 实验基准与吞吐定位

根据 [CQDC-Warp（Ding 等，2026）](https://arxiv.org/abs/2610.21349) 报告的评测数据：

- **GPU 吞吐量**：在单张 NVIDIA RTX 4090 上以 $W=2048$ 个并行世界测试，前向仿真吞吐达到 $2.06\times 10^5$ 世界步/秒，反向梯度计算吞吐达到 $2.25\times 10^5$ 世界步/秒。在单步求解器对比中，结合柔顺接触的无约束批量牛顿求解较 CPU 凸优化求解器（如 Clarabel）及 GPU 对比求解器（如 MOREAU）在迭代次数与批量前向耗时上均表现出明显优势。
- **Allegro 灵巧手手内旋转基准**：在包含 $17$ 种几何物体的基准集上共进行 $17\,408$ 次试验，CQDC-Warp 的接触引导轨迹优化取得 $79.8\%$ 的成功率，高于对照基线 CFree（$73.7\%$）与 IMPACT（$65.2\%$），同时将平均轨迹生成时间分别缩短了 $27.0\times$ 与 $50.2\times$。
- **跨平台验证**：除 Allegro 手外，论文还将同一框架扩展至 LEAP、Shadow 与 Sharpa 等多指灵巧手（并开展了真机轨迹重放），以及利用环境接触的操作、双臂协同和四足、人形机器人的全身接触控制任务。

### 5.2 与 Kamino 及 MuJoCo Warp 的核心特征对照

三类 GPU 刚体/接触仿真系统针对不同物理域与计算目标作出了差异化权衡：

| 对比维度 | CQDC-Warp（2026） | Kamino（2026） | MuJoCo Warp（2025–2026） |
|---|---|---|---|
| 动力学假设 | 准静态（步初速度置零，舍弃高频惯性瞬态） | 全刚体动力学（速度-冲量级，保留完整动量） | 全刚体动力学（广义加速度级，保留完整动量） |
| 坐标与惯性耦合 | 广义坐标，保留完整广义质量矩阵 $M(q)$ 及基座–关节耦合 | 最大坐标，闭环关节与接触以显式约束统一耦合 | 广义（约简）坐标，树状拓扑为主，辅以等式约束 |
| 接触与摩擦模型 | 柔顺位移级凸接触（ $R=\rho I_3$ ），三维圆形对偶摩擦锥投影 | 硬接触非线性互补问题（NCP），De Saxcé 修正摩擦锥 | 柔顺加速度级凸接触（金字塔或椭圆摩擦锥，单侧二次罚） |
| 前向核心求解器 | 无约束严格凸目标上的 GPU 批量牛顿法与 Cholesky 分解 | 近端 ADMM，内层为分块 Cholesky 或无矩阵共轭残差（CR） | GPU 批量牛顿法 / 共轭梯度法（CG）与线搜索 |
| 梯度与可微机制 | 原生可微：收敛点隐式微分（复用因子）+ 共享 soft-argmax 代理几何梯度 | 主要面向高精度前向仿真与强化学习采样，非可微规划专用 | 面向高吞吐前向仿真与强化学习 rollout（如 [5.1 节](../05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)） |
| 典型时间步长 | 较大（准静态步长，适合中短视野轨迹优化） | 较小（毫秒级，需解析闭环冲击与高速接触） | 较小（毫秒级，匹配显式/隐式控制子步） |
| 优势场景 | 低速强摩擦灵巧操作、接触引导批量梯度 MPC | 含复杂闭环传动与硬接触约束的足式/工业机器人高保真仿真 | 大规模并行强化学习训练、动作模仿与策略采样 |

### 5.3 适用条件与局限性

在工程应用与模型选型中，需要明确区分准静态建模假设与数值实现带来的适用边界：

1. **准静态物理假设的失效场景**：由于每步忽略步初速度记忆与高频惯性瞬态，CQDC-Warp **不适用于**以下三类强动态物理过程：
   - **高速撞击与显著弹性回弹**：碰撞恢复系数、冲击波及速度瞬时反转超出准静态平衡描述范围；
   - **自由腾空与抛体/弹道运动**：物体脱离接触后的惯性飞行轨迹（如抛接球、动态跳跃腾空阶段）依赖跨步动量守恒，准静态重置速度会直接抹除惯性滑行；
   - **动量主导的高速甩动操作**：依赖离心力、科里奥利力或高速角动量传递完成的操作任务需回归全动力学模型（如 Kamino 或 MuJoCo Warp）。
2. **凸松弛与柔顺正则引入的几何偏差**：Anitescu 摩擦锥松弛在大位移滑动时会产生微弱法向间隙抬升；柔顺参数 $\rho$ 过大则会在高负载接触中产生不可忽略的物理穿透，需按任务刚度与数值条件数折中标定。
3. **规划初值与长时域依赖**：如 [CQDC-Warp（2026）](https://arxiv.org/abs/2610.21349) 作者所指出的，当前接触引导规划仍明显依赖合理的轨迹初始化与预先指定的预期接触连杆。对于缺乏先验接触引导、需要大量非局部重抓取与复杂模态切换的超长时域操作任务，单一局部梯度 MPC 仍可能受困于局部极小，需要与高层采样规划、接触序列搜索或学习型先验策略结合。

## 6. 习题

1. 设某单自由度机械手关节的等效质量为 $m_a=0.04\ \mathrm{kg}$，位置控制刚度为 $k_p=10\ \mathrm{N/m}$，关节黏性阻尼系数为 $c_d=0.6\ \mathrm{N\cdot s/m}$，准静态时间步长取 $h=0.1\ \mathrm s$。假设步初速度按准静态近似置零，写出计入隐式黏性阻尼项 $c_d\delta q/h$ 后的等效矩阵系数 $Q$ 数值，并检验各项的物理量纲是否一致。
2. 在第 3 节的一维推块模型中，保持 $q_a=0,q_u=1,u=2$ 与机械手刚度 $k_a=1$ 不变，将滑块的有效阻力提高至 $k_u=3$。分别计算：
   （a）硬接触模型下的步末位置 $q_u^+$、接触力 $f$ 与梯度 $\mathrm dq_u^+/\mathrm du$；
   （b）柔顺接触模型（取 $\rho=1/3$）下的接触力 $f_\rho$、步末物理穿透量 $s_\rho$ 与梯度 $\mathrm dq_u^+/\mathrm du$，并利用 $2\times 2$ Hessian 矩阵的隐式微分公式验算梯度。
3. 结合第 2.4 节与第 4.2 节说明：（a）为何在 GPU 上采用隐式微分时，单步反向吞吐量能够接近甚至略高于前向吞吐量；（b）若前向批量牛顿法因迭代上限过小而在残差 $F(\delta q^{(K)})\ne 0$ 处提前截断，直接复用当前点的 Hessian 矩阵进行隐式求导会产生哪两类潜在误差。

<details>
<summary>参考解答</summary>

1. 各项数值与量纲分别为：惯性等效项 $m_a/h^2=0.04/0.01=4\ \mathrm{N/m}$（量纲 $\mathrm{kg/s^2=(kg\cdot m/s^2)/m=N/m}$），阻尼等效项 $c_d/h=0.6/0.1=6\ \mathrm{N/m}$（量纲 $\mathrm{(N\cdot s/m)/s=N/m}$），控制刚度项 $k_p=10\ \mathrm{N/m}$。三项量纲一致，合并得 $Q=4+6+10=20\ \mathrm{N/m}$。
2. （a）硬接触下 $q_a^+=q_u^+$，由 $k_a(q^+-u)+k_u(q^+-1)=0$ 得 $q_u^+=(1\cdot 2+3\cdot 1)/(1+3)=1.25$，接触力 $f=k_u(q_u^+-1)=0.75$，梯度 $\mathrm dq_u^+/\mathrm du=k_a/(k_a+k_u)=0.25$。
   （b）柔顺接触下 $q_a^+=u-f_\rho/k_a$、 $q_u^+=1+f_\rho/k_u$，代入 $s_\rho=q_u^+-q_a^+=-\rho f_\rho$ 得 $f_\rho=(u-1)/(k_a^{-1}+k_u^{-1}+\rho)=1/(1+1/3+1/3)=0.6$，物理穿透量 $s_\rho=-\rho f_\rho=-0.2$（穿透深度 $0.2$）， $q_u^+=1+0.6/3=1.2$，梯度 $\mathrm dq_u^+/\mathrm du=(1/k_u)/(k_a^{-1}+k_u^{-1}+\rho)=0.2$。隐式微分验算：激活分支的对称 Hessian 满足 $(H_\rho)_{11}=k_a+1/\rho=4$、 $(H_\rho)_{22}=k_u+1/\rho=6$、 $(H_\rho)_{12}=(H_\rho)_{21}=-1/\rho=-3$，行列式 $\det H_\rho=4\times 6-(-3)^2=15$；求解 $H_\rho(\mathrm dq^+/\mathrm du)=(k_a,0)^T=(1,0)^T$ 得 $\mathrm dq^+/\mathrm du=(6/15,3/15)^T=(0.4,0.2)^T$，从而 $\mathrm dq_u^+/\mathrm du=0.2$，完全一致。
3. （a）前向单步需执行碰撞检测、多轮牛顿迭代（每轮包含 Hessian 组装、Cholesky 分解与线搜索）及锥投影；反向隐式微分无需迭代，直接复用前向收敛点已完成的 Cholesky 因子，仅做一次三角代换求伴随向量，再并行累加局部雅可比与代理几何梯度，因此反向单步运算量常低于前向。
   （b）其一，隐式函数定理要求求导点满足 $F(\delta q^\ast)=0$，非零残差会导致隐式导数偏离截断迭代映射的真实导数（与 [6.5 节习题 4](../06-research-reports/05-parallel-methods-survey.md) 同理）；其二，若未收敛导致某些接触点尚停留在错误的分离、黏着或滑动分支上，则投影导数 $\mathrm D\Pi_i$ 反映的是错误接触模式的局部曲率，从而引入方向性梯度偏差。

</details>

[目录](../README.md) · [4.3 ComFree-Sim](03-comfree-sim-analytical-contact.md) · [4.5 FLASH](05-flash-parallel-ncp-manipulation.md) · [6.5 并行仿真方法比较](../06-research-reports/05-parallel-methods-survey.md)
