# 1.3 计算力学与离散时间积分基础：变分隐式欧拉、FEM 弹性与广义坐标

> **阅读目标**：打通“物理定律”到“矩阵方程/优化问题”的最后一道桥梁。本篇严格证明为什么现代高精度物理仿真器（IPC、VBD、MuJoCo）都能把**隐式欧拉时间积分重写为极小化一个能量函数**，并讲清**有限元变形梯度 $\mathbf{F}$** 与**约简坐标 vs 最大坐标**的本质分歧。

---

## 1. 动力学方程与为什么显式积分在“高刚度”下必炸？

根据牛顿第二定律（或拉格朗日方程），含质量矩阵 $\mathbf{M}$、外力 $\mathbf{f}_{\text{ext}}$ 与保守内力 $-\nabla \Psi(\mathbf{x})$ 的连续动力学方程为：

$$\mathbf{M}\ddot{\mathbf{x}}(t) = -\nabla \Psi(\mathbf{x}(t)) + \mathbf{f}_{\text{ext}}$$

其中 $\mathbf{x}(t)$ 是位置，$\mathbf{v}(t) = \dot{\mathbf{x}}(t)$ 是速度，$\Psi(\mathbf{x})$ 是总势能（如弹性势能、接触势垒）。

### 1.1 显式欧拉 vs 隐式欧拉的稳定性推导（1D 弹簧模型）
为了彻底理解“刚性（Stiffness）”的数学含义，考虑最简单的 1D 弹簧振子：$m \ddot{x} = -k x$，令固有角频率 $\omega = \sqrt{k/m}$。写成一阶系统：

$$\begin{bmatrix} \dot{x} \\ \dot{v} \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ -\omega^2 & 0 \end{bmatrix} \begin{bmatrix} x \\ v \end{bmatrix}$$

1. **显式欧拉（Explicit Euler）**：用当前时刻 $t_n$ 的力更新下一时刻 $t_{n+1} = t_n + h$：
   $$\begin{bmatrix} x_{n+1} \\ v_{n+1} \end{bmatrix} = \begin{bmatrix} 1 & h \\ -h\omega^2 & 1 \end{bmatrix} \begin{bmatrix} x_n \\ v_n \end{bmatrix} = \mathbf{G}_{\text{exp}} \begin{bmatrix} x_n \\ v_n \end{bmatrix}$$
   求传递矩阵 $\mathbf{G}_{\text{exp}}$ 的特征值：$(1 - \mu)^2 + h^2 \omega^2 = 0 \implies \mu = 1 \pm i h \omega$，其模长为：
   $$|\mu| = \sqrt{1 + h^2 \omega^2} > 1 \quad (\forall h > 0)$$
   **能量每步都在指数级注入！** 哪怕改用辛欧拉（半隐式欧拉），稳定域也是 $h\omega < 2$。对于钢铁或高模量塑料（$E \sim 10^8\text{ Pa}$，网格尺寸 $\Delta l \sim 1\text{ mm}$），$\omega \sim 10^6\text{ rad/s}$，显式时间步长必须小于 $h < 10^{-6}\text{ s}$（每秒跑 100 万步，完全不可行！）。

2. **后向隐式欧拉（Backward Implicit Euler）**：用**未来未知时刻 $t_{n+1}$** 的力来更新：
   $$x_{n+1} = x_n + h v_{n+1}, \qquad v_{n+1} = v_n - h \omega^2 x_{n+1}$$
   写成矩阵形式 $\begin{bmatrix} 1 & -h \\ h\omega^2 & 1 \end{bmatrix} \begin{bmatrix} x_{n+1} \\ v_{n+1} \end{bmatrix} = \begin{bmatrix} x_n \\ v_n \end{bmatrix}$，求逆得传递矩阵 $\mathbf{G}_{\text{imp}} = \frac{1}{1+h^2\omega^2}\begin{bmatrix} 1 & h \\ -h\omega^2 & 1 \end{bmatrix}$。其特征值为：
   $$\mu = \frac{1 \pm i h\omega}{1 + h^2\omega^2} \implies |\mu| = \frac{1}{\sqrt{1 + h^2\omega^2}} < 1 \quad (\forall h > 0,\; \forall \omega > 0)$$
   **无条件稳定（Unconditionally Stable）！** 无论刚度 $k$ 多大、时间步长 $h$ 多大，振幅绝不发散。代价是每一步必须求解一个**非线性方程组**。

#### 🧮 手算小例子 1：硬弹簧（$m=1, k=100, h=0.5$）—— 2 步看清显式爆炸 vs 隐式稳如泰山！
把弹簧拉到 $x_0 = 1.0$ 静止松手（$v_0 = 0$），$\omega^2 = k/m = 100$：
- **显式欧拉**（$x_{n+1} = x_n + 0.5 v_n,\; v_{n+1} = v_n - 50 x_n$）：
  - 第 1 步：$x_1 = 1.0,\; v_1 = -50$；
  - 第 2 步：$x_2 = 1.0 + 0.5(-50) = \mathbf{-24.0},\; v_2 = -50 - 50(1.0) = \mathbf{-100}$；
  - 第 3 步：$x_3 = -24 + 0.5(-100) = \mathbf{-74.0}$……**瞬间炸出宇宙！**
- **隐式欧拉**（$x_{n+1} = \frac{x_n + h v_n}{1 + h^2\omega^2},\; v_{n+1} = \frac{v_n - h\omega^2 x_n}{1 + h^2\omega^2}$，分母 $1 + 0.25\times 100 = 26$）：
  - 第 1 步：$x_1 = \frac{1}{26} \approx \mathbf{+0.0385},\; v_1 = \frac{-50}{26} \approx \mathbf{-1.923}$；
  - 第 2 步：$x_2 = \frac{0.0385 + 0.5(-1.923)}{26} \approx \mathbf{-0.0355}$——**平滑回到平衡位置，丝毫不炸！**

---

## 2. 核心定理：隐式欧拉的优化变分等价形式（Incremental Potential）

回到一般多维系统，后向隐式欧拉离散格式为：

$$\begin{cases}
\mathbf{x}^{n+1} = \mathbf{x}^n + h \mathbf{v}^{n+1} \\
\mathbf{M}(\mathbf{v}^{n+1} - \mathbf{v}^n) = h\big(-\nabla \Psi(\mathbf{x}^{n+1}) + \mathbf{f}_{\text{ext}}\big)
\end{cases}$$

**逐步代数改写**：
1. 由第一式解出 $\mathbf{v}^{n+1} = \frac{1}{h}(\mathbf{x}^{n+1} - \mathbf{x}^n)$，代入第二式并两边同乘 $h$：
   $$\mathbf{M}(\mathbf{x}^{n+1} - \mathbf{x}^n - h\mathbf{v}^n) + h^2 \nabla \Psi(\mathbf{x}^{n+1}) - h^2 \mathbf{f}_{\text{ext}} = \mathbf{0}$$
2. 定义**无内力预测位置（惯性自由落体目标点）**：
   $$\hat{\mathbf{x}} := \mathbf{x}^n + h \mathbf{v}^n + h^2 \mathbf{M}^{-1}\mathbf{f}_{\text{ext}}$$
3. 代回上式，立刻得到极其对称的非线性方程：
   $$\mathbf{M}(\mathbf{x}^{n+1} - \hat{\mathbf{x}}) + h^2 \nabla \Psi(\mathbf{x}^{n+1}) = \mathbf{0}$$
4. 观察左端——它恰好是下面这个标量函数关于 $\mathbf{x}$ 的**精确梯度 $\nabla E(\mathbf{x})$**！

$$E(\mathbf{x}) := \underbrace{\frac{1}{2}(\mathbf{x} - \hat{\mathbf{x}})^\top \mathbf{M} (\mathbf{x} - \hat{\mathbf{x}})}_{\text{惯性势能（抵抗偏离预测轨迹）}} + \underbrace{h^2 \Psi(\mathbf{x})}_{\text{弹性 + 接触势能}}$$

**里程碑结论（Optimization Time Integration, Gast et al. 2015; IPC, Li et al. 2020）**：
> 隐式欧拉求根方程 $\nabla E(\mathbf{x}^{n+1}) = \mathbf{0}$ 严格等价于**极小化增量势（Incremental Potential）**：
> $$\mathbf{x}^{n+1} = \arg\min_{\mathbf{x}} E(\mathbf{x})$$
> 这就是为什么我们可以直接把 **Projected Newton + 回溯线搜索 + CCD 无穿透截断** 套在物理时间步上，并在每一步用牛顿法求解线性系统：
> $$\Big(\mathbf{M} + h^2 \nabla^2 \Psi(\mathbf{x}_k)\Big)\mathbf{d}_k = -\nabla E(\mathbf{x}_k)$$
> 此时系统矩阵 $\mathbf{A} = \mathbf{M} + h^2 \mathbf{K}$：当物体刚度 $E_{\text{Young}}$ 很大时，$h^2 \mathbf{K}$ 的特征值跨度高达 $10^5\text{–}10^8$，直接决定了条件数 $\kappa(\mathbf{A})$ 的大小！

---

## 3. 连续介质与有限元（FEM）弹性基础

如何为一块三维软体橡胶或一块二维布料写出具体的弹性势能 $\Psi(\mathbf{x})$？答案是**有限元法（Finite Element Method, FEM）**。

### 3.1 变形梯度（Deformation Gradient）$\mathbf{F}$
将三维连续体离散为大量四面体单元（布料则为三角形单元）。以单个四面体为例，记 4 个顶点在初始无应力状态（材料空间）的坐标为 $\mathbf{X}_0, \mathbf{X}_1, \mathbf{X}_2, \mathbf{X}_3 \in \mathbb{R}^3$，在当前变形状态（世界空间）的坐标为 $\mathbf{x}_0, \mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3 \in \mathbb{R}^3$。

假设单元内部形变是线性仿射映射 $\mathbf{x}(\mathbf{X}) = \mathbf{F}\mathbf{X} + \mathbf{t}$，分别用 $\mathbf{X}_1-\mathbf{X}_0, \mathbf{X}_2-\mathbf{X}_0, \mathbf{X}_3-\mathbf{X}_0$ 构造 $3\times 3$ 边矩阵：

$$\mathbf{D}_m = [\mathbf{X}_1 - \mathbf{X}_0,\; \mathbf{X}_2 - \mathbf{X}_0,\; \mathbf{X}_3 - \mathbf{X}_0], \qquad \mathbf{D}_s = [\mathbf{x}_1 - \mathbf{x}_0,\; \mathbf{x}_2 - \mathbf{x}_0,\; \mathbf{x}_3 - \mathbf{x}_0]$$

由于 $\mathbf{x}_i - \mathbf{x}_0 = \mathbf{F}(\mathbf{X}_i - \mathbf{X}_0)$，立得线性四面体内的恒定**变形梯度矩阵**：

$$\mathbf{F} = \mathbf{D}_s \mathbf{D}_m^{-1} \in \mathbb{R}^{3\times 3}$$

*(其中 $\mathbf{D}_m^{-1}$ 仅依赖初始网格，仿真开始前预计算一次即可！注意 $\mathbf{F}$ 是顶点位置 $\mathbf{x}$ 的**纯线性函数**。)*

**$\mathbf{F}$ 的几何与物理含义**：
- $\mathbf{F} = \mathbf{I}$：无变形；
- $\mathbf{F} = \mathbf{R} \in SO(3)$（旋转矩阵）：纯刚体旋转，弹性势能**必须严格为 0**（客观性/旋转不变性）；
- $J = \det(\mathbf{F})$：体积变化比！$J = 1$ 保体积，$J \le 0$ 表示四面体被压扁甚至**翻转（Inversion）**——物理上绝对不允许！

#### 🧮 手算小例子 2：用 2D 直角三角形秒懂变形梯度 $\mathbf{F}$ 与 $\det(\mathbf{F})$！
取初始三角形三顶点 $\mathbf{X}_0=(0,0),\; \mathbf{X}_1=(1,0),\; \mathbf{X}_2=(0,1)$，于是初始边矩阵是单位阵 $\mathbf{D}_m = \mathbf{I}_2$，变形梯度直接就是当前边矩阵 $\mathbf{F} = \mathbf{D}_s$！
- **情况 A（刚体逆时针旋转 $90^\circ$）**：新边为 $(0,1)$ 与 $(-1,0) \implies \mathbf{F} = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$。检验 $\mathbf{F}^\top \mathbf{F} = \mathbf{I}_2$、$J = \det(\mathbf{F}) = +1 \implies$ 弹性势能严格等于 $0$！
- **情况 B（水平拉长 2 倍）**：$\mathbf{F} = \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix} \implies I_1 = \|\mathbf{F}\|_F^2 = 5 > 2,\; J = +2$（面积变 2 倍，产生弹性回拉力）。
- **情况 C（顶点 1 翻转穿过对边跑到 $(-1, 0)$）**：$\mathbf{F} = \begin{bmatrix} -1 & 0 \\ 0 & 1 \end{bmatrix} \implies J = \det(\mathbf{F}) = \mathbf{-1 < 0}$！**三角形里外翻面了！** 这就是为什么 Stable Neo-Hookean 要用 $J-1$ 项、IPC 要用对数屏障强力阻止 $J \le 0$ 翻转。

### 3.2 应变不变量与常用本构势能
为了满足旋转不变性（$\Psi(\mathbf{R}\mathbf{F}) = \Psi(\mathbf{F})$），能量密度 $\psi(\mathbf{F})$ 只能依赖右柯西-格林变形张量 $\mathbf{C} = \mathbf{F}^\top \mathbf{F}$ 的不变量：
- $I_1 = \operatorname{tr}(\mathbf{C}) = \|\mathbf{F}\|_F^2$（总拉伸量度）；
- $I_3 = \det(\mathbf{C}) = J^2$，通常直接用 $J = \det(\mathbf{F})$（体积量度）；
- **各向异性第五不变量** $I_5(\mathbf{F}, \mathbf{n}) = \mathbf{n}^\top \mathbf{F}^\top \mathbf{F} \mathbf{n} = \|\mathbf{F}\mathbf{n}\|_2^2$：恰好是沿特定材料方向 $\mathbf{n}$（如布料经纬线）的**拉伸比平方**！（这是 Stiff-GIPC 三次应变限制能量的数学基础！）

**Stable Neo-Hookean（体积软体，Smith et al. 2018）**：
$$\psi_{\text{SNH}}(\mathbf{F}) = \frac{\mu}{2}(I_1 - 3) - \mu(J - 1) + \frac{\lambda}{2}(J - 1)^2$$
其中拉梅常数 $\mu, \lambda$ 由杨氏模量 $E$ 和泊松比 $\nu$ 唯一确定：$\mu = \frac{E}{2(1+\nu)},\; \lambda = \frac{E\nu}{(1+\nu)(1-2\nu)}$。对所有四面体体积求和即得总弹性势 $\Psi(\mathbf{x}) = \sum_e V_e \psi(\mathbf{F}_e(\mathbf{x}))$。

---

## 4. 多刚体系统的两种坐标体系：约简坐标 vs 最大坐标

在方向 B（Kamino）与方向 C（MuJoCo Warp / InstantMimic）中，面对由几十上百个刚体通过关节连成的机器人，力学建模分成了两大流派：

### 4.1 约简/广义坐标（Reduced / Generalized Coordinates）
- **思想**：只保留**独立关节自由度** $\mathbf{q} \in \mathbb{R}^{n_v}$（例如 Unitree G1 人形机器人：6 个浮基位姿 + 29 个关节角 = 仅 $n_v = 35$ 维！）。
- **动力学方程**（由拉格朗日方程推出）：
  $$\mathbf{M}(\mathbf{q})\ddot{\mathbf{q}} + \mathbf{c}(\mathbf{q}, \dot{\mathbf{q}}) = \boldsymbol{\tau} + \mathbf{J}_c(\mathbf{q})^\top \boldsymbol{\lambda}_c$$
  其中 $\mathbf{M}(\mathbf{q}) \in \mathbb{R}^{n_v \times n_v}$ 是随姿态变化的稠密（或树状稀疏）广义惯量矩阵，$\mathbf{c}$ 是科氏力/离心力/重力项。
- **优势**：维度极小（35 维），树状结构的关节约束**自动精确满足（零脱臼漂移）**，且依托 Featherstone 的树状 $O(n_v)$ 稀疏 $LDL^\top$ 算法（MuJoCo Warp / InstantMimic）速度极快。
- **致命短板**：一旦机器人包含**闭环运动链（Closed Kinematic Loops）**（如四连杆腿部驱动、并联机械手），各关节角不再独立，必须人为“剪断”闭环并额外附加软等式约束，导致过约束病态、模型偏置与漂移。

### 4.2 最大坐标（Maximal Coordinates）
- **思想**：不管有多少关节，让每个刚体 $i \in \{1,\dots,n_b\}$ 各自独立拥有完整的三维位姿 $\mathbf{q}_i = (\mathbf{r}_i, \mathfrak{q}_i) \in \mathbb{R}^3 \times S^3$ 与 6D 空间旋量速度 $\mathbf{u}_i = (\mathbf{v}_i, \boldsymbol{\omega}_i) \in \mathbb{R}^6$（关于旋转矩阵 $\mathbf{R}_i$、四元数 $\mathfrak{q}_i$、世界系惯量 $\mathbf{R}_i \mathbf{I}_i^b \mathbf{R}_i^\top$ 以及雅可比 $\mathbf{J}_b$ 的完整手推过程，详见专门的独立基础篇 [1.5 三维刚体运动学与约束雅可比手推实战](05-3d-rotations-rigid-body-and-jacobians.md)！）。
- **质量矩阵**：极其简单！永远是 $6\times 6$ 的**块对角矩阵**（求逆只需对每个 $3\times 3$ 惯量张量单独求逆，复杂度严格 $O(n_b)$）：
  $$\mathbf{M} = \operatorname{diag}(\mathbf{M}_1, \dots, \mathbf{M}_{n_b}), \qquad \mathbf{M}_i = \begin{bmatrix} m_i \mathbf{I}_3 & \mathbf{0} \\ \mathbf{0} & \mathbf{R}_i \mathbf{I}_i^b \mathbf{R}_i^\top \end{bmatrix}$$
- **所有关节与闭环完全统一**：每个关节写为代数双边约束 $\mathbf{f}(\mathbf{q}) = \mathbf{0}$，其速度级形式为 $\mathbf{J}_b(\mathbf{q})\mathbf{u} = \mathbf{0}$。**闭环约束与普通串联关节在方程里长得一模一样，零特殊处理！**
- **代价**：系统维数上升（如 DR Legs 有 31 刚体 $\implies 186$ 速度维、$228$ 双边约束维），且因为关节由代数约束维持，时间离散必须使用高精度稳定化格式（如 Baumgarte 稳定化 + Moreau-Jean 中点积分）并通过精确求解器消除闭环漂移——这正是 **Kamino（方向 B）** 及其创新优化 **SRA-MP-NCP** 的主战场！

| 维度 | 约简坐标（MuJoCo Warp / InstantMimic） | 最大坐标（Kamino / Newton） |
| :--- | :--- | :--- |
| 坐标维度 | 极小（仅独立关节，如 G1 为 35） | 较大（$6 \times n_b$ + 所有双边约束） |
| 质量矩阵 $\mathbf{M}$ | 姿态相关树状稠密，需树状 $LDL^\top$ | **恒为 $6\times 6$ 块对角，求逆 $O(n_b)$** |
| 树状机构效率 | **极高（主导 RL 树状人形）** | 较低（需解双边约束） |
| 闭环/并联/过约束机构 | 弱（需剪断加软约束，易漂移） | **原生精确统一，零模型偏置** |

---

## ✅ 本章自检清单
1. 为什么在 1D 弹簧模型中，显式欧拉无论步长多小都会向系统注入能量，而隐式欧拉对任意刚度和步长都满足 $|\mu| < 1$？
2. 请从后向隐式欧拉出发，亲手写出惯性预测点 $\hat{\mathbf{x}}$ 并验证 $\nabla E(\mathbf{x}) = \mathbf{0}$ 等价于隐式欧拉方程。
3. 为什么在有 6 个嵌套四连杆闭环的双足机器人（DR Legs）上，最大坐标比约简坐标更有优势？代价是什么？

> **下一篇**：[1.4 GPU 硬件微架构、Roofline 与 CUDA Graph](04-gpu-architecture-and-roofline.md)
