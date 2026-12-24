# 1.2 数值优化与约束 KKT 理论：牛顿法、拉格朗日对偶与凸集投影

> **阅读目标**：物理仿真的现代范式早已从“列微分方程积分”演变为“每时间步求解一个（带约束的）优化问题”。本篇从零推导梯度、Hessian、**牛顿法的二次收敛定理**、**拉格朗日乘子与 KKT 条件**，以及接触求解器最常用的**欧氏投影算子与变分不等式（VI）**。

---

## 1. 无约束优化、梯度与 Hessian 矩阵

设目标函数 $f: \mathbb{R}^n \to \mathbb{R}$ 二阶连续可微（$C^2$）。在当前点 $\mathbf{x}_k$ 附近施加微小位移 $\mathbf{d} \in \mathbb{R}^n$，做二阶泰勒展开：

$$f(\mathbf{x}_k + \mathbf{d}) = f(\mathbf{x}_k) + \nabla f(\mathbf{x}_k)^\top \mathbf{d} + \frac{1}{2}\mathbf{d}^\top \nabla^2 f(\mathbf{x}_k)\,\mathbf{d} + o(\|\mathbf{d}\|^2)$$

其中：
- **梯度（Gradient）** $\mathbf{g}_k = \nabla f(\mathbf{x}_k) \in \mathbb{R}^n$，第 $i$ 个分量为 $\frac{\partial f}{\partial x_i}$，指向函数上升最快的方向（物理上 $-\nabla E(\mathbf{x})$ 就是广义力！）；
- **Hessian 矩阵** $\mathbf{H}_k = \nabla^2 f(\mathbf{x}_k) \in \mathbb{R}^{n\times n}$，第 $(i,j)$ 个元素为 $\frac{\partial^2 f}{\partial x_i \partial x_j}$。只要 $f \in C^2$，混合偏导次序可交换，因此 **$\mathbf{H}_k$ 必然对称**（物理上对应切线刚度矩阵）。

### 一阶与二阶极小值条件
若 $\mathbf{x}^*$ 是局部极小值点：
- **一阶必要条件**：$\nabla f(\mathbf{x}^*) = \mathbf{0}$（受力平衡）；
- **二阶必要条件**：$\nabla^2 f(\mathbf{x}^*) \succeq \mathbf{0}$（局部不向下凹）；
- **二阶充分条件**：若 $\nabla f(\mathbf{x}^*) = \mathbf{0}$ 且 $\nabla^2 f(\mathbf{x}^*) \succ \mathbf{0}$，则 $\mathbf{x}^*$ 必为严格局部极小值点；若 $f$ 全局凸（处处 $\nabla^2 f \succeq \mathbf{0}$），任何驻点都是全局极小值点。

---

## 2. 牛顿法、阻尼线搜索与局部二次收敛证明

### 2.1 牛顿方向是怎么推出来的？
直接对二阶泰勒展开的二次代理模型 $q_k(\mathbf{d}) = f(\mathbf{x}_k) + \mathbf{g}_k^\top \mathbf{d} + \frac{1}{2}\mathbf{d}^\top \mathbf{H}_k \mathbf{d}$ 关于 $\mathbf{d}$ 求导并令其为 $\mathbf{0}$：

$$\nabla_{\mathbf{d}} q_k(\mathbf{d}) = \mathbf{g}_k + \mathbf{H}_k \mathbf{d} = \mathbf{0} \implies \mathbf{H}_k \mathbf{d}_k = -\mathbf{g}_k$$

这就是物理仿真中最核心的**牛顿线性系统**！

### 2.2 为什么必须做“SPD 投影”与“线搜索”？（Projected Newton）
在非线性弹性大变形（如 Neo-Hookean 四面体发生剧烈挤压翻转）或 IPC 接触势垒中，精确的 $\mathbf{H}_k$ 可能出现**负特征值**（不定矩阵）。此时求解 $\mathbf{H}_k \mathbf{d}_k = -\mathbf{g}_k$ 得到的方向甚至可能让能量**上升**！

**保证方向下降的充要判据**：要使 $\mathbf{d}_k$ 是下降方向，需满足方向导数 $\mathbf{g}_k^\top \mathbf{d}_k < 0$。若我们用某个对称正定矩阵 $\mathbf{P}_k \succ \mathbf{0}$ 替换 $\mathbf{H}_k$（例如将 $\mathbf{H}_k$ 逐单元做特征分解，把负特征值截断为 0，得到 $\mathbf{P}_k = \mathbf{Q}\max(\boldsymbol{\Lambda}, 0)\mathbf{Q}^\top$，称为 **Projected Newton**），则：

$$\mathbf{g}_k^\top \mathbf{d}_k = -\mathbf{g}_k^\top \mathbf{P}_k^{-1} \mathbf{g}_k < 0 \quad (\forall \mathbf{g}_k \ne \mathbf{0})$$

因为 $\mathbf{P}_k \succ \mathbf{0} \implies \mathbf{P}_k^{-1} \succ \mathbf{0}$，这**数学上绝对保证了 $\mathbf{d}_k$ 是严格下降方向**！

再配合 **Armijo 回溯线搜索（Backtracking Line Search）**：从 $\alpha = 1$（或在 IPC 中从 CCD 无穿透最大步长 $\alpha_{\max}$）开始，不断令 $\alpha \leftarrow 0.5\alpha$ 直到满足能量充分下降条件：

$$f(\mathbf{x}_k + \alpha \mathbf{d}_k) \le f(\mathbf{x}_k) + c_1 \alpha \mathbf{g}_k^\top \mathbf{d}_k \qquad (c_1 \in (0, 1), \text{ 典型取 } 10^{-4})$$

这就保证了全局单调降能、绝不爆炸。

### 2.3 牛顿法局部二次收敛性证明（为什么 MuJoCo/IPC 都爱牛顿法？）
**定理**：设 $\nabla f(\mathbf{x}^*) = \mathbf{0}$，$\mathbf{H}(\mathbf{x}^*) \succ \mathbf{0}$，且 $\mathbf{H}(\mathbf{x})$ 在 $\mathbf{x}^*$ 邻域满足 $L$-Lipschitz 连续（$\|\mathbf{H}(\mathbf{x}) - \mathbf{H}(\mathbf{y})\| \le L\|\mathbf{x}-\mathbf{y}\|$）。当 $\mathbf{x}_k$ 足够接近 $\mathbf{x}^*$ 时，纯牛顿迭代 $\mathbf{x}_{k+1} = \mathbf{x}_k - \mathbf{H}(\mathbf{x}_k)^{-1}\nabla f(\mathbf{x}_k)$ 满足**二次收敛**：

$$\|\mathbf{x}_{k+1} - \mathbf{x}^*\| \le C \|\mathbf{x}_k - \mathbf{x}^*\|^2$$

**逐步证明**：
1. 令误差 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^*$，代入牛顿更新公式并利用 $\nabla f(\mathbf{x}^*) = \mathbf{0}$：
   $$\mathbf{e}_{k+1} = \mathbf{e}_k - \mathbf{H}(\mathbf{x}_k)^{-1}\big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^*)\big) = \mathbf{H}(\mathbf{x}_k)^{-1}\Big(\mathbf{H}(\mathbf{x}_k)\mathbf{e}_k - \big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^*)\big)\Big)$$
2. 由微积分基本定理（路径积分表示梯度差）：
   $$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^*) = \int_0^1 \mathbf{H}(\mathbf{x}^* + t \mathbf{e}_k)\,\mathbf{e}_k \, dt$$
3. 代回上式，合并进同一个积分内：
   $$\mathbf{e}_{k+1} = \mathbf{H}(\mathbf{x}_k)^{-1} \int_0^1 \Big(\mathbf{H}(\mathbf{x}_k) - \mathbf{H}(\mathbf{x}^* + t\mathbf{e}_k)\Big)\mathbf{e}_k \, dt$$
4. 两边取范数并利用 Hessian 的 $L$-Lipschitz 条件（注意 $\|\mathbf{x}_k - (\mathbf{x}^* + t\mathbf{e}_k)\| = (1-t)\|\mathbf{e}_k\|$）：
   $$\|\mathbf{e}_{k+1}\| \le \|\mathbf{H}(\mathbf{x}_k)^{-1}\| \int_0^1 L(1-t)\|\mathbf{e}_k\| \cdot \|\mathbf{e}_k\|\,dt = \frac{L}{2}\|\mathbf{H}(\mathbf{x}_k)^{-1}\| \|\mathbf{e}_k\|^2$$
5. 在 $\mathbf{x}^*$ 邻域内 $\|\mathbf{H}(\mathbf{x}_k)^{-1}\| \le 2\|\mathbf{H}(\mathbf{x}^*)^{-1}\|$ 有界，令 $C = L\|\mathbf{H}(\mathbf{x}^*)^{-1}\|$，证毕！

> **直觉震撼**：如果误差为 $10^{-1}$，二次收敛只需 **4 步**就会变成 $10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$（有效数字每步翻倍！）。这就是为什么 MuJoCo Warp 的牛顿求解器在 Unitree G1 上中位数只需 **3 步迭代**！
> 同时注意第 1 步推导的副产品：在距离解还远（$\|\mathbf{e}_k\|$ 很大）的早期牛顿步，精确求解 $\mathbf{H}_k \mathbf{d}_k = -\mathbf{g}_k$ 到 $10^{-6}$ 完全是浪费！只需让内层线性残差满足 $\|\mathbf{H}_k \mathbf{d}_k + \mathbf{g}_k\| \le \eta_k \|\mathbf{g}_k\|$（即 **Inexact Newton / Eisenstat-Walker 准则**，要求 $\eta_k = O(\|\mathbf{g}_k\|)$ 即可保持二次收敛！），这就是我们方向 A 中 **接触拓扑感知 Eisenstat-Walker** 省下 50% 以上迭代的理论根基。

---

## 3. 带约束优化：拉格朗日乘子与 KKT 条件完整推导

物理仿真中最常见的约束有两类：
- **等式约束（双边约束，如铰链关节、闭环连杆）**：$h_i(\mathbf{x}) = 0,\; i=1,\dots,m$；
- **不等式约束（单边约束，如不穿透 $g(\mathbf{x}) \ge 0$、关节限位）**：$c_j(\mathbf{x}) \le 0,\; j=1,\dots,p$。

考虑一般约束优化问题：

$$\min_{\mathbf{x} \in \mathbb{R}^n} f(\mathbf{x}) \qquad \text{s.t.} \quad \mathbf{h}(\mathbf{x}) = \mathbf{0}, \quad \mathbf{c}(\mathbf{x}) \le \mathbf{0}$$

### 3.1 构造拉格朗日函数（Lagrangian）
引入等式乘子 $\boldsymbol{\nu} \in \mathbb{R}^m$（无符号限制）与不等式乘子 $\boldsymbol{\lambda} \in \mathbb{R}_+^p$（**必须满足 $\boldsymbol{\lambda} \ge \mathbf{0}$**），定义拉格朗日函数：

$$\mathcal{L}(\mathbf{x}, \boldsymbol{\nu}, \boldsymbol{\lambda}) = f(\mathbf{x}) + \boldsymbol{\nu}^\top \mathbf{h}(\mathbf{x}) + \boldsymbol{\lambda}^\top \mathbf{c}(\mathbf{x})$$

**为什么要限制 $\boldsymbol{\lambda} \ge \mathbf{0}$？**
思考其极小极大博弈解释（Min-Max Game）：

$$\max_{\boldsymbol{\nu},\; \boldsymbol{\lambda} \ge \mathbf{0}} \mathcal{L}(\mathbf{x}, \boldsymbol{\nu}, \boldsymbol{\lambda}) = \begin{cases} f(\mathbf{x}), & \text{若 } \mathbf{h}(\mathbf{x})=\mathbf{0} \text{ 且 } \mathbf{c}(\mathbf{x}) \le \mathbf{0} \\ +\infty, & \text{只要违背任意一条约束!} \end{cases}$$

检验一下：
- 如果某条等式约束 $h_i(\mathbf{x}) \ne 0$，对手可以把 $\nu_i$ 推向 $\pm \infty$ 使 $\nu_i h_i \to +\infty$；
- 如果某条不等式约束被违背，即 $c_j(\mathbf{x}) > 0$，对手可以把 $\lambda_j \to +\infty$ 使 $\lambda_j c_j \to +\infty$；
- 如果约束严格满足，$c_j(\mathbf{x}) < 0$，因为 $\lambda_j \ge 0$，对手最大化 $\lambda_j c_j$ 的唯一最优选择就是取 $\lambda_j = 0$（**互补松弛性的本源！**）。

因此原约束优化问题**精确等价于**：

$$\min_{\mathbf{x}} \max_{\boldsymbol{\nu},\; \boldsymbol{\lambda} \ge \mathbf{0}} \mathcal{L}(\mathbf{x}, \boldsymbol{\nu}, \boldsymbol{\lambda})$$

### 3.2 KKT（Karush-Kuhn-Tucker）最优性条件
在满足约束规范（如 LICQ 或 Slater 条件）时，最优解 $(\mathbf{x}^*, \boldsymbol{\nu}^*, \boldsymbol{\lambda}^*)$ 必然满足四组 **KKT 条件**：

1. **平稳性（Stationarity，受力平衡）**：
   $$\nabla_{\mathbf{x}} \mathcal{L}(\mathbf{x}^*, \boldsymbol{\nu}^*, \boldsymbol{\lambda}^*) = \nabla f(\mathbf{x}^*) + \mathbf{J}_h(\mathbf{x}^*)^\top \boldsymbol{\nu}^* + \mathbf{J}_c(\mathbf{x}^*)^\top \boldsymbol{\lambda}^* = \mathbf{0}$$
   *(物理翻译：外力 + 关节双边约束力 $\mathbf{J}_h^\top \boldsymbol{\nu}^*$ + 接触推力 $\mathbf{J}_c^\top \boldsymbol{\lambda}^* = \mathbf{0}$！)*
2. **原始可行性（Primal Feasibility，不穿模不脱臼）**：
   $$\mathbf{h}(\mathbf{x}^*) = \mathbf{0}, \qquad \mathbf{c}(\mathbf{x}^*) \le \mathbf{0}$$
3. **对偶可行性（Dual Feasibility，接触只能推不能吸）**：
   $$\boldsymbol{\lambda}^* \ge \mathbf{0}$$
4. **互补松弛性（Complementary Slackness，分开时接触力必为零）**：
   $$\lambda_j^* \, c_j(\mathbf{x}^*) = 0, \qquad \forall j = 1, \dots, p$$

常将后三条简写为互补记号：$\mathbf{0} \le \boldsymbol{\lambda}^* \perp (-\mathbf{c}(\mathbf{x}^*)) \ge \mathbf{0}$。

> **为什么物理仿真中的拉格朗日乘子就是“约束反力”？**
> 当两个物体未接触（间隙 $g = -c > 0$），互补松弛强制接触力 $\lambda = 0$；当接触发生（$g = 0$），才允许产生非负推力 $\lambda \ge 0$；一旦物体要分离，推力不能为负（不能粘连）。**KKT 条件和 Signorini 刚体接触定律在数学上是完全同构的！**

---

## 4. 凸集欧氏投影、法锥与变分不等式（VI）

当约束是一个一般的**闭凸集** $\mathcal{K} \subset \mathbb{R}^n$（例如非负象限 $\mathbb{R}_+^n$，或者 3D 库仑摩擦圆锥 $\mathcal{K}_\mu = \{(\mathbf{t}, n) \in \mathbb{R}^3 : \|\mathbf{t}\|_2 \le \mu n\}$）时，考虑问题：

$$\min_{\mathbf{x} \in \mathcal{K}} f(\mathbf{x})$$

### 4.1 变分不等式（Variational Inequality, VI）
设 $f$ 可微且 $\mathcal{K}$ 是闭凸集。如果 $\mathbf{x}^* \in \mathcal{K}$ 是极小值点，那么沿任何指向集合内部的可行方向 $\mathbf{y} - \mathbf{x}^*$（$\forall \mathbf{y} \in \mathcal{K}$），函数都不可能再下降，即方向导数必非负：

$$\nabla f(\mathbf{x}^*)^\top (\mathbf{y} - \mathbf{x}^*) \ge 0, \qquad \forall \mathbf{y} \in \mathcal{K}$$

用几何语言来说，负梯度 $-\nabla f(\mathbf{x}^*)$ 必须指向集合 $\mathcal{K}$ 在 $\mathbf{x}^*$ 处的**外法锥（Normal Cone）** $N_{\mathcal{K}}(\mathbf{x}^*)$：

$$-\nabla f(\mathbf{x}^*) \in N_{\mathcal{K}}(\mathbf{x}^*) := \{\mathbf{w} : \mathbf{w}^\top (\mathbf{y} - \mathbf{x}^*) \le 0,\; \forall \mathbf{y} \in \mathcal{K}\}$$

### 4.2 欧氏投影算子 $\Pi_{\mathcal{K}}$ 与不动点等价定理（极其常用！）
定义点 $\mathbf{z} \in \mathbb{R}^n$ 到闭凸集 $\mathcal{K}$ 的**欧氏投影（Euclidean Projection）**：

$$\Pi_{\mathcal{K}}(\mathbf{z}) := \arg\min_{\mathbf{u} \in \mathcal{K}} \frac{1}{2}\|\mathbf{u} - \mathbf{z}\|_2^2$$

因为目标函数 $g(\mathbf{u}) = \frac{1}{2}\|\mathbf{u} - \mathbf{z}\|_2^2$ 的梯度是 $\nabla g(\mathbf{u}) = \mathbf{u} - \mathbf{z}$，套用上一节的变分不等式，投影点 $\mathbf{p} = \Pi_{\mathcal{K}}(\mathbf{z})$ 唯一由下式刻画（**投影钝角定理**）：

$$(\mathbf{p} - \mathbf{z})^\top (\mathbf{y} - \mathbf{p}) \ge 0, \qquad \forall \mathbf{y} \in \mathcal{K}$$

**重要推论（VI 与投影不动点的严格等价性）**：
对任意步长 $\alpha > 0$，把 $\mathbf{z} = \mathbf{x}^* - \alpha \nabla f(\mathbf{x}^*)$ 代入投影钝角定理：

$$\mathbf{x}^* = \Pi_{\mathcal{K}}\big(\mathbf{x}^* - \alpha \nabla f(\mathbf{x}^*)\big) \iff \big(\mathbf{x}^* - (\mathbf{x}^* - \alpha \nabla f(\mathbf{x}^*))\big)^\top (\mathbf{y} - \mathbf{x}^*) \ge 0 \iff \nabla f(\mathbf{x}^*)^\top (\mathbf{y} - \mathbf{x}^*) \ge 0$$

**这行公式贯穿了整个方向 B！**
1. 它给出了衡量摩擦接触 NCP 精确残差的**自然映射残差（Natural Residual）**：
   $$r_{\text{nat}}(\boldsymbol{\lambda}) = \left\|\boldsymbol{\lambda} - \Pi_{\mathcal{K}}\big(\boldsymbol{\lambda} - \hat{\mathbf{v}}(\boldsymbol{\lambda})\big)\right\|_\infty$$
   当且仅当 $r_{\text{nat}}(\boldsymbol{\lambda}) = 0$ 时，$\boldsymbol{\lambda}$ 是精确解！我们在所有方向 B 实验表格中的 `NCP Med`、`Contact Error` 正是用这个**完全不依赖求解器内部缩放的精确 FP64 指标**评测的。
2. 它告诉我们：只要把投影步写进迭代（如 PGS、PADMM、Anderson 加速），就在直接逼近这个精确不动点方程。

---

## ✅ 本章自检清单
1. 在 Projected Newton 中，为什么把非正定 Hessian $\mathbf{H}_k$ 替换为 SPD 近似 $\mathbf{P}_k \succ \mathbf{0}$ 就能保证搜索方向必然降能？
2. 根据牛顿法局部二次收敛的证明，为什么在前期远离解时没必要把线性方程解到 $10^{-6}$？
3. 请用 3 句话说明 KKT 条件的四条方程分别对应刚体接触的哪四条物理规律。

> **下一篇**：[1.3 计算力学与离散时间积分基础](03-computational-mechanics-basics.md)
