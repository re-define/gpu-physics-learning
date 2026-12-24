# 2.3 摩擦接触力学：Signorini-Coulomb、De Saxcé 双势、Delassus 矩阵与 Proximal-ADMM

> **阅读目标**：刚体摩擦接触是计算力学里最微妙的非线性非光滑问题之一。本篇从物理公理出发，一步步推导：**为什么经典库仑摩擦是非关联的（直接凸优化会产生“滑动时自动向上漂浮”的虚假物理！）**；**De Saxcé 双势修正算子 $\boldsymbol{\Gamma}$ 如何精准修复这一悖论**；**Schur 补如何导出 Delassus 矩阵 $\mathbf{D}$**；**三维库仑摩擦锥欧氏投影 $\Pi_{\mathcal{K}_\mu}$ 的完整 KKT 闭式推导**；以及 **Proximal-ADMM（PADMM）** 为什么能在闭环奇异系统上稳健求解且零偏差。

---

## 1. Signorini 单边接触与三维库仑摩擦定律

考虑第 $k$ 个接触点，建立局部正交坐标系：两个切向轴 $(\mathbf{t}_1, \mathbf{t}_2)$ 与一个由支撑面指向物体的法向轴 $\mathbf{n}$。记该接触点处的相对接触速度为 $\mathbf{v}_k = (v_{t1}, v_{t2}, v_n)^\top = (\mathbf{v}_t, v_n)^\top \in \mathbb{R}^3$，接触冲量（力×时间步）为 $\boldsymbol{\lambda}_k = (\lambda_{t1}, \lambda_{t2}, \lambda_n)^\top = (\boldsymbol{\lambda}_t, \lambda_n)^\top \in \mathbb{R}^3$，摩擦系数为 $\mu_k > 0$。

### 1.1 法向：Signorini 单边互补律
1. 不可穿透：$v_n \ge 0$（接触点处的法向相对速度只能分离或静止，不能继续扎入）；
2. 只能推不能吸：$\lambda_n \ge 0$；
3. 分离时无接触力：$\lambda_n \, v_n = 0$。

简写为：$0 \le \lambda_n \perp v_n \ge 0$。

### 1.2 切向：库仑摩擦锥与最大耗散原理（MDP）
接触冲量必须落在**三维二阶库仑摩擦圆锥（3D Coulomb Friction Cone）**内部：

$$\mathcal{K}_{\mu_k} := \left\{ (\boldsymbol{\lambda}_t, \lambda_n) \in \mathbb{R}^3 \;\Big|\; \|\boldsymbol{\lambda}_t\|_2 \le \mu_k \lambda_n \right\}$$

**最大耗散原理（Maximum Dissipation Principle）**：在给定法向力 $\lambda_n$ 的前提下，切向摩擦力 $\boldsymbol{\lambda}_t$ 必须选择圆盘 $\|\boldsymbol{\lambda}_t\|_2 \le \mu_k \lambda_n$ 内使摩擦耗散功率 $-\boldsymbol{\lambda}_t^\top \mathbf{v}_t$ 最大（即 $\boldsymbol{\lambda}_t^\top \mathbf{v}_t$ 最小）的值：
- **静摩擦粘滞（Sticking）**：若 $\mathbf{v}_t = \mathbf{0}$，则 $\|\boldsymbol{\lambda}_t\|_2 \le \mu_k \lambda_n$；
- **动摩擦滑动（Sliding）**：若 $\mathbf{v}_t \ne \mathbf{0}$，则摩擦力达到圆锥边界且严格反向于切向滑动速度：
  $$\boldsymbol{\lambda}_t = -\mu_k \lambda_n \frac{\mathbf{v}_t}{\|\mathbf{v}_t\|_2}$$

---

## 2. 核心悖论：为什么库仑摩擦“非关联”？以及 De Saxcé 修正推导

### 2.1 什么是“关联法向法则”？为什么它会出物理 bug？
回顾 [1.2 节](../01-foundations/02-optimization-and-kkt-theory.md)：如果我们将接触定律**直接强行写成**圆锥 $\mathcal{K}_\mu$ 上的标准凸优化变分不等式（即令速度 $\mathbf{v}$ 落在对偶锥 $\mathcal{K}_\mu^*$ 中且与 $\boldsymbol{\lambda}$ 正交，这就是 MuJoCo / 凸化 CCP 近似所做的事）：

$$\mathcal{K}_\mu^* \ni \mathbf{v} \perp \boldsymbol{\lambda} \in \mathcal{K}_\mu$$

先求三维库仑锥 $\mathcal{K}_\mu$ 的**对偶锥** $\mathcal{K}_\mu^* := \{(\mathbf{v}_t, v_n) : \mathbf{v}_t^\top \boldsymbol{\lambda}_t + v_n \lambda_n \ge 0,\; \forall (\boldsymbol{\lambda}_t, \lambda_n) \in \mathcal{K}_\mu\}$：
取最坏方向 $\boldsymbol{\lambda}_t = -\mu \lambda_n \frac{\mathbf{v}_t}{\|\mathbf{v}_t\|_2}$，代入不等式：

$$-\mu \lambda_n \|\mathbf{v}_t\|_2 + v_n \lambda_n \ge 0 \iff v_n \ge \mu \|\mathbf{v}_t\|_2$$

**惊人的物理 bug 暴露了！！**
在凸化关联定律 $\mathbf{v} \in \mathcal{K}_\mu^*$ 下，当物体在水平地面上贴地滑动（$\|\mathbf{v}_t\|_2 > 0$ 且 $\lambda_n > 0$，位于锥侧面）时，互补条件 $\mathbf{v}^\top \boldsymbol{\lambda} = 0$ 强制要求：

$$v_n = +\mu \|\mathbf{v}_t\|_2 > 0$$

也就是说，**只要物体一滑动，凸化模型就会产生一个凭空向上的法向速度 $v_n = \mu \|\mathbf{v}_t\|_2$，让物体像踩在隐形斜坡上一样“自动向上起飞/爬坡”（称为 Gliding/Detachment Artifact）！** 真实物理中贴地滑动时法向速度明明必须是 $v_n = 0$！

> **🧮 10 秒数字直觉**：把一块摩擦系数 $\mu = 0.5$ 的木块以 $v_t = 1.0\text{ m/s}$ 的速度水平推过冰面：
> - 凸化关联模型会强行算出一个垂直向上的起飞速度 $v_n = 0.5 \times 1.0 = \mathbf{+0.5\text{ m/s}}$（木块莫名其妙飘离桌面！）；
> - 而下面的 De Saxcé 修正把 $\hat{v}_n = v_n + 0.5$ 代入 $\hat{v}_n = 0.5$，精准解出真实物理 $v_n = \mathbf{0}$！

### 2.2 De Saxcé 双势修正算子 $\boldsymbol{\Gamma}_\mu$ 的神来之笔
De Saxcé & Feng (1998) 发现：把真实接触速度 $\mathbf{v}$ 沿法向人为加上一个非负偏移量：

$$\hat{\mathbf{v}}_k := \mathbf{v}_k + \boldsymbol{\Gamma}_{\mu_k}(\mathbf{v}_k), \qquad \boldsymbol{\Gamma}_{\mu_k}(\mathbf{v}_k) := \begin{bmatrix} 0 \\ 0 \\ \mu_k \|\mathbf{v}_{t,k}\|_2 \end{bmatrix}$$

然后对**修正后的速度 $\hat{\mathbf{v}}_k$** 写锥互补条件（**非线性互补问题, NCP**）：

$$\mathcal{K}_{\mu_k}^* \ni \hat{\mathbf{v}}_k \;\perp\; \boldsymbol{\lambda}_k \in \mathcal{K}_{\mu_k}$$

**立刻逐项验算真实物理是否 100% 精准还原！**
1. **对偶锥条件 $\hat{\mathbf{v}}_k \in \mathcal{K}_{\mu_k}^*$**：
   $$\hat{v}_n \ge \mu_k \|\hat{\mathbf{v}}_t\|_2 \iff v_n + \mu_k \|\mathbf{v}_t\|_2 \ge \mu_k \|\mathbf{v}_t\|_2 \iff v_n \ge 0$$
   完美还原 Signorini 无穿透条件！
2. **滑动情形（$\lambda_n > 0, \mathbf{v}_t \ne \mathbf{0}$）**：互补正交 $\hat{\mathbf{v}}_k^\top \boldsymbol{\lambda}_k = 0$ 给出：
   $$\mathbf{v}_t^\top \boldsymbol{\lambda}_t + (v_n + \mu_k \|\mathbf{v}_t\|_2)\lambda_n = 0$$
   由于 $\mathbf{v}_t^\top \boldsymbol{\lambda}_t \ge -\|\mathbf{v}_t\|_2 \|\boldsymbol{\lambda}_t\|_2 \ge -\mu_k \lambda_n \|\mathbf{v}_t\|_2$，且 $v_n \lambda_n \ge 0$，两项之和等于 0 的**唯一可能**是两项同时取等号：
   $$\begin{cases} v_n \lambda_n = 0 \implies v_n = 0 & \text{（严格贴地滑动，零虚假抬升！）} \\ \boldsymbol{\lambda}_t = -\mu_k \lambda_n \dfrac{\mathbf{v}_t}{\|\mathbf{v}_t\|_2} & \text{（精确库仑动摩擦定律！）} \end{cases}$$
3. **分离情形（$v_n > 0$）**：$v_n \lambda_n = 0 \implies \lambda_n = 0 \implies \|\boldsymbol{\lambda}_t\|_2 \le 0 \implies \boldsymbol{\lambda}_k = \mathbf{0}$！

**所有三种接触状态（分离、粘滞、滑动）全部被一行优美的锥互补方程 $\mathcal{K}^* \ni \hat{\mathbf{v}}(\boldsymbol{\lambda}) \perp \boldsymbol{\lambda} \in \mathcal{K}$ 严丝合缝地统一！**

---

## 3. 从多刚体 KKT 系统用 Schur 补导出 Delassus 矩阵

回顾 [1.3 节](../01-foundations/03-computational-mechanics-basics.md)，多刚体速度级时间离散动力学方程（整合了双边关节约束、单边限位与 3D 摩擦接触，总雅可比 $\mathbf{J}$，总合规/正则矩阵 $\mathbf{R} \succeq \mathbf{0}$）为：

$$\begin{cases}
\mathbf{M}(\mathbf{u}^+ - \mathbf{u}^-) = \Delta t\,\mathbf{h} + \mathbf{J}^\top \boldsymbol{\lambda} \\
\mathbf{v}^+ = \mathbf{J}\mathbf{u}^+ + \mathbf{v}^* + \mathbf{R}\boldsymbol{\lambda}
\end{cases}$$

**一步 Schur 消元消去广义速度 $\mathbf{u}^+$**：
由第一式解出 $\mathbf{u}^+ = \mathbf{u}^- + \Delta t\,\mathbf{M}^{-1}\mathbf{h} + \mathbf{M}^{-1}\mathbf{J}^\top \boldsymbol{\lambda}$，代入第二式：

$$\mathbf{v}^+(\boldsymbol{\lambda}) = \underbrace{\big(\mathbf{J}\mathbf{M}^{-1}\mathbf{J}^\top + \mathbf{R}\big)}_{\text{Delassus 矩阵 } \mathbf{D}} \boldsymbol{\lambda} + \underbrace{\mathbf{J}\big(\mathbf{u}^- + \Delta t\,\mathbf{M}^{-1}\mathbf{h}\big) + \mathbf{v}^*}_{\text{自由约束速度 } \mathbf{v}_f}$$

**物理意义**：
- **自由速度 $\mathbf{v}_f$**：如果没有任何约束力和接触力，所有约束/接触点下一瞬间原本会产生的相对速度；
- **Delassus 矩阵 $\mathbf{D} = \mathbf{J}\mathbf{M}^{-1}\mathbf{J}^\top + \mathbf{R}$**：约束空间里的“逆有效惯量矩阵”（单位约束冲量能引发多大约束速度变化）。它在物理上永远**对称半正定**（若无过约束冗余则严格 SPD）。

把 $\mathbf{v}^+(\boldsymbol{\lambda}) = \mathbf{D}\boldsymbol{\lambda} + \mathbf{v}_f$ 代入 De Saxcé 锥互补条件，整个刚体接触问题归约为约束反力空间（对偶空间）上的极小化/不动点问题：

$$\boldsymbol{\lambda}^* = \arg\min_{\mathbf{x} \in \mathcal{K}} \;\frac{1}{2}\mathbf{x}^\top \mathbf{D}\mathbf{x} + \mathbf{x}^\top \Big(\mathbf{v}_f + \boldsymbol{\Gamma}\big(\mathbf{v}^+(\boldsymbol{\lambda}^*)\big)\Big)$$

*(注：$\mathcal{K} = \mathbb{R}^{n_b} \times \prod_{k=1}^{n_c/3} \mathcal{K}_{\mu_k}$，其中 $n_b$ 个双边关节反力无符号限制属于 $\mathbb{R}^{n_b}$。)*

---

## 4. 三维库仑摩擦锥欧氏投影 $\Pi_{\mathcal{K}_\mu}(\mathbf{z})$ 的完整 KKT 推导

在 PADMM、PGS、SRA-MP-NCP 的每一次迭代中，最核心的非线性算子就是把任意三维向量 $\mathbf{z} = (\mathbf{z}_t, z_n) \in \mathbb{R}^3$ 精确投影到三维库仑圆锥 $\mathcal{K}_\mu$ 上：

$$\mathbf{p}^* = \Pi_{\mathcal{K}_\mu}(\mathbf{z}) = \arg\min_{\mathbf{p}=(\mathbf{p}_t, p_n)} \;\frac{1}{2}\|\mathbf{p}_t - \mathbf{z}_t\|_2^2 + \frac{1}{2}(p_n - z_n)^2 \qquad \text{s.t.} \quad \|\mathbf{p}_t\|_2 - \mu p_n \le 0$$

### 按几何区域分三种情况严格推导
记 $r = \|\mathbf{z}_t\|_2 \ge 0$。由旋转对称性，最优投影点的切向分量必与 $\mathbf{z}_t$ 同向，即 $\mathbf{p}_t^* = \alpha \hat{\mathbf{t}}$（$\alpha \ge 0,\; \hat{\mathbf{t}} = \mathbf{z}_t / r$）。原三维问题简化为二维凸优化问题：

$$\min_{\alpha \ge 0,\; p_n \ge 0} \;\frac{1}{2}(\alpha - r)^2 + \frac{1}{2}(p_n - z_n)^2 \qquad \text{s.t.} \quad \alpha - \mu p_n \le 0$$

- **情形 1：$\mathbf{z}$ 已在圆锥内部（$r \le \mu z_n$）**
  无约束极小值点 $\alpha = r, p_n = z_n$ 本身满足约束，因此直接返回原值：
  $$\Pi_{\mathcal{K}_\mu}(\mathbf{z}) = \mathbf{z}$$

- **情形 2：$\mathbf{z}$ 落在圆锥的极锥（Polar Cone）内（$\mu r + z_n \le 0$）**
  检验极锥定义：圆锥外法线方向的极限角恰好是斜率 $-\mu$。检验任意 $(\alpha, p_n) \in \mathcal{K}_\mu$（满足 $\alpha \le \mu p_n$）与 $\mathbf{z}$ 的内积：
  $$\alpha r + p_n z_n \le \mu p_n r + p_n z_n = p_n(\mu r + z_n) \le 0$$
  因此距离平方 $\frac{1}{2}(\|\mathbf{p}\|^2 - 2\mathbf{p}^\top\mathbf{z} + \|\mathbf{z}\|^2) \ge \frac{1}{2}\|\mathbf{z}\|^2$，唯一最小点在原点：
  $$\Pi_{\mathcal{K}_\mu}(\mathbf{z}) = \mathbf{0}$$

- **情形 3：$\mathbf{z}$ 落在中间区域（需投影到圆锥侧面 $\alpha = \mu p_n,\; p_n > 0$）**
  将约束等式 $\alpha = \mu p_n$ 直接代入目标函数，变成关于单变量 $p_n$ 的二次函数：
  $$g(p_n) = \frac{1}{2}(\mu p_n - r)^2 + \frac{1}{2}(p_n - z_n)^2$$
  对 $p_n$ 求导并令其为 0：
  $$g'(p_n) = \mu(\mu p_n - r) + (p_n - z_n) = (1 + \mu^2)p_n - (z_n + \mu r) = 0$$
  立刻解出闭式法向与切向分量：
  $$p_n^* = \frac{z_n + \mu r}{1 + \mu^2} > 0, \qquad \mathbf{p}_t^* = \mu p_n^* \frac{\mathbf{z}_t}{r}$$

汇总三种情形，即得 Kamino 与 SRA-MP-NCP 内核中使用的**零迭代精确解析投影公式**：

$$\Pi_{\mathcal{K}_\mu}(\mathbf{z}_t, z_n) = \begin{cases}
(\mathbf{z}_t, z_n), & \|\mathbf{z}_t\|_2 \le \mu z_n \\
(\mathbf{0}, 0), & \mu \|\mathbf{z}_t\|_2 + z_n \le 0 \\
\left(\dfrac{\mu p_n^*}{\|\mathbf{z}_t\|_2}\mathbf{z}_t,\; p_n^*\right),\;\; p_n^* = \dfrac{z_n + \mu\|\mathbf{z}_t\|_2}{1+\mu^2}, & \text{其他}
\end{cases}$$

#### 🧮 手算小例子：3 组具体向量验收全部 3 个分支（设 $\mu = 0.5$，故 $1+\mu^2 = 1.25$）
1. **粘滞（锥内部）** $\mathbf{z} = (1, 0, 4)$：$r = 1 \le 0.5\times 4 = 2 \implies \Pi(\mathbf{z}) = \mathbf{(1, 0, 4)}$（原样保留）；
2. **分离（极锥区）** $\mathbf{z} = (1, 0, -2)$：$\mu r + z_n = 0.5 - 2 = -1.5 \le 0 \implies \Pi(\mathbf{z}) = \mathbf{(0, 0, 0)}$（接触力归零）；
3. **滑动（锥侧面）** $\mathbf{z} = (3, 4, 2)$：$r = \sqrt{3^2+4^2} = 5 > 0.5\times 2 = 1$ 且 $\mu r + z_n = 4.5 > 0$，套用闭式公式：
   $$p_n^* = \frac{2 + 0.5\times 5}{1.25} = \mathbf{3.6}, \qquad \mathbf{p}_t^* = \frac{0.5\times 3.6}{5}(3, 4) = \mathbf{(1.08,\; 1.44)}$$
   **验算是否刚好落在圆锥边界上**：$\|\mathbf{p}_t^*\|_2 = \sqrt{1.08^2+1.44^2} = 1.80 = 0.5 \times 3.6 = \mu p_n^*$——分毫不差！

---

## 5. Proximal-ADMM（PADMM）推导：为何能制服奇异过约束系统？

将光滑二次项与非光滑锥指示函数 $\Psi_{\mathcal{K}}(\mathbf{y})$（$\mathbf{y}\in\mathcal{K}$ 时为 $0$，否则 $+\infty$）通过分裂变量 $\mathbf{x} = \mathbf{y}$ 分离，同时加上权重为 $\eta > 0$ 的**近端正则项** $\frac{\eta}{2}\|\mathbf{x} - \mathbf{x}^-\|_2^2$ 和罚系数为 $\rho > 0$ 的**增广拉格朗日项**：

$$\mathcal{L}_{\rho,\eta}(\mathbf{x}, \mathbf{y}, \mathbf{z}) = \frac{1}{2}\mathbf{x}^\top \mathbf{D}\mathbf{x} + \mathbf{x}^\top(\mathbf{v}_f + \mathbf{s}) + \Psi_{\mathcal{K}}(\mathbf{y}) + \frac{\eta}{2}\|\mathbf{x} - \mathbf{x}^-\|_2^2 + \frac{\rho}{2}\|\mathbf{x} - \mathbf{y} - \rho^{-1}\mathbf{z}\|_2^2 - \frac{1}{2\rho}\|\mathbf{z}\|_2^2$$

交替最小化 $\mathbf{x}$、$\mathbf{y}$ 并执行对偶上升 $\mathbf{z}$：

1. **$\mathbf{x}$-子问题（全局线性方程）**：令 $\nabla_{\mathbf{x}} \mathcal{L} = \mathbf{0}$：
   $$\big(\mathbf{D} + (\eta + \rho)\mathbf{I}\big)\mathbf{x}^{k+1} = -\big(\mathbf{v}_f + \mathbf{s}^k\big) + \eta \mathbf{x}^k + \rho \mathbf{y}^k + \mathbf{z}^k$$
   **两大结构红利**：
   - 即使闭环过约束导致 $\mathbf{D}$ 奇异半正定，因为 $\eta + \rho > 0$，左端矩阵 $\mathbf{D} + (\eta+\rho)\mathbf{I}$ **永远严格正定**！
   - 整个时间步内左端矩阵保持恒定，Cholesky 分解只需做 **1 次**！
   - 在收敛不动点（$\mathbf{x}^* = \mathbf{x}^- = \mathbf{y}^*$）处，近端项的梯度 $\eta(\mathbf{x}^* - \mathbf{x}^-) = \mathbf{0}$ **精确消失**——也就是说近端正则化对最终物理精确解**零偏差**！

2. **$\mathbf{y}$-子问题（逐接触完全解耦的闭式锥投影！）**：
   $$\mathbf{y}^{k+1} = \arg\min_{\mathbf{y} \in \mathcal{K}} \frac{\rho}{2}\left\|\mathbf{y} - \left(\mathbf{x}^{k+1} - \rho^{-1}\mathbf{z}^k\right)\right\|_2^2 = \Pi_{\mathcal{K}}\left(\mathbf{x}^{k+1} - \rho^{-1}\mathbf{z}^k\right)$$
   所有接触点彼此彻底独立，可在 GPU 上并行单行计算！

3. **$\mathbf{z}$-对偶更新**（在缩放形式 $\mathbf{w} = -\rho^{-1}\mathbf{z}$ 下）：
   $$\mathbf{w}^{k+1} = \mathbf{w}^k + (\mathbf{x}^{k+1} - \mathbf{y}^{k+1})$$

4. **Nesterov 动量外推 + 自适应重启（Goldstein et al. 2014）**：
   维护原始残差 $r_p^k = \|\mathbf{x}^k - \mathbf{y}^k\|_2$ 与对偶残差 $r_d^k = \|\mathbf{y}^k - \mathbf{y}^{k-1}\|_2$ 的组合度量 $c_k = \rho(r_p^k)^2 + \rho(r_d^k)^2$：
   - 若 $c_k < 0.999\,c_{k-1}$，施加 Nesterov 动量 $a_{k+1} = \frac{1 + \sqrt{1 + 4a_k^2}}{2}$，$\beta_k = \frac{a_k - 1}{a_{k+1}}$；
   - 否则说明动量冲过头，立刻重启 $a_{k+1} = 1, \beta_k = 0$，防止震荡！

> **但 PADMM 仍有两个致命弱点**：① 当矩阵 $\mathbf{D}$ 各行尺度相差 **41 万倍**（如真实闭环机器人 DR Legs）时，单一标量 $\rho$ 顾此失彼导致收敛极慢；② Nesterov 只是标量一阶动量，在强耦合多接触摩擦下不如多步准牛顿方法快。这正是下一篇（**Ruiz 平衡 + Anderson($m$) + 混合精度迭代精修**）要解决的问题！

---

## ✅ 本章自检清单
1. 为什么把库仑摩擦直接写成凸优化关联法则 $\mathbf{v} \in \mathcal{K}_\mu^*$ 会产生“贴地滑动时自动向上抬升”的物理假象？De Saxcé 算子是如何精确消除它的？
2. 请遮住正文，从二维凸优化 $\min \frac{1}{2}(\alpha-r)^2 + \frac{1}{2}(p_n-z_n)^2$ 重新推导出库仑锥侧面投影公式 $p_n^* = \frac{z_n + \mu r}{1 + \mu^2}$。
3. 为什么 PADMM 的近端项 $\frac{\eta}{2}\|\mathbf{x} - \mathbf{x}^-\|_2^2$ 既能挽救奇异的过约束 Delassus 矩阵，又不会给收敛后的精确解引入任何软化偏差？

> **下一篇**：[2.4 Anderson 加速、Ruiz 平衡与混合精度迭代精修](04-anderson-ruiz-and-mixed-precision-ir.md)
