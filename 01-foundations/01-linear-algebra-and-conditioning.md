# 1.1 线性代数与数值病态分析：SPD、特征值、条件数、Cholesky 与 Schur 补

> **阅读目标**：理解物理仿真中几乎所有核心线性系统 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 的数学本质——为什么物理矩阵几乎都是对称正定（SPD）的？什么是条件数 $\kappa(\mathbf{A})$，为什么“刚度差 100 万倍”会让求解器停滞甚至炸掉？如何高效求解 Cholesky 分解？以及如何用 **Schur 补（Schur Complement）** 将几百维耦合系统精确压缩成几十维？
> **零基础提示**：如果对矩阵转置、内积或范数记号不熟，建议先花 5 分钟浏览 [0.0 零基础总导读与符号速查手册](../00-start-here-guide-and-glossary.md)。

---

## 1. 对称正定矩阵（SPD）与物理能量的几何意义

> **💡 一句话直觉**：可以把任意实数 $a > 0$ 的一元二次函数 $y = \frac{1}{2}a x^2$ 想象成一个**开口严格向上的光滑圆碗**——无论你在碗边哪里放一颗玻璃球，它一定会滚到唯一最低的碗底！**对称正定矩阵（SPD）就是正数 $a > 0$ 在 $n$ 维空间里的完美推广**。

### 1.1 定义
设 $\mathbf{A} \in \mathbb{R}^{n \times n}$ 是一个实方阵。如果同时满足：
1. **对称性（Symmetric）**：$\mathbf{A}^\top = \mathbf{A}$；
2. **正定性（Positive Definite）**：对任意非零向量 $\mathbf{x} \in \mathbb{R}^n \setminus \{\mathbf{0}\}$，都有严格大于零的二次型：

$$\mathbf{x}^\top \mathbf{A} \mathbf{x} > 0$$

则称 $\mathbf{A}$ 为**对称正定矩阵（Symmetric Positive Definite, SPD）**，记作 $\mathbf{A} \succ \mathbf{0}$。若仅满足 $\mathbf{x}^\top \mathbf{A} \mathbf{x} \ge 0$，则称**对称半正定（Symmetric Positive Semi-Definite, PSD）**，记作 $\mathbf{A} \succeq \mathbf{0}$。

### 1.2 为什么物理仿真里的矩阵几乎都是 SPD？
在力学中，许多核心矩阵天然来自**能量泛函的二阶导数（Hessian）**：
- **动能与质量矩阵 $\mathbf{M}$**：质点系动能 $T(\mathbf{v}) = \frac{1}{2}\mathbf{v}^\top \mathbf{M} \mathbf{v}$。只要所有刚体/质点质量与主转动惯量严格大于 0，任何非零速度的动能必然严格为正，因此 $\mathbf{M} \succ \mathbf{0}$。
- **弹性势能的局部二次近似**：弹性体在平衡态附近的势能增量 $\Delta \Psi(\Delta \mathbf{x}) \approx \frac{1}{2}\Delta \mathbf{x}^\top \mathbf{K} \Delta \mathbf{x}$，刚度矩阵 $\mathbf{K} \succeq \mathbf{0}$（刚体平移/旋转不产生形变，对应 6 个零特征值，故静态 $\mathbf{K}$ 是 PSD）。但在动力学时间积分中，总系统矩阵为 $\mathbf{A} = \mathbf{M} + \Delta t^2 \mathbf{K}$：因为 $\mathbf{M} \succ \mathbf{0}$ 且 $\Delta t^2 \mathbf{K} \succeq \mathbf{0}$，二者相加必然满足 $\mathbf{x}^\top \mathbf{A} \mathbf{x} = \mathbf{x}^\top \mathbf{M} \mathbf{x} + \Delta t^2 \mathbf{x}^\top \mathbf{K} \mathbf{x} > 0$，因此 **隐式动力学系统矩阵天然严格正定（SPD）**！

### 1.3 SPD 矩阵的 $\mathbf{A}$-内积与能量范数
因为 $\mathbf{A} \succ \mathbf{0}$，我们可以定义一种全新的内积与向量长度（范数）：

$$\langle \mathbf{u}, \mathbf{v} \rangle_{\mathbf{A}} := \mathbf{u}^\top \mathbf{A} \mathbf{v}, \qquad \|\mathbf{u}\|_{\mathbf{A}} := \sqrt{\mathbf{u}^\top \mathbf{A} \mathbf{u}}$$

**为什么这极其重要？** 考虑求解 $\mathbf{A}\mathbf{x} = \mathbf{b}$，设精确解为 $\mathbf{x}^* = \mathbf{A}^{-1}\mathbf{b}$。构造二次能量函数：

$$\phi(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{A} \mathbf{x} - \mathbf{b}^\top \mathbf{x}$$

将 $\mathbf{b} = \mathbf{A}\mathbf{x}^*$ 代入并配完全平方（逐步展开）：

$$\begin{aligned}
\phi(\mathbf{x}) &= \frac{1}{2}\mathbf{x}^\top \mathbf{A} \mathbf{x} - (\mathbf{x}^*)^\top \mathbf{A} \mathbf{x} \\
&= \frac{1}{2}(\mathbf{x} - \mathbf{x}^*)^\top \mathbf{A} (\mathbf{x} - \mathbf{x}^*) - \frac{1}{2}(\mathbf{x}^*)^\top \mathbf{A} \mathbf{x}^* \\
&= \frac{1}{2}\|\mathbf{x} - \mathbf{x}^*\|_{\mathbf{A}}^2 - \text{const}
\end{aligned}$$

**核心结论**：当 $\mathbf{A}$ 是 SPD 矩阵时，**求解线性方程 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 严格等价于求严格凸二次碗形函数 $\phi(\mathbf{x})$ 的唯一全局极小值点**，等价于在 $\mathbf{A}$-能量范数下将误差 $\|\mathbf{e}\|_{\mathbf{A}} = \|\mathbf{x} - \mathbf{x}^*\|_{\mathbf{A}}$ 压缩至 0！这就是共轭梯度法（PCG）的全部几何基石。

---

## 2. 谱分解、特征值与条件数 $\kappa(\mathbf{A})$

### 2.1 对称矩阵的谱定理（Spectral Theorem）
任意实对称矩阵 $\mathbf{A} \in \mathbb{R}^{n\times n}$ 必存在一组标准正交特征向量 $\mathbf{q}_1, \dots, \mathbf{q}_n$（即 $\mathbf{Q} = [\mathbf{q}_1,\dots,\mathbf{q}_n]$ 满足 $\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}$）与全为实数的特征值 $\lambda_1, \dots, \lambda_n$，使得：

$$\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top = \sum_{i=1}^n \lambda_i \mathbf{q}_i \mathbf{q}_i^\top, \qquad \boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$$

若 $\mathbf{A}$ 是 SPD，则所有特征值严格为正，不妨按升序排列：

$$0 < \lambda_{\min} = \lambda_1 \le \lambda_2 \le \dots \le \lambda_n = \lambda_{\max}$$

**几何图像**：在特征基坐标系 $\tilde{\mathbf{x}} = \mathbf{Q}^\top \mathbf{x}$ 下，能量等值面 $\mathbf{x}^\top \mathbf{A} \mathbf{x} = 1$ 变成了一个标准的 $n$ 维椭球：

$$\sum_{i=1}^n \lambda_i \tilde{x}_i^2 = 1$$

沿第 $i$ 根主轴 $\mathbf{q}_i$ 的半轴长度为 $1/\sqrt{\lambda_i}$：
- **大特征值 $\lambda_{\max}$** 对应曲率极陡、半轴极短的方向（物理上是**极硬的局部高频拉伸/接触碰撞模态**）；
- **小特征值 $\lambda_{\min}$** 对应曲率平缓、半轴极长的方向（物理上是**全局低频弯曲/软体变形模态**）。

### 2.2 条件数 $\kappa(\mathbf{A})$ 的定义与误差放大定理
对于 SPD 矩阵，其欧氏 2-范数条件数（Condition Number）定义为最大与最小特征值之比：

$$\kappa_2(\mathbf{A}) := \|\mathbf{A}\|_2 \|\mathbf{A}^{-1}\|_2 = \frac{\lambda_{\max}(\mathbf{A})}{\lambda_{\min}(\mathbf{A})} \ge 1$$

> **几何直觉**：$\sqrt{\kappa_2(\mathbf{A})}$ 就是能量椭球“最长轴与最短轴的扁平比”。
> - 若 $\kappa = 1$，等值面是完美正球体，任意方向负梯度都直指球心，1 步即可收敛；
> - 若 $\kappa = 10^6$（例如 Stiff-GIPC 中的软硬体耦合，或 Kamino 闭环机器人的真实 Delassus 矩阵 $\kappa = 9.74 \times 10^6$），等值面是一个**长宽比高达 1000:1 的极度狭长峡谷**！

#### 定理：条件数如何决定浮点舍入误差上界？
假设我们求解 $\mathbf{A}\mathbf{x} = \mathbf{b}$，但由于计算机浮点表示（如 FP32 机器精度 $u_{32} \approx 1.19 \times 10^{-7}$，FP64 机器精度 $u_{64} \approx 2.22 \times 10^{-16}$），右端项存在微小相对扰动 $\Delta \mathbf{b}$。求得的解 $\mathbf{x} + \Delta \mathbf{x}$ 满足 $\mathbf{A}(\mathbf{x} + \Delta \mathbf{x}) = \mathbf{b} + \Delta \mathbf{b}$，即 $\Delta \mathbf{x} = \mathbf{A}^{-1}\Delta \mathbf{b}$。

**逐步推导相对误差界**：
1. 对 $\Delta \mathbf{x} = \mathbf{A}^{-1}\Delta \mathbf{b}$ 取 2-范数并利用相容性：
   $$\|\Delta \mathbf{x}\|_2 = \|\mathbf{A}^{-1}\Delta \mathbf{b}\|_2 \le \|\mathbf{A}^{-1}\|_2 \|\Delta \mathbf{b}\|_2$$
2. 同时对原方程 $\mathbf{b} = \mathbf{A}\mathbf{x}$ 取 2-范数：
   $$\|\mathbf{b}\|_2 = \|\mathbf{A}\mathbf{x}\|_2 \le \|\mathbf{A}\|_2 \|\mathbf{x}\|_2 \implies \frac{1}{\|\mathbf{x}\|_2} \le \frac{\|\mathbf{A}\|_2}{\|\mathbf{b}\|_2}$$
3. 将两式相乘，立刻得到数值线性代数最核心的不等式之一：

$$\frac{\|\Delta \mathbf{x}\|_2}{\|\mathbf{x}\|_2} \le \|\mathbf{A}\|_2 \|\mathbf{A}^{-1}\|_2 \frac{\|\Delta \mathbf{b}\|_2}{\|\mathbf{b}\|_2} = \kappa_2(\mathbf{A}) \frac{\|\Delta \mathbf{b}\|_2}{\|\mathbf{b}\|_2}$$

**物理仿真中的致命后果（数值墙计算）**：
- 在 FP32（有效数字约 7.2 位，$u_{32} \approx 1.2\times 10^{-7}$）下，如果一个闭环机器人 Delassus 矩阵的 $\kappa \approx 10^7$（如真实 DR Legs）或 $10^{10}$（1000:1 极端质量比）：
  - 当 $\kappa = 10^7$ 时，FP32 舍入误差最多可被放大至 $10^7 \times 10^{-7} = O(1)$，有效精度仅剩 1–3 位（表现为闭环漂移或残差卡死在 $10^{-3}$）；
  - 当 $\kappa = 10^{10}$ 时，纯 FP32 彻底撞上数值墙（哪怕迭代一万次也无法越过 $3\times 10^{-3}$）！
- 这正是我们在 **方向 B** 引入**保库仑锥 Ruiz 矩阵平衡**（降低 $\kappa$）与**按需 FP64 迭代精修**（利用 $u_{64} \approx 2.2\times 10^{-16}$）的根本原因。

#### 🧮 手算小例子 1：亲眼见证 $\kappa = 100$ 如何把 1% 输入误差放大 100 倍！
设 $2\times 2$ 对角矩阵 $\mathbf{A} = \begin{bmatrix} 100 & 0 \\ 0 & 1 \end{bmatrix}$（显然 $\lambda_{\max}=100, \lambda_{\min}=1 \implies \kappa_2(\mathbf{A}) = 100$），右端项 $\mathbf{b} = \begin{bmatrix} 100 \\ 0 \end{bmatrix}$，精确解是 $\mathbf{x}^* = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$（$\|\mathbf{x}^*\|_2 = 1$）。
现在给右端项混入一个极小的舍入扰动 $\Delta \mathbf{b} = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$（相对误差仅 $\frac{\|\Delta \mathbf{b}\|_2}{\|\mathbf{b}\|_2} = \frac{1}{100} = \mathbf{1\%}$！）：
- 求解 $\mathbf{A}\Delta \mathbf{x} = \Delta \mathbf{b}$ 得 $\Delta \mathbf{x} = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$；
- 解的相对误差变成 $\frac{\|\Delta \mathbf{x}\|_2}{\|\mathbf{x}^*\|_2} = \frac{1}{1} = \mathbf{100\%}$！
**仅仅 1% 的微小噪音，经过 $\kappa=100$ 的矩阵一解，直接把答案彻底毁掉（放大了整整 100 倍！）** —— 而现实软硬体耦合的 $\kappa$ 是 $10^6$ 甚至 $10^{12}$！

---

## 3. Cholesky 分解（$\mathbf{A} = \mathbf{L}\mathbf{L}^\top$）的逐步推导

对于中小型稠密 SPD 矩阵（如方向 B 中 $228\times 228$ 双边约束块、$24\times 24$ 接触 Schur 块，或方向 C 中 Unitree G1 的 $35\times 35$ 广义惯量 Hessian），直接求解最稳健高效的方法是 **Cholesky 分解**。

### 3.1 存在性与唯一性
**定理**：任意 SPD 矩阵 $\mathbf{A} \succ \mathbf{0}$ 存在**唯一**的下三角矩阵 $\mathbf{L}$（对角元严格为正 $L_{ii} > 0$），满足：

$$\mathbf{A} = \mathbf{L}\mathbf{L}^\top$$

### 3.2 逐元素递推公式推导
写出矩阵乘法 $(\mathbf{L}\mathbf{L}^\top)_{ij} = \sum_{k=1}^{n} L_{ik} L_{jk}$。因为 $\mathbf{L}$ 是下三角矩阵（$k > i$ 时 $L_{ik}=0$，$k > j$ 时 $L_{jk}=0$），求和上限自动截断为 $\min(i, j)$：

$$A_{ij} = \sum_{k=1}^{\min(i,j)} L_{ik} L_{jk}$$

我们按列 $j = 1, 2, \dots, n$ 从左到右依次求解 $\mathbf{L}$ 的第 $j$ 列（称为 **Left-Looking Cholesky**，极易在 GPU 上跨行并行）：

1. **求对角元 $L_{jj}$（令 $i = j$）**：
   $$A_{jj} = \sum_{k=1}^{j} L_{jk}^2 = \left(\sum_{k=1}^{j-1} L_{jk}^2\right) + L_{jj}^2 \implies L_{jj} = \sqrt{A_{jj} - \sum_{k=1}^{j-1} L_{jk}^2}$$
   *(因为 $\mathbf{A} \succ \mathbf{0}$，根号内必然严格为正；若矩阵接近半正定奇异，工程中常加微小近端正则项 $\eta > 0$，即分解 $\mathbf{A} + \eta \mathbf{I}$ 保证根号内安全为正。)*

2. **求对角元下方的列元素 $L_{ij}$（对所有 $i > j$）**：
   $$A_{ij} = \left(\sum_{k=1}^{j-1} L_{ik} L_{jk}\right) + L_{ij} L_{jj} \implies L_{ij} = \frac{1}{L_{jj}} \left( A_{ij} - \sum_{k=1}^{j-1} L_{ik} L_{jk} \right)$$

> **GPU 并行观察**：一旦第 $j$ 列对角元 $L_{jj}$ 由 0 号线程算出，下方所有行 $i = j+1, \dots, n$ 的 $L_{ij}$ 彼此**完全独立**！这正是我们在方向 B 的 `Warp-Parallel SRA-MP-NCP` 中用 32 个 Warp 线程同时并行计算每一列 $L_{ij}$、以及在方向 C 中用 32 线程协同求解 35×35 牛顿 Hessian 的底层依据！

### 3.3 计算复杂度与前代/回代
- **分解复杂度**：求和 $\sum_{j=1}^n \sum_{i=j+1}^n 2j \approx \frac{1}{3}n^3$ 次乘加（仅需普通 LU 分解的一半运算量与一半显存）。
- **三角求解复杂度**：得到 $\mathbf{L}$ 后，求解 $\mathbf{A}\mathbf{x} = \mathbf{L}\mathbf{L}^\top \mathbf{x} = \mathbf{b}$ 只需两步 $O(n^2)$ 运算：
  1. **前向代换（Forward Substitution）** 解 $\mathbf{L}\mathbf{y} = \mathbf{b}$：$y_i = \frac{1}{L_{ii}}\left(b_i - \sum_{k=1}^{i-1} L_{ik} y_k\right)$（$i=1\to n$）；
  2. **后向代换（Backward Substitution）** 解 $\mathbf{L}^\top \mathbf{x} = \mathbf{y}$：$x_i = \frac{1}{L_{ii}}\left(y_i - \sum_{k=i+1}^{n} L_{ki} x_k\right)$（$i=n\to 1$）。

**关键特性**：如果方程左边矩阵 $\mathbf{A}$ 不变，而右端项 $\mathbf{b}$ 反复变化（例如 ADMM 迭代 50 次，或混合精度迭代精修），只需做 **1 次 $O(n^3)$ 分解**，后续每次只需极便宜的 **$O(n^2)$ 三角代换**！

#### 🧮 手算小例子 2：30 秒手算一个 $3\times 3$ 矩阵的 Cholesky 分解！
对 $\mathbf{A} = \begin{bmatrix} 4 & 2 & 0 \\ 2 & 10 & 3 \\ 0 & 3 & 10 \end{bmatrix}$ 套用上面的左视递推公式（逐列从左到右算）：
- **第 1 列（$j=1$）**：
  $L_{11} = \sqrt{A_{11}} = \sqrt{4} = \mathbf{2}$；
  $L_{21} = A_{21}/L_{11} = 2/2 = \mathbf{1}$；
  $L_{31} = A_{31}/L_{11} = 0/2 = \mathbf{0}$。
- **第 2 列（$j=2$）**：
  $L_{22} = \sqrt{A_{22} - L_{21}^2} = \sqrt{10 - 1^2} = \mathbf{3}$；
  $L_{32} = (A_{32} - L_{31}L_{21})/L_{22} = (3 - 0\times 1)/3 = \mathbf{1}$。
- **第 3 列（$j=3$）**：
  $L_{33} = \sqrt{A_{33} - L_{31}^2 - L_{32}^2} = \sqrt{10 - 0^2 - 1^2} = \mathbf{3}$。

得到 $\mathbf{L} = \begin{bmatrix} 2 & 0 & 0 \\ 1 & 3 & 0 \\ 0 & 1 & 3 \end{bmatrix}$！心算验算 $\mathbf{L}\mathbf{L}^\top$，每一个元素都一字不差还原出原矩阵 $\mathbf{A}$！

---

## 4. 块矩阵 Schur 补（Schur Complement）：精确降维的核心武器

在多体物理仿真中，**Schur 补**出现了至少两次关键应用：
1. 从速度-反力耦合的 KKT 系统消去速度 $\mathbf{u}^+$，导出纯约束空间的 **Delassus 矩阵 $\mathbf{D} = \mathbf{J}\mathbf{M}^{-1}\mathbf{J}^\top$**（Kamino 理论核心）；
2. 在我们的方向 B 原创算法 **SRA-MP-NCP** 中，从 $(228 + 24) = 252$ 维 Delassus 系统中精确消去全部 228 个双边闭环关节变量，把非线性摩擦接触迭代压缩到极小的 **$24\times 24$ 接触 Schur 空间**！

### 4.1 严格推导
考虑分块线性方程组（设左上块 $\mathbf{A} \in \mathbb{R}^{m\times m}$ 可逆）：

$$\begin{bmatrix} \mathbf{A} & \mathbf{B} \\ \mathbf{C} & \mathbf{D} \end{bmatrix} \begin{bmatrix} \mathbf{x} \\ \mathbf{y} \end{bmatrix} = \begin{bmatrix} \mathbf{f} \\ \mathbf{g} \end{bmatrix}$$

展开为两个块方程：

$$\text{(1)}\quad \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{y} = \mathbf{f}$$

$$\text{(2)}\quad \mathbf{C}\mathbf{x} + \mathbf{D}\mathbf{y} = \mathbf{g}$$

**第一步（消元）**：由方程 (1) 左乘 $\mathbf{A}^{-1}$，将 $\mathbf{x}$ 精确表示为 $\mathbf{y}$ 的函数：

$$\mathbf{x} = \mathbf{A}^{-1}(\mathbf{f} - \mathbf{B}\mathbf{y})$$

**第二步（代入降维）**：将上式代入方程 (2)：

$$\mathbf{C}\mathbf{A}^{-1}(\mathbf{f} - \mathbf{B}\mathbf{y}) + \mathbf{D}\mathbf{y} = \mathbf{g}$$

整理含 $\mathbf{y}$ 的项到左侧、常数项到右侧：

$$\underbrace{\left(\mathbf{D} - \mathbf{C}\mathbf{A}^{-1}\mathbf{B}\right)}_{\text{Schur 补 } \mathbf{S}} \mathbf{y} = \mathbf{g} - \mathbf{C}\mathbf{A}^{-1}\mathbf{f}$$

我们称矩阵 $\mathbf{S} := \mathbf{D} - \mathbf{C}\mathbf{A}^{-1}\mathbf{B}$ 为块矩阵关于 $\mathbf{A}$ 的 **Schur 补**。

### 4.2 对称正定情形下的 Cholesky 高效计算形式
在物理仿真中，原分块矩阵通常是对称的（$\mathbf{C} = \mathbf{B}^\top$）且 $\mathbf{A} \succ \mathbf{0}$。此时**绝不能显式求逆矩阵 $\mathbf{A}^{-1}$**！正确的高效算法如下：

1. 对 $\mathbf{A}$ 做一次 Cholesky 分解：$\mathbf{A} = \mathbf{L}\mathbf{L}^\top$；
2. 解三角矩阵方程 $\mathbf{L}\mathbf{Y} = \mathbf{B}$（即 $\mathbf{Y} = \mathbf{L}^{-1}\mathbf{B}$）与三角向量方程 $\mathbf{L}\mathbf{y}_0 = \mathbf{f}$（即 $\mathbf{y}_0 = \mathbf{L}^{-1}\mathbf{f}$）；
3. 代入 Schur 补公式，利用 $\mathbf{A}^{-1} = (\mathbf{L}\mathbf{L}^\top)^{-1} = \mathbf{L}^{-\top}\mathbf{L}^{-1}$：

$$\mathbf{S} = \mathbf{D} - \mathbf{B}^\top \mathbf{L}^{-\top}\mathbf{L}^{-1}\mathbf{B} = \mathbf{D} - (\mathbf{L}^{-1}\mathbf{B})^\top (\mathbf{L}^{-1}\mathbf{B}) = \mathbf{D} - \mathbf{Y}^\top \mathbf{Y}$$

$$\tilde{\mathbf{g}} = \mathbf{g} - \mathbf{B}^\top \mathbf{L}^{-\top}\mathbf{L}^{-1}\mathbf{f} = \mathbf{g} - \mathbf{Y}^\top \mathbf{y}_0$$

4. 解出 $\mathbf{y}$ 后，**反推恢复 $\mathbf{x}$** 时同样无需 $\mathbf{A}^{-1}$，只需解一次上三角方程：

$$\mathbf{L}^\top \mathbf{x} = \mathbf{L}^{-1}(\mathbf{f} - \mathbf{B}\mathbf{y}) = \mathbf{y}_0 - \mathbf{Y}\mathbf{y}$$

### 4.3 关键定理：SPD 的 Schur 补仍是 SPD！
**证明**：若分块矩阵 $\mathbf{M} = \begin{bmatrix} \mathbf{A} & \mathbf{B} \\ \mathbf{B}^\top & \mathbf{D} \end{bmatrix} \succ \mathbf{0}$，则对任意非零向量 $\mathbf{y} \in \mathbb{R}^k$，取特殊向量 $\mathbf{z} = \begin{bmatrix} -\mathbf{A}^{-1}\mathbf{B}\mathbf{y} \\ \mathbf{y} \end{bmatrix} \ne \mathbf{0}$，计算二次型：

$$\begin{aligned}
0 < \mathbf{z}^\top \mathbf{M} \mathbf{z} &= \begin{bmatrix} -\mathbf{y}^\top \mathbf{B}^\top \mathbf{A}^{-1} & \mathbf{y}^\top \end{bmatrix} \begin{bmatrix} \mathbf{A}(-\mathbf{A}^{-1}\mathbf{B}\mathbf{y}) + \mathbf{B}\mathbf{y} \\ \mathbf{B}^\top(-\mathbf{A}^{-1}\mathbf{B}\mathbf{y}) + \mathbf{D}\mathbf{y} \end{bmatrix} \\
&= \begin{bmatrix} -\mathbf{y}^\top \mathbf{B}^\top \mathbf{A}^{-1} & \mathbf{y}^\top \end{bmatrix} \begin{bmatrix} \mathbf{0} \\ (\mathbf{D} - \mathbf{B}^\top \mathbf{A}^{-1}\mathbf{B})\mathbf{y} \end{bmatrix} \\
&= \mathbf{y}^\top \mathbf{S} \mathbf{y}
\end{aligned}$$

因此 **$\mathbf{S} \succ \mathbf{0}$ 严格对称正定**！这保证了我们在方向 B 把闭环系统凝聚到接触空间 $\mathbf{S}_{cc}$ 后，仍可直接对 $\mathbf{S}_{cc}$ 做无忧的 Cholesky 分解与稳健 ADMM/Anderson 求解。

#### 🧮 手算小例子 3：用同一个 $3\times 3$ 矩阵秒懂 Schur 补降维！
把上面例子的 $3\times 3$ 矩阵切成左上 $2\times 2$ 块（假想为“双边关节” $\mathbf{A}_{11}$）和右下 $1\times 1$ 块（假想为“接触点” $D$）：
$$\mathbf{A}_{11} = \begin{bmatrix} 4 & 2 \\ 2 & 10 \end{bmatrix}, \quad \mathbf{B} = \begin{bmatrix} 0 \\ 3 \end{bmatrix}, \quad D = 10$$
1. 前面已经算过左上块的 Cholesky 因子 $\mathbf{L}_1 = \begin{bmatrix} 2 & 0 \\ 1 & 3 \end{bmatrix}$；
2. 解下三角方程 $\mathbf{L}_1 \mathbf{y} = \mathbf{B}$：$2y_1 = 0 \implies y_1 = 0$；$1\cdot 0 + 3y_2 = 3 \implies y_2 = 1$，得 $\mathbf{y} = [0, 1]^\top$；
3. 算出 $1\times 1$ Schur 补：
   $$S = D - \mathbf{y}^\top \mathbf{y} = 10 - (0^2 + 1^2) = \mathbf{9}$$
**惊人的呼应**：回头看手算例子 2 中的 $L_{33} = 3$——$L_{33}^2 = \mathbf{9}$ 正好就是 $S$！本质上，**Cholesky 分解每消去一列，剩下的右下角子矩阵就是当前的 Schur 补！** 方向 B 的双边 Schur 凝聚就是“先把 228 个线性闭环一次性消元打包，只留 24 维接触 Schur 补做非线性迭代”！

---

## ✅ 本章自检清单
1. 为什么隐式动力学系统 $\mathbf{M} + \Delta t^2 \mathbf{K}$ 必然是 SPD，从而使线性方程求解等价于最小化能量范数误差？
2. 为什么 $\kappa(\mathbf{A}) = 10^7$ 的系统在 FP32 下必然损失 6–7 位有效数字？
3. 给定 $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$，请不看正文写出精确计算 $\mathbf{S} = \mathbf{D} - \mathbf{B}^\top \mathbf{A}^{-1}\mathbf{B}$ 并由 $\mathbf{y}$ 恢复 $\mathbf{x}$ 的三步公式。

> **下一篇**：[1.2 数值优化与约束 KKT 理论](02-optimization-and-kkt-theory.md)
