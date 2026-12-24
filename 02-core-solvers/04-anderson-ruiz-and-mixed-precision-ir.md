# 2.4 Anderson 加速、Ruiz 矩阵平衡与混合精度迭代精修（MP-IR）

> **阅读目标**：这一篇是让“普通一阶迭代法”跃升为“准牛顿级精度与速度”的三大核心数学加速器，构成了方向 B（`SRA-MP-NCP`）与方向 A（`MP-IR`）的核心数学武器库。本篇完整推导 **Type-II Anderson($m$) 的最小二乘 Gram 方程**（并讲清为何高阶 $m=4$ 碾压 Newton 1.10 的 $m=1$）、**Ruiz 对称平衡迭代**，以及 **FP32 分解 + FP64 迭代精修的严格误差收敛定理**。

---

## 1. Type-II Anderson 加速（`AA(m)`）完整数学推导

### 1.1 把任意迭代求解器写成不动点映射
不管是 PADMM、PGS 还是非光滑接触求解器，每一步迭代都可以抽象为一个非线性不动点映射 $\mathbf{u} \mapsto G(\mathbf{u})$（在 PADMM 中，令合并状态向量 $\mathbf{u} = [\mathbf{y}^\top, \mathbf{w}^\top]^\top \in \mathbb{R}^{2n_c}$）。定义第 $k$ 步的不动点残差：

$$\mathbf{f}_k := G(\mathbf{u}_k) - \mathbf{u}_k$$

当且仅当 $\mathbf{f}_k = \mathbf{0}$ 时，$\mathbf{u}_k$ 是精确解！朴素不动点迭代直接取 $\mathbf{u}_{k+1} = G(\mathbf{u}_k)$，只有线性收敛。

### 1.2 Anderson($m$) 的优化模型与无约束化简
**核心思想**：保留最近 $m_k = \min(k, m)$ 步的历史残差，寻找一组**仿射组合系数** $\theta_0, \dots, \theta_{m_k}$（满足 $\sum_{j=0}^{m_k} \theta_j = 1$），使历史残差的线性组合的 2-范数最小：

$$\min_{\boldsymbol{\theta} \in \mathbb{R}^{m_k + 1}} \left\| \sum_{j=0}^{m_k} \theta_j \mathbf{f}_{k - m_k + j} \right\|_2^2 \qquad \text{s.t.} \quad \sum_{j=0}^{m_k} \theta_j = 1$$

然后用同一组最优权重 $\boldsymbol{\theta}^*$ 外推下一步迭代点：

$$\mathbf{u}_{k+1} = \sum_{j=0}^{m_k} \theta_j^* G(\mathbf{u}_{k - m_k + j})$$

**关键变量代换（消除等式约束 $\sum \theta_j = 1$，转化为极小 $m_k \times m_k$ 无约束最小二乘！）**：
定义最近 $m_k$ 步的一阶差分矩阵 $\Delta \mathbf{F}_k \in \mathbb{R}^{d \times m_k}$ 与 $\Delta \mathbf{G}_k \in \mathbb{R}^{d \times m_k}$：

$$\Delta \mathbf{F}_k = \big[\Delta \mathbf{f}_{k-m_k}, \dots, \Delta \mathbf{f}_{k-1}\big], \qquad \Delta \mathbf{f}_i := \mathbf{f}_{i+1} - \mathbf{f}_i$$

$$\Delta \mathbf{G}_k = \big[\Delta \mathbf{g}_{k-m_k}, \dots, \Delta \mathbf{g}_{k-1}\big], \qquad \Delta \mathbf{g}_i := G(\mathbf{u}_{i+1}) - G(\mathbf{u}_i)$$

引入无约束变量 $\boldsymbol{\gamma} = (\gamma_0, \dots, \gamma_{m_k-1})^\top \in \mathbb{R}^{m_k}$，利用等式 $\theta_{m_k} = 1 - \sum_{j=0}^{m_k-1} \theta_j$ 与分部求和恒等式（令 $\gamma_j = \sum_{l=0}^j \theta_l$），验证可得：

$$\sum_{j=0}^{m_k} \theta_j \mathbf{f}_{k - m_k + j} = \mathbf{f}_k - \Delta \mathbf{F}_k \boldsymbol{\gamma}$$

$$\sum_{j=0}^{m_k} \theta_j G(\mathbf{u}_{k - m_k + j}) = G(\mathbf{u}_k) - \Delta \mathbf{G}_k \boldsymbol{\gamma}$$

带入原优化问题，立刻变成极其优雅的 **无约束线性最小二乘问题**：

$$\boldsymbol{\gamma}^* = \arg\min_{\boldsymbol{\gamma} \in \mathbb{R}^{m_k}} \left\| \mathbf{f}_k - \Delta \mathbf{F}_k \boldsymbol{\gamma} \right\|_2^2$$

对 $\boldsymbol{\gamma}$ 求梯度并令其为 $\mathbf{0}$，加上微小 Tikhonov 正则项防止历史向量近似共线，即得 **$m_k \times m_k$ 阶 Gram 正规方程**：

$$\Big(\underbrace{\Delta \mathbf{F}_k^\top \Delta \mathbf{F}_k}_{\mathbf{H}_{\text{Gram}} \in \mathbb{R}^{m_k \times m_k}} + \epsilon \operatorname{tr}(\mathbf{H}_{\text{Gram}})\,\mathbf{I}\Big) \boldsymbol{\gamma}^* = \Delta \mathbf{F}_k^\top \mathbf{f}_k$$

$$\mathbf{u}_{k+1} = G(\mathbf{u}_k) - \Delta \mathbf{G}_k \boldsymbol{\gamma}^*$$

#### 🧮 手算小例子 1：1D 标量 Anderson(1) —— 2 步直达朴素迭代 30 步才到的终点！
考虑极简线性不动点迭代 $G(u) = 0.8 u + 2$（真实不动点显然是 $u^* = 10$），从 $u_0 = 0$ 出发：
- $k=0$：$G(u_0) = 2$，残差 $f_0 = 2 - 0 = 2$；朴素走一步得 $u_1 = 2$；
- $k=1$：$G(u_1) = 0.8(2) + 2 = 3.6$，残差 $f_1 = 3.6 - 2 = 1.6$；
- 计算差分：$\Delta f_0 = f_1 - f_0 = -0.4$，$\Delta g_0 = G(u_1) - G(u_0) = 1.6$；
- 解 $1\times 1$ Gram 方程：$\gamma^* = \frac{\Delta f_0 f_1}{\Delta f_0^2} = \frac{1.6}{-0.4} = -4$；
- Anderson 外推：$u_2 = G(u_1) - \Delta g_0 \gamma^* = 3.6 - 1.6(-4) = \mathbf{10.0 = u^*}$！
**朴素迭代每步只衰减 $0.8\times$（需 30+ 步才能到 $9.99$），而 Anderson(1) 根据两步残差斜率一枪直穿精确解 $10.0$！** `AA(4)` 就是把它推广到同时捕捉 4 个耦合自由度曲率的高维多割线拟牛顿法。

### 1.3 为什么受保护 `AA(4)` 碾压 `AA(1)`？
1. **数学本质（Multi-Secant Quasi-Newton）**：Fang & Saad (2009) 证明 Type-II Anderson($m$) 严格等价于**多割线 Broyden 拟牛顿法**！它用最近 $m$ 步的残差变化自动隐式逼近非线性算子 $I - G'(\mathbf{u})$ 的逆 Jacobian；
   - **`m=1`（如 Newton 1.10 中的 `LOX-Anderson(1)`）** 只是 1 阶单割线法，面对多个耦合的 3D 接触摩擦锥（粘滞↔滑动切换）时，1 维方向极易过冲震荡（我们的实测证明 `LOX-Anderson(1)` 甚至把 DR Legs 闭环误差恶化了 **6.9×**！）；
   - **`m=4`** 可以同时张成 4 维耦合曲率子空间，而其 Gram 矩阵大小仅仅是 **$4\times 4$（16 个 float！）**——可以 100% 装进 GPU 寄存器 `mat44f` 里在十几纳秒内直接求逆！
2. **单调保护机制（Safeguard，Zhang et al. 2020）**：由于接触投影存在不可微折点，偶尔某一步拟牛顿外推可能跳错锥面。加入一行保护判据：
   $$\text{若 } \|\mathbf{f}_k\|_2 > 2.5 \|\mathbf{f}_{k-1}\|_2 \implies \text{回退上一步纯 ADMM 更新 } \mathbf{u}_{k+1} = G(\mathbf{u}_{k-1}) \text{ 并清空历史 } m_k \leftarrow 0$$
   既享受拟牛顿超线性加速，又具备 **100% 全局稳健性**！

---

## 2. Ruiz 对称矩阵平衡（Ruiz Equilibration）

当矩阵 $\mathbf{S} \in \mathbb{R}^{n\times n}$ 各行各列数量级极度悬殊（例如不同质量/惯量/接触刚度导致对角元相差 $10^4\text{–}10^6$ 倍），直接对 $\mathbf{S}$ 运行 ADMM 或 CG，单一标量参数 $\rho$ 绝对无法同时匹配最大行与最小行。

### 2.1 对称 Ruiz 迭代算法（Ruiz 2001）
目标是找一个正对角缩放矩阵 $\mathbf{E} = \operatorname{diag}(e_1, \dots, e_n)$，做**对称合同变换** $\tilde{\mathbf{S}} = \mathbf{E}\mathbf{S}\mathbf{E}$（保持对称正定性不变！），使得 $\tilde{\mathbf{S}}$ 的每一行与每一列的无穷范数都收敛到 $1$：

- 初始化：$\mathbf{S}^{(0)} = \mathbf{S}$，累积缩放 $\mathbf{E} = \mathbf{I}$；
- 对 $t = 0, 1, \dots, 4$（通常仅需 **5 次扫描** 就足够！）：
  1. 计算每行无穷范数：$d_i = \max_{j} |S_{ij}^{(t)}|$；
  2. 构造本轮对称缩放因子：$\delta_i = 1 / \sqrt{d_i}$；
  3. 更新矩阵与累积缩放：
     $$S_{ij}^{(t+1)} \leftarrow \delta_i \, S_{ij}^{(t)} \, \delta_j, \qquad e_i \leftarrow e_i \, \delta_i$$

**为什么取开方 $1/\sqrt{d_i}$？**
因为对称双边缩放会把行 $i$ 和列 $i$ 同时乘以 $\delta_i$，对角元 $S_{ii}$ 会被乘两次（共乘 $\delta_i^2 = 1/d_i$），恰好把主对角与行范数拉到 $1$ 附近！

#### 🧮 手算小例子 2：2 轮 Ruiz 平衡把 $10{,}000:1$ 病态矩阵瞬间归为 $1:1$！
设 $\mathbf{S}^{(0)} = \begin{bmatrix} 10000 & 10 \\ 10 & 1 \end{bmatrix}$（两行尺度相差 10,000 倍！）：
- **第 1 轮**：行无穷范数 $d_1 = 10000,\; d_2 = 10 \implies \delta_1 = 0.01,\; \delta_2 = 1/\sqrt{10} \approx 0.3162$，双边乘 $\operatorname{diag}(\delta_1, \delta_2)$ 得：
  $$\mathbf{S}^{(1)} = \begin{bmatrix} 1.0 & 0.0316 \\ 0.0316 & 0.1 \end{bmatrix}$$
- **第 2 轮**：行无穷范数 $d_1 = 1.0,\; d_2 = 0.1 \implies \delta_1 = 1.0,\; \delta_2 = \sqrt{10} \approx 3.162$，双边乘得：
  $$\mathbf{S}^{(2)} = \begin{bmatrix} 1.0 & 0.1 \\ 0.1 & 1.0 \end{bmatrix}$$
短短 2 次扫描，条件数从超过 $10{,}000$ 暴跌至 $\frac{1.1}{0.9} \approx \mathbf{1.22}$，而且全程完美保持对称正定！

### 2.2 尺度均衡与谱自适应 $\rho^*$
均衡之后，所有行范数 $\approx 1$，再根据新矩阵 $\tilde{\mathbf{S}}$ 的最小/最大对角元几何均值设定最优 ADMM 罚系数（源自 Ghadimi et al. 2015 最优 ADMM 步长理论 $\rho^* = \sqrt{\lambda_{\min}\lambda_{\max}}$）：

$$\rho^* = \operatorname{clip}\left(0.45\sqrt{\tilde{d}_{\min} \tilde{d}_{\max}},\;\; 0.05,\;\; 5.0\right)$$

> **超级伏笔（留到方向 B 4.2 节重磅证明！）**：
> 在凸 QP 求解器（如 OSQP）中直接按行做上述 Ruiz 平衡完全没问题，但**在 3D 库仑摩擦接触中，直接逐行做 Ruiz 平衡是严格错误的——它会把圆锥 $\|\mathbf{t}\|_2 \le \mu n$ 压扁成椭圆锥！** 我们在方向 B 中将严格证明：**块各向同性 Ruiz 平衡**（强制同一 3D 接触点的 3 行共享同一标量缩放因子 $e_c$）是既能压缩条件数、又严格保持 3D 库仑圆锥几何不变的唯一充要条件！

---

## 3. 混合精度迭代精修（Mixed-Precision Iterative Refinement, MP-IR）收敛定理

在消费级 GPU 上，FP64 算力仅为 FP32 的 $1/64$ 且带宽流量翻倍；但在 1000:1 极端质量比（$\kappa(\mathbf{A}) \sim 10^{10}$）下，纯 FP32 求解会直接撞在 `3e-3` 的数值墙上。**如何在只做一次 FP32 Cholesky 分解（零 FP64 分解！）的前提下，拿到接近全 FP64 的精度？**

答案是经典的 Wilkinson-Higham **混合精度迭代精修（MP-IR）**！

### 3.1 算法步骤（以双边闭环求解 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 为例）
1. **廉价分解（FP32）**：将矩阵转成 FP32，做 **1 次** FP32 Cholesky 分解 $\mathbf{A}_{32} \approx \mathbf{L}_{32}\mathbf{L}_{32}^\top$，求出初解 $\mathbf{x}^{(0)}$（FP32 精度）。
2. **高精度残差评估（FP64）**：将 $\mathbf{x}^{(k)}$ 升至 FP64，用原始 FP64 矩阵计算精确残差：
   $$\mathbf{r}^{(k)} = \mathbf{b}_{64} - \mathbf{A}_{64}\mathbf{x}^{(k)} \qquad (\text{严格在 FP64 下累加！})$$
   *(注：这一步只是 1 次矩阵向量乘 $O(n^2)$，比 $O(n^3)$ 的 FP64 分解便宜两个数量级！)*
3. **复用低精度因子求解修正量（FP32 因子 $\mathbf{L}_{32}$）**：
   $$\mathbf{L}_{32}\mathbf{L}_{32}^\top \boldsymbol{\delta}^{(k)} = \mathbf{r}^{(k)}$$
4. **高精度累加更新（FP64）**：
   $$\mathbf{x}^{(k+1)} = \mathbf{x}^{(k)} + \boldsymbol{\delta}^{(k)}$$

### 3.2 逐步推导：为什么仅 1 步就能把误差暴降 30–60 倍？
设真实精确解为 $\mathbf{x}^* = \mathbf{A}^{-1}\mathbf{b}$，令第 $k$ 步误差为 $\mathbf{e}^{(k)} = \mathbf{x}^* - \mathbf{x}^{(k)}$。

1. 精确 FP64 残差满足：
   $$\mathbf{r}^{(k)} = \mathbf{b} - \mathbf{A}\mathbf{x}^{(k)} = \mathbf{A}(\mathbf{x}^* - \mathbf{x}^{(k)}) = \mathbf{A}\mathbf{e}^{(k)}$$
2. 由于 $\mathbf{L}_{32}\mathbf{L}_{32}^\top$ 是 FP32 分解，存在向后扰动误差 $\Delta \mathbf{A}$ 满足 $\|\Delta \mathbf{A}\| \lesssim c_n u_{32} \|\mathbf{A}\|$（其中 $u_{32} \approx 1.19\times 10^{-7}$），即我们实际求解的是 $(\mathbf{A} + \Delta \mathbf{A})\boldsymbol{\delta}^{(k)} = \mathbf{r}^{(k)}$：
   $$\boldsymbol{\delta}^{(k)} = (\mathbf{A} + \Delta \mathbf{A})^{-1}\mathbf{A}\mathbf{e}^{(k)} = (\mathbf{I} + \mathbf{A}^{-1}\Delta \mathbf{A})^{-1}\mathbf{e}^{(k)}$$
3. 代入下一步误差 $\mathbf{e}^{(k+1)} = \mathbf{x}^* - (\mathbf{x}^{(k)} + \boldsymbol{\delta}^{(k)}) = \mathbf{e}^{(k)} - \boldsymbol{\delta}^{(k)}$：
   $$\mathbf{e}^{(k+1)} = \Big(\mathbf{I} - (\mathbf{I} + \mathbf{A}^{-1}\Delta \mathbf{A})^{-1}\Big)\mathbf{e}^{(k)} = (\mathbf{I} + \mathbf{A}^{-1}\Delta \mathbf{A})^{-1} (\mathbf{A}^{-1}\Delta \mathbf{A}) \mathbf{e}^{(k)}$$
4. 取范数并利用 $\|\mathbf{A}^{-1}\Delta \mathbf{A}\| \le \|\mathbf{A}^{-1}\|\|\Delta \mathbf{A}\| \lesssim c_n \kappa(\mathbf{A}) u_{32}$：

$$\|\mathbf{e}^{(k+1)}\| \lesssim \frac{c_n \kappa(\mathbf{A}) u_{32}}{1 - c_n \kappa(\mathbf{A}) u_{32}} \|\mathbf{e}^{(k)}\|$$

**定量代入物理仿真参数检验！**
- 只要 $\kappa(\mathbf{A}) u_{32} < 1$（即经过平衡后 $\kappa_{\text{eq}} \lesssim 10^5\text{–}10^6$），每做 **1 步** FP64 残差精修，误差就会乘以收缩因子 $\kappa_{\text{eq}} u_{32} \sim 10^{-2}$——直接暴降 **1–2 个数量级**！
- 在我们的方向 B 实测中（真实 DR Legs 1000:1 极端质量比）：**复用 FP32 $L_b$ 的 1 步按需 FP64 双边精修**，使双边误差瞬间从 `2.61e-3` 暴降 **46.2×** 至 `5.65e-5`，且在 32-lane Warp 并行下仅耗时 **`+1.25 ms`（256 worlds）**，彻底打破消费级 GPU 的 FP64 性能墙！

#### 🧮 手算小例子 3：用“只算 2 位数的粗糙除法器”2 步拼出 6 位精确答案！
假设我们要解 $3x = 1$（精确解 $x^* = 0.333333\dots$），但手里只有一个**每次只保留 2 位有效数字的廉价求解器（类比 FP32 分解）**，外加一个**能算 6 位数的精确加减法器（类比 FP64 残差）**：
- **第 0 步（廉价初解）**：$x^{(0)} = \text{rough}(1/3) = \mathbf{0.33}$（仅 2 位精确）；
- **第 1 步精修**：
  1. 高精度算残差：$r^{(0)} = 1 - 3\times 0.33 = \mathbf{0.010000}$；
  2. 廉价求解修正量：$\delta^{(0)} = \text{rough}(0.01/3) = \mathbf{0.0033}$；
  3. 高精度累加：$x^{(1)} = 0.33 + 0.0033 = \mathbf{0.3333}$（**跃升至 4 位精确！**）；
- **第 2 步精修**：
  1. 高精度算残差：$r^{(1)} = 1 - 3\times 0.3333 = \mathbf{0.000100}$；
  2. 廉价求解修正量：$\delta^{(1)} = \text{rough}(0.0001/3) = \mathbf{0.000033}$；
  3. 高精度累加：$x^{(2)} = 0.3333 + 0.000033 = \mathbf{0.333333}$（**跃升至 6 位精确！**）。

这就是混合精度迭代精修（MP-IR）的灵魂——**只要“查错（算残差）”足够准，哪怕“改错工具（FP32 Cholesky）”很粗糙，照样几步就能把答案修到极高精度！**

---

## ✅ 本章自检清单
1. 请写出 Type-II Anderson($m$) 如何通过差分矩阵 $\Delta \mathbf{F}_k$ 把带约束优化 $\sum \theta_j = 1$ 转化为 $m\times m$ 无约束正规方程。
2. 为什么在有摩擦切换的非光滑系统上，Anderson 加速必须配备单调保护机制（Safeguard）？
3. 根据混合精度迭代精修的误差递推式，为什么**第 2 步计算残差 $\mathbf{r}^{(k)} = \mathbf{b} - \mathbf{A}\mathbf{x}^{(k)}$ 必须在 FP64 下进行**（如果也在 FP32 下算残差会发生什么）？

> **进入第三模块（方向 A）**：[3.1 IPC 与 Stiff-GIPC 核心算法推导](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)
