# 2.1 共轭梯度法（PCG）、Lanczos 三对角化与跨牛顿谱消元

> **阅读目标**：彻底推导大型稀疏 SPD 线性方程组 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 的王者算法——预处理共轭梯度法（PCG），并一步步证明两个令方向 A（`Ritz-Cheb-IPC`）实现跨越式突破的核心定理：① 如何**零额外矩阵乘法**直接从 PCG 标量还原 Lanczos 三对角阵 $\mathbf{T}_m$ 提取最慢特征向量；② 如何通过 **$\mathbf{A}$-正交 Galerkin 谱消元** 把拖慢收敛的病态小特征值从系统里彻底抹除。

---

## 1. 为什么最速下降法在病态系统上会“锯齿震荡”？

回顾 [1.1 节](../01-foundations/01-linear-algebra-and-conditioning.md)：当 $\mathbf{A} \succ \mathbf{0}$ 时，解 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 等价于最小化二次碗形能量 $\phi(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{A} \mathbf{x} - \mathbf{b}^\top \mathbf{x}$。其负梯度恰好就是当前线性**残差（Residual）**：

$$\mathbf{r}_k := \mathbf{b} - \mathbf{A}\mathbf{x}_k = -\nabla \phi(\mathbf{x}_k)$$

最速下降法每步沿 $\mathbf{r}_k$ 做精确一维线搜索：$\mathbf{x}_{k+1} = \mathbf{x}_k + \alpha_k \mathbf{r}_k$，使 $\frac{d}{d\alpha}\phi(\mathbf{x}_k + \alpha \mathbf{r}_k) = 0 \implies \mathbf{r}_{k+1}^\top \mathbf{r}_k = 0$。这意味着下一步方向必须和当前方向严格垂直（$90^\circ$）。当条件数 $\kappa(\mathbf{A}) = 10^6$（能量等值面是 1000:1 的极窄峡谷）时，搜索轨迹会在峡谷两侧疯狂做“之字形”来回撞墙，每步误差衰减因子高达 $\frac{\kappa - 1}{\kappa + 1} \approx 1 - 2\times 10^{-6}$——需约 **百万步** 才能收敛！

---

## 2. 共轭梯度法（CG）的严格推导

### 2.1 核心思想：$\mathbf{A}$-共轭方向（$\mathbf{A}$-Conjugacy）
如果一组非零搜索方向 $\mathbf{p}_0, \mathbf{p}_1, \dots, \mathbf{p}_{n-1} \in \mathbb{R}^n$ 满足彼此关于 $\mathbf{A}$ 正交（即 **$\mathbf{A}$-共轭**）：

$$\mathbf{p}_i^\top \mathbf{A} \mathbf{p}_j = 0 \qquad (\forall i \ne j)$$

那么在 $\mathbf{A}$-内积空间里，这个 1000:1 的窄峡谷被完美还原成了**正球体**！沿第 $k$ 个方向 $\mathbf{p}_k$ 做一次最优更新后，在后续所有步骤中**永远不会破坏已经在 $\mathbf{p}_k$ 方向上消除掉的误差**！

**数学验证（精确步长 $\alpha_k$ 推导）**：
设误差 $\mathbf{e}_k = \mathbf{x}^* - \mathbf{x}_k$（注意 $\mathbf{A}\mathbf{e}_k = \mathbf{b} - \mathbf{A}\mathbf{x}_k = \mathbf{r}_k$）。令 $\mathbf{x}_{k+1} = \mathbf{x}_k + \alpha_k \mathbf{p}_k$，使 $\phi(\mathbf{x}_k + \alpha \mathbf{p}_k)$ 最小化：

$$\frac{d}{d\alpha}\phi(\mathbf{x}_k + \alpha \mathbf{p}_k) = (\mathbf{A}\mathbf{x}_k + \alpha \mathbf{A}\mathbf{p}_k - \mathbf{b})^\top \mathbf{p}_k = -\mathbf{r}_k^\top \mathbf{p}_k + \alpha \mathbf{p}_k^\top \mathbf{A} \mathbf{p}_k = 0$$

解得最优步长：

$$\alpha_k = \frac{\mathbf{r}_k^\top \mathbf{p}_k}{\mathbf{p}_k^\top \mathbf{A} \mathbf{p}_k}$$

此时残差更新为 $\mathbf{r}_{k+1} = \mathbf{b} - \mathbf{A}(\mathbf{x}_k + \alpha_k \mathbf{p}_k) = \mathbf{r}_k - \alpha_k \mathbf{A}\mathbf{p}_k$。

### 2.2 如何用短递推（只记前 1 步！）构造全部 $\mathbf{A}$-共轭方向？
按常理，要让新方向 $\mathbf{p}_{k+1}$ 与**之前所有** $\mathbf{p}_0, \dots, \mathbf{p}_k$ 都 $\mathbf{A}$-共轭，似乎需要做完整的 Gram-Schmidt 正交化（存下所有历史向量）。CG 最神奇的魔法在于：利用 Krylov 子空间 $\mathcal{K}_{k+1}(\mathbf{A}, \mathbf{r}_0) = \operatorname{span}\{\mathbf{r}_0, \mathbf{A}\mathbf{r}_0, \dots, \mathbf{A}^k \mathbf{r}_0\}$ 的对称性，**新残差 $\mathbf{r}_{k+1}$ 自动与之前所有残差正交（$\mathbf{r}_{k+1}^\top \mathbf{r}_j = 0,\; \forall j \le k$）**，因此只需对前一个方向 $\mathbf{p}_k$ 消去分量：

$$\mathbf{p}_{k+1} = \mathbf{r}_{k+1} + \beta_k \mathbf{p}_k$$

**逐步推导 $\beta_k$**：
1. 强制要求 $\mathbf{p}_{k+1}$ 与 $\mathbf{p}_k$ 满足 $\mathbf{A}$-共轭，即 $\mathbf{p}_k^\top \mathbf{A} \mathbf{p}_{k+1} = 0$：
   $$\mathbf{p}_k^\top \mathbf{A} (\mathbf{r}_{k+1} + \beta_k \mathbf{p}_k) = 0 \implies \beta_k = -\frac{\mathbf{r}_{k+1}^\top \mathbf{A} \mathbf{p}_k}{\mathbf{p}_k^\top \mathbf{A} \mathbf{p}_k}$$
2. 利用残差递推式 $\mathbf{r}_{k+1} = \mathbf{r}_k - \alpha_k \mathbf{A}\mathbf{p}_k$，反解出 $\mathbf{A}\mathbf{p}_k = \frac{1}{\alpha_k}(\mathbf{r}_k - \mathbf{r}_{k+1})$，代入分子：
   $$\mathbf{r}_{k+1}^\top \mathbf{A} \mathbf{p}_k = \frac{1}{\alpha_k}\mathbf{r}_{k+1}^\top (\mathbf{r}_k - \mathbf{r}_{k+1}) = -\frac{1}{\alpha_k}\mathbf{r}_{k+1}^\top \mathbf{r}_{k+1} \qquad (\text{因为 } \mathbf{r}_{k+1}^\top \mathbf{r}_k = 0)$$
3. 同时因为 $\mathbf{p}_k = \mathbf{r}_k + \beta_{k-1}\mathbf{p}_{k-1}$ 且 $\mathbf{r}_k^\top \mathbf{p}_{k-1} = 0$，可得 $\mathbf{r}_k^\top \mathbf{p}_k = \mathbf{r}_k^\top \mathbf{r}_k$，故 $\alpha_k \mathbf{p}_k^\top \mathbf{A}\mathbf{p}_k = \mathbf{r}_k^\top \mathbf{r}_k$。代回 $\beta_k$ 式即得极其简洁的 Fletcher-Reeves 公式：

$$\alpha_k = \frac{\mathbf{r}_k^\top \mathbf{r}_k}{\mathbf{p}_k^\top \mathbf{A} \mathbf{p}_k}, \qquad \beta_k = \frac{\mathbf{r}_{k+1}^\top \mathbf{r}_{k+1}}{\mathbf{r}_k^\top \mathbf{r}_k}$$

#### 🧮 手算小例子 1：亲手跑一遍 $2\times 2$ CG——2 步直达精确解！
求解 $\mathbf{A}\mathbf{x} = \mathbf{b}$，其中 $\mathbf{A} = \begin{bmatrix} 4 & 0 \\ 0 & 1 \end{bmatrix},\; \mathbf{b} = \begin{bmatrix} 4 \\ 1 \end{bmatrix}$（精确解 $\mathbf{x}^* = [1, 1]^\top$），从 $\mathbf{x}_0 = [0, 0]^\top$ 出发：
- **第 0 步**：$\mathbf{r}_0 = \mathbf{p}_0 = [4, 1]^\top$，$\gamma_0 = 4^2+1^2 = 17$，$\mathbf{A}\mathbf{p}_0 = [16, 1]^\top$，$\mathbf{p}_0^\top \mathbf{A}\mathbf{p}_0 = 65$：
  $$\alpha_0 = \frac{17}{65}, \qquad \mathbf{x}_1 = \begin{bmatrix} 68/65 \\ 17/65 \end{bmatrix}, \qquad \mathbf{r}_1 = \mathbf{r}_0 - \alpha_0\mathbf{A}\mathbf{p}_0 = \frac{12}{65}\begin{bmatrix} -1 \\ 4 \end{bmatrix}$$
  *(核对：$\mathbf{r}_1^\top \mathbf{r}_0 = \frac{12}{65}(-4+4) = 0$，新旧残差严格正交！)*
- **第 1 步**：$\gamma_1 = \frac{144\times 17}{65^2}$，$\beta_0 = \frac{\gamma_1}{\gamma_0} = \frac{144}{65^2}$（注意 $\sqrt{\beta_0} = \frac{12}{65}$！），新共轭方向：
  $$\mathbf{p}_1 = \mathbf{r}_1 + \beta_0\mathbf{p}_0 = \frac{12\times 17}{65^2}\begin{bmatrix} -1 \\ 16 \end{bmatrix}$$
  *(核对 $\mathbf{A}$-共轭：$\mathbf{p}_0^\top \mathbf{A}\mathbf{p}_1 \propto [4,1]\cdot[-4,16] = 0$！)*
  算得 $\alpha_1 = \frac{65}{68}$，更新：
  $$\mathbf{x}_2 = \begin{bmatrix} 68/65 \\ 17/65 \end{bmatrix} + \frac{65}{68}\cdot\frac{12\times 17}{65^2}\begin{bmatrix} -1 \\ 16 \end{bmatrix} = \begin{bmatrix} (68-3)/65 \\ (17+48)/65 \end{bmatrix} = \mathbf{\begin{bmatrix} 1 \\ 1 \end{bmatrix} = \mathbf{x}^*}$$
最速下降法会沿垂直锯齿无限逼近，而 CG 仅用 **2 步** 就零误差直达碗底！

### 2.3 CG 的收敛速率定理
通过 Chebyshev 多项式极小极大性质可以严格证明，CG 第 $k$ 步的 $\mathbf{A}$-能量误差满足：

$$\|\mathbf{x}^* - \mathbf{x}_k\|_{\mathbf{A}} \le 2 \left(\frac{\sqrt{\kappa(\mathbf{A})} - 1}{\sqrt{\kappa(\mathbf{A})} + 1}\right)^k \|\mathbf{x}^* - \mathbf{x}_0\|_{\mathbf{A}}$$

对比最速下降法，**条件数 $\kappa$ 被开了一次平方根 $\sqrt{\kappa}$！**（$\kappa = 10^6$ 时所需迭代从百万级骤降到数千步）。但如果 $\kappa = 10^6$，千步迭代在实时物理仿真中依然太慢——这就引出了**预条件（Preconditioning）**。

---

## 3. 预处理共轭梯度法（PCG）与 SPD 约束的必要性

### 3.1 预条件的本质
寻找一个容易求逆的 SPD 矩阵 $\mathbf{M} \approx \mathbf{A}$（称为预条件器），使变换后系统的条件数 $\kappa(\mathbf{M}^{-1}\mathbf{A}) \ll \kappa(\mathbf{A})$。

为了保持对称正定性以应用 CG，令 $\mathbf{M} = \mathbf{E}\mathbf{E}^\top$（例如 $\mathbf{E} = \mathbf{M}^{1/2}$），对原方程做**对称双边变换**：

$$\underbrace{\left(\mathbf{E}^{-1}\mathbf{A}\mathbf{E}^{-\top}\right)}_{\tilde{\mathbf{A}}\ \text{(仍为 SPD!)}} \underbrace{\left(\mathbf{E}^\top \mathbf{x}\right)}_{\tilde{\mathbf{x}}} = \underbrace{\mathbf{E}^{-1}\mathbf{b}}_{\tilde{\mathbf{b}}}$$

将标准 CG 写在 $(\tilde{\mathbf{A}}, \tilde{\mathbf{x}}, \tilde{\mathbf{b}})$ 上，再把变量代回原空间（定义预条件残差 $\mathbf{z}_k := \mathbf{M}^{-1}\mathbf{r}_k$），所有 $\mathbf{E}$ 和 $\mathbf{E}^\top$ **全部神奇地配对消去成 $\mathbf{M}^{-1}$**！得到标准 **PCG 算法**：

1. 初始化：$\mathbf{r}_0 = \mathbf{b} - \mathbf{A}\mathbf{x}_0$，$\mathbf{z}_0 = \mathbf{M}^{-1}\mathbf{r}_0$，$\mathbf{p}_0 = \mathbf{z}_0$，$\gamma_0 = \mathbf{r}_0^\top \mathbf{z}_0$；
2. 对 $k = 0, 1, \dots$：
   $$\mathbf{w}_k = \mathbf{A}\mathbf{p}_k, \qquad \alpha_k = \frac{\gamma_k}{\mathbf{p}_k^\top \mathbf{w}_k}$$
   $$\mathbf{x}_{k+1} = \mathbf{x}_k + \alpha_k \mathbf{p}_k, \qquad \mathbf{r}_{k+1} = \mathbf{r}_k - \alpha_k \mathbf{w}_k$$
   $$\mathbf{z}_{k+1} = \mathbf{M}^{-1}\mathbf{r}_{k+1}, \qquad \gamma_{k+1} = \mathbf{r}_{k+1}^\top \mathbf{z}_{k+1}$$
   $$\beta_k = \frac{\gamma_{k+1}}{\gamma_k}, \qquad \mathbf{p}_{k+1} = \mathbf{z}_{k+1} + \beta_k \mathbf{p}_k$$

> **重要警示（解释我们实验 A2-b 的负向教训！）**：
> 上述推导严格依赖 $\mathbf{M}$ 本身**对称且严格正定**！如果某预条件器失去对称性或因 FP32 舍入出现负特征值，内积 $\gamma_k = \mathbf{r}_k^\top \mathbf{M}^{-1} \mathbf{r}_k$ 可能变为负数或破坏正交性，PCG 立刻停滞甚至发散！这就是为什么我们在方向 A 中特意采用**对称的 Chebyshev 前后平滑**与 **FP64 精确粗网格求解**来保证 `Cheb-V-MAS` 严格对称正定。

---

## 4. 零额外 SpMV：从 PCG 标量直接导出 Lanczos 三对角阵 $\mathbf{T}_m$

这是方向 A 原创算法 **Ritz-Cheb-IPC** 中“跨牛顿谱回收”的数学灵魂！在运行 PCG 的过程中，**其实你在后台已经免费把预条件算子 $\mathbf{M}^{-1}\mathbf{A}$ 的主特征值与特征向量算了一遍**！

### 逐步推导
记归一化预条件残差基向量：

$$\mathbf{v}_k := \frac{\mathbf{z}_k}{\sqrt{\gamma_k}} = \frac{\mathbf{M}^{-1}\mathbf{r}_k}{\sqrt{\mathbf{r}_k^\top \mathbf{M}^{-1}\mathbf{r}_k}}, \qquad (k = 0, 1, \dots, m-1)$$

它们关于 $\mathbf{M}$-内积严格标准正交：$\mathbf{v}_i^\top \mathbf{M} \mathbf{v}_j = \delta_{ij}$。

1. 从 PCG 的残差更新 $\mathbf{r}_{k+1} = \mathbf{r}_k - \alpha_k \mathbf{A}\mathbf{p}_k$ 两边左乘 $\mathbf{M}^{-1}$：
   $$\mathbf{z}_{k+1} = \mathbf{z}_k - \alpha_k \mathbf{M}^{-1}\mathbf{A}\mathbf{p}_k \implies \mathbf{M}^{-1}\mathbf{A}\mathbf{p}_k = \frac{1}{\alpha_k}(\mathbf{z}_k - \mathbf{z}_{k+1})$$
2. 又由搜索方向递推 $\mathbf{p}_k = \mathbf{z}_k + \beta_{k-1}\mathbf{p}_{k-1}$（约定 $\beta_{-1}=0$），两边左乘 $\mathbf{M}^{-1}\mathbf{A}$ 得：
   $$\mathbf{M}^{-1}\mathbf{A}\mathbf{z}_k = \mathbf{M}^{-1}\mathbf{A}\mathbf{p}_k - \beta_{k-1}\mathbf{M}^{-1}\mathbf{A}\mathbf{p}_{k-1}$$
3. 将步骤 1 代入步骤 2 的两项：
   $$\mathbf{M}^{-1}\mathbf{A}\mathbf{z}_k = \frac{1}{\alpha_k}(\mathbf{z}_k - \mathbf{z}_{k+1}) - \frac{\beta_{k-1}}{\alpha_{k-1}}(\mathbf{z}_{k-1} - \mathbf{z}_k) = -\frac{\beta_{k-1}}{\alpha_{k-1}}\mathbf{z}_{k-1} + \left(\frac{1}{\alpha_k} + \frac{\beta_{k-1}}{\alpha_{k-1}}\right)\mathbf{z}_k - \frac{1}{\alpha_k}\mathbf{z}_{k+1}$$
4. 两边同除以 $\sqrt{\gamma_k}$，并利用 $\frac{\sqrt{\gamma_{k+1}}}{\sqrt{\gamma_k}} = \sqrt{\beta_k}$ 与 $\frac{\sqrt{\gamma_{k-1}}}{\sqrt{\gamma_k}} = \frac{1}{\sqrt{\beta_{k-1}}}$ 化简，立得 **三项 Lanczos 递推关系**：

$$\mathbf{M}^{-1}\mathbf{A}\mathbf{v}_k = -\frac{\sqrt{\beta_{k-1}}}{\alpha_{k-1}}\mathbf{v}_{k-1} + \left(\frac{1}{\alpha_k} + \frac{\beta_{k-1}}{\alpha_{k-1}}\right)\mathbf{v}_k - \frac{\sqrt{\beta_k}}{\alpha_k}\mathbf{v}_{k+1}$$

写成矩阵形式 $\mathbf{M}^{-1}\mathbf{A}\mathbf{V}_m = \mathbf{V}_m \mathbf{T}_m + \text{秩-1 尾项}$，其中 **对称三对角 Lanczos 矩阵** $\mathbf{T}_m \in \mathbb{R}^{m\times m}$ 完全由 PCG 已经算出的标量 $(\alpha_k, \beta_k)$ 拼成：

$$\mathbf{T}_m = \begin{bmatrix}
\frac{1}{\alpha_0} & -\frac{\sqrt{\beta_0}}{\alpha_0} & & \\
-\frac{\sqrt{\beta_0}}{\alpha_0} & \frac{1}{\alpha_1} + \frac{\beta_0}{\alpha_0} & -\frac{\sqrt{\beta_1}}{\alpha_1} & \\
& \ddots & \ddots & -\frac{\sqrt{\beta_{m-2}}}{\alpha_{m-2}} \\
& & -\frac{\sqrt{\beta_{m-2}}}{\alpha_{m-2}} & \frac{1}{\alpha_{m-1}} + \frac{\beta_{m-2}}{\alpha_{m-2}}
\end{bmatrix}$$

对这个极小的 $m \times m$（如 $m \le 60$）三对角矩阵做一次几乎零成本的特征分解 $\mathbf{T}_m \mathbf{s}_j = \theta_j \mathbf{s}_j$，取最小的 $r = 6$ 个特征值对应的 **Ritz 向量** $\mathbf{u}_j = \mathbf{V}_m \mathbf{s}_j$，就**零额外 SpMV** 精准抓住了预条件系统 $\mathbf{M}^{-1}\mathbf{A}$ 中最拖后腿的 6 个极低频/高刚度瓶颈模态！

#### 🧮 手算小例子 2：用上面手算的 3 个 CG 标量 $(\alpha_0, \alpha_1, \beta_0)$ 魔法般还原 $\mathbf{A}$ 的精确特征值！
把刚才手算例子 1 中顺手得到的 3 个标量 $\alpha_0 = \frac{17}{65},\; \alpha_1 = \frac{65}{68},\; \sqrt{\beta_0} = \frac{12}{65}$ 直接填进 $2\times 2$ Lanczos 矩阵 $\mathbf{T}_2$：
- $T_{11} = \frac{1}{\alpha_0} = \frac{65}{17}$；
- $T_{12} = T_{21} = -\frac{\sqrt{\beta_0}}{\alpha_0} = -\frac{12}{17}$；
- $T_{22} = \frac{1}{\alpha_1} + \frac{\beta_0}{\alpha_0} = \frac{68}{65} + \frac{144}{65\times 17} = \frac{20}{17}$。

于是 $\mathbf{T}_2 = \frac{1}{17}\begin{bmatrix} 65 & -12 \\ -12 & 20 \end{bmatrix}$。立刻检查它的迹与行列式：
$$\operatorname{tr}(\mathbf{T}_2) = \frac{65+20}{17} = \mathbf{5}, \qquad \det(\mathbf{T}_2) = \frac{65\times 20 - 12^2}{17^2} = \frac{1156}{289} = \mathbf{4}$$
特征方程 $\theta^2 - 5\theta + 4 = 0 \implies \theta_1 = \mathbf{4},\; \theta_2 = \mathbf{1}$ —— **与原矩阵 $\mathbf{A}=\operatorname{diag}(4,1)$ 的真实特征值一字不差完全相等，且没有多算哪怕一次矩阵乘法！**

---

## 5. $\mathbf{A}$-正交 Galerkin 谱消元（Deflated PCG）严格证明

拿到上一牛顿步提取的 $r=6$ 个瓶颈模态 $\mathbf{U} \in \mathbb{R}^{n\times r}$ 后，进入下一个牛顿步求解新矩阵 $\mathbf{A}_{\text{new}}\mathbf{x} = \mathbf{b}_{\text{new}}$（即使活跃接触集刚发生了 20% 的变化，整体网格的低频刚性模态依然高度相似！）。

### 算法三步曲与正交性证明
1. 计算 $\mathbf{W} = \mathbf{A}\mathbf{U}$（仅需 $r=6$ 次 SpMV）以及极小的 $r\times r$ 对称正定投影矩阵 $\mathbf{E} = \mathbf{U}^\top \mathbf{W} = \mathbf{U}^\top \mathbf{A} \mathbf{U}$。
2. **第 0 步精确 Galerkin 投影初值**：
   $$\mathbf{x}_0 = \mathbf{U}\mathbf{E}^{-1}\mathbf{U}^\top \mathbf{b}$$
   检验初值残差 $\mathbf{r}_0 = \mathbf{b} - \mathbf{A}\mathbf{x}_0$ 在子空间 $\mathbf{U}$ 上的投影：
   $$\mathbf{U}^\top \mathbf{r}_0 = \mathbf{U}^\top \mathbf{b} - \underbrace{(\mathbf{U}^\top \mathbf{A}\mathbf{U})}_{\mathbf{E}}\mathbf{E}^{-1}\mathbf{U}^\top \mathbf{b} = \mathbf{0}$$
   **结论**：在迭代开始前的第 0 步，误差在 $\operatorname{span}(\mathbf{U})$ 内的分量已经被**一次性精确清零**！
3. **迭代中保持搜索方向严格 $\mathbf{A}$-正交于 $\mathbf{U}$**：
   定义 $\mathbf{A}$-正交投影算子 $\mathbf{P}_D = \mathbf{I} - \mathbf{U}\mathbf{E}^{-1}\mathbf{W}^\top$，并修改搜索方向更新：
   $$\mathbf{p}_k = \mathbf{P}_D \mathbf{z}_k + \beta_{k-1}\mathbf{p}_{k-1} = \mathbf{z}_k - \mathbf{U}\mathbf{E}^{-1}(\mathbf{W}^\top \mathbf{z}_k) + \beta_{k-1}\mathbf{p}_{k-1}$$
   检验 $\mathbf{U}^\top \mathbf{A} \mathbf{p}_k$（假设 $\mathbf{U}^\top \mathbf{A}\mathbf{p}_{k-1} = \mathbf{0}$）：
   $$\mathbf{U}^\top \mathbf{A} \mathbf{p}_k = \mathbf{W}^\top \mathbf{z}_k - \underbrace{(\mathbf{W}^\top \mathbf{U})}_{\mathbf{E}}\mathbf{E}^{-1}\mathbf{W}^\top \mathbf{z}_k + \beta_{k-1}\cdot \mathbf{0} = \mathbf{0}$$
   **谱压缩效果**：由于所有搜索方向被锁死在 $\mathbf{U}$ 的 $\mathbf{A}$-正交补空间内，PCG 感受到的**有效条件数**从 $\frac{\lambda_{\max}}{\lambda_1}$ 直接锐减为：

$$\kappa_{\text{eff}} = \frac{\lambda_{\max}}{\lambda_{r+1}} \ll \frac{\lambda_{\max}}{\lambda_1}$$

这就是在我们的实验 A-SOTA-1 中，仅仅消去 $r=6$ 个模式就让后半程牛顿步的 PCG 迭代直降 **34%–41%**、末步残差再紧 **22.4×** 的严格数学原因！

---

## ✅ 本章自检清单
1. 为什么在 PCG 中，如果预条件器 $\mathbf{M}$ 失去对称正定性，算法可能彻底崩溃？
2. 请核对 Lanczos 三对角阵 $\mathbf{T}_m$ 的主对角元 $\frac{1}{\alpha_k} + \frac{\beta_{k-1}}{\alpha_{k-1}}$ 和次对角元 $-\frac{\sqrt{\beta_k}}{\alpha_k}$ 是如何从 PCG 两行递推式推导出来的。
3. 为什么谱消元的初值 $\mathbf{x}_0 = \mathbf{U}(\mathbf{U}^\top \mathbf{A}\mathbf{U})^{-1}\mathbf{U}^\top \mathbf{b}$ 只需计算一个 $6\times 6$ 小矩阵求逆，就能把最慢的 6 个全局模态误差清零？

> **下一篇**：[2.2 区域分解 Schwarz 与 Chebyshev 多项式平滑](02-schwarz-multigrid-and-chebyshev.md)
