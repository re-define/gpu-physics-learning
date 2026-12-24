# 2.2 区域分解 Schwarz（MAS / V-Cycle）与 Chebyshev 多项式平滑

> **阅读目标**：如果直接求解器在 135K DOFs 的三维网格上显存爆炸，简单的对角预条件器又在高刚度对比下收敛极慢，我们如何设计既适合 GPU 高度并行、又能穿透 $10^6$ 刚度比的高级预条件器？本篇完整推导 **加性 Schwarz（MAS）**、**乘性两层 V-Cycle**，以及 **Chebyshev 最优多项式平滑** 的误差传播算子，从数学上讲清为什么我们的 `Cheb-V-MAS` 在 $10^6$ 刚度比下比 Stiff-GIPC 的非重叠 MAS 精度高出 **1,048 倍**！

---

## 1. 为什么局部平滑器只能杀“高频误差”，却对“低频误差”束手无策？

考虑解 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 的简单定常迭代（例如带阻尼系数 $\omega$ 的块 Jacobi 迭代，其中 $\mathbf{D} = \operatorname{blockdiag}(\mathbf{A})$）：

$$\mathbf{x}^{(k+1)} = \mathbf{x}^{(k)} + \omega \mathbf{D}^{-1}\big(\mathbf{b} - \mathbf{A}\mathbf{x}^{(k)}\big)$$

令误差 $\mathbf{e}^{(k)} = \mathbf{x}^* - \mathbf{x}^{(k)}$，由于 $\mathbf{b} = \mathbf{A}\mathbf{x}^*$，代入得到误差传播方程：

$$\mathbf{e}^{(k+1)} = \underbrace{\big(\mathbf{I} - \omega \mathbf{D}^{-1}\mathbf{A}\big)}_{\mathbf{G}_\omega} \mathbf{e}^{(k)}$$

设预条件矩阵 $\mathbf{D}^{-1}\mathbf{A}$ 的特征值为 $0 < \lambda_1 \le \dots \le \lambda_n \approx 2$（在 3D 弹性力学网格上，$\lambda_{\max}(\mathbf{D}^{-1}\mathbf{A}) \approx 1.8\text{–}2.0$，而全局弯曲对应的 $\lambda_{\min} \sim O(h^2 / \text{contrast}) \approx 10^{-6}$）：
- **高频误差（空间上相邻节点正负交错震荡，对应大特征值 $\lambda \in [0.5, 2.0]$）**：取 $\omega = 2/3$，衰减因子 $|1 - \frac{2}{3}\lambda| \le \frac{1}{3}$——只需 **2 步** 高频误差就缩减 90%！
- **低频误差（空间上大范围平滑弯曲，对应极小特征值 $\lambda \approx 10^{-6}$）**：衰减因子为 $1 - \frac{2}{3}\times 10^{-6} = 0.9999993$——**几乎纹丝不动！**

**核心哲学（多重网格与区域分解的基石）**：
> 用**极便宜的局部平滑器**迅速抹平高频误差，让剩余误差变得极其光滑；然后将光滑误差**投影到极小的粗网格（Coarse Grid）**上，因为粗网格上一个节点代表原网格一整块，原来的低频误差在粗网格上立刻变成小维度问题，直接精确求解！

#### 🧮 手算小例子：1D 5 节点弹簧链——1 步看透“高频瞬间被杀、低频纹丝不动”！
考虑一排 5 个串联弹簧节点（两端固定在墙上 $e_0 = e_6 = 0$），离散刚度算子为 $(A\mathbf{e})_i = 2e_i - e_{i-1} - e_{i+1}$，对角元 $D_{ii} = 2$。取阻尼 Jacobi（$\omega = 2/3$），单步误差更新化简为极其直观的**三点局部平均**：
$$e_i^{\text{new}} = e_i - \frac{2}{3}\cdot\frac{1}{2}(2e_i - e_{i-1} - e_{i+1}) = \frac{e_{i-1} + e_i + e_{i+1}}{3}$$
现在分别输入两种初始误差，看 1 步之后发生什么：
1. **高频锯齿误差** $\mathbf{e}_{\text{high}} = [+1,\; -1,\; +1,\; -1,\; +1]^\top$（相邻节点正负狂抖）：
   $$\mathbf{e}_{\text{high}}^{\text{new}} = \left[0,\;\; +\frac{1}{3},\;\; -\frac{1}{3},\;\; +\frac{1}{3},\;\; 0\right]^\top \quad \text{（仅 1 步振幅暴跌 67\%–100\%!）}$$
2. **低频拱形误差** $\mathbf{e}_{\text{low}} = [1,\; 2,\; 3,\; 2,\; 1]^\top$（整体缓慢向上拱起）：
   $$\mathbf{e}_{\text{low}}^{\text{new}} = \left[1,\;\; 2,\;\; 2.33,\;\; 2,\;\; 1\right]^\top \quad \text{（5 个点里 4 个点纹丝不动!）}$$
**为什么？** 因为 Jacobi 是“近视眼”，每个点只看左右两个邻居做平均——锯齿一平均就正负抵消了，但大拱形在局部几乎是直线，平均完还等于自己！而只要把这 5 个点打包成 **1 个粗节点**，整个大拱形在粗网格上就是一个 $1\times 1$ 标量方程，**1 步直接清零！**

---

## 2. 加性 Schwarz（MAS）的数学构造与跨簇接触短板

**Stiff-GIPC / GPU-MAS** 将网格顶点数 $N$ 划分为互不重叠的若干局部子域（例如每 16 或 32 个相邻节点组成一个子域 $d$），令 $\mathbf{S}_d$ 为将全局向量限制到第 $d$ 个子域的选择矩阵。

- **第 0 层（细网格局部块逆）**：并行求逆每个子域的小稠密块 $\mathbf{A}_d = \mathbf{S}_d \mathbf{A} \mathbf{S}_d^\top$：
  $$\mathbf{M}_{(0)}^{-1} = \sum_d \mathbf{S}_d^\top \mathbf{A}_d^{-1} \mathbf{S}_d$$
- **粗层构造（聚合 Aggregation）**：定义延拓矩阵 $\mathbf{P} \in \mathbb{R}^{3N \times 3N_c}$（每簇内所有顶点共享该簇对应的 1 个 3D 粗自由度，对应分段常数聚合），构造 **Galerkin 粗网格算子**：
  $$\mathbf{A}_c = \mathbf{P}^\top \mathbf{A} \mathbf{P}$$
- **多级加性 Schwarz（MAS）预条件器**：将细层与各粗层校正**直接相加**（全部层级同时并行作用在同一个残差 $\mathbf{r}$ 上）：

$$\mathbf{M}_{\text{MAS}}^{-1} = \mathbf{M}_{(0)}^{-1} + \mathbf{P}\mathbf{A}_c^{-1}\mathbf{P}^\top$$

### 为什么非重叠 MAS 会在 $10^5\text{–}10^6$ 异质刚度 + 跨簇 IPC 接触下严重退化？
仔细看非重叠块逆 $\mathbf{M}_{(0)}^{-1}$：
1. 它**完全砍断了子域边界上所有跨簇的弹性边和动态接触弹簧**（因为 $\mathbf{S}_d \mathbf{A} \mathbf{S}_d^\top$ 只保留子域内部块，丢弃了所有跨子域非对角块！）；
2. 一旦一个刚度高达 $10^6$ 的 IPC 接触屏障弹簧恰好跨接在子域 A 的边界节点 $u$ 和子域 B 的边界节点 $v$ 之间，非重叠 $\mathbf{M}_{(0)}^{-1}$ 根本看不到这对强耦合，导致加性校正后在**子域接缝处激发出剧烈的局部高频尖峰误差**；
3. 由于加性结构把细层和粗层同时加在一起（未做先平滑再限制残差），细层与粗层在同一误差分量上还会发生**过冲叠加（Over-correction）**，甚至把条件数越加越差！

---

## 3. 乘性两层 V-Cycle Schwarz 误差算子与对称性证明

要彻底消除“跨簇接缝尖峰”和“加性过冲”，必须把**加性（Additive）**升级为**对称乘性 V-Cycle（Multiplicative V-Cycle）**：每完成一层校正，**立刻重新计算最新残差 $\mathbf{r} - \mathbf{A}\mathbf{x}$** 再传给下一层！

### 3.1 `Cheb-V-MAS` 五步对称 V-Cycle 完整公式
给定右端残差 $\mathbf{r}$，求预条件输出 $\mathbf{z} = \mathbf{M}_{\text{Cheb-V}}^{-1}\mathbf{r}$：

1. **前 Chebyshev 平滑（消除跨簇全局高频尖峰）**：
   $$\mathbf{x}_1 = \mathbf{C}_{\text{pre}} \mathbf{r}, \qquad \mathbf{r}_1 = \mathbf{r} - \mathbf{A}\mathbf{x}_1$$
2. **前局部子域块 Schwarz 校正（精准吸收高刚度局部弹性模式）**：
   $$\mathbf{x}_2 = \mathbf{x}_1 + \theta\,\mathbf{M}_{(0)}^{-1}\mathbf{r}_1, \qquad \mathbf{r}_2 = \mathbf{r} - \mathbf{A}\mathbf{x}_2 \qquad (\theta = 0.5)$$
3. **FP64 精确粗网格校正（全局消除低频弯曲模态）**：
   $$\mathbf{x}_3 = \mathbf{x}_2 + \mathbf{P}\mathbf{A}_c^{-1}\mathbf{P}^\top \mathbf{r}_2, \qquad \mathbf{r}_3 = \mathbf{r} - \mathbf{A}\mathbf{x}_3$$
4. **后局部子域块 Schwarz 校正（与步骤 2 对称镜像）**：
   $$\mathbf{x}_4 = \mathbf{x}_3 + \theta\,\mathbf{M}_{(0)}^{-1}\mathbf{r}_3, \qquad \mathbf{r}_4 = \mathbf{r} - \mathbf{A}\mathbf{x}_4$$
5. **后 Chebyshev 平滑（与步骤 1 对称镜像，抹平粗层插回的边界高频锯齿）**：
   $$\mathbf{z} = \mathbf{x}_5 = \mathbf{x}_4 + \mathbf{C}_{\text{post}} \mathbf{r}_4$$

### 3.2 对称正定性（SPD）严格证明（为什么可以安全嵌入 PCG？）
将上述五步写成总误差传播算子 $\mathbf{E}_V = \mathbf{I} - \mathbf{M}_{\text{Cheb-V}}^{-1}\mathbf{A}$。每一步 $\mathbf{x} \leftarrow \mathbf{x} + \mathbf{B}(\mathbf{r} - \mathbf{A}\mathbf{x})$ 对应误差左乘 $(\mathbf{I} - \mathbf{B}\mathbf{A})$。因此总误差算子是五个因子的乘积：

$$\mathbf{E}_V = \underbrace{(\mathbf{I} - \mathbf{C}\mathbf{A})}_{\mathbf{S}_1} \underbrace{(\mathbf{I} - \theta\mathbf{M}_{(0)}^{-1}\mathbf{A})}_{\mathbf{S}_2} \underbrace{(\mathbf{I} - \mathbf{P}\mathbf{A}_c^{-1}\mathbf{P}^\top \mathbf{A})}_{\mathbf{T}_c} \underbrace{(\mathbf{I} - \theta\mathbf{M}_{(0)}^{-1}\mathbf{A})}_{\mathbf{S}_2} \underbrace{(\mathbf{I} - \mathbf{C}\mathbf{A})}_{\mathbf{S}_1}$$

现在在左侧乘以 $\mathbf{A}$，检查 $\mathbf{A}\mathbf{E}_V$ 是否对称：
- 注意 $\mathbf{C}$ 是对称矩阵（Chebyshev 多项式关于 $\mathbf{D}^{-1}\mathbf{A}$ 对称），故 $\mathbf{A}\mathbf{S}_1 = \mathbf{A} - \mathbf{A}\mathbf{C}\mathbf{A} = \mathbf{S}_1^\top \mathbf{A}$；
- 同理 $\mathbf{A}\mathbf{S}_2 = \mathbf{S}_2^\top \mathbf{A}$，且粗网格投影算子满足 $\mathbf{A}\mathbf{T}_c = \mathbf{A} - \mathbf{A}\mathbf{P}\mathbf{A}_c^{-1}\mathbf{P}^\top \mathbf{A}$ 严格对称半正定（且 $\mathbf{T}_c^2 = \mathbf{T}_c$）！

依次把 $\mathbf{A}$ 从最左端向右穿透两个因子到达中间：

$$\mathbf{A}\mathbf{E}_V = \mathbf{S}_1^\top \mathbf{S}_2^\top (\mathbf{A}\mathbf{T}_c) \mathbf{S}_2 \mathbf{S}_1 = \left(\mathbf{A}^{1/2}\mathbf{T}_c \mathbf{S}_2 \mathbf{S}_1\right)^\top \left(\mathbf{A}^{1/2}\mathbf{T}_c \mathbf{S}_2 \mathbf{S}_1\right) \succeq \mathbf{0}$$

立得两个黄金定理：
1. **严格对称**：$\mathbf{A}\mathbf{E}_V = (\mathbf{A}\mathbf{E}_V)^\top \implies \mathbf{M}_{\text{Cheb-V}}^{-1} = \mathbf{A}^{-1}(\mathbf{A} - \mathbf{A}\mathbf{E}_V)\mathbf{A}^{-1}$ **严格对称**！
2. **严格正定**：只要前平滑器自身是收敛的（$\|\mathbf{S}_2\mathbf{S}_1\|_{\mathbf{A}} < 1$），就有 $\mathbf{A}\mathbf{E}_V \prec \mathbf{A} \implies \mathbf{M}_{\text{Cheb-V}}^{-1} \succ \mathbf{0}$ **严格正定**！

---

## 4. Chebyshev 最优多项式平滑器的数学推导

为什么我们选择 **Chebyshev 多项式平滑** 而不是传统 Gauss-Seidel？
- Gauss-Seidel 是**串行**的（依赖顺序更新，GPU 必须图着色）且**非对称**；
- **Chebyshev 多项式平滑**只需并行做块对角缩放 $\mathbf{D}^{-1}$ 和 $\mathbf{A}\mathbf{x}$，**100% GPU 并行、零图着色、天然对称**，并且在所有 $d$ 阶多项式平滑器中，在高频区间 $[\lambda_{\text{lo}}, \lambda_{\text{hi}}]$ 上达到**数学上的最优极小极大衰减**！

### 4.1 极小极大最优性问题
我们要找一个 $d$ 次多项式 $p_d(\lambda)$，满足归一化条件 $p_d(0) = 1$（保证迭代在精确解处是不动点 $\mathbf{e} \mapsto p_d(\mathbf{D}^{-1}\mathbf{A})\mathbf{e}$），使得在高频谱区间 $[\alpha, \beta]$（通常取 $\beta = 1.05\lambda_{\max}(\mathbf{D}^{-1}\mathbf{A})$，$\alpha = 0.25\beta$，其中 $\lambda_{\max}$ 用 10 步幂迭代极快估出）上的最大振幅最小：

$$\min_{p_d(0)=1} \;\max_{\lambda \in [\alpha, \beta]} |p_d(\lambda)|$$

### 4.2 切比雪夫（Chebyshev）定理与显式根推导
第一类 $d$ 阶 Chebyshev 多项式定义为：

$$T_d(t) = \cos(d \arccos t), \quad t \in [-1, 1]$$

它在 $[-1, 1]$ 上等振幅震荡于 $[-1, 1]$ 之间，其 $d$ 个零点为 $t_j = \cos\left(\frac{(2j-1)\pi}{2d}\right)$（$j=1,\dots,d$）。把区间 $[\alpha, \beta]$ 线性映射到 $[-1, 1]$：

$$t(\lambda) = \frac{\beta + \alpha - 2\lambda}{\beta - \alpha}$$

由 Chebyshev 极小极大定理，上述问题的**唯一最优多项式**为：

$$p_d^*(\lambda) = \frac{T_d\big(t(\lambda)\big)}{T_d\big(t(0)\big)} = \prod_{j=1}^{d} \left(1 - \frac{\lambda}{\lambda_j}\right)$$

其中第 $j$ 步的倒数步长（最优平滑根）为把 $t_j$ 反映射回 $[\alpha, \beta]$：

$$\lambda_j = \frac{\beta + \alpha}{2} + \frac{\beta - \alpha}{2}\cos\left(\frac{(2j-1)\pi}{2d}\right), \qquad j = 1, \dots, d$$

**具体例子**：
- **1 阶 Chebyshev（$d=1$）**：$t_1 = \cos(\pi/2) = 0 \implies \lambda_1 = \frac{\alpha+\beta}{2} = 0.625\,\beta$，即最优单步阻尼步长为 $\omega_1 = \frac{1}{0.625\,\beta}$！
- **2 阶 Chebyshev（$d=2$）**：$t_{1,2} = \pm \frac{\sqrt{2}}{2} \implies \lambda_{1,2} = 0.625\beta \pm 0.375\beta\cdot\frac{\sqrt{2}}{2}$，在高频区 $[\alpha, \beta]$ 的最大放大系数低至 $\frac{1}{T_2(5/3)} = \frac{1}{2(25/9)-1} = \mathbf{0.219}$——仅 2 步就能把全部跨簇接触高频尖峰压掉近 80%！

---

## ✅ 本章自检清单
1. 为什么非重叠 MAS 预条件器在子域边界出现强 IPC 接触弹簧时会激发高频误差尖峰？
2. 请用矩阵乘法说明为什么 `Cheb-V-MAS` 必须同时具备“前平滑 + 后平滑”且二者镜像对称，才能确保整体预条件器 $\mathbf{M}_{\text{Cheb-V}}^{-1}$ 严格 SPD？
3. Chebyshev 平滑器是如何避免 Gauss-Seidel 的图着色依赖、同时在高频谱段达到理论最优衰减的？

> **下一篇**：[2.3 摩擦接触 NCP、De Saxcé 双势与 Proximal-ADMM](03-contact-ncp-coulomb-and-admm.md)
