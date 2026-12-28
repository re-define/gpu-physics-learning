# 2.1 共轭梯度、预条件与 Lanczos 谱信息

[目录](../README.md) · [先修：正定矩阵](../01-foundations/01-linear-algebra-and-conditioning.md) · [先修：稀疏乘法与归约](../01-foundations/06-sparse-matrices-and-gpu-data-structures.md)

本章的 $A$ 是实对称正定矩阵。先在精确算术下推导，再说明浮点和 GPU 实现的限制。第一次阅读完成第 1 至 3 节即可写出标准 PCG。第 4、5 节解释怎样从一系列相近的方程中复用信息。

## 1. 从最速下降到共轭方向

令 $\phi(x)=\tfrac12x^TAx-b^Tx$，精确解为 $x^\ast$。本章令 $e_k=x^\ast -x_k$， $r_k=b-Ax_k=Ae_k=-\nabla\phi(x_k)$。沿任意非零方向 $p_k$，

$$
\phi(x_k+\alpha p_k)=\phi(x_k)-\alpha r_k^Tp_k+\frac{\alpha^2}{2}p_k^TAp_k.
$$

令关于 $\alpha$ 的导数为零，因分母为正，

$$
\alpha_k=\frac{r_k^Tp_k}{p_k^TAp_k},\qquad
x_{k+1}=x_k+\alpha_kp_k,\qquad
r_{k+1}=r_k-\alpha_kAp_k .
$$

代回可见 $r_{k+1}^Tp_k=0$。最速下降每次取 $p_k=r_k$，相邻残差正交，但后续更新可能破坏更早方向上的最优性。若能让 $p_i^TAp_k=0$（ $i\lt k$），就有

$$
p_i^Tr_{k+1}=p_i^Tr_k-\alpha_kp_i^TAp_k=p_i^Tr_k .
$$

这种关系称为 **$A$ 共轭**。它使已经满足的早期正交条件在后续步骤继续成立。

## 2. 为什么只需记住上一条方向

从 $p_0=r_0$ 开始。假定 $p_0,\ldots,p_k$ 两两共轭，且 $r_k$ 正交于更早的方向。做上面的一维最小化后， $r_{k+1}$ 正交于所有 $p_0,\ldots,p_k$。因为 $r_i=p_i-\beta_{i-1}p_{i-1}$（ $r_0=p_0$），它也正交于此前所有残差。

当 $r_{k+1}\ne0$ 时，尝试 $p_{k+1}=r_{k+1}+\beta_kp_k$。对 $i\lt k$，利用 $Ap_i=(r_i-r_{i+1})/\alpha_i$，

$$
p_i^TAr_{k+1}=\frac{(r_i-r_{i+1})^Tr_{k+1}}{\alpha_i}=0.
$$

所以只需让新方向与 $p_k$ 共轭。解 $p_k^TAp_{k+1}=0$ 得

$$
\beta_k=-\frac{r_{k+1}^TAp_k}{p_k^TAp_k}
=\frac{r_{k+1}^Tr_{k+1}}{\alpha_kp_k^TAp_k}
=\frac{r_{k+1}^Tr_{k+1}}{r_k^Tr_k}.
$$

最后一步用了 $r_k^Tp_k=r_k^Tr_k$。这就完成归纳。非零共轭方向线性无关，所以 $n$ 维系统在精确算术下最多 $n$ 步收敛。若初始残差为零则直接返回，避免零除。

### 2.1 先用两质点的矩阵走一遍

沿用 [0.2](../00-primer/02-two-particles-one-step.md) 中的方程。为展示两个方向，这里选零初值，和 0.2 的 Jacobi 预测初值不同。

```math
A=\tfrac14\begin{bmatrix}5&-1\\-1&5\end{bmatrix},
\qquad b=(1,0)^T,\qquad x_0=(0,0)^T.
```

1. $r_0=p_0=(1,0)^T$， $Ap_0=(5/4,-1/4)^T$，故 $\alpha_0=4/5$。得到 $x_1=(4/5,0)^T$、 $r_1=(0,1/5)^T$。
2. $\beta_0=1/25$， $p_1=(1/25,1/5)^T$， $Ap_1=(0,6/25)^T$。首分量为零，验出 $p_0^TAp_1=0$。
3. $\alpha_1=(1/25)/(6/125)=5/6$，所以 $x_2=(5/6,1/6)^T$， $r_2=0$，与直接消元相同。

### 2.2 为 Lanczos 留下三个标量

改用对角矩阵 $A=\operatorname{diag}(4,1)$，右端 $b=(4,1)^T$，精确解 $x^\ast =(1,1)^T$。取 $x_0=0$，记 $\gamma_k=r_k^Tr_k$。这个例子知道全部特征值，便于核对第 4 节的谱推导。

**第一轮。** $p_0=r_0=(4,1)^T$，所以 $\gamma_0=17$， $Ap_0=(16,1)^T$， $p_0^TAp_0=65$。代入更新式，

```math
\alpha_0=\frac{17}{65},\qquad x_1=\frac1{65}\begin{bmatrix}68\\17\end{bmatrix},
\qquad r_1=\frac{12}{65}\begin{bmatrix}-1\\4\end{bmatrix}.
```

检验 $r_1^Tr_0=\tfrac{12}{65}(-4+4)=0$。此时 $`\gamma_1=17\,(12/65)^2`$，所以 $\beta_0=\gamma_1/\gamma_0=(12/65)^2$。

**第二轮。** 构造共轭方向，

```math
p_1=r_1+\beta_0p_0=\frac{12\cdot17}{65^2}\begin{bmatrix}-1\\16\end{bmatrix}.
```

于是 $p_0^TAp_1$ 正比于 $4(-4)+1\cdot16=0$。将 $p_1^TAp_1=(12\cdot17/65^2)^2(4+16^2)$ 代入步长式，可得

```math
\alpha_1=\frac{\gamma_1}{p_1^TAp_1}=\frac{65}{68},\qquad
x_2=x_1+\alpha_1p_1
=\frac{1}{65}\begin{bmatrix}68-3\\17+48\end{bmatrix}
=\begin{bmatrix}1\\1\end{bmatrix}.
```

保留 $\alpha_0,\alpha_1,\beta_0$，第 4 节会再用到。

### 2.3 收敛界的由来

定义 Krylov 空间 $`\mathcal K_k(A,r_0)=\operatorname{span}\{r_0,Ar_0,\ldots,A^{k-1}r_0\}`$。从递推可知前 $k$ 个搜索方向都在其中。收敛前它们线性无关，故张成该空间。残差正交条件说明 CG 在 $x_0+\mathcal K_k$ 上最小化 $\phi$，即最小化能量范数误差。

任取次数不超过 $k$ 且 $p(0)=1$ 的多项式， $p(A)e_0=e_0-q(A)r_0$，其中 $q(t)=(1-p(t))/t$。因此这类误差都来自候选解。用谱分解，有

$$
\frac{\Vert e_k\Vert_A}{\Vert e_0\Vert_A}
\le\min_{\deg p\le k,\ p(0)=1}\max_{\lambda\in[\lambda_{\min},\lambda_{\max}]}|p(\lambda)|.
$$

代入[下一节的 Chebyshev 多项式](02-schwarz-multigrid-and-chebyshev.md)，记 $\kappa=\lambda_{\max}/\lambda_{\min}$，得到

$$
\Vert\mathbf{x}^\ast  - \mathbf{x}_k\Vert_{\mathbf{A}} \le 2 \left(\frac{\sqrt{\kappa(\mathbf{A})} - 1}{\sqrt{\kappa(\mathbf{A})} + 1}\right)^k \Vert\mathbf{x}^\ast  - \mathbf{x}_0\Vert_{\mathbf{A}}
$$

这是最坏情形上界。特征值聚类、初始误差方向和舍入均影响实际收敛。

## 3. PCG 的变换、实现与同步

本节 $M$ 表示易于求解的**预条件矩阵**，与动力学中的质量矩阵区分。假定 $M=EE^T\succ0$ 在整个线性求解期间固定。令 $\tilde x=E^Tx$，

$$
\tilde A\tilde x=\tilde b,\qquad
\tilde A=E^{-1}AE^{-T},\qquad
\tilde b=E^{-1}b.
$$

对 $u\ne0$， $u^T\tilde Au=(E^{-T}u)^TA(E^{-T}u)\gt 0$。所以可在对称系统上直接使用 CG。 $M^{-1}A$ 与 $\tilde A$ 相似，但一般不是欧氏对称矩阵。上面的条件数界使用 $\kappa_2(\tilde A)$。

把 $\tilde r=E^{-1}r$、 $p=E^{-T}\tilde p$ 代入 CG，则 $\tilde r^T\tilde r=r^TM^{-1}r$、 $\tilde p^T\tilde A\tilde p=p^TAp$。令 $z=M^{-1}r,\gamma=r^Tz$，得到完整递推。

```text
r = b - A*x
若 r 已满足容差，返回 x
z = solve(M, r)
p = z
gamma = dot(r, z)
重复直到达到上限：
    w = A*p
    sigma = dot(p, w)
    若 gamma 或 sigma 非正或非有限，检查输入和正定性，停止本次递推
    alpha = gamma / sigma
    若 alpha 非正或非有限，停止并报告数值异常
    x = x + alpha*p
    r = r - alpha*w
    若递推残差候选达标：
        重算 b-A*x，确认达标再返回
        若未达标，按重算残差重新初始化 z、p、gamma 后继续
    z = solve(M, r)
    gamma_new = dot(r, z)
    若 gamma_new 非正或非有限，重算残差并检查预条件器，停止本次递推
    beta = gamma_new / gamma
    若 beta 非正或非有限，停止并报告数值异常
    p = z + beta*p
    gamma = gamma_new
达到上限时用重算残差判断是否收敛，报告结果
```

实际还需在除法前检查非有限量、终止阈值和精度。 $\sqrt{\gamma}$ 是预条件残差范数，未必等于 $\Vert b-Ax\Vert_2$。若要求欧氏范数，可将 $r^Tr$ 与 $r^Tz$ 合并归约后再作候选判断。伪代码中提前检查可能另需一次归约。

| 阶段 | 可并行部分 | 依赖 |
|---|---|---|
| $w=Ap,\ \sigma=p^Tw$ | 稀疏行或矩阵块及逐项乘法 | 完成第一次系统级归约才知道 $\alpha$ |
| $x,r$ 更新 | 按分量融合写入 | 需要同一 $\alpha$ |
| $z=M^{-1}r$ | 对角、子域或多层解法的可并行部分 | 取决于预条件器的结构 |
| $\gamma_{\rm new}=r^Tz,\ p=z+\beta p$ | 归约与逐分量更新 | 第二次系统级归约给出 $\beta$ |

若预条件器随迭代改变，或近似求解对输入是非线性的，不能直接沿用以上固定变换证明。后面的 Lanczos 关系也依赖同一固定算子且中途没有重启。

## 4. 如何从 PCG 标量得到 Lanczos 三对角阵

在精确算术下， $\tilde r_i^T\tilde r_j=0$（ $i\ne j$）。令 $v_k=z_k/\sqrt{\gamma_k}$，则 $v_i^TMv_j=\delta_{ij}$，这里 $\delta_{ij}$ 在 $i=j$ 时为 1，否则为 0。只在 $\gamma_k\gt 0$ 时定义 $v_k$。

先将残差公式 $r_{k+1}=r_k-\alpha_k Ap_k$ 左乘 $M^{-1}$，再利用 $z_k=p_k-\beta_{k-1}p_{k-1}$，得到

```math
\begin{aligned}
M^{-1}Ap_k&=(z_k-z_{k+1})/\alpha_k,\\[2pt]
M^{-1}Az_k&=M^{-1}Ap_k-\beta_{k-1}M^{-1}Ap_{k-1}\\[2pt]
&=\frac{z_k-z_{k+1}}{\alpha_k}
-\frac{\beta_{k-1}}{\alpha_{k-1}}(z_{k-1}-z_k).
\end{aligned}
```

两边除以 $\sqrt{\gamma_k}$。例如 $z_{k-1}/\sqrt{\gamma_k}=v_{k-1}/\sqrt{\beta_{k-1}}$，所以前一项系数中的 $\beta_{k-1}$ 会变成 $\sqrt{\beta_{k-1}}$。合并同类项得

$$
M^{-1}Av_k=-\frac{\sqrt{\beta_{k-1}}}{\alpha_{k-1}}v_{k-1}
+\left(\frac1{\alpha_k}+\frac{\beta_{k-1}}{\alpha_{k-1}}\right)v_k
-\frac{\sqrt{\beta_k}}{\alpha_k}v_{k+1}.
$$

当 $k=0$ 时略去所有带负下标的项。若第 $k+1$ 步收敛，尾项取零，无需构造 $v_{k+1}$。令 $V_m=[v_0,\dots,v_{m-1}]$。左乘 $V_m^TM$ 后得到 $T_m=V_m^TAV_m$，

```math
\mathbf{T}_m = \begin{bmatrix}
\frac{1}{\alpha_0} & -\frac{\sqrt{\beta_0}}{\alpha_0} & & \\[2pt]
-\frac{\sqrt{\beta_0}}{\alpha_0} & \frac{1}{\alpha_1} + \frac{\beta_0}{\alpha_0} & -\frac{\sqrt{\beta_1}}{\alpha_1} & \\[2pt]
& \ddots & \ddots & -\frac{\sqrt{\beta_{m-2}}}{\alpha_{m-2}} \\[2pt]
& & -\frac{\sqrt{\beta_{m-2}}}{\alpha_{m-2}} & \frac{1}{\alpha_{m-1}} + \frac{\beta_{m-2}}{\alpha_{m-2}}
\end{bmatrix}
```

因此**构造三对角阵**无需额外的 $A$ 乘向量。对小矩阵解 $T_ms=\theta s$ 得到 Ritz 值 $\theta$。要构造原空间向量 $V_ms$，仍需保存、压缩或重新生成基向量，另有小矩阵分解和通信开销。

**手算。** 第 2.2 节 $\alpha_0=17/65,\alpha_1=65/68,\sqrt{\beta_0}=12/65$，代入有

```math
T_2=\frac1{17}\begin{bmatrix}65&-12\\-12&20\end{bmatrix},
\qquad \operatorname{tr}(T_2)=5,\quad\det T_2=4 .
```

两根为 1 和 4。这里 $M=I$ 且基张成整个二维空间，才得到原矩阵的全部特征值。截断时 Ritz 值近似的是预条件系统的谱。若初值根本不含某个特征方向，Krylov 子空间也可能始终看不到它。

## 5. 在下一次求解中复用方向

以当前正定矩阵 $A$ 为准。若旧基 $U$ 列线性无关，令 $W=AU$、 $E_c=U^TW\succ0$。从任意猜测 $\bar x$ 开始，求一次 Galerkin 校正，

```math
\begin{aligned}
r_{\rm in}&=b-A\bar x,\qquad x_0=\bar x+UE_c^{-1}U^Tr_{\rm in},\\[2pt]
U^Tr_0&=U^Tr_{\rm in}-E_cE_c^{-1}U^Tr_{\rm in}=0.
\end{aligned}
```

这使误差关于 $A$ 正交于 $U$。为使之后的搜索不破坏这一条件，定义

$$
P=I-UE_c^{-1}W^T,\qquad p_k=Pz_k+\beta_{k-1}p_{k-1}.
$$

因为 $U^TAP=W^T-E_cE_c^{-1}W^T=0$，所以 $U^TAp_k=0$，从而 $U^Tr_{k+1}=U^Tr_k$。残差落在 $\ker U^T$，满足 $P^Tr=r$，于是 $P M^{-1}r=P M^{-1}P^Tr$ 且 $r^TP M^{-1}r=r^TM^{-1}r$。这解释了在该受限空间上仍使用原来的 $\gamma$。有限精度下需查基的线性相关性和正交性漂移。

若 $U$ 恰好张成当前广义特征问题 $Au=\lambda Mu$ 中最小 $r$ 个模态，剩余谱的极值比为 $\lambda_{\max}/\lambda_{r+1}$。旧基近似、接触变化或预条件器变动时，不能直接套用这个数。还要计入构建 $AU$、求解 $E_c$ 和每轮投影归约的成本。详见[子空间复用方法](https://arxiv.org/abs/1208.0264)和[方向 A](../03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md)。

## 自测

1. $r_k$ 与 $p_k$ 之间的哪条关系使步长分子可以写成 $r_k^Tr_k$？
2. 只保存 $\alpha,\beta$ 能恢复完整的 Ritz 向量吗？
3. 若新矩阵改变了，为什么不能继续使用旧的 $E_c$？

<details>
<summary>核对答案</summary>

1. 未预条件 CG 中 $p_k-r_k$ 属于更早方向的张成空间，而 $r_k$ 与该空间正交。PCG 的相应分子为 $r_k^Tz_k$。
2. 只能构造 $T_m$，还需要 $V_m$ 或等价的恢复途径。
3. 正交性证明用到了 $E_c=U^TAU$。若该投影矩阵变了，旧因子就不能直接代替新因子。

</details>

> **下一篇**：[2.2 区域分解 Schwarz 与 Chebyshev 多项式平滑](02-schwarz-multigrid-and-chebyshev.md)
