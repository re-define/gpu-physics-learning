# 2.1 预条件共轭梯度法、Lanczos 三对角化与子空间校正

[目录](../README.md) · [先修 正定矩阵](../01-foundations/01-linear-algebra-and-conditioning.md) · [先修 稀疏乘法与归约](../01-foundations/06-sparse-matrices-and-gpu-data-structures.md)

隐式积分和 Newton 迭代常产生一系列稀疏线性系统 $Ax=b$。当 $A$ 为实对称正定矩阵时，共轭梯度法（CG）可通过矩阵向量积和内积逐步求解，无需显式分解 $A$。在 GPU 上，前者可按行并行，后者需要归约同一系统内的全部贡献。预条件共轭梯度法（PCG）引入一个较易求解的辅助系统，目的是减少达到指定精度所需的迭代次数。以下递推先假定精确算术，有限精度下的停止条件见第 3 节。

## 1. 二次目标与共轭方向

由于 $A\succ0$，方程的唯一解 $x^\ast$ 也是二次目标 $\phi(x)=\tfrac12x^TAx-b^Tx$ 的唯一极小点。记第 $k$ 步的误差为 $e_k=x^\ast-x_k$，残差为 $r_k=b-Ax_k=Ae_k=-\nabla\phi(x_k)$。沿任意非零方向 $p_k$ 展开目标函数，得到

$$
\phi(x_k+\alpha p_k)=\phi(x_k)-\alpha r_k^Tp_k+\frac{\alpha^2}{2}p_k^TAp_k.
$$

关于 $\alpha$ 的一阶导数为 $-r_k^Tp_k+\alpha p_k^TAp_k$，二阶导数 $p_k^TAp_k$ 严格为正。因此令一阶导数为零即可确定沿该方向的唯一极小点。步长、近似解与残差满足

$$
\alpha_k=\frac{r_k^Tp_k}{p_k^TAp_k},\qquad
x_{k+1}=x_k+\alpha_kp_k,\qquad
r_{k+1}=r_k-\alpha_kAp_k .
$$

将步长代回残差更新式，得到 $r_{k+1}^Tp_k=0$。最速下降法取 $p_k=r_k$，因而相邻残差正交。然而，下一次更新可能破坏已满足的正交条件。若搜索方向满足 $p_i^TAp_k=0$（ $i\lt k$），则

$$
p_i^Tr_{k+1}=p_i^Tr_k-\alpha_kp_i^TAp_k=p_i^Tr_k .
$$

条件 $p_i^TAp_k=0$ 表示两个方向在 $A$ 内积下正交，称为 $A$ 共轭。上式表明，沿新方向最小化目标函数时，先前各方向上的一阶最优性条件仍然成立。

## 2. 共轭方向的短递推

取 $p_0=r_0$。假设已构造的 $p_0,\ldots,p_k$ 两两共轭，且 $r_k$ 正交于此前的搜索方向。由第 1 节的结论， $r_{k+1}$ 正交于 $p_0,\ldots,p_k$。若前 $k$ 步均按 $p_i=r_i+\beta_{i-1}p_{i-1}$ 递推，则每个 $r_i$ 都属于已构造方向的张成空间，故 $r_{k+1}$ 也与此前所有残差正交。

当 $r_{k+1}\ne0$ 时，令 $p_{k+1}=r_{k+1}+\beta_kp_k$。对 $i\lt k$，根据 $A$ 的对称性及 $Ap_i=(r_i-r_{i+1})/\alpha_i$，有

$$
p_i^TAr_{k+1}=\frac{(r_i-r_{i+1})^Tr_{k+1}}{\alpha_i}=0.
$$

因此新方向与 $p_0,\ldots,p_{k-1}$ 的共轭性自动成立。由剩余条件 $p_k^TAp_{k+1}=0$ 可以唯一确定系数

$$
\beta_k=-\frac{r_{k+1}^TAp_k}{p_k^TAp_k}
=\frac{r_{k+1}^Tr_{k+1}}{\alpha_kp_k^TAp_k}
=\frac{r_{k+1}^Tr_{k+1}}{r_k^Tr_k}.
$$

最后一个等号使用了 $r_k^Tp_k=r_k^Tr_k$。上述关系从 $p_0=r_0$ 出发逐步成立，故每次仅需保留上一条搜索方向。若 $\sum_i a_i p_i=0$，左乘 $p_j^TA$ 得 $a_jp_j^TAp_j=0$，非零方向对应的系数 $a_j$ 必为零。由线性无关性， $n$ 维系统在精确算术下至多经过 $n$ 步即收敛。初始残差为零时无需迭代。

### 2.1 两质点弹簧系统

沿用 [0.2 的两质点方程](../00-primer/02-two-particles-one-step.md)。为展示两个共轭方向的构造，取零初值。0.2 中的 Jacobi 迭代采用预测位置作为初值，两例仅比较最终解。

```math
A=\tfrac14\begin{bmatrix}5&-1\\-1&5\end{bmatrix},
\qquad b=(1,0)^T,\qquad x_0=(0,0)^T.
```

1. $r_0=p_0=(1,0)^T$， $Ap_0=(5/4,-1/4)^T$，故 $\alpha_0=4/5$。得到 $x_1=(4/5,0)^T$、 $r_1=(0,1/5)^T$。
2. $\beta_0=1/25$， $p_1=(1/25,1/5)^T$， $Ap_1=(0,6/25)^T$。由于 $Ap_1$ 的首分量为零， $p_0^TAp_1=0$。
3. $\alpha_1=(1/25)/(6/125)=5/6$，所以 $x_2=(5/6,1/6)^T$， $r_2=0$，与直接消元相同。

### 2.2 对角系统的步长与方向系数

取 $A=\operatorname{diag}(4,1)$， $b=(4,1)^T$，则 $x^\ast=(1,1)^T$。该系统的两个特征值已知，可直接核对第 4 节由递推系数恢复的谱。取 $x_0=0$，记 $\gamma_k=r_k^Tr_k$。

第一步有 $p_0=r_0=(4,1)^T$， $\gamma_0=17$， $Ap_0=(16,1)^T$， $p_0^TAp_0=65$。相应的步长和更新结果为

```math
\alpha_0=\frac{17}{65},\qquad x_1=\frac1{65}\begin{bmatrix}68\\17\end{bmatrix},
\qquad r_1=\frac{12}{65}\begin{bmatrix}-1\\4\end{bmatrix}.
```

内积 $r_1^Tr_0=\tfrac{12}{65}(-4+4)=0$ 与残差正交性一致。由 $`\gamma_1=17\,(12/65)^2`$ 得 $\beta_0=\gamma_1/\gamma_0=(12/65)^2$。

第二步的搜索方向为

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

由此得到 $\alpha_0=17/65$、 $\alpha_1=65/68$、 $\beta_0=(12/65)^2$。这三个标量足以确定一个对称二阶三对角矩阵。

### 2.3 Krylov 子空间与能量范数误差界

定义 Krylov 子空间 $`\mathcal K_k(A,r_0)=\operatorname{span}\{r_0,Ar_0,\ldots,A^{k-1}r_0\}`$。由递推式，前 $k$ 个搜索方向都在该空间内。收敛前它们线性无关，故张成整个子空间。残差正交条件恰为 $\phi$ 在 $x_0+\mathcal K_k$ 上的一阶最优性条件。由 $\phi(x)-\phi(x^\ast)=\tfrac12\Vert x-x^\ast\Vert_A^2$，CG 最小化的是该仿射空间中的能量范数误差。

任取次数不超过 $k$ 且 $p(0)=1$ 的多项式。此时 $q(t)=(1-p(t))/t$ 为次数至多 $k-1$ 的多项式，故 $p(A)e_0=e_0-q(A)r_0$ 对应于候选解 $x_0+q(A)r_0$。将初始误差按 $A$ 的标准正交特征向量展开为 $e_0=\sum_i c_i u_i$，可得

$$
\Vert p(A)e_0\Vert_A^2
=\sum_i\lambda_i c_i^2p(\lambda_i)^2
\le \max_i|p(\lambda_i)|^2\Vert e_0\Vert_A^2 .
$$

利用 CG 的最优性，将最大值的范围从离散特征值扩展至整个谱区间，得到

$$
\frac{\Vert e_k\Vert_A}{\Vert e_0\Vert_A}
\le\min_{\deg p\le k,\ p(0)=1}\max_{\lambda\in[\lambda_{\min},\lambda_{\max}]}|p(\lambda)|.
$$

代入 [2.2 中的 Chebyshev 极小极大多项式](02-schwarz-multigrid-and-chebyshev.md)，记 $\kappa=\lambda_{\max}/\lambda_{\min}$，得到

$$
\Vert e_k\Vert_A \le 2\left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^k\Vert e_0\Vert_A .
$$

这一上界仅使用两个谱端点。特征值聚类及初始误差在各特征方向上的分布会影响实际收敛速度。在浮点算术中，舍入还可能破坏方向的共轭性。

## 3. 对称预条件变换与 GPU 同步

本节以 $M$ 表示预条件矩阵。与动力学中的质量矩阵不同，此处 $M$ 的选取依据是求解 $Mz=r$ 的代价以及变换后的谱分布。设 $M=EE^T\succ0$ 在一次线性求解期间固定。令 $\tilde x=E^Tx$，将 $x=E^{-T}\tilde x$ 代回原方程并左乘 $E^{-1}$，得到

$$
\tilde A\tilde x=\tilde b,\qquad
\tilde A=E^{-1}AE^{-T},\qquad
\tilde b=E^{-1}b.
$$

对 $u\ne0$，有 $u^T\tilde Au=(E^{-T}u)^TA(E^{-T}u)\gt 0$，故可在变换后的对称正定系统上应用 CG。尽管 $M^{-1}A$ 与 $\tilde A$ 相似，前者一般不具有欧氏内积下的对称性。第 2.3 节的条件数界应使用 $\kappa_2(\tilde A)$。

把 $\tilde r=E^{-1}r$、 $p=E^{-T}\tilde p$ 代入 CG，则 $\tilde r^T\tilde r=r^TM^{-1}r$、 $\tilde p^T\tilde A\tilde p=p^TAp$。令 $z=M^{-1}r,\gamma=r^Tz$，得到完整递推。

```text
r = b - A*x
若 r 已满足容差，返回 x
z = solve(M, r)
p = z
gamma = dot(r, z)
对 k 从 0 到最大迭代次数减 1 执行
    w = A*p
    sigma = dot(p, w)
    若 gamma 或 sigma 非正或非有限，检查输入和正定性，停止本次递推
    alpha = gamma / sigma
    若 alpha 非正或非有限，停止并报告数值异常
    x = x + alpha*p
    r = r - alpha*w
    若递推残差满足预设停止阈值
        r = b - A*x
        若 r 已满足容差，返回 x
        z = solve(M, r)
        p = z
        gamma = dot(r, z)
        进入下一轮迭代
    z = solve(M, r)
    gamma_new = dot(r, z)
    若 gamma_new 非正或非有限，重算残差并检查预条件器，停止本次递推
    beta = gamma_new / gamma
    若 beta 非正或非有限，停止并报告数值异常
    p = z + beta*p
    gamma = gamma_new
达到上限时用重算残差判断是否收敛，报告结果
```

若重算残差未满足容差，以上算法重启 PCG，以恢复残差、预条件残差与搜索方向之间的一致性。预条件残差范数 $\sqrt{\gamma}$ 与欧氏残差范数 $\Vert b-Ax\Vert_2$ 的量纲和数值可能不同。若停止条件使用欧氏范数，提前检查可能额外引入一次归约。也可将 $r^Tr$ 与 $r^Tz$ 合并归约，再判断是否需要重算残差。

| 阶段 | 可并行部分 | 依赖 |
|---|---|---|
| $w=Ap,\ \sigma=p^Tw$ | 稀疏行或矩阵块及逐项乘法 | 完成第一次系统级归约才知道 $\alpha$ |
| $x,r$ 更新 | 按分量融合写入 | 需要同一 $\alpha$ |
| $z=M^{-1}r$ | 对角、子域或多层解法的可并行部分 | 取决于预条件器的结构 |
| $\gamma_{\rm new}=r^Tz,\ p=z+\beta p$ | 归约与逐分量更新 | 第二次系统级归约给出 $\beta$ |

若预条件器随迭代改变，或局部近似求解对输入呈非线性，固定变换的证明不再适用。以下 Lanczos 关系限于使用同一固定算子且未重启的连续迭代段。

## 4. PCG 递推系数与 Lanczos 三对角化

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

当 $k=0$ 时略去所有带负下标的项。若第 $k+1$ 步收敛，尾项取零，无需构造 $v_{k+1}$。令 $V_m=[v_0,\dots,v_{m-1}]$。左乘 $V_m^TM$ 后得到 $T_m=V_m^TAV_m$，其三对角形式为

```math
\mathbf{T}_m = \begin{bmatrix}
\frac{1}{\alpha_0} & -\frac{\sqrt{\beta_0}}{\alpha_0} & & \\[2pt]
-\frac{\sqrt{\beta_0}}{\alpha_0} & \frac{1}{\alpha_1} + \frac{\beta_0}{\alpha_0} & -\frac{\sqrt{\beta_1}}{\alpha_1} & \\[2pt]
& \ddots & \ddots & -\frac{\sqrt{\beta_{m-2}}}{\alpha_{m-2}} \\[2pt]
& & -\frac{\sqrt{\beta_{m-2}}}{\alpha_{m-2}} & \frac{1}{\alpha_{m-1}} + \frac{\beta_{m-2}}{\alpha_{m-2}}
\end{bmatrix}
```

由 $\alpha_k,\beta_k$ 构造 $T_m$ 无需额外的矩阵向量积。求解低维特征问题 $T_ms=\theta s$ 得到 Ritz 值 $\theta$，相应的 Ritz 向量为 $V_ms$。恢复该向量仍需保存、压缩或重新生成基向量，并承担小矩阵分解及通信开销。

将第 2.2 节的 $\alpha_0=17/65,\alpha_1=65/68,\sqrt{\beta_0}=12/65$ 代入，得到

```math
T_2=\frac1{17}\begin{bmatrix}65&-12\\-12&20\end{bmatrix},
\qquad \operatorname{tr}(T_2)=5,\quad\det T_2=4 .
```

特征方程 $\theta^2-5\theta+4=0$ 的两根为 1 和 4。此例中 $M=I$，且基张成整个二维空间，故能恢复原矩阵的全部特征值。截断时，Ritz 值近似预条件系统的谱。若变换后的初始残差在某一特征子空间的投影为零，精确算术下所有 Krylov 向量在该子空间的投影均为零。

## 5. 跨线性系统的子空间校正

相邻时间步的系统可能具有相近的低频模态。设上一次求解保留的基 $U$ 列线性无关。根据当前正定矩阵 $A$ 计算 $W=AU$、 $E_c=U^TW\succ0$。对初值 $\bar x$ 施加一次 Galerkin 校正，得到

```math
\begin{aligned}
r_{\rm in}&=b-A\bar x,\qquad x_0=\bar x+UE_c^{-1}U^Tr_{\rm in},\\[2pt]
U^Tr_0&=U^Tr_{\rm in}-E_cE_c^{-1}U^Tr_{\rm in}=0.
\end{aligned}
```

因 $r_0=Ae_0$，校正后的误差 $e_0$ 在 $A$ 内积下正交于 $U$ 的列空间。为了在随后的搜索中保持该性质，可将预条件残差投影到相同的正交补上，定义

$$
P=I-UE_c^{-1}W^T,\qquad p_k=Pz_k+\beta_{k-1}p_{k-1}.
$$

由 $U^TAP=W^T-E_cE_c^{-1}W^T=0$ 和 $p_0=Pz_0$ 归纳可得 $U^TAp_k=0$，从而 $U^Tr_{k+1}=U^Tr_k=0$。残差位于 $\ker U^T$，满足 $P^Tr=r$。因此 $P M^{-1}r=P M^{-1}P^Tr$ 且 $r^TP M^{-1}r=r^TM^{-1}r$，仍可沿用原有的 $\gamma$ 递推。有限精度下还需监测基的线性相关性和正交性漂移。

若 $U$ 恰好张成当前广义特征问题 $Au=\lambda Mu$ 中最小的 $r$ 个特征值对应的子空间，剩余谱的极值比为 $\lambda_{\max}/\lambda_{r+1}$。若所保留的基仅为近似，或接触集与预条件器已改变，则该比值未必成立。实际代价还包括形成 $AU$、求解粗系统及每轮投影归约。相关方法见[子空间复用研究](https://arxiv.org/abs/1208.0264)和 [3.2 中的跨步投影](../03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md)。

## 习题

1. 由搜索方向递推与残差正交性证明 $r_k^Tp_k=r_k^Tr_k$，并给出 PCG 中对应的步长分子。
2. 说明仅保存 $\alpha,\beta$ 时可以恢复的谱信息及构造 Ritz 向量的附加条件。
3. 固定 $U$，将 $A$ 更新为 $A+\Delta A$。推导旧粗矩阵 $E_c$ 仍可直接复用的条件。

<details>
<summary>参考解答</summary>

1. 未预条件 CG 中 $p_k-r_k$ 属于更早方向的张成空间，而 $r_k$ 与该空间正交。PCG 的相应分子为 $r_k^Tz_k$。
2. 递推系数确定 $T_m$ 及其特征对。将小矩阵的特征向量映回原空间还需 $V_m$ 或等价的基向量恢复方法。
3. 新粗矩阵为 $U^T(A+\Delta A)U=E_c+U^T\Delta A U$。当且仅当 $U^T\Delta A U=0$ 时，旧粗矩阵与新粗矩阵相同。

</details>

[下一篇 2.2 Schwarz 区域分解与 Chebyshev 多项式平滑](02-schwarz-multigrid-and-chebyshev.md)
