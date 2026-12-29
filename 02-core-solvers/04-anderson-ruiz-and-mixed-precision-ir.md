# 2.4 Anderson 加速、Ruiz 矩阵平衡与混合精度迭代精修

[目录](../README.md) · [上一节 近端 ADMM](03-contact-ncp-coulomb-and-admm.md) · [浮点舍入与相消](../01-foundations/08-floating-point-and-numerical-stability.md)

在嵌套迭代中，外层不动点收敛缓慢、内层方程尺度不均以及低精度分解误差可能同时存在。Anderson 加速利用外层迭代历史构造新候选，Ruiz 平衡通过变量变换调整矩阵的行列尺度，混合精度精修则以原方程残差修正近似解。三者作用于不同的计算环节，收敛判据均需联系原始方程。

## 1. II 型 Anderson 加速的残差最小化

设基础迭代为 $u_{k+1}=G(u_k)$，记 $g_i=G(u_i)$、 $f_i=g_i-u_i$。不动点满足 $f=0$。若最多保存 $m$ 个历史差分，则第 $k$ 步可用的差分数为 $s=\min(k,m)$，最早的状态编号为 $j=k-s$。在系数和为一的条件下，最小化历史残差组合的二范数，并将相同系数用于迭代映射的输出，得到

$$
\min_{\sum_{i=0}^s\theta_i=1}
\left\Vert\sum_{i=0}^s\theta_i f_{j+i}\right\Vert_2^2,\qquad
u_{\rm cand}=\sum_{i=0}^s\theta_i g_{j+i}.
$$

这里允许 $\theta_i$ 取负值，因此候选点可能超出历史点的凸包。最小二乘目标控制的是历史残差的仿射组合，候选点的实际残差 $G(u_{\rm cand})-u_{\rm cand}$ 仍需单独计算。

### 1.1 从仿射约束到差分最小二乘

当 $s=0$ 时， $\theta_0=1$，更新退化为基础迭代。对 $s\ge1$，令 $\gamma_\ell=\sum_{i=0}^{\ell}\theta_i$，其中 $\ell=0,\ldots,s-1$。此时 $\theta_0=\gamma_0$， $\theta_i=\gamma_i-\gamma_{i-1}$（ $0\lt i\lt s$）， $\theta_s=1-\gamma_{s-1}$。代入并合并同类项得

$$
\sum_{i=0}^s\theta_i f_{j+i}
=f_k-\sum_{\ell=0}^{s-1}\gamma_\ell(f_{j+\ell+1}-f_{j+\ell})
=f_k-\Delta F\gamma .
$$

矩阵 $\Delta F$ 的第 $\ell$ 列为 $f_{j+\ell+1}-f_{j+\ell}$，相应地定义 $\Delta G$ 的列为 $g_{j+\ell+1}-g_{j+\ell}$。引入正则化参数 $\xi\ge0$，得到无约束问题

$$
\min_\gamma \tfrac12\Vert f_k-\Delta F\gamma\Vert_2^2+\tfrac{\xi}{2}\Vert\gamma\Vert_2^2 .
$$

目标函数对 $\gamma$ 的梯度为 $-\Delta F^T(f_k-\Delta F\gamma)+\xi\gamma$。由一阶最优性条件及相同的差分恒等式可得

$$
(\Delta F^T\Delta F+\xi I)\gamma=\Delta F^T f_k,\qquad
u_{\rm cand}=g_k-\Delta G\gamma.
$$

当 $\xi=0$ 时，上式与原最小二乘问题等价。当 $\xi\gt0$ 时，额外的二次项限制了系数的幅值。若 $\Delta F$ 列满秩， $\Delta F^T\Delta F$ 的特征值等于 $\Delta F$ 的奇异值的平方，故未正则化的正规方程满足 $\kappa_2(\Delta F^T\Delta F)=\kappa_2(\Delta F)^2$。历史差分近线性相关时，可缩短历史、直接采用 QR 分解求解最小二乘，或引入正则化。当 $\Delta F=0$ 时，与 Gram 矩阵迹成比例的正则项也为零，不能恢复可逆性。

### 1.2 一维仿射算例与候选接受条件

取 $G(u)=0.8u+2$ 和 $u_0=0$。第一步有 $g_0=f_0=2$，按基础迭代得 $u_1=2$。继而 $g_1=3.6,f_1=1.6$。令 $m=1,\xi=0$，则

$$
\Delta f=-0.4,\quad \Delta g=1.6,\quad\gamma=f_1/\Delta f=-4,
\qquad u_{\rm cand}=3.6-1.6(-4)=10.
$$

代入可验证 $G(10)=10$。这里一次外推即得到精确解，原因是标量残差 $f(u)=2-0.2u$ 为仿射函数。摩擦锥投影存在不同的活跃分支，跨分支的历史信息可能无法预测当前残差。可将候选与基础步骤分别代入同一个目标残差。若候选出现非有限数值、违反可行性要求或残差较大，则保留基础步骤并缩短历史。若迭代状态含乘子或其他对偶变量，回退应恢复完整状态。

### 1.3 历史向量的存储与并行归约

对 $u\in\mathbb R^n$，形成 Gram 矩阵约需 $O(ns^2)$ 次运算，保存历史差分需 $O(ns)$ 空间，求解小规模稠密系统约需 $O(s^3)$ 次运算。例如 $s=4$ 时，对称 Gram 矩阵有 10 个独立元素，右端项另需 4 个内积。这些量可在同一次向量遍历中累加，再通过并行归约汇总。当 $n$ 远大于 $s$ 时，主要开销可能来自数据读取和归约，以及评估候选残差所需的额外算子调用。参见 [Anderson 加速在几何优化与物理仿真中的应用](https://arxiv.org/abs/1805.05715)。

## 2. Ruiz 平衡与对称变量变换

给定对称线性系统 $Sx=b$，取对角元均为正的对角矩阵 $E$，令 $x=E\tilde x$。两侧左乘 $E$ 得

$$
\tilde S\tilde x=\tilde b,\qquad \tilde S=ESE,\qquad \tilde b=Eb .
$$

若 $S$ 正定，则对任意 $p\ne0$ 有 $p^T\tilde Sp=(Ep)^TS(Ep)\gt0$。这一合同变换保持正定性和秩，不能消除原方程中冗余约束引起的秩亏。行列尺度的均衡也不保证二范数条件数降低。

### 2.1 对称行列缩放与并行依赖

令 $S^{(0)}=S,E=I$。对当前矩阵逐行计算

$$
d_i=\max_j|S^{(t)}_{ij}|,\qquad
D_{ii}=d_i^{-1/2},\qquad
S^{(t+1)}=DS^{(t)}D,\qquad E\leftarrow ED .
$$

若某一行全零， $d_i^{-1/2}$ 无定义，需单独处理对应的约束或变量。当对角元的绝对值等于该行最大绝对值时，双侧乘法使其变为 $D_{ii}^2d_i=1$，这就是采用逆平方根的原因。若非对角元主导，一轮缩放后各行范数未必相等。在 GPU 上，各行可独立归约求出 $d_i$，但矩阵元 $(i,j)$ 的更新必须使用同一轮确定的 $D_{ii}$ 和 $D_{jj}$。算法见 [Ruiz 原始报告](https://epubs.stfc.ac.uk/manifestation/271/raltr-2001034.pdf)。

以下二阶矩阵的首轮行最大绝对值分别为 $10000,10$，故 $D_1=\operatorname{diag}(0.01,1/\sqrt{10})$。第二轮行最大绝对值分别为 $1,0.1$，故 $D_2=\operatorname{diag}(1,\sqrt{10})$。两次变换的结果为

```math
\begin{bmatrix}10000&10\\10&1\end{bmatrix}
\longrightarrow
\begin{bmatrix}1&0.1/\sqrt{10}\\0.1/\sqrt{10}&0.1\end{bmatrix}
\longrightarrow
\begin{bmatrix}1&0.1\\0.1&1\end{bmatrix}.
```

最终矩阵的各行无穷范数均为 1，两个特征值为 $1.1$ 和 $0.9$，条件数为 $11/9$。若将两个非对角元均改为 $0.999$，行范数保持不变，但两个特征值变为 $1.999$ 和 $0.001$，条件数增至 $1999$。这一差异来自两行趋于线性相关。

### 2.2 接触锥与残差的坐标变换

若 $x=(x_t,x_n)$ 表示接触冲量，约束 $\Vert x_t\Vert\le\mu x_n$ 在新坐标中变为 $\Vert E_t\tilde x_t\Vert\le\mu E_n\tilde x_n$，并保留 $\tilde x_n\ge0$。三个分量使用相同正系数时，原圆锥保持不变。逐分量采用不同缩放时，需重新推导对应的锥及投影。具体反例见 [4.2](../04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md)。

平衡后的线性残差为 $\tilde r=\tilde b-\tilde S\tilde x=Er$。比较不同缩放方法时，可通过 $r=E^{-1}\tilde r$ 恢复原坐标下的残差。若缩放用于 ADMM 子问题，罚项相对于原目标的尺度也需相应分析。

## 3. 混合精度迭代精修

求解 $Ax=b$ 时，将原始方程保留在较高精度下，并用较低精度构造近似因子。以下记 $\widehat A$ 为这些因子对应的矩阵。对于对称正定系统，可采用 Cholesky 分解。若低精度分解出现非正主元，需重新核对矩阵性质、缩放和分解精度。精修过程复用已构造的因子，依次求解残差方程。

```text
用低精度因子求初解 x，转换到工作精度
在满足误差要求或达到迭代上限之前重复
    r = b - A*x                 # 用原始数据和较高精度计算
    若后向误差达标则返回
    用已保存的因子解 A_hat * delta = r
    x = x + delta               # 用足够高的精度累加
    若出现非有限值或持续停滞，则停止并报告数值异常
```

上述停止条件可采用范数型相对后向误差。当分母非零时，取

$$
\eta_k=\frac{\Vert b-Ax_k\Vert_\infty}
{\Vert A\Vert_\infty\Vert x_k\Vert_\infty+\Vert b\Vert_\infty}.
$$

若分母为零且 $A$ 可逆，则 $x_k=b=0$，原方程已满足。采用后向误差时，病态系统的前向解误差仍可能较大。

### 3.1 固定扰动模型下的收缩条件

先假设残差和更新均精确，把低精度分解及代换简化为固定扰动 $\widehat A=A+\Delta A$ 的精确求解。令 $e_k=x^\ast -x_k$，则

```math
\begin{aligned}
e_{k+1}
&=e_k-(A+\Delta A)^{-1}Ae_k\\[2pt]
&=(A+\Delta A)^{-1}\Delta A\,e_k
=(I+F)^{-1}F e_k,\qquad F=A^{-1}\Delta A .
\end{aligned}
```

若 $q=\Vert F\Vert \lt 1$，几何级数 $(I+F)^{-1}=I-F+F^2-\cdots$ 给出 $\Vert (I+F)^{-1}\Vert\le1/(1-q)$。于是

$$
\Vert e_{k+1}\Vert\le\frac{q}{1-q}\Vert e_k\Vert.
$$

要使该上界严格小于 $\Vert e_k\Vert$，需要 $q/(1-q)\lt1$，即 $q\lt1/2$。这是一条保守的充分条件。若 $\Vert\Delta A\Vert\le c_n u_{\rm low}\Vert A\Vert$，则 $q\le c_n\kappa(A)u_{\rm low}$，其中 $u_{\rm low}$ 为低精度运算的单位舍入误差， $c_n$ 依赖分解算法与问题规模。

若计算得到的残差为 $b-Ax_k+\epsilon_k$，误差递推中还将出现 $-(A+\Delta A)^{-1}\epsilon_k$。当更新精度不足以表示修正后的数值时，迭代可能停滞。实际的三角代换误差也会随迭代改变，相关分析见[三种精度下的迭代精修](https://eprints.maths.manchester.ac.uk/2629/)。

### 3.2 标量方程中的累加精度

解 $3x=1$。假设只有除法保留两位十进制有效数字，其余运算暂按精确处理。初解为 $0.33$。

| $x_k$ | $1-3x_k$ | 两位有效数字的修正量 | $x_{k+1}$ |
|---:|---:|---:|---:|
| 0.33 | 0.01 | 0.0033 | 0.3333 |
| 0.3333 | 0.0001 | 0.000033 | 0.333333 |

若更新后仍用两位有效数字存储 $x$，则首轮的 $0.3333$ 将舍入为 $0.33$，已计算出的修正量随之丢失。本节假定原方程可逆。对于存在冗余约束的[闭环近端精修](../06-research-reports/06-research-questions.md)，需另行分析零空间中的残差分量。

## 习题

1. 区分 Anderson 历史深度 $m$ 与物理系统自由度 $n$，说明两者对存储量的影响。
2. 令两个切向分量的缩放系数分别为 2 和 1，法向系数为 1。推导变换后的库仑锥截面。
3. 在固定扰动模型下取 $q=0.6$。说明仅凭该值无法判定精修的收敛性，并给出标量反例。

<details>
<summary>参考解答</summary>

1. $m$ 限制可用的历史差分数，与自由度 $n$ 相互独立。每个差分向量长度为 $n$，保存 $m$ 轮差分需 $O(nm)$ 空间。
2. 对固定的 $\tilde x_n\ge0$，截面为 $4\tilde x_{t,1}^2+\tilde x_{t,2}^2\le(\mu\tilde x_n)^2$。当 $\mu\tilde x_n\gt0$ 时，该区域为椭圆内部及其边界。继续使用原圆盘投影将改变可行域。
3. 上界为 $0.6/(1-0.6)=1.5$。在标量情形， $F=0.6$ 时误差因子为 $0.6/1.6=0.375$，而 $F=-0.6$ 时为 $-0.6/0.4=-1.5$。两者的 $q$ 相同，前者收敛，后者对非零初始误差发散。

</details>

[方向 A · 3.1 IPC](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) · [方向 B · 4.1 闭环刚体](../04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md) · [方向 C · 5.1 机器人训练](../05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)
