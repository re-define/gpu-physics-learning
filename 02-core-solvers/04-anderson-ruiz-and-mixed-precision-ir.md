# 2.4 Anderson 加速、Ruiz 平衡与混合精度精修

[目录](../README.md) · [上一节：近端 ADMM](03-contact-ncp-coulomb-and-admm.md) · [复习：舍入与相消](../01-foundations/08-floating-point-and-numerical-stability.md)

这三种方法针对不同问题。外层不动点迭代进展慢时，可以利用历史方向。方程各行尺度差异大时，可以变换变量。低精度线性解仍有明显残差时，可以复用因子求修正。每种方法都有独立的验收条件。

## 1. 用历史残差构造 Type-II Anderson 候选

将迭代写成 $u_{k+1}=G(u_k)$，记 $g_i=G(u_i)$、 $f_i=g_i-u_i$。不动点满足 $f=0$。选历史深度 $m$，当前实际可用的深度为 $s=\min(k,m)$，起点 $j=k-s$。考虑残差的仿射组合，

$$
\min_{\sum_{i=0}^s\theta_i=1}
\left\Vert\sum_{i=0}^s\theta_i f_{j+i}\right\Vert_2^2,\qquad
u_{\rm cand}=\sum_{i=0}^s\theta_i g_{j+i}.
$$

系数和为一，允许负系数。若 $G$ 非线性，组合后的实际残差与历史残差的线性组合一般不同，外推后需另作检查。

### 1.1 从约束问题得到小型最小二乘

令 $\gamma_\ell=\sum_{i=0}^{\ell}\theta_i$， $\ell=0,\ldots,s-1$。则 $\theta_0=\gamma_0$， $\theta_i=\gamma_i-\gamma_{i-1}$（ $0\lt i\lt s$）， $\theta_s=1-\gamma_{s-1}$。当 $s=0$，直接用基础迭代。对 $s\ge1$ 展开，

$$
\sum_{i=0}^s\theta_i f_{j+i}
=f_k-\sum_{\ell=0}^{s-1}\gamma_\ell(f_{j+\ell+1}-f_{j+\ell})
=f_k-\Delta F\gamma .
$$

$\Delta F$ 每列是相邻两轮的残差差，类似地定义 $\Delta G$。取正则参数 $\xi\ge0$，求

$$
\min_\gamma \tfrac12\Vert f_k-\Delta F\gamma\Vert_2^2+\tfrac{\xi}{2}\Vert\gamma\Vert_2^2 .
$$

关于 $\gamma$ 求导为 $-\Delta F^T(f_k-\Delta F\gamma)+\xi\gamma$。令其为零，

$$
(\Delta F^T\Delta F+\xi I)\gamma=\Delta F^T f_k,\qquad
u_{\rm cand}=g_k-\Delta G\gamma.
$$

$\xi=0$ 对应原最小二乘， $\xi\gt 0$ 改变了目标、限制大系数。满列秩时正规方程的二范数条件数是 $\Delta F$ 条件数的平方。历史近线性相关时可缩短历史、用 QR 分解或带正则的求解。全零历史不能仅靠与迹成比例的正则项消除奇异。

### 1.2 一维手算与保护

取 $G(u)=0.8u+2$，从 $u_0=0$ 开始。 $g_0=2,f_0=2$，普通更新得 $u_1=2$。继而 $g_1=3.6,f_1=1.6$。无正则的 Anderson(1) 有

$$
\Delta f=-0.4,\quad \Delta g=1.6,\quad
\gamma=f_1/\Delta f=-4,\quad u_{\rm cand}=3.6-1.6(-4)=10.
$$

验证 $G(10)=10$。这里的映射是仿射函数。真实摩擦投影会切换分支，历史不能保证一直有效。可设一条保护规则，先完整评估候选和基础步骤的目标残差。若候选非有限、不可行或残差更大，使用基础步骤并缩短历史。若状态包含乘子或对偶变量，需保证恢复后的整个状态一致。评估成本也要计入总时间。

**GPU 代价。** 当 $u\in\mathbb R^n$ 时，构造 Gram 矩阵约需 $O(ns^2)$ 工作，保存差分约需 $O(ns)$ 空间，解小系统约需 $O(s^3)$ 工作。 $s=4$ 时对称 Gram 矩阵只有 10 个独立元素，另有 4 个右端点积，可在同一遍向量读取中累计。向量长时主要成本可能在归约。参考 [Anderson 在几何优化与物理仿真中的应用](https://arxiv.org/abs/1805.05715)。

## 2. Ruiz 平衡改变变量尺度

对称系统 $Sx=b$，取对角元均为正的 $E$，令 $x=E\tilde x$。左乘 $E$ 得

$$
\tilde S\tilde x=\tilde b,\qquad \tilde S=ESE,\qquad \tilde b=Eb .
$$

若 $S$ 正定， $p^T\tilde Sp=(Ep)^TS(Ep)\gt 0$。合同变换保持正定性和秩，不保证降低二范数条件数，也不能消除真实的约束冗余。

### 2.1 一轮对称缩放

令 $S^{(0)}=S,E=I$。对当前矩阵逐行计算

$$
d_i=\max_j|S^{(t)}_{ij}|,\qquad
D_{ii}=d_i^{-1/2},\qquad
S^{(t+1)}=DS^{(t)}D,\qquad E\leftarrow ED .
$$

若某行全零，需检查变量与约束，不能除以零。对于由对角元控制行最大值的情形，双侧乘法使 $D_{ii}^2d_i=1$，因此取平方根。非对角元主导时需要多轮。[Ruiz 原始报告](https://epubs.stfc.ac.uk/manifestation/271/raltr-2001034.pdf)

**手算两轮。** 第一轮行最大值为 $10000,10$，所以 $D_1=\operatorname{diag}(0.01,1/\sqrt{10})$。第二轮行最大值为 $1,0.1$， $D_2=\operatorname{diag}(1,\sqrt{10})$。逐元乘得

```math
\begin{bmatrix}10000&10\\10&1\end{bmatrix}
\longrightarrow
\begin{bmatrix}1&0.1/\sqrt{10}\\0.1/\sqrt{10}&0.1\end{bmatrix}
\longrightarrow
\begin{bmatrix}1&0.1\\0.1&1\end{bmatrix}.
```

最终行无穷范数都是 $1$，而特征值为 $1.1$ 和 $0.9$，条件数为 $11/9$。行尺度完全相同不意味着条件数等于一。若将非对角元改为 $0.999$，行尺度仍相同，条件数却是 $1999$。

### 2.2 接触锥和原始残差也要变换

若 $x=(x_t,x_n)$ 是接触冲量，原约束 $\Vert x_t\Vert\le\mu x_n$ 变为 $\Vert E_t\tilde x_t\Vert\le\mu E_n\tilde x_n$。给三个分量同一个正系数可以继续使用原来的圆锥投影。一般逐行缩放就需要同步修改锥与投影。详见 [4.2 的反例](../04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md)。

平衡后线性残差 $\tilde r=\tilde b-\tilde S\tilde x=Er$，故应先按 $r=E^{-1}\tilde r$ 恢复再作跨方案比较。ADMM 罚参数的合适尺度也可能改变，需区分理论估计与依赖数据的经验常数。

## 3. 混合精度迭代精修

要解 $Ax=b$。保留高精度的原始方程，用较低精度获得近似因子。对称正定时可用 Cholesky，若低精度下出现非正主元，应检查缩放、矩阵性质或提高分解精度。以下写 $\widehat A$ 表示所用因子对应的近似矩阵。

```text
用低精度因子求初解 x，转换到工作精度
重复直到满足误差要求或达到上限：
    r = b - A*x                 # 用原始数据和较高精度计算
    若后向误差达标则返回
    用已保存的因子解 A_hat * delta = r
    x = x + delta               # 用足够高的精度累加
    若出现非有限值或持续停滞，报告并考虑更高精度分解
```

### 3.1 什么时候能保证误差缩小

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

**由这条界推出严格收缩需 $q\lt 1/2$。** $q\lt 1$ 保证上述估计可用，却不保证估计值小于一。 $q\lt 1/2$ 只是一条保守的充分条件。若分解有 $\Vert\Delta A\Vert\le c_n u_{\rm low}\Vert A\Vert$，则 $q\le c_n\kappa(A)u_{\rm low}$，其中常数与算法和规模有关。

若计算残差时另有误差 $\epsilon_k$，递推还会增加 $-(A+\Delta A)^{-1}\epsilon_k$。若修正量小到无法改变现有 $x$，也会停滞。实际代换误差会随迭代变化，完整分析见[三种精度下的迭代精修](https://eprints.maths.manchester.ac.uk/2629/)。

### 3.2 两位有效数字的修正

解 $3x=1$。假设只有除法保留两位十进制有效数字，其余运算暂按精确处理。初解为 $0.33$。

| $x_k$ | $1-3x_k$ | 两位有效数字的修正量 | $x_{k+1}$ |
|---:|---:|---:|---:|
| 0.33 | 0.01 | 0.0033 | 0.3333 |
| 0.3333 | 0.0001 | 0.000033 | 0.333333 |

精度来自对未消除部分的重新计算。若每次把新解又存回两位有效数字，第一行就退回到 $0.33$。这是可逆线性系统上的精修。[闭环近端精修](../06-research-reports/06-research-questions.md)还要单独分析零空间。

## 自测

1. Anderson 的 $m$ 与物理系统的自由度有什么关系？
2. 同一个摩擦锥的两个切向分别乘 2 和 1，会发生什么？
3. 若 $q=0.6$，由上式能否断言收敛或发散？

<details>
<summary>核对答案</summary>

1. $m$ 是保存的差分历史长度，可远小于自由度，不能解释为恰好解决 $m$ 个物理模态。
2. 在新变量中截面一般变成椭圆，继续使用原圆锥投影会改变可行集。
3. 上界为 $1.5$，不能证明收缩，也不能证明发散。需分析实际误差算子或重新检查残差。

</details>

[方向 A · 3.1 IPC](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) · [方向 B · 4.1 闭环刚体](../04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md) · [方向 C · 5.1 机器人训练](../05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)
