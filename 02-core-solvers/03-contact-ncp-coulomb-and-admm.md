# 2.3 摩擦接触：从单边约束到锥投影与近端 ADMM

[目录](../README.md) · [先修：KKT 与投影](../01-foundations/02-optimization-and-kkt-theory.md) · [先修：接触雅可比](../01-foundations/05-3d-rotations-rigid-body-and-jacobians.md)

**符号约定。** 接触局部坐标按两个切向、一个法向排列。 $v=(v_t,v_n)$ 为接触相对速度， $v_n\gt 0$ 表示分离。 $\lambda=(\lambda_t,\lambda_n)$ 表示一步冲量，单位 $`\mathrm{N\,s}`$。先看已闭合、无恢复、没有初始间隙修正的接触，再说明多体系统中的偏置项。

## 1. 法向互补、摩擦锥和最大耗散

位置级 Signorini 条件用间隙 $g_n$ 与法向反力 $f_n$ 表述为 $0\le f_n\perp g_n\ge0$。在上述闭合接触的一步速度模型中，用

$$
v_n\ge0,\qquad \lambda_n\ge0,\qquad v_n\lambda_n=0 .
$$

分离时法向冲量为零。若接触仍有正间隙，物体可以先相向运动，不能对所有候选直接强制 $v_n\ge0$。如一阶预测 $g_n^+=g_n+h v_n^+$，非穿透条件就含有 $g_n/h$ 这一速度偏置。冲击恢复也会改变相应条件。

给定摩擦系数 $\mu\ge0$，容许冲量属于库仑锥

```math
\mathcal K_\mu=\{(\lambda_t,\lambda_n):\lambda_n\ge0,\ \Vert\lambda_t\Vert_2\le\mu\lambda_n\}.
```

固定 $\lambda_n$，最大耗散原理要求在半径 $\mu\lambda_n$ 的圆盘内最小化 $\lambda_t^Tv_t$。由 Cauchy–Schwarz 不等式，

$$
\lambda_t^Tv_t\ge-\Vert\lambda_t\Vert\Vert v_t\Vert\ge-\mu\lambda_n\Vert v_t\Vert.
$$

当 $v_t\ne0$，取等号需要 $\lambda_t=-\mu\lambda_n v_t/\Vert v_t\Vert$。当 $v_t=0$，圆盘内所有向量都满足这一局部条件，具体冲量由整体动力学决定。分离时 $\lambda_n=0$ 还强制 $\lambda_t=0$。

## 2. 为什么要作 De Saxcé 修正

### 2.1 先求对偶锥

对偶锥定义为 $`\mathcal K_\mu^\ast =\{w:w^T\lambda\ge0,\ \forall\lambda\in\mathcal K_\mu\}`$。固定 $\lambda_n$，用刚才的切向最小值得

$$
\min_{\Vert\lambda_t\Vert\le\mu\lambda_n}w^T\lambda
=\lambda_n(w_n-\mu\Vert w_t\Vert).
$$

要对所有非负 $\lambda_n$ 都非负，恰好要求 $w_n\ge\mu\Vert w_t\Vert$。如果直接令 $w=v$ 并要求 $w^T\lambda=0$，有承载的滑动会给出 $v_n=\mu\Vert v_t\Vert$。例如 $\mu=0.5$、切向速率为 $1\ \mathrm{m/s}$，模型给出的分离速度为 $0.5\ \mathrm{m/s}$。这与本章要求的 $v_n=0$ 不符。

### 2.2 恢复非关联库仑摩擦

取 $\hat v=v+\Gamma_\mu(v)$，其中 $\Gamma_\mu(v)=(0,0,\mu\Vert v_t\Vert)^T$。考虑锥互补问题

$$
\lambda\in\mathcal K_\mu,\qquad \hat v\in\mathcal K_\mu^\ast ,
\qquad \lambda^T\hat v=0 .
$$

对偶可行性变为 $v_n+\mu\Vert v_t\Vert\ge\mu\Vert v_t\Vert$，恰好给出 $v_n\ge0$。再看互补关系，

$$
0=\lambda^T\hat v
=\underbrace{\lambda_n v_n}_{\ge0}
+\underbrace{\lambda_t^Tv_t+\mu\lambda_n\Vert v_t\Vert}_{\ge0}.
$$

两项都非负，所以都为零。第一项给出法向互补，第二项给出最大耗散的取等条件。反向代入也成立。 $\mu=0$ 时退化为无摩擦法向约束。

## 3. 多个接触点怎样耦合

给定正定质量矩阵 $M$、广义速度 $u$、已知广义力 $f$、约束雅可比 $J$ 与速度偏置 $v_{\rm bias}$。在单个物理步内冻结这些系数，

$$
M(u^+-u^-)=hf+J^T\lambda,\qquad
v=Ju^++v_{\rm bias}+R\lambda .
$$

这里 $R\succeq0$ 是可选的模型项，刚性版本可取零。含偏置或柔顺项时， $v$ 表示进入约束律的速度量，报告物体真实速度时应使用 $Ju^+$。消去 $u^+$，

$$
u_f=u^-+hM^{-1}f,\qquad
v(\lambda)=\underbrace{(JM^{-1}J^T+R)}_D\lambda
+\underbrace{Ju_f+v_{\rm bias}}_{v_f}.
$$

严格地说，Delassus 算子为 $JM^{-1}J^T$，本文用 $D$ 表示加上 $R$ 的系统矩阵。因为

$$
p^TDp=\Vert M^{-1/2}J^Tp\Vert_2^2+p^TRp,
$$

$D$ 半正定。若 $R=0$ 且 $J$ 有冗余行， $D$ 就是奇异的。

**手算耦合。** 两个单位质量沿同一轴运动，取 $R=0$。第一行测第一个质点相对地面的速度，第二行测两点相对速度。于是

```math
J=\begin{bmatrix}1&0\\-1&1\end{bmatrix},\qquad
D=JJ^T=\begin{bmatrix}1&-1\\-1&2\end{bmatrix}.
```

只在第一条约束施加单位冲量，两个相对速度分别改变 $+1$ 和 $-1$。逐点投影可并行，整体动力学仍有非对角耦合。

令 $\mathcal K$ 为各接触锥的笛卡尔积， $\Gamma$ 逐接触点作用。双边约束对应整条实轴，其修正项为零。设 $F(\lambda)=D\lambda+v_f+\Gamma(v(\lambda))$，则非线性互补问题（NCP）等价于

$$
\lambda=\Pi_{\mathcal K}(\lambda-\alpha F(\lambda)),\qquad \alpha>0 .
$$

这是 [1.2 的投影不动点](../01-foundations/02-optimization-and-kkt-theory.md)。对锥取测试点 $0$ 和 $2\lambda$ 即可从 VI 推出正交性，再取任意锥内点得到对偶可行性。 $\alpha$ 还承担将速度换算至冲量尺度的作用。

## 4. 三维摩擦锥的欧氏投影

给定 $z=(z_t,z_n)$，令 $r=\Vert z_t\Vert$。若 $r\gt 0$，在给定切向长度 $a$ 时， $p_t$ 与 $z_t$ 同向使距离最小，即 $p_t=a z_t/r$。所以只需求解

$$
\min_{a\ge0,\ n\ge0}\ \tfrac12(a-r)^2+\tfrac12(n-z_n)^2
\quad\text{s.t.}\quad a-\mu n\le0.
$$

1. 若 $z_n\ge0$ 且 $r\le\mu z_n$，输入自身就是最近可行点。
2. 若 $z_n+\mu r\le0$，则对任何锥内 $p$ 都有 $z^Tp\le(z_n+\mu r)p_n\le0$。展开 $\Vert p-z\Vert^2$ 可知在 $p=0$ 处取到最小值。
3. 其他情况落在锥侧面。设 $\mu\gt 0$，用乘子 $\nu$ 处理活跃约束 $a-\mu n=0$。平稳性给出 $a-r+\nu=0,\ n-z_n-\mu\nu=0$。代入 $a=\mu n$，

$$
\nu=\frac{r-\mu z_n}{1+\mu^2},\qquad
p_n=\frac{z_n+\mu r}{1+\mu^2},\qquad
p_t=\frac{\mu p_n}{r}z_t .
$$

若 $r=0$ 或 $\mu=0$，可先直接返回 $(0,0,\max(0,z_n))$，避免除零。这是欧氏投影。若换用不等权重的距离度量，不能直接沿用。

| $\mu=0.5$ 时的输入 | 代入 | 投影 |
|---|---|---|
| $(1,0,4)$ | $1\le2$ | $(1,0,4)$ |
| $(1,0,-2)$ | $-2+0.5\le0$ | $(0,0,0)$ |
| $(3,4,2)$ | $r=5,\ p_n=(2+2.5)/1.25=3.6$ | $(1.08,1.44,3.6)$ |

最后一行切向长度为 $1.8=0.5\times3.6$。投影分支只描述输入的几何位置。是否滑动还要检查实际切向速度。

## 5. 近端 ADMM 的全局解与局部投影

暂时固定修正 $s$，令 $q=v_f+s$。引入两份冲量变量 $x,y$， $\iota_{\mathcal K}$ 在锥内为零、锥外为 $+\infty$。考虑

$$
\min_{x=y}\ \tfrac12x^TDx+q^Tx+\iota_{\mathcal K}(y).
$$

固定 $s$ 后这是凸子问题。完整 NCP 还要求 $s=\Gamma(v(\lambda))$ 自洽。不能把依赖 $\lambda$ 的修正当作常量直接对整个目标求导。以下是一种滞后更新的写法，便于理解各算子的依赖。

### 5.1 配方与三步更新

取罚参数 $\rho\gt 0$，近端参数 $\eta\ge0$，缩放对偶变量 $w$。从普通乘子项 $\ell^T(x-y)$ 取 $w=\ell/\rho$，与二次罚项配方，

$$
\ell^T(x-y)+\frac\rho2\Vert x-y\Vert^2
=\frac\rho2\Vert x-y+w\Vert^2-\frac\rho2\Vert w\Vert^2 .
$$

第 $k$ 轮令 $q^k=v_f+s^k$。在 $x$ 子问题加 $\tfrac\eta2\Vert x-x^k\Vert^2$。对 $x$ 求导，

$$
Dx+q^k+\eta(x-x^k)+\rho(x-y^k+w^k)=0.
$$

整理并完成另外两个更新，

```math
\begin{aligned}
[D+(\rho+\eta)I]x^{k+1}&=-q^k+\eta x^k+\rho(y^k-w^k),\\[2pt]
y^{k+1}&=\Pi_{\mathcal K}(x^{k+1}+w^k),\\[2pt]
w^{k+1}&=w^k+x^{k+1}-y^{k+1}.
\end{aligned}
```

例如可取 $s^{k+1}=\Gamma(v(y^{k+1}))$，并在下一轮使用。采用相反乘子符号的文献写成 $z=-\rho w$，则第一式右侧的 $-\rho w^k$ 变为 $+z^k$、投影参数变为 $x^{k+1}-z^k/\rho$。

### 5.2 可证明什么，需要监控什么

- **分解复用。** $D\succeq0$ 且 $\rho+\eta\gt 0$ 时，线性子问题正定。只有 $D$ 和移位不变时才能直接复用同一数值分解。调整 $\rho$ 还需一致处理缩放对偶变量。
- **不动点。** 若收敛到 $x=y=\lambda$ 且 $s=\Gamma(v(\lambda))$，近端梯度 $\eta(x^{k+1}-x^k)$ 消失。由第一式得到 $F(\lambda)=-\rho w$，代入投影式得到原 NCP 的不动点。这说明固定点满足目标条件，不能单独保证完整非线性迭代必然收敛。永久的 $R\lambda$ 不会随迭代消失。
- **停止条件。** 固定 $\rho$ 时可记录原始残差 $\Vert x^k-y^k\Vert$ 和对偶残差 $\rho\Vert y^k-y^{k-1}\Vert$。对非线性修正还要用当前未冻结的 $F$ 重算自然残差 $\Vert\lambda-\Pi_{\mathcal K}(\lambda-\alpha F(\lambda))\Vert_\infty$。同时报告 $\alpha$ 和变量单位。
- **动量与重启。** 可对选定的迭代状态 $u$ 尝试 $u^{k+1}+\beta_k(u^{k+1}-u^k)$，例如 $a_{k+1}=(1+\sqrt{1+4a_k^2})/2$， $\beta_k=(a_k-1)/a_{k+1}$，初始 $a_0=1$。若候选不满足残差或可行性要求，舍弃它，重置 $a=1$。这是可选加速策略。

**GPU 分工。** 不同世界的线性系统可分批解。同一世界中的第一式涉及全局耦合，第二式可给每个接触块一个任务，第三式按分量更新。只有所有相关冲量就绪，才能形成下一轮所需的完整接触速度。

进一步阅读 [接触模型的比较](https://arxiv.org/abs/2304.06372)、[从柔顺到刚性接触的统一方法](https://arxiv.org/abs/2405.17020)和 [Kamino 的方法与附录](https://arxiv.org/html/2603.16536v2)。

## 自测

1. $\lambda_n\gt 0$、 $v_t\ne0$ 时，为何修正前后的法向速度条件不同？
2. $\mu=0$ 且 $z=(3,4,2)$ 的投影是什么？
3. 为什么 $D+(\rho+\eta)I$ 可逆，仍不能保证原问题乘子唯一？

<details>
<summary>核对答案</summary>

1. 未修正时，正交性与切向耗散取等共同要求 $v_n=\mu\Vert v_t\Vert$。修正项抵消这一项后剩下 $v_n=0$。
2. $(0,0,2)$。
3. 移位只保证子问题可逆。原约束可能冗余，乘子沿 $\ker J^T$ 的变化可能产生同一个广义冲量。

</details>

[下一篇 2.4 Anderson 加速、Ruiz 平衡与迭代精修](04-anderson-ruiz-and-mixed-precision-ir.md)
