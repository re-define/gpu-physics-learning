# 2.3 摩擦接触的锥互补模型与近端交替方向乘子法

[目录](../README.md) · [先修 KKT 与投影](../01-foundations/02-optimization-and-kkt-theory.md) · [先修 接触雅可比](../01-foundations/05-3d-rotations-rigid-body-and-jacobians.md)

刚体接触同时受到两类限制。法向冲量只能阻止相互穿透，切向冲量则受库仑摩擦定律约束。单点的容许冲量可由局部圆锥描述，但同一刚体上各接触点的相对速度由共同的广义速度决定。近端交替方向乘子法（PADMM）利用这一结构，将全局动力学耦合与逐接触点的锥投影分开处理。

以下按两个切向分量和一个法向分量排列局部坐标。记 $v=(v_t,v_n)$ 为接触点相对速度， $v_n\gt0$ 表示分离。记 $\lambda=(\lambda_t,\lambda_n)$ 为一个时间步内的冲量，单位为 $`\mathrm{N\,s}`$。第 1、2 节假设接触已经闭合、恢复系数为零，且不含初始间隙修正。

## 1. 法向互补、摩擦锥和最大耗散

设 $g_n$ 为法向间隙， $f_n$ 为法向反力。位置级 Signorini 条件 $0\le f_n\perp g_n\ge0$ 要求两者均非负，且至少一项为零。对于已闭合接触，一步速度模型中的互补条件为

$$
v_n\ge0,\qquad \lambda_n\ge0,\qquad v_n\lambda_n=0 .
$$

当 $v_n\gt0$ 时，法向冲量必须为零。当 $\lambda_n\gt0$ 时，接触点保持闭合且 $v_n=0$。该条件的适用范围受初始间隙限制。若 $g_n\gt0$，物体仍可相向运动。由一阶预测 $g_n^+=g_n+h v_n^+$，步末非穿透条件为 $v_n^++g_n/h\ge0$，其中 $g_n/h$ 为速度偏置。非零恢复系数也会改变速度条件。

给定摩擦系数 $\mu\ge0$，容许冲量属于库仑锥

```math
\mathcal K_\mu=\{(\lambda_t,\lambda_n):\lambda_n\ge0,\ \Vert\lambda_t\Vert_2\le\mu\lambda_n\}.
```

固定 $\lambda_n$，最大耗散原理要求在半径 $\mu\lambda_n$ 的圆盘内最小化 $\lambda_t^Tv_t$。由 Cauchy–Schwarz 不等式可得

$$
\lambda_t^Tv_t\ge-\Vert\lambda_t\Vert\Vert v_t\Vert\ge-\mu\lambda_n\Vert v_t\Vert.
$$

当 $v_t\ne0$ 时，下界在 $\lambda_t=-\mu\lambda_n v_t/\Vert v_t\Vert$ 处达到，冲量方向与滑动速度相反。当 $v_t=0$ 时，圆盘内所有向量的目标值均为零，静摩擦冲量需结合整体动力学确定。分离时 $\lambda_n=0$，由锥约束得 $\lambda_t=0$。

## 2. De Saxcé 修正与库仑摩擦的等价表述

### 2.1 对偶锥与滑动时的法向速度

对偶锥定义为 $`\mathcal K_\mu^\ast =\{w:w^T\lambda\ge0,\ \forall\lambda\in\mathcal K_\mu\}`$。固定 $\lambda_n$，对切向分量取最小值得

$$
\min_{\Vert\lambda_t\Vert\le\mu\lambda_n}w^T\lambda
=\lambda_n(w_n-\mu\Vert w_t\Vert).
$$

该表达式对任意 $\lambda_n\ge0$ 均非负的充要条件是 $w_n\ge\mu\Vert w_t\Vert$。若将未经修正的速度 $v$ 直接代入对偶锥，并要求 $v^T\lambda=0$，则在 $\lambda_n\gt0$ 且 $v_t\ne0$ 的滑动状态下，最大耗散条件将给出 $v_n=\mu\Vert v_t\Vert$。例如 $\mu=0.5$、切向速率为 $1\ \mathrm{m/s}$ 时，法向分离速度为 $0.5\ \mathrm{m/s}$，违反第 1 节的法向互补条件。

### 2.2 非关联摩擦律的锥互补形式

取 $\hat v=v+\Gamma_\mu(v)$，其中 $\Gamma_\mu(v)=(0,0,\mu\Vert v_t\Vert)^T$。考虑锥互补问题

$$
\lambda\in\mathcal K_\mu,\qquad \hat v\in\mathcal K_\mu^\ast ,
\qquad \lambda^T\hat v=0 .
$$

修正后的对偶可行性为 $v_n+\mu\Vert v_t\Vert\ge\mu\Vert v_t\Vert$，与 $v_n\ge0$ 等价。互补内积可拆分为

$$
0=\lambda^T\hat v
=\underbrace{\lambda_n v_n}_{\ge0}
+\underbrace{\lambda_t^Tv_t+\mu\lambda_n\Vert v_t\Vert}_{\ge0}.
$$

两项非负且和为零，故各自为零。第一项对应法向互补，第二项对应最大耗散条件。反向代入可验证第 1 节的接触律也满足修正后的锥互补系统。当 $\mu=0$ 时，该系统退化为无摩擦法向约束。

## 3. 多点接触的动力学耦合

给定正定质量矩阵 $M$、广义速度 $u$、已知广义力 $f$、约束雅可比 $J$ 与速度偏置 $v_{\rm bias}$。将系数固定在当前时间步内，得到

$$
M(u^+-u^-)=hf+J^T\lambda,\qquad
v=Ju^++v_{\rm bias}+R\lambda .
$$

其中 $R\succeq0$ 表示直接引入约束模型的附加项，理想刚性接触可取 $R=0$。含偏置或柔顺项时， $v$ 表示约束律的输入，实际接触点相对速度为 $Ju^+$。令 $u_f$ 为无约束冲量时的预测速度，消去 $u^+$ 得

$$
u_f=u^-+hM^{-1}f,\qquad
v(\lambda)=\underbrace{(JM^{-1}J^T+R)}_D\lambda
+\underbrace{Ju_f+v_{\rm bias}}_{v_f}.
$$

Delassus 算子 $JM^{-1}J^T$ 将约束冲量映射为相对速度的增量。本章用 $D$ 表示包含 $R$ 的系统矩阵。对任意向量 $p$ 有

$$
p^TDp=\Vert M^{-1/2}J^Tp\Vert_2^2+p^TRp\ge0 .
$$

因此 $D$ 半正定。若 $R=0$ 且 $J$ 的行线性相关，则存在 $p\ne0$ 满足 $J^Tp=0$，此时 $D$ 奇异。

以沿同一直线运动的两个单位质量质点为例，取 $R=0$。第一行约束表示第一个质点相对地面的速度，第二行表示两质点间的相对速度。相应矩阵为

```math
J=\begin{bmatrix}1&0\\-1&1\end{bmatrix},\qquad
D=JJ^T=\begin{bmatrix}1&-1\\-1&2\end{bmatrix}.
```

若只在第一条约束施加单位冲量，两个相对速度分别改变 $+1$ 和 $-1$。非零的非对角元表明，即使各接触点的可行集相互独立，冲量的动力学响应仍可能耦合。

令 $\mathcal K$ 为各接触锥的笛卡尔积， $\Gamma$ 逐接触点作用。双边约束对应整条实轴，其修正项为零。设 $F(\lambda)=D\lambda+v_f+\Gamma(v(\lambda))$，则非线性互补问题（NCP）等价于

$$
\lambda=\Pi_{\mathcal K}(\lambda-\alpha F(\lambda)),\qquad \alpha>0 .
$$

由 [1.2 的投影最优性条件](../01-foundations/02-optimization-and-kkt-theory.md)，上式等价于 $F(\lambda)^T(y-\lambda)\ge0$ 对所有 $y\in\mathcal K$ 成立，且 $\lambda\in\mathcal K$。分别取 $y=0$ 和 $y=2\lambda$ 即得 $\lambda^TF(\lambda)=0$。代回后得到 $F(\lambda)^Ty\ge0$，即对偶可行性。反向推导亦成立。对平移接触，参数 $\alpha$ 将速度换算到冲量尺度。

## 4. 三维摩擦锥的欧氏投影

给定待投影的向量 $z=(z_t,z_n)$，令 $r=\Vert z_t\Vert$。当 $r\gt0$ 时，若投影的切向长度固定为 $a$，则 $p_t=a z_t/r$ 使欧氏距离最小。记 $n=p_n$ 为法向投影分量，原三维问题化为

$$
\min_{a\ge0,\ n\ge0}\ \tfrac12(a-r)^2+\tfrac12(n-z_n)^2
\quad\text{s.t.}\quad a-\mu n\le0.
$$

1. 若 $z_n\ge0$ 且 $r\le\mu z_n$，则 $z$ 已位于锥内，投影为 $z$。
2. 若 $z_n+\mu r\le0$，则对任何锥内 $p$ 都有 $z^Tp\le(z_n+\mu r)p_n\le0$。展开 $\Vert p-z\Vert^2$ 可知在 $p=0$ 处取到最小值。
3. 当 $\mu\gt0$ 且前两种情形均不成立时，最近点位于锥侧面。活跃约束 $a-\mu n=0$ 的乘子为 $\nu$。平稳性条件为 $a-r+\nu=0,\ n-z_n-\mu\nu=0$。代入 $a=\mu n$ 并消去 $a$，得到

$$
\nu=\frac{r-\mu z_n}{1+\mu^2},\qquad
p_n=\frac{z_n+\mu r}{1+\mu^2},\qquad
p_t=\frac{\mu p_n}{r}z_t .
$$

当 $r=0$ 或 $\mu=0$ 时，投影可直接写为 $(0,0,\max(0,z_n))$，无需除以 $r$。上述公式适用于欧氏距离。改变切向与法向的相对权重后，需要重新求解加权投影问题。

| $\mu=0.5$ 时的输入 | 代入 | 投影 |
|---|---|---|
| $(1,0,4)$ | $1\le2$ | $(1,0,4)$ |
| $(1,0,-2)$ | $-2+0.5\le0$ | $(0,0,0)$ |
| $(3,4,2)$ | $r=5,\ p_n=(2+2.5)/1.25=3.6$ | $(1.08,1.44,3.6)$ |

第三个投影点的切向长度为 $1.8=0.5\times3.6$，位于锥侧面。位于锥侧面是冲量的几何性质，判定摩擦是否处于滑动状态还需结合实际切向速度。

## 5. 近端 ADMM 的变量分裂与收敛判据

暂时固定修正 $s$，令 $q=v_f+s$。引入两份冲量变量 $x,y$， $\iota_{\mathcal K}$ 在锥内为零、锥外为 $+\infty$。考虑

$$
\min_{x=y}\ \tfrac12x^TDx+q^Tx+\iota_{\mathcal K}(y).
$$

固定 $s$ 后，目标由凸二次型和凸集指示函数构成。完整的 NCP 还要求 $s=\Gamma(v(\lambda))$，因此固定 $s$ 的子问题只描述一次局部更新。若将 $s$ 对 $\lambda$ 的依赖直接代入目标再求导，会额外引入修正项的导数。以下采用滞后一轮更新修正项的形式。

### 5.1 增广拉格朗日函数与三步更新

取罚参数 $\rho\gt 0$，近端参数 $\eta\ge0$，以 $\ell$ 表示等式约束乘子。令缩放对偶变量 $w=\ell/\rho$，将乘子项与二次罚项配方，得到

$$
\ell^T(x-y)+\frac\rho2\Vert x-y\Vert^2
=\frac\rho2\Vert x-y+w\Vert^2-\frac\rho2\Vert w\Vert^2 .
$$

第 $k$ 轮令 $q^k=v_f+s^k$，在 $x$ 子问题中加入近端项 $\tfrac\eta2\Vert x-x^k\Vert^2$。对 $x$ 求导并令梯度为零得

$$
Dx+q^k+\eta(x-x^k)+\rho(x-y^k+w^k)=0.
$$

对 $y$ 的最小化等价于寻找锥内距 $x^{k+1}+w^k$ 最近的点。再由一致性误差 $x^{k+1}-y^{k+1}$ 更新缩放对偶变量，完整递推为

```math
\begin{aligned}
[D+(\rho+\eta)I]x^{k+1}&=-q^k+\eta x^k+\rho(y^k-w^k),\\[2pt]
y^{k+1}&=\Pi_{\mathcal K}(x^{k+1}+w^k),\\[2pt]
w^{k+1}&=w^k+x^{k+1}-y^{k+1}.
\end{aligned}
```

例如可取 $s^{k+1}=\Gamma(v(y^{k+1}))$，并在下一轮使用。采用相反乘子符号的文献写成 $z=-\rho w$，则第一式右侧的 $-\rho w^k$ 变为 $+z^k$、投影参数变为 $x^{k+1}-z^k/\rho$。

### 5.2 不动点与停止条件

由于 $D\succeq0$ 且 $\rho+\eta\gt0$，移位后的线性子问题正定。若 $D$ 与移位保持不变，可在多轮迭代间复用同一数值分解。若将 $\rho$ 更新为 $\rho'$ 而保持乘子 $\ell$ 不变，需同时令 $w'=(\rho/\rho')w$。

若迭代收敛至 $x=y=\lambda$ 且 $s=\Gamma(v(\lambda))$，近端项的梯度 $\eta(x^{k+1}-x^k)$ 消失。此时由第一式得 $F(\lambda)=-\rho w$。代入第二式得到第 3 节的不动点条件，其中 $\alpha=1/\rho$。这一推导说明收敛极限满足原方程，尚不足以证明完整的非线性迭代必定收敛。模型中的 $R\lambda$ 项在极限处仍然存在。

固定 $\rho$ 时，原始残差 $\Vert x^k-y^k\Vert$ 与对偶残差 $\rho\Vert y^k-y^{k-1}\Vert$ 分别反映两份变量的一致性和投影变量的变化。对带有非线性修正的接触问题，可用当前冲量重新计算 $F$，以如下自然残差检验原接触条件

$$
r_\alpha(\lambda)=\Vert\lambda-\Pi_{\mathcal K}(\lambda-\alpha F(\lambda))\Vert_\infty .
$$

比较不同算法时需统一 $\alpha$ 与变量单位。若采用外推加速，可对迭代状态 $u$ 构造候选 $u^{k+1}+\beta_k(u^{k+1}-u^k)$，例如取 $a_0=1$、 $a_{k+1}=(1+\sqrt{1+4a_k^2})/2$ 和 $\beta_k=(a_k-1)/a_{k+1}$。若候选不满足残差或可行性要求，则保留基础迭代结果，令 $a=1$ 重新开始外推。

### 5.3 GPU 上的执行依赖

多个独立环境的线性系统可批量求解。在同一环境内，第一步包含全局约束耦合，第二步可为每个接触点独立分配投影任务，第三步则按分量更新。下一轮所需的接触速度依赖所有作用于相关刚体的冲量，因此共享刚体上的贡献必须在速度更新前完成归并。

接触律与数值算法的比较见[接触模型研究](https://arxiv.org/abs/2304.06372)。近端方法的推导及其 GPU 实现分别见[从柔顺到刚性接触的统一方法](https://arxiv.org/abs/2405.17020)和 [Kamino 正文与附录](https://arxiv.org/html/2603.16536v2)。

## 习题

1. 设 $\lambda_n\gt0$ 且 $v_t\ne0$，推导 De Saxcé 修正前后的法向速度条件。
2. 求 $\mu=0$ 时向量 $z=(3,4,2)$ 在接触锥上的欧氏投影。
3. 构造一个移位矩阵 $D+(\rho+\eta)I$ 可逆而原约束乘子不唯一的例子。

<details>
<summary>参考解答</summary>

1. 未修正时，正交性与切向耗散取等共同要求 $v_n=\mu\Vert v_t\Vert$。修正项抵消这一项后剩下 $v_n=0$。
2. 无摩擦锥退化为非负法向射线。切向分量均为零，法向分量为 $\max(0,2)=2$，故投影为 $(0,0,2)$。
3. 取两个相同的双边约束行， $J=(1,1)^T$， $M=1$， $R=0$。此时 $D=JJ^T$ 的特征值为 0 和 2，加正移位后均为正。原方程 $D\lambda=(1,1)^T$ 仅要求 $\lambda_1+\lambda_2=1$，因此乘子不唯一。

</details>

[下一篇 2.4 Anderson 加速、Ruiz 平衡与迭代精修](04-anderson-ruiz-and-mixed-precision-ir.md)
