# 1.2 数值优化中的 Newton 方向与约束最优性条件

[目录](../README.md) · [上一节 · 正定性与消元](01-linear-algebra-and-conditioning.md)

[两质点弹簧系统](../00-primer/02-two-particles-one-step.md)的后向欧拉方程可由二次目标函数的驻点条件得到。大变形材料的势能通常不再是二次函数，而地面接触又限制了位移的可行范围。前者引出局部二次近似与 Newton 迭代，后者要求在最优性条件中显式计入约束。

## 1. 无约束优化的局部二次模型

设目标函数 $f: \mathbb{R}^n \to \mathbb{R}$ 二阶连续可微（ $C^2$）。在当前点 $`\mathbf{x}_k`$ 附近取扰动 $\mathbf{d} \in \mathbb{R}^n$，二阶 Taylor 展开为

```math
f(\mathbf{x}_k + \mathbf{d}) = f(\mathbf{x}_k) + \nabla f(\mathbf{x}_k)^\top \mathbf{d} + \frac{1}{2}\mathbf{d}^\top \nabla^2 f(\mathbf{x}_k)\,\mathbf{d} + o(\Vert\mathbf{d}\Vert^2)
```

其中 $o(\Vert d\Vert^2)$ 表示余项除以 $\Vert d\Vert^2$ 后随 $d\to0$ 而趋于零。多元展开中的两个系数可由单变量求导得到。固定方向 $d$，对一元函数 $\varphi(s)=f(x_k+sd)$ 求导。链式法则给出 $\varphi'(0)=\nabla f(x_k)^Td$ 和 $\varphi''(0)=d^T\nabla^2f(x_k)d$。

记 $g_k=\nabla f(x_k)$、 $H_k=\nabla^2 f(x_k)$。 $C^2$ 保证混合偏导可以交换，所以 $H_k$ 对称。若 $f$ 是势能， $-g_k$ 表示保守力。若 $f$ 是离散增量势，梯度还含惯性项。

### 1.1 局部极小值的一阶与二阶条件

在无约束的内点 $x^\ast$，任取方向 $p$，令 $\varphi(t)=f(x^\ast +tp)$。若 $x^\ast$ 是局部极小点， $t=0$ 也必须是这个一维函数的局部极小点。

- 在局部极小点， $\varphi'(0)=\nabla f(x^\ast )^Tp=0$ 对任意 $p$ 成立，因此 $\nabla f(x^\ast)=0$。这是一阶必要条件。
- 同理， $\varphi''(0)=p^T\nabla^2 f(x^\ast )p\ge0$ 对任意 $p$ 成立，因此 $\nabla^2 f(x^\ast)\succeq0$。这是二阶必要条件。
- 若梯度为零且 Hessian 正定，Taylor 展开中的二次项至少为 $\tfrac12\lambda_{\min}\Vert d\Vert^2$。当非零扰动 $d$ 足够小时，该项大于余项的绝对值，故 $x^\ast$ 为严格局部极小点。这是充分条件。

### 1.2 凸性与全局最优性

若对所有 $x,y$ 及 $0\le t\le1$ 都有 $f(x+t(y-x))\le(1-t)f(x)+tf(y)$，就称 $f$ 凸。两边同时减去 $f(x)$、除以 $t\gt 0$，再令 $t\to0^+$，得到

$$
\nabla f(x)^T(y-x)\le f(y)-f(x).
$$

因此当 $\nabla f(x)=0$，所有 $y$ 都满足 $f(y)\ge f(x)$，驻点是全局极小点。若对所有 $x$ 有 $\nabla^2 f(x)\succeq\mu I$，其中 $\mu\gt 0$，则称这个二阶可微函数强凸。此时 $f(x)-\tfrac{\mu}{2}\Vert x\Vert_2^2$ 仍凸，代回上式可知右侧至少比左侧大 $\tfrac{\mu}{2}\Vert y-x\Vert_2^2$，所以极小点至多一个。

二阶必要条件本身不足以保证极小性。例如 $f(x)=x^4$ 与 $f(x)=-x^4$ 在零点的一、二阶导数都为零，但前者取极小、后者取极大。二阶项消失时，仅靠 Hessian 无法区分二者。

## 2. Newton 法、线搜索与收敛性

### 2.1 局部二次模型的驻点

保留 Taylor 展开的常数项、一次项与二次项，得到 $q_k(\mathbf{d}) = f(\mathbf{x}_k) + \mathbf{g}_k^\top \mathbf{d} + \frac{1}{2}\mathbf{d}^\top \mathbf{H}_k \mathbf{d}$。令模型关于 $\mathbf{d}$ 的梯度为零，即

$$
\nabla_{\mathbf{d}} q_k(\mathbf{d}) = \mathbf{g}_k + \mathbf{H}_k \mathbf{d} = \mathbf{0} \implies \mathbf{H}_k \mathbf{d}_k = -\mathbf{g}_k
$$

当 $H_k\succ0$ 时，所得方向是局部二次模型的唯一极小点。若 $f$ 本身是正定二次函数，精确解出这一步即可到达全局最小点。

### 2.2 不定 Hessian 的修正与下降方向

非线性材料和接触项的 Hessian 可能不定。例如 $f(x)=x^4/4-x^2/2$ 在 $x=1/2$ 处有 $g=-3/8,H=-1/4$，纯 Newton 步 $d=-g/H=-3/2$ 使 $gd=9/16\gt 0$，因而小步长下目标值反而升高。

为保证下降，取 $P_k\succ0$，解 $P_kd_k=-g_k$。当 $g_k\ne0$ 时，

$$
\mathbf{g}_k^\top \mathbf{d}_k = -\mathbf{g}_k^\top \mathbf{P}_k^{-1} \mathbf{g}_k < 0 \quad (\forall \mathbf{g}_k \ne \mathbf{0})
$$

严格负的方向导数保证充分小的正步长能降低目标。可在全局矩阵或单元矩阵上进行正定化处理。

- 对称矩阵 $H=Q\operatorname{diag}(\lambda_i)Q^T$ 可将特征值截断到正下界 $\epsilon\gt 0$，取 $P=Q\operatorname{diag}(\max(\lambda_i,\epsilon))Q^T$。
- 逐单元截断到零只得到半正定项。若另有正定质量项，可组装 $P=M+h^2\sum_e R_e^T H_e^+ R_e$，其中 $R_e$ 提取局部变量， $H_e^+\succeq0$。任意非零 $p$ 满足 $p^TPp\ge p^TMp\gt 0$。

回溯线搜索从 $1$ 或更小的可行上界开始，每次将步长 $\alpha$ 减半，直至满足 Armijo 充分下降条件

$$
f(\mathbf{x}_k + \alpha \mathbf{d}_k) \le f(\mathbf{x}_k) + c_1 \alpha \mathbf{g}_k^\top \mathbf{d}_k \qquad (c_1 \in (0, 1), \text{ 典型取 } 10^{-4})
$$

由 $f(x+\alpha d)=f(x)+\alpha g^Td+o(\alpha)$ 可知， $g^Td\lt 0$ 时充分小的步长会满足不等式。非凸问题中的单调下降不能推出全局最优。含接触的时间步还须满足路径可行性。若内层系统仅近似求解，则需检验实际方向导数 $g^Td$ 的符号。

### 2.3 全步 Newton 迭代的局部二次收敛性

设 $\nabla f(\mathbf{x}^\ast ) = \mathbf{0}$， $\mathbf{H}(\mathbf{x}^\ast ) \succ \mathbf{0}$，且 $\mathbf{H}(\mathbf{x})$ 在 $`\mathbf{x}^\ast`$ 邻域满足 $L$-Lipschitz 连续（ $\Vert\mathbf{H}(\mathbf{x}) - \mathbf{H}(\mathbf{y})\Vert\le L\Vert\mathbf{x}-\mathbf{y}\Vert$）。当 $`\mathbf{x}_k`$ 足够接近 $`\mathbf{x}^\ast`$ 时，全步 Newton 迭代 $`\mathbf{x}_{k+1} = \mathbf{x}_k - \mathbf{H}(\mathbf{x}_k)^{-1}\nabla f(\mathbf{x}_k)`$ 满足二次收敛估计

$$
\Vert\mathbf{x}_{k+1} - \mathbf{x}^\ast \Vert\le C \Vert\mathbf{x}_k - \mathbf{x}^\ast \Vert^2
$$

**证明**

记 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\ast$。将误差代入 Newton 更新式并利用 $\nabla f(\mathbf{x}^\ast ) = \mathbf{0}$，得到

```math
\begin{aligned}
e_{k+1}&=e_k-H_k^{-1}\big(\nabla f(x_k)-\nabla f(x^\ast )\big)\\[2pt]
&=H_k^{-1}\Big(H_ke_k-\big(\nabla f(x_k)-\nabla f(x^\ast )\big)\Big).
\end{aligned}
```

沿 $x^\ast$ 至 $x_k$ 的线段对梯度积分，由微积分基本定理有

```math
\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\ast ) = \int_0^1 \mathbf{H}(\mathbf{x}^\ast  + t \mathbf{e}_k)\,\mathbf{e}_k \, dt
```

将梯度差的积分表达式代入误差递推式，得到

```math
\mathbf{e}_{k+1} = \mathbf{H}(\mathbf{x}_k)^{-1} \int_0^1 \Big(\mathbf{H}(\mathbf{x}_k) - \mathbf{H}(\mathbf{x}^\ast  + t\mathbf{e}_k)\Big)\mathbf{e}_k \, dt
```

由 $\Vert\mathbf{x}_k - (\mathbf{x}^\ast + t\mathbf{e}_k)\Vert= (1-t)\Vert\mathbf{e}_k\Vert$ 及 Hessian 的 $L$-Lipschitz 条件可得

```math
\Vert\mathbf{e}_{k+1}\Vert\le \Vert\mathbf{H}(\mathbf{x}_k)^{-1}\Vert\int_0^1 L(1-t)\Vert\mathbf{e}_k\Vert\cdot \Vert\mathbf{e}_k\Vert\,dt = \frac{L}{2}\Vert\mathbf{H}(\mathbf{x}_k)^{-1}\Vert\Vert\mathbf{e}_k\Vert^2
```

由于 $H(x^\ast)$ 可逆，且矩阵求逆在可逆矩阵集上连续，故在 $`\mathbf{x}^\ast`$ 的充分小邻域内有 $\Vert\mathbf{H}(\mathbf{x}_k)^{-1}\Vert\le 2\Vert\mathbf{H}(\mathbf{x}^\ast )^{-1}\Vert$。取 $C = L\Vert\mathbf{H}(\mathbf{x}^\ast )^{-1}\Vert$，即得所述估计。若初值位于该邻域内且满足 $C\Vert e_0\Vert\lt1$，则各次迭代均保持在该邻域内。

例如在正半轴上极小化 $f(x)=x^3/3-2x$。由 $g=x^2-2$ 和 $H=2x$，取初值 $x_0=1.5$，得到

$$
x_{k+1}=\frac12(x_k+2/x_k),\qquad
x_{k+1}-\sqrt2=\frac{(x_k-\sqrt2)^2}{2x_k}.
$$

前三次迭代依次得到 $1.41666667$、 $1.41421569$ 和 $1.4142135623747$。由第二式，误差的平方项系数趋于 $1/(2\sqrt{2})$。该极小化过程等价于求梯度 $g$ 在正半轴上的零点。

### 2.4 非精确 Newton 法的内层残差

设内层线性系统的近似解满足 $H_kd_k=-g_k+s_k$，其中 $s_k=H_kd_k+g_k$ 为内层线性残差的相反数（采用右端减左端的残差定义）。相对于精确的 Newton 步，新位置多出 $H_k^{-1}s_k$。因此在上述邻域内，全步迭代的误差满足

$$
\Vert e_{k+1}\Vert\le C\Vert e_k\Vert^2+\Vert H_k^{-1}\Vert\Vert s_k\Vert.
$$

因 $g(x^\ast )=0$ 且邻域内 $H$ 有界， $\Vert g_k\Vert=O(\Vert e_k\Vert)$。若 $\Vert s_k\Vert\le\eta_k\Vert g_k\Vert$ 且 $\eta_k=O(\Vert g_k\Vert)$，附加项也是二阶小量。这为随迭代进展收紧内层容差提供了依据，见 [3.2](../03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md)。结论依赖局部光滑、准确的 Hessian 和全步更新。

## 3. 带约束优化与 KKT 条件

双边约束要求等式成立，例如铰链两侧的锚点重合。单边约束只禁止越过某一侧，例如法向间隙 $g(x)\ge0$。为统一乘子的符号，将不等式写成 $c_j(x)\le0$，于是对间隙取 $c_j=-g$。本节中下标化的 $h_i$ 专指等式约束函数。

将 $m$ 条等式、 $p$ 条不等式分别排成向量，目标写为

$$
\min_{\mathbf{x} \in \mathbb{R}^n} f(\mathbf{x}) \qquad \text{s.t.} \quad \mathbf{h}(\mathbf{x}) = \mathbf{0}, \quad \mathbf{c}(\mathbf{x}) \le \mathbf{0}
$$

### 3.1 拉格朗日函数与弱对偶

等式乘子 $\boldsymbol{\nu} \in \mathbb{R}^m$ 可取任意符号。由于不等式统一写为 $c_j(x)\le0$，相应乘子取 $\boldsymbol{\lambda} \in \mathbb{R}_+^p$。定义拉格朗日函数

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\nu}, \boldsymbol{\lambda}) = f(\mathbf{x}) + \boldsymbol{\nu}^\top \mathbf{h}(\mathbf{x}) + \boldsymbol{\lambda}^\top \mathbf{c}(\mathbf{x})
$$

下文 $\sup$ 表示上确界，即所有上界中最小的一个， $\inf$ 表示下确界。二者均不要求函数实际取到该界。对固定的 $x$，若某个 $h_i(x)\ne0$，无约束的 $\nu_i$ 可以取对应符号，使 $\nu_i h_i$ 任意大。若 $c_j(x)\gt 0$，同理可令 $\lambda_j\to+\infty$。在可行点， $\lambda^Tc\le0$，取 $\lambda=0$ 即可达到 $f(x)$。因而

```math
\sup_{\nu,\;\lambda\ge0}\mathcal L(x,\nu,\lambda)=
\begin{cases}
f(x),& h(x)=0,\ c(x)\le0,\\[2pt]
+\infty,& \text{其他情况}.
\end{cases}
```

在关于乘子的上确界中， $\nu$ 始终遍历整个 $\mathbb R^m$，仅对 $\lambda$ 施加非负约束。由上式，原问题的最优值为 $p^\ast=\inf_x\sup_{\nu,\lambda\ge0}\mathcal L$。对偶函数 $q(\nu,\lambda)=\inf_x\mathcal L(x,\nu,\lambda)$ 在 $\lambda\ge0$ 时给出 $p^\ast$ 的下界，故 $\sup_{\nu,\lambda\ge0}q\le p^\ast$，即弱对偶。交换上下确界得到等号需要额外条件。

### 3.2 Karush–Kuhn–Tucker（KKT）条件

若 $c_j(x^\ast )=0$，称该不等式在 $x^\ast$ 处活跃。若可微问题的局部极小点满足约束资格条件，则存在一组乘子使以下四项成立。例如，所有活跃不等式与全部等式的梯度线性无关，即满足线性无关约束资格（LICQ）。

**平稳性**

$$
\nabla_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\ast , \boldsymbol{\nu}^\ast , \boldsymbol{\lambda}^\ast ) = \nabla f(\mathbf{x}^\ast ) + \mathbf{J}_h(\mathbf{x}^\ast )^\top \boldsymbol{\nu}^\ast  + \mathbf{J}_c(\mathbf{x}^\ast )^\top \boldsymbol{\lambda}^\ast  = \mathbf{0}
$$

**原始可行性**

$$
\mathbf{h}(\mathbf{x}^\ast ) = \mathbf{0}, \qquad \mathbf{c}(\mathbf{x}^\ast ) \le \mathbf{0}
$$

**对偶可行性**

$$
\boldsymbol{\lambda}^\ast  \ge \mathbf{0}
$$

**互补松弛性**

```math
\lambda_j^\ast  \, c_j(\mathbf{x}^\ast ) = 0, \qquad \forall j = 1, \dots, p
```

若 $f,c_j$ 均凸、 $h_i$ 仿射，KKT 条件也足以推出全局最优。其原因是 $\mathcal L$ 关于 $x$ 凸，平稳性使 $x^\ast$ 最小化 $\mathcal L$。可行性与互补性给出 $\mathcal L(x^\ast ,\nu^\ast ,\lambda^\ast )=f(x^\ast )$，对任意可行 $x$ 又有 $\mathcal L(x,\nu^\ast ,\lambda^\ast )\le f(x)$。对最优值有限的此类凸问题，若存在满足等式且严格满足全部不等式的点，则 Slater 条件保证强对偶且对偶最优解存在。详见 [Boyd 与 Vandenberghe 的凸优化教材，第 5 章](https://web.stanford.edu/~boyd/cvxbook/)。

约束资格失效时，局部极小点未必存在相应乘子。例如取 $\min_x x$，约束 $x^2\le0$。唯一可行点 $0$ 是最优点，但平稳性要求 $1+2\lambda x=0$，在 $0$ 处没有任何乘子可满足。

### 3.3 单侧地面约束与乘子的物理量纲

设质点到地面的有符号间隙为 $z$，预测值 $z_{\rm free}$。只考虑竖直运动， $c(z)=-z\le0$。

$$
\min_{z \in \mathbb{R}} \frac{1}{2}m(z - z_{\text{free}})^2 \qquad \text{s.t.} \quad -z \le 0
$$

$\mathcal L=\tfrac12m(z-z_{\rm free})^2-\lambda z$，四项条件为 $m(z-z_{\rm free})-\lambda=0$、 $z\ge0$、 $\lambda\ge0$、 $\lambda z=0$。分离时 $\lambda=0$，接触时 $z=0$，合并得到

$$
z^\ast =\max(0,z_{\rm free}),\qquad \lambda^\ast =m\max(0,-z_{\rm free}).
$$

取 $m=2\ \mathrm{kg}$。若 $z_{\rm free}=3\ \mathrm m$，则 $\lambda^\ast =0$。若 $z_{\rm free}=-0.5\ \mathrm m$，则 $`\lambda^\ast =1\ \mathrm{kg\,m}`$。此处目标函数采用位置形式，相当于将能量形式乘以 $h^2$。由 $\Delta v=(z^\ast -z_{\rm free})/h$，冲量为 $\lambda^\ast /h$，平均力为 $\lambda^\ast /h^2$。例如 $h=0.1\ \mathrm s$ 时分别是 $`10\ \mathrm{N\,s}`$ 和 $100\ \mathrm N$。该模型仅约束步末位置，未描述步内碰撞及回弹过程。

## 4. 凸集投影与变分不等式

设 $\mathcal K$ 非空、闭且凸。凸意味着任意 $x,y\in\mathcal K$ 的整条连线 $(1-t)x+ty$（ $0\le t\le1$）也在集合中。例如非负正交象限和库仑摩擦锥都满足这一条件。考虑

$$
\min_{\mathbf{x} \in \mathcal{K}} f(\mathbf{x})
$$

### 4.1 变分不等式与法锥

若 $f$ 在闭凸集 $\mathcal{K}$ 上可微，且 $\mathbf{x}^\ast \in \mathcal{K}$ 为局部极小点，则对任意 $y\in\mathcal K$，连接 $x^\ast$ 与 $y$ 的线段均可行。因此沿方向 $\mathbf{y} - \mathbf{x}^\ast$ 的单侧方向导数非负，即

$$
\nabla f(\mathbf{x}^\ast )^\top (\mathbf{y} - \mathbf{x}^\ast ) \ge 0, \qquad \forall \mathbf{y} \in \mathcal{K}
$$

由外法锥的定义，上式等价于负梯度 $-\nabla f(\mathbf{x}^\ast )$ 属于集合 $\mathcal{K}$ 在 $`\mathbf{x}^\ast`$ 处的外法锥 $N_{\mathcal{K}}(\mathbf{x}^\ast )$，即

```math
-\nabla f(\mathbf{x}^\ast ) \in N_{\mathcal{K}}(\mathbf{x}^\ast ) := \{\mathbf{w} : \mathbf{w}^\top (\mathbf{y} - \mathbf{x}^\ast ) \le 0,\; \forall \mathbf{y} \in \mathcal{K}\}
```

若 $f$ 凸， $f(y)\ge f(x^\ast )+\nabla f(x^\ast )^T(y-x^\ast )$，故上述不等式也是充分条件。

### 4.2 欧氏投影与不动点

定义点 $\mathbf{z} \in \mathbb{R}^n$ 到闭凸集 $\mathcal{K}$ 的**欧氏投影（Euclidean Projection）**

$$
\Pi_{\mathcal{K}}(\mathbf{z}) := \arg\min_{\mathbf{u} \in \mathcal{K}} \frac{1}{2}\Vert\mathbf{u} - \mathbf{z}\Vert_2^2
$$

投影问题的目标函数 $g(\mathbf{u}) = \frac{1}{2}\Vert\mathbf{u} - \mathbf{z}\Vert_2^2$ 严格凸，梯度为 $\nabla g(\mathbf{u}) = \mathbf{u} - \mathbf{z}$。应用上一节的变分不等式，可知投影点 $\mathbf{p} = \Pi_{\mathcal{K}}(\mathbf{z})$ 由下式唯一确定。

$$
(\mathbf{p} - \mathbf{z})^\top (\mathbf{y} - \mathbf{p}) \ge 0, \qquad \forall \mathbf{y} \in \mathcal{K}
$$

给定 $x^\ast \in\mathcal K$，令 $z=x^\ast -\alpha F(x^\ast )$， $p=x^\ast$，代入并约去 $\alpha\gt 0$，即得

$$
x^\ast =\Pi_{\mathcal K}\big(x^\ast -\alpha F(x^\ast )\big)
\iff
F(x^\ast )^T(y-x^\ast )\ge0 \quad\forall y\in\mathcal K .
$$

这里 $F$ 可以取 $\nabla f$，也可以是一般向量场。由此定义自然残差 $r_\alpha(x)=\Vert x-\Pi_{\mathcal K}(x-\alpha F(x))\Vert_\infty$。对固定的正 $\alpha$，残差为零等价于满足 VI。比较不同方法的残差时，应统一 $\alpha$、变量尺度和单位。不动点方程与变分不等式等价，并不保证直接迭代一定收敛。

若可行集为笛卡尔积 $\mathcal K=\prod_i\mathcal K_i$，则欧氏距离的平方分解为各块距离平方之和，投影可按块并行。由于 $F(x)$ 仍可能包含跨块耦合，[接触求解器](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md)通常同时包含全局线性求解和局部投影。

## 习题

1. 将 $H=\operatorname{diag}(-1,2)$ 的负特征值截断到零，判断修正后的矩阵是否可逆。
2. 在地面接触算例中，将目标函数除以 $h^2$，推导最优位置和乘子的变化。
3. 对 $f(x)=x^2/2$ 及可行集 $\mathbb R$，分析步长 $\alpha=3$ 下投影迭代的收敛性。

<details>
<summary>参考解答</summary>

1. 修正后为 $\operatorname{diag}(0,2)$，因存在零特征值而不可逆。
2. 位置不变，乘子变为原来的 $1/h^2$，对应平均力。
3. 除非从零点出发，否则 $x_{k+1}=-2x_k$ 会发散。零点仍然是不动点。

</details>

[下一节 · 1.3 计算力学与时间积分](03-computational-mechanics-basics.md)
