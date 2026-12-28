# 1.5 三维刚体：从点速度推导关节与接触雅可比

[目录](../README.md) · [先修：质量矩阵与坐标](03-computational-mechanics-basics.md)

**约定。** 本章使用右手坐标系、列向量与主动旋转。 $R$ 把刚体局部坐标变换到世界系， $r$ 为质心位置。除非另有说明，角速度、力臂和惯量都在世界系表示，六维速度按 $u=(v^T,\omega^T)^T$ 排列。目标是从 $p^w=r+Rp^b$ 推出 $v_p=Ju$，再由 $J^T$ 得到力矩。

## 1. 旋转与点速度

三维旋转一般不可交换。取单位向量 $e_y$，分别绕固定世界轴右手旋转 $90^\circ$。先绕 $x$ 再绕 $z$，有 $e_y\to e_z\to e_z$。逆序则 $e_y\to-e_x\to-e_x$。矩阵乘积从右向左作用，故 $R_zR_x e_y\ne R_xR_z e_y$。

### 1.1 旋转矩阵 $\mathbf{R} \in SO(3)$ 的定义与性质

设刚体上固连一个局部坐标系（Body Frame），其三个单位基向量在世界坐标系中分别表示为 $\mathbf{e}_x, \mathbf{e}_y, \mathbf{e}_z \in \mathbb{R}^3$。把它们并排拼成一个 $3\times 3$ 矩阵，

$$
\mathbf{R} = \begin{bmatrix} \mathbf{e}_x & \mathbf{e}_y & \mathbf{e}_z \end{bmatrix} \in \mathbb{R}^{3\times 3}
$$

刚体上任意一点在局部坐标系里的固定坐标为 $\mathbf{p}^b$，它在世界坐标系中的位置就是

$$
\mathbf{p}^w = \mathbf{r} + \mathbf{R}\mathbf{p}^b
$$

其中 $\mathbf{r} \in \mathbb{R}^3$ 是质心的世界坐标。为保持长度、夹角和右手坐标系的定向，需要两条性质。

1. 正交性要求 $R^TR=RR^T=I_3$，因此求逆时可直接取 $R^{-1}=R^T$。
2. 保持定向要求 $\det R=+1$，排除行列式为 $-1$ 的镜面反射。

满足这两条的 $3\times 3$ 矩阵全体就记为 $SO(3)$。

### 1.2 角速度 $\boldsymbol{\omega}$ 与反对称矩阵 $[\boldsymbol{\omega}]_\times$ 的推导

刚体旋转时，矩阵 $\mathbf{R}(t)$ 随时间变化。如何描述它的“旋转速度”？
对恒等式 $\mathbf{R}(t)\mathbf{R}(t)^\top = \mathbf{I}_3$ 两边关于时间 $t$ 求导，

$$
\dot{\mathbf{R}}\mathbf{R}^\top + \mathbf{R}\dot{\mathbf{R}}^\top = \mathbf{0} \implies \dot{\mathbf{R}}\mathbf{R}^\top = -\big(\dot{\mathbf{R}}\mathbf{R}^\top\big)^\top
$$

这说明 $3\times 3$ 矩阵 $\boldsymbol{\Omega} := \dot{\mathbf{R}}\mathbf{R}^\top$ 必然是**反对称矩阵（Skew-Symmetric Matrix）**。任何 $3\times 3$ 反对称矩阵主对角线全为 0，只有 **3 个独立数字** $(\omega_x, \omega_y, \omega_z)$，

```math
[\boldsymbol{\omega}]_\times := \begin{bmatrix} 0 & -\omega_z & \omega_y \\ \omega_z & 0 & -\omega_x \\ -\omega_y & \omega_x & 0 \end{bmatrix}
```

直接相乘可以验证叉积矩阵的作用，

```math
[\boldsymbol{\omega}]_\times \mathbf{a} = \begin{bmatrix} \omega_y a_z - \omega_z a_y \\ \omega_z a_x - \omega_x a_z \\ \omega_x a_y - \omega_y a_x \end{bmatrix} = \boldsymbol{\omega} \times \mathbf{a}
```

于是我们把 $\dot{\mathbf{R}}\mathbf{R}^\top = [\boldsymbol{\omega}]_\times$ 两边右乘 $\mathbf{R}$，得到**刚体旋转运动学核心方程**

$$
\dot{\mathbf{R}} = [\boldsymbol{\omega}]_\times \mathbf{R}
$$

将其代入刚体上任意点 $\mathbf{p}^w(t) = \mathbf{r}(t) + \mathbf{R}(t)\mathbf{p}^b$ 并求时间导数（ $\mathbf{p}^b$ 是常量， $\dot{\mathbf{p}}^b = \mathbf{0}$），

$$
\dot{\mathbf{p}}^w = \dot{\mathbf{r}} + \dot{\mathbf{R}}\mathbf{p}^b = \mathbf{v} + [\boldsymbol{\omega}]_\times (\mathbf{R}\mathbf{p}^b) = \mathbf{v} + \boldsymbol{\omega} \times \mathbf{r}_p
$$

其中 $\mathbf{r}_p := \mathbf{R}\mathbf{p}^b = \mathbf{p}^w - \mathbf{r}$ 是从质心指向该点的世界系力臂向量。

符号检查可用 $`[\omega]_\times r_p=-[r_p]_\times\omega`$。后者把未知量 $\omega$ 放在右端，便于读出雅可比矩阵。

## 2. 姿态的几种表示

### 2.1 为什么欧拉角会有奇异点

约定 $R=R_z(\psi)R_y(\theta)R_x(\phi)$。三个角的瞬时世界转轴依次是 $R_zR_y e_x$、 $R_z e_y$ 和 $e_z$。将它们作为列向量，

```math
\omega^w=
\begin{bmatrix}
\cos\psi\cos\theta&-\sin\psi&0\\[2pt]
\sin\psi\cos\theta&\cos\psi&0\\[2pt]
-\sin\theta&0&1
\end{bmatrix}
\begin{bmatrix}\dot\phi\\\dot\theta\\\dot\psi\end{bmatrix}.
```

此矩阵行列式为 $\cos\theta$。当 $\theta=\pm\pi/2$，第一列与第三列共线，无法唯一恢复三种角速率。这是参数化奇异，刚体本身仍能绕三个方向转动。

### 2.2 单位四元数与更新顺序

取标量在前的 Hamilton 约定。单位四元数满足

```math
\mathfrak{q} = (w,\; \mathbf{q}_v) = (w,\; x,\; y,\; z) \in \mathbb{R}^4, \qquad \Vert\mathfrak{q}\Vert_2 = \sqrt{w^2 + x^2 + y^2 + z^2} = 1
```

绕单位旋转轴 $\hat{\mathbf{n}} \in \mathbb{R}^3$ 右手旋转角度 $\theta$，对应的单位四元数就是

```math
\mathfrak{q} = \left(\cos\frac{\theta}{2},\;\; \hat{\mathbf{n}}\sin\frac{\theta}{2}\right)
```

例如绕 $z$ 轴旋转 $90^\circ$，半角为 $45^\circ$，得 $q=(\sqrt2/2,0,0,\sqrt2/2)$。模长平方为 $1/2+1/2=1$。

#### 四元数乘法与旋转向量

将标量部和向量部分开，Hamilton 乘积定义为

```math
(w_1, \mathbf{v}_1) \otimes (w_2, \mathbf{v}_2) = \big(w_1 w_2 - \mathbf{v}_1^\top \mathbf{v}_2,\;\; w_1 \mathbf{v}_2 + w_2 \mathbf{v}_1 + \mathbf{v}_1 \times \mathbf{v}_2\big)
```

单位四元数的共轭 $q^\ast =(w,-v)$ 满足 $q\otimes q^\ast =(w^2+v^Tv,0)=(1,0)$，故 $q^{-1}=q^\ast$。用 $(0,p')=q\otimes(0,p)\otimes q^\ast$ 旋转一个三维向量 $p$。把上面的乘法展开两次，利用 $(v\times p)\times v=(v^Tv)p-(v^Tp)v$，可得

$$
p'=(w^2-v^Tv)p+2v(v^Tp)+2w(v\times p).
$$

令 $w=\cos(\theta/2)$、 $v=\hat n\sin(\theta/2)$，用二倍角公式合并，

```math
p'=\cos\theta\,p+(1-\cos\theta)\hat n(\hat n^Tp)
+\sin\theta\,(\hat n\times p).
```

这就是 Rodrigues 旋转公式。平行于 $\hat n$ 的分量不变，垂直分量旋转 $\theta$。这也解释了四元数里为什么出现半角。

$q$ 与 $-q$ 产生相同的旋转，比较姿态时不能只比较四个分量之差。世界系角速度从左乘，刚体系角速度从右乘，

$$
\dot q=\tfrac12(0,\omega^w)\otimes q
=\tfrac12 q\otimes(0,\omega^b),\qquad \omega^b=R^T\omega^w.
$$

例如在步内冻结 $\omega^w$。时间 $\delta$ 对应增量 $(\cos(\delta\Vert\omega\Vert /2),\hat\omega\sin(\delta\Vert\omega\Vert /2))$，在 $\delta=0$ 求导就得到上式。两种常见离散更新如下。

**归一化的一阶更新**先作线性近似，再除以模长。选择本步采用的角速度估计 $\omega^{n+1}$ 时，

$$
\mathfrak{q}^{n+1} = \frac{\mathfrak{q}^n + \frac{h}{2}(0, \boldsymbol{\omega}^{n+1})\otimes \mathfrak{q}^n}{\left\Vert\mathfrak{q}^n + \frac{h}{2}(0, \boldsymbol{\omega}^{n+1})\otimes \mathfrak{q}^n\right\Vert_2}
$$

**指数更新**在角速度为常量时给出精确旋转。令 $\theta=h\Vert\omega\Vert$，

$$
q^{n+1}=\left(\cos(\theta/2),\frac{\omega}{\Vert\omega\Vert}\sin(\theta/2)\right)\otimes q^n.
$$

$\omega=0$ 时取单位增量 $(1,0,0,0)$。角速度随时间变化时，冻结它本身就是近似。浮点实现还要检查模长漂移。

## 3. 转动惯量张量 $\mathbf{I}$ 与牛顿-欧拉方程推导

### 3.1 从转动动能得到惯量

把刚体看成由许多微元质点 $m_k$ 组成，它们相对质心的向量为 $\mathbf{r}_k$。纯旋转时第 $k$ 个质点速度为 $`\mathbf{v}_k = \boldsymbol{\omega} \times \mathbf{r}_k = -[\mathbf{r}_k]_\times \boldsymbol{\omega}`$。求全部质点的旋转动能总和，

```math
\begin{aligned}
T_{\rm rot}
&=\tfrac12\sum_k m_k\Vert\omega\times r_k\Vert_2^2\\[2pt]
&=\tfrac12\sum_k m_k(-[r_k]_\times\omega)^T(-[r_k]_\times\omega)\\[2pt]
&=\tfrac12\omega^T
\underbrace{\left(\sum_k m_k[r_k]_\times^T[r_k]_\times\right)}_{\text{惯量张量 }I}\omega .
\end{aligned}
```

利用反对称矩阵恒等式 $`[\mathbf{r}]_\times^\top = -[\mathbf{r}]_\times`$ 及 $`[\mathbf{r}]_\times^\top [\mathbf{r}]_\times = \Vert\mathbf{r}\Vert_2^2 \mathbf{I}_3 - \mathbf{r}\mathbf{r}^\top`$，得到惯量张量的显式定义，

```math
\mathbf{I} = \sum_k m_k \left(\Vert\mathbf{r}_k\Vert_2^2 \mathbf{I}_3 - \mathbf{r}_k \mathbf{r}_k^\top\right) = \sum_k m_k \begin{bmatrix} y_k^2+z_k^2 & -x_k y_k & -x_k z_k \\ -x_k y_k & x_k^2+z_k^2 & -y_k z_k \\ -x_k z_k & -y_k z_k & x_k^2+y_k^2 \end{bmatrix}
```

由 $\omega^TI\omega=\sum_km_k\Vert\omega\times r_k\Vert^2$ 可知，质量非负时惯量半正定。若所有有质量的点都在同一条过质心的直线上，绕线转动的惯量为零。常规有体积的刚体在正质量分布下具有正定惯量。

### 3.2 为什么世界系惯量张量等于 $\mathbf{I}^w = \mathbf{R}\mathbf{I}^b\mathbf{R}^\top$？

在刚体自身的局部坐标系里，质点位置 $\mathbf{r}_k^b$ 永远不变，所以局部惯量张量 $\mathbf{I}^b$ 是**常量矩阵**（只需初始化算一次）。当刚体旋转到姿态 $\mathbf{R}$ 时，世界系力臂变为 $\mathbf{r}_k^w = \mathbf{R}\mathbf{r}_k^b$，代入上式（注意 $\Vert\mathbf{R}\mathbf{r}_k^b\Vert_2 = \Vert\mathbf{r}_k^b\Vert_2$ 且 $\mathbf{I}_3 = \mathbf{R}\mathbf{R}^\top$），

```math
\begin{aligned}
I^w&=\sum_k m_k\left(\Vert r_k^b\Vert_2^2 RR^T-(Rr_k^b)(Rr_k^b)^T\right)\\[2pt]
&=R\left(\sum_k m_k\left(\Vert r_k^b\Vert_2^2 I_3-r_k^b(r_k^b)^T\right)\right)R^T\\[2pt]
&=RI^bR^T.
\end{aligned}
```

### 3.3 完整 6D 牛顿-欧拉方程

角动量定义为 $\mathbf{L} = \mathbf{I}^w \boldsymbol{\omega}$。对时间求导（注意 $`\frac{d}{dt}\mathbf{I}^w = \dot{\mathbf{R}}\mathbf{I}^b\mathbf{R}^\top + \mathbf{R}\mathbf{I}^b\dot{\mathbf{R}}^\top = [\boldsymbol{\omega}]_\times \mathbf{I}^w - \mathbf{I}^w [\boldsymbol{\omega}]_\times`$，而 $[\boldsymbol{\omega}]_\times \boldsymbol{\omega} = \mathbf{0}$），

$$
\boldsymbol{\tau} = \frac{d}{dt}(\mathbf{I}^w \boldsymbol{\omega}) = \mathbf{I}^w \dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times (\mathbf{I}^w \boldsymbol{\omega})
$$

把平动与转动拼成紧凑的 **6D 空间动力学方程**（即 Kamino 中每个刚体的方程），

```math
\underbrace{\begin{bmatrix} m\mathbf{I}_3 & \mathbf{0} \\ \mathbf{0} & \mathbf{I}^w \end{bmatrix}}_{\mathbf{M}_i \in \mathbb{R}^{6\times 6}} \underbrace{\begin{bmatrix} \dot{\mathbf{v}}_i \\ \dot{\boldsymbol{\omega}}_i \end{bmatrix}}_{\dot{\mathbf{u}}_i} + \begin{bmatrix} \mathbf{0} \\ \boldsymbol{\omega}_i \times (\mathbf{I}^w \boldsymbol{\omega}_i) \end{bmatrix} = \begin{bmatrix} \mathbf{f}_i \\ \boldsymbol{\tau}_i \end{bmatrix}
```

上式右边是合力与关于质心的合力矩。陀螺项与 $\omega$ 正交，所以它本身不改变瞬时转动功率。

## 4. 约束雅可比与力的传递

### 4.1 从位置约束到虚功

固定几何约束 $c(q)=0$ 对时间求导。若 $\dot q=N(q)u$，则

$$
\dot c=\frac{\partial c}{\partial q}N(q)u=J(q)u.
$$

$J$ 的列数等于速度分量数，与四元数位形的存储长度可能不同。显含时间的约束还需加上 $\partial c/\partial t$。对理想双边约束，反力对任意可行虚速度 $\delta u\in\ker J$ 都不做功，

$$
f_c^T\delta u=0\quad\Longrightarrow\quad
f_c\in(\ker J)^\perp=\operatorname{range}(J^T)
\quad\Longrightarrow\quad f_c=J^T\lambda.
$$

另一个检查是功率配对 $u^TJ^T\lambda=(Ju)^T\lambda$。摩擦力也可以用接触雅可比转置映射，但滑动摩擦通常做负功，不适用理想约束的零虚功假设。

### 4.2 球窝关节的三行约束

刚体 A 与 B 的锚点重合，记 $r'_A=R_Ap_A^b$、 $r'_B=R_Bp_B^b$。

$$
\mathbf{c}_{\text{ball}} = (\mathbf{r}_A + \mathbf{R}_A \mathbf{p}_A^b) - (\mathbf{r}_B + \mathbf{R}_B \mathbf{p}_B^b) = \mathbf{0}
$$

套用点速度公式，

$$
\dot{\mathbf{c}}_{\text{ball}} = \mathbf{v}_A - [\mathbf{r}_A']_\times \boldsymbol{\omega}_A - \mathbf{v}_B + [\mathbf{r}_B']_\times \boldsymbol{\omega}_B = \mathbf{0}
$$

所以矩阵和矩阵的作用分别是

```math
J_{\rm ball}=\begin{bmatrix}I_3&-[r'_A]_\times&-I_3&[r'_B]_\times\end{bmatrix}
\in\mathbb R^{3\times12},\qquad
\dot c_{\rm ball}=J_{\rm ball}
\begin{bmatrix}v_A\\ \omega_A\\v_B\\\omega_B\end{bmatrix}\in\mathbb R^3.
```

反对称矩阵转置变号，于是

```math
\mathbf{J}_{\text{ball}}^\top \boldsymbol{\lambda} = \begin{bmatrix} \boldsymbol{\lambda} \\ \mathbf{r}_A' \times \boldsymbol{\lambda} \\ -\boldsymbol{\lambda} \\ -\mathbf{r}_B' \times \boldsymbol{\lambda} \end{bmatrix}
```

两物体受到的力大小相等、方向相反，两个力矩分别是各自力臂叉乘各自的力。

### 4.3 固定地面上的接触

设地面外法向 $n=(0,0,1)^T$，两个切向 $t_1=(1,0,0)^T,t_2=(0,1,0)^T$，接触点相对质心的力臂为 $r_p$。平面上任选固定点 $p_{\rm floor}$。

法向间隙为 $g_n=n^T(r_A+R_Ap^b-p_{\rm floor})$，不穿透要求 $g_n\ge0$。对固定的局部材料点求时间导数，并用标量三重积的轮换性质，得到

```math
\begin{aligned}
v_n=\dot g_n&=n^T(v_A+\omega_A\times r_p)\\[2pt]
&=n^Tv_A+(r_p\times n)^T\omega_A.
\end{aligned}
```

用同一标量三重积恒等式处理两个切向分量，按 $(t_1,t_2,n)$ 排列，

```math
\mathbf{J}_c = \begin{bmatrix} \mathbf{t}_1^\top & (\mathbf{r}_p \times \mathbf{t}_1)^\top \\ \mathbf{t}_2^\top & (\mathbf{r}_p \times \mathbf{t}_2)^\top \\ \mathbf{n}^\top & (\mathbf{r}_p \times \mathbf{n})^\top \end{bmatrix} \in \mathbb{R}^{3\times 6}
```

切向行直接描述接触点相对速度。若接触法向和接触点不断变化，需要随当前几何更新这一局部坐标架。

### 4.4 手算有效逆质量

给定一个刚体，质量 $m=2\ \mathrm{kg}$，惯量 $`I^w=I_3\ \mathrm{kg\,m^2}`$，接触力臂 $r_p=(1,0,-1)^T\ \mathrm m$。由 $r_p\times n=(0,-1,0)^T$ 得

$$
J_n=[0,0,1,\ 0,-1,0],\qquad M^{-1}=\operatorname{diag}(1/2,1/2,1/2,1,1,1).
$$

$$
D_{nn}=J_nM^{-1}J_n^T
=\frac1m+(r_p\times n)^T(I^w)^{-1}(r_p\times n)
=1.5\ \mathrm{kg}^{-1}.
$$

施加 $`1\ \mathrm{N\,s}`$ 的向上冲量后，接触点法向速度增加 $1.5\ \mathrm{m/s}$，其中平移贡献 $0.5$，转动贡献 $1$。该方向的有效质量为 $1/D_{nn}=2/3\ \mathrm{kg}$。

### 4.5 同一雅可比的两个 GPU 方向

$Ju$ 可以交给每条约束，从相接的刚体读取速度。 $J^T\lambda$ 将贡献送回刚体，多个接触点可能写向同一刚体。可按刚体收集、按接触点做原子累加，或分两步归并。要计算 $D\lambda$，可以依次做 $J^T\lambda$、各个刚体块的质量求解、 $J\Delta u$，无需显式形成稠密 $D$。

## 自测

1. 为什么不能把 $3\times12$ 的球窝关节矩阵与乘完速度后的三维向量混用？
2. 若 $r_p=(0,0,-1)^T$，第 4.4 节的有效逆质量是多少？
3. $R$ 把局部坐标转到世界系时，若使用刚体系角速度，四元数增量应乘在哪一边？

<details>
<summary>核对答案</summary>

1. 前者是把任意速度映射到约束空间的算子，后者只是它对某个速度的输出。只有算子能转置后映射任意约束冲量。
2. $r_p\times n=0$，只剩 $1/m=0.5\ \mathrm{kg}^{-1}$。
3. 在本文约定下右乘。若改变坐标映射或四元数乘法约定，就要重新核对。

</details>

> **下一篇**：[1.6 稀疏矩阵数据结构（CSR/BSR）、RCM 重排与 GPU 并行原语](06-sparse-matrices-and-gpu-data-structures.md)
