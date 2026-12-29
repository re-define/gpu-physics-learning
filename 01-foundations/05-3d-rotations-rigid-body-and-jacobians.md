# 1.5 三维刚体的运动方程与约束雅可比矩阵

[目录](../README.md) · [先修 · 质量矩阵与坐标](03-computational-mechanics-basics.md)

刚体的关节与接触约束通常作用在偏离质心的点上。由点的位置 $p^w=r+Rp^b$ 可求出点速度 $v_p=Ju$。约束雅可比矩阵的转置 $J^T$ 则将约束力映射为质心处的合力与合力矩。

以下采用右手坐标系、列向量与主动旋转。 $R$ 将以质心为原点的刚体坐标系映射至世界系， $r$ 表示质心在世界系中的位置。除非另有说明，角速度、力臂和惯量均在世界系中表示。六维速度按 $u=(v^T,\omega^T)^T$ 排列。

## 1. 旋转与点速度

三维旋转一般不可交换。取单位向量 $e_y$，分别绕固定世界轴右手旋转 $90^\circ$。先绕 $x$ 再绕 $z$，有 $e_y\to e_z\to e_z$。逆序则 $e_y\to-e_x\to-e_x$。矩阵乘积从右向左作用，故 $R_zR_x e_y\ne R_xR_z e_y$。

### 1.1 旋转矩阵与坐标变换

刚体坐标系的三个单位基向量在世界系中的表示为 $\mathbf{e}_x, \mathbf{e}_y, \mathbf{e}_z \in \mathbb{R}^3$。以这三个向量为列，构造 $3\times 3$ 矩阵

```math
\mathbf{R} = \begin{bmatrix} \mathbf{e}_x & \mathbf{e}_y & \mathbf{e}_z \end{bmatrix} \in \mathbb{R}^{3\times 3}
```

刚体上固定点的局部坐标为 $\mathbf{p}^b$。该点在世界系中的位置为

$$
\mathbf{p}^w = \mathbf{r} + \mathbf{R}\mathbf{p}^b
$$

其中 $\mathbf{r} \in \mathbb{R}^3$。保持向量的长度、夹角与坐标系定向，分别对应下列条件。

1. 正交性要求 $R^TR=RR^T=I_3$，因此求逆时可直接取 $R^{-1}=R^T$。
2. 保持定向要求 $\det R=+1$，排除行列式为 $-1$ 的镜面反射。

满足这两个条件的 $3\times 3$ 矩阵构成三维特殊正交群 $SO(3)$。

### 1.2 角速度与旋转矩阵的时间导数

刚体转动时， $\mathbf{R}(t)$ 的各列随时间变化，但任意两列的内积保持不变。
对 $\mathbf{R}(t)\mathbf{R}(t)^\top = \mathbf{I}_3$ 关于 $t$ 求导，得到

$$
\dot{\mathbf{R}}\mathbf{R}^\top + \mathbf{R}\dot{\mathbf{R}}^\top = \mathbf{0} \implies \dot{\mathbf{R}}\mathbf{R}^\top = -\big(\dot{\mathbf{R}}\mathbf{R}^\top\big)^\top
$$

故 $3\times 3$ 矩阵 $\boldsymbol{\Omega} := \dot{\mathbf{R}}\mathbf{R}^\top$ 反对称。 $3\times 3$ 反对称矩阵的对角元为零，三个独立分量 $(\omega_x, \omega_y, \omega_z)$ 唯一确定一个向量 $\omega$。以此向量定义叉积矩阵

```math
[\boldsymbol{\omega}]_\times := \begin{bmatrix} 0 & -\omega_z & \omega_y \\ \omega_z & 0 & -\omega_x \\ -\omega_y & \omega_x & 0 \end{bmatrix}
```

由矩阵乘法可验证

```math
[\boldsymbol{\omega}]_\times \mathbf{a} = \begin{bmatrix} \omega_y a_z - \omega_z a_y \\ \omega_z a_x - \omega_x a_z \\ \omega_x a_y - \omega_y a_x \end{bmatrix} = \boldsymbol{\omega} \times \mathbf{a}
```

令 $\dot{\mathbf{R}}\mathbf{R}^\top = [\boldsymbol{\omega}]_\times$，等式两边右乘 $\mathbf{R}$，得到旋转运动学方程

$$
\dot{\mathbf{R}} = [\boldsymbol{\omega}]_\times \mathbf{R}
$$

对固连点的位置 $\mathbf{p}^w(t) = \mathbf{r}(t) + \mathbf{R}(t)\mathbf{p}^b$ 求时间导数。由于 $\mathbf{p}^b$ 固定， $\dot{\mathbf{p}}^b = \mathbf{0}$，于是

$$
\dot{\mathbf{p}}^w = \dot{\mathbf{r}} + \dot{\mathbf{R}}\mathbf{p}^b = \mathbf{v} + [\boldsymbol{\omega}]_\times (\mathbf{R}\mathbf{p}^b) = \mathbf{v} + \boldsymbol{\omega} \times \mathbf{r}_p
$$

其中 $\mathbf{r}_p := \mathbf{R}\mathbf{p}^b = \mathbf{p}^w - \mathbf{r}$ 是从质心指向该点的世界系力臂向量。

由叉积的反交换性， $`[\omega]_\times r_p=-[r_p]_\times\omega`$。以 $v$、 $\omega$ 为自变量时，点速度对角速度的雅可比块为 $`-[r_p]_\times`$。

## 2. 姿态参数化与时间更新

### 2.1 欧拉角的参数化奇异性

令 $R=R_z(\psi)R_y(\theta)R_x(\phi)$。角速率 $\dot\phi$、 $\dot\theta$ 和 $\dot\psi$ 对应的瞬时转轴在世界系中分别为 $R_zR_y e_x$、 $R_z e_y$ 和 $e_z$。角速度为这三个向量与相应角速率乘积之和，即

```math
\omega^w=
\begin{bmatrix}
\cos\psi\cos\theta&-\sin\psi&0\\[2pt]
\sin\psi\cos\theta&\cos\psi&0\\[2pt]
-\sin\theta&0&1
\end{bmatrix}
\begin{bmatrix}\dot\phi\\\dot\theta\\\dot\psi\end{bmatrix}.
```

系数矩阵的行列式为 $\cos\theta$。当 $\theta=\pm\pi/2$ 时，第一列与第三列共线，给定角速度不能唯一确定三个角速率。此时欧拉角参数化退化，刚体的转动自由度仍为三。

### 2.2 单位四元数与更新顺序

取标量在前的 Hamilton 约定。单位四元数满足

```math
\mathfrak{q} = (w,\; \mathbf{q}_v) = (w,\; x,\; y,\; z) \in \mathbb{R}^4, \qquad \Vert\mathfrak{q}\Vert_2 = \sqrt{w^2 + x^2 + y^2 + z^2} = 1
```

绕单位轴 $\hat{\mathbf{n}} \in \mathbb{R}^3$ 按右手规则旋转 $\theta$ 所对应的单位四元数为

```math
\mathfrak{q} = \left(\cos\frac{\theta}{2},\;\; \hat{\mathbf{n}}\sin\frac{\theta}{2}\right)
```

例如绕 $z$ 轴旋转 $90^\circ$，半角为 $45^\circ$，得 $q=(\sqrt2/2,0,0,\sqrt2/2)$。模长平方为 $1/2+1/2=1$。

#### Hamilton 乘积与向量旋转

本小节以 $q=(w,v)$ 表示四元数， $v$ 表示向量部。Hamilton 乘积定义为

```math
(w_1, \mathbf{v}_1) \otimes (w_2, \mathbf{v}_2) = \big(w_1 w_2 - \mathbf{v}_1^\top \mathbf{v}_2,\;\; w_1 \mathbf{v}_2 + w_2 \mathbf{v}_1 + \mathbf{v}_1 \times \mathbf{v}_2\big)
```

单位四元数的共轭 $q^\ast =(w,-v)$ 满足 $q\otimes q^\ast =(w^2+v^Tv,0)=(1,0)$，因而 $q^{-1}=q^\ast$。三维向量 $p$ 旋转后的结果由 $(0,p')=q\otimes(0,p)\otimes q^\ast$ 定义。展开两次乘法并利用 $(v\times p)\times v=(v^Tv)p-(v^Tp)v$，得到

$$
p'=(w^2-v^Tv)p+2v(v^Tp)+2w(v\times p).
$$

令 $w=\cos(\theta/2)$、 $v=\hat n\sin(\theta/2)$，用二倍角公式合并，

```math
p'=\cos\theta\,p+(1-\cos\theta)\hat n(\hat n^Tp)
+\sin\theta\,(\hat n\times p).
```

上式为 Rodrigues 旋转公式。平行于 $\hat n$ 的分量保持不变，垂直分量旋转 $\theta$。四元数乘积含有关于标量部和向量部的二次项，故表示旋转时采用半角。

$q$ 与 $-q$ 对应相同的旋转，故四元数的分量差不能直接度量姿态差。世界系下的增量从左侧相乘，刚体系下的增量从右侧相乘。两种写法给出同一导数

$$
\dot q=\tfrac12(0,\omega^w)\otimes q
=\tfrac12 q\otimes(0,\omega^b),\qquad \omega^b=R^T\omega^w.
$$

设步内 $\omega^w$ 恒定。经过时间 $\delta$ 后，左乘的增量四元数为 $(\cos(\delta\Vert\omega\Vert /2),\hat\omega\sin(\delta\Vert\omega\Vert /2))$。在 $\delta=0$ 处求导即得上式。时间步长为 $h$ 时，可以采用以下两种离散格式。

一阶更新将线性近似归一化到单位球面。以步末角速度估计 $\omega^{n+1}$ 为例，

$$
\mathfrak{q}^{n+1} = \frac{\mathfrak{q}^n + \frac{h}{2}(0, \boldsymbol{\omega}^{n+1})\otimes \mathfrak{q}^n}{\left\Vert\mathfrak{q}^n + \frac{h}{2}(0, \boldsymbol{\omega}^{n+1})\otimes \mathfrak{q}^n\right\Vert_2}
$$

指数更新保留增量的三角函数形式。令 $\theta=h\Vert\omega\Vert$，则

$$
q^{n+1}=\left(\cos(\theta/2),\frac{\omega}{\Vert\omega\Vert}\sin(\theta/2)\right)\otimes q^n.
$$

$\omega=0$ 时取单位增量 $(1,0,0,0)$。指数更新对恒定角速度给出精确旋转。当角速度随时间变化时，以单个估计值代替步内变化会产生离散误差。浮点运算也可能导致模长偏离一。

## 3. 惯量张量与牛顿–欧拉方程

### 3.1 转动动能的二次型

设刚体由质量为 $m_k$ 的质点组成，各质点相对于质心的位置向量为 $\mathbf{r}_k$。纯转动时，第 $k$ 个质点的速度为 $`\mathbf{v}_k = \boldsymbol{\omega} \times \mathbf{r}_k = -[\mathbf{r}_k]_\times \boldsymbol{\omega}`$。各质点的动能之和为

```math
\begin{aligned}
T_{\rm rot}
&=\tfrac12\sum_k m_k\Vert\omega\times r_k\Vert_2^2\\[2pt]
&=\tfrac12\sum_k m_k(-[r_k]_\times\omega)^T(-[r_k]_\times\omega)\\[2pt]
&=\tfrac12\omega^T
\underbrace{\left(\sum_k m_k[r_k]_\times^T[r_k]_\times\right)}_{\text{惯量张量 }I}\omega .
\end{aligned}
```

由 $`[\mathbf{r}]_\times^\top = -[\mathbf{r}]_\times`$ 及 $`[\mathbf{r}]_\times^\top [\mathbf{r}]_\times = \Vert\mathbf{r}\Vert_2^2 \mathbf{I}_3 - \mathbf{r}\mathbf{r}^\top`$，惯量张量可写为

```math
\mathbf{I} = \sum_k m_k \left(\Vert\mathbf{r}_k\Vert_2^2 \mathbf{I}_3 - \mathbf{r}_k \mathbf{r}_k^\top\right) = \sum_k m_k \begin{bmatrix} y_k^2+z_k^2 & -x_k y_k & -x_k z_k \\ -x_k y_k & x_k^2+z_k^2 & -y_k z_k \\ -x_k z_k & -y_k z_k & x_k^2+y_k^2 \end{bmatrix}
```

由 $\omega^TI\omega=\sum_km_k\Vert\omega\times r_k\Vert^2$ 可知，质量非负时惯量张量半正定。若所有正质量质点均位于过质心的同一直线上，绕该轴的转动惯量为零。若正质量质点不共线，则对任意非零角速度，总有至少一个质点的线速度非零，故惯量张量正定。

### 3.2 惯量张量的坐标变换

质点的局部坐标 $\mathbf{r}_k^b$ 恒定，故局部惯量张量 $\mathbf{I}^b$ 可预先计算。姿态为 $\mathbf{R}$ 时，世界系中的力臂为 $\mathbf{r}_k^w = \mathbf{R}\mathbf{r}_k^b$。由 $\Vert\mathbf{R}\mathbf{r}_k^b\Vert_2 = \Vert\mathbf{r}_k^b\Vert_2$ 及 $\mathbf{I}_3 = \mathbf{R}\mathbf{R}^\top$ 可得

```math
\begin{aligned}
I^w&=\sum_k m_k\left(\Vert r_k^b\Vert_2^2 RR^T-(Rr_k^b)(Rr_k^b)^T\right)\\[2pt]
&=R\left(\sum_k m_k\left(\Vert r_k^b\Vert_2^2 I_3-r_k^b(r_k^b)^T\right)\right)R^T\\[2pt]
&=RI^bR^T.
\end{aligned}
```

### 3.3 平动与转动的耦合方程

刚体对质心的角动量为 $\mathbf{L} = \mathbf{I}^w \boldsymbol{\omega}$。考虑到惯量张量随姿态变化，对其求导得 $`\frac{d}{dt}\mathbf{I}^w = \dot{\mathbf{R}}\mathbf{I}^b\mathbf{R}^\top + \mathbf{R}\mathbf{I}^b\dot{\mathbf{R}}^\top = [\boldsymbol{\omega}]_\times \mathbf{I}^w - \mathbf{I}^w [\boldsymbol{\omega}]_\times`$。再由 $[\boldsymbol{\omega}]_\times \boldsymbol{\omega} = \mathbf{0}$，可将合力矩写为

$$
\boldsymbol{\tau} = \frac{d}{dt}(\mathbf{I}^w \boldsymbol{\omega}) = \mathbf{I}^w \dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times (\mathbf{I}^w \boldsymbol{\omega})
$$

联立质心平动方程与角动量方程，得到 Kamino 所用的单刚体六维动力学方程

```math
\underbrace{\begin{bmatrix} m\mathbf{I}_3 & \mathbf{0} \\ \mathbf{0} & \mathbf{I}^w \end{bmatrix}}_{\mathbf{M}_i \in \mathbb{R}^{6\times 6}} \underbrace{\begin{bmatrix} \dot{\mathbf{v}}_i \\ \dot{\boldsymbol{\omega}}_i \end{bmatrix}}_{\dot{\mathbf{u}}_i} + \begin{bmatrix} \mathbf{0} \\ \boldsymbol{\omega}_i \times (\mathbf{I}^w \boldsymbol{\omega}_i) \end{bmatrix} = \begin{bmatrix} \mathbf{f}_i \\ \boldsymbol{\tau}_i \end{bmatrix}
```

右端依次为合力与关于质心的合力矩。陀螺项垂直于 $\omega$，其瞬时功率为零。

## 4. 约束雅可比与力的传递

### 4.1 从位置约束到虚功

以下以 $q$ 表示包含位置与姿态的广义坐标。对无显式时间依赖的几何约束 $c(q)=0$ 求导。若 $\dot q=N(q)u$，则

$$
\dot c=\frac{\partial c}{\partial q}N(q)u=J(q)u.
$$

$J$ 的列数等于速度分量数，与四元数位形的存储长度可能不同。显含时间的约束还需加上 $\partial c/\partial t$。对理想双边约束，反力对任意可行虚速度 $\delta u\in\ker J$ 都不做功，

$$
f_c^T\delta u=0\quad\Longrightarrow\quad
f_c\in(\ker J)^\perp=\operatorname{range}(J^T)
\quad\Longrightarrow\quad f_c=J^T\lambda.
$$

同一映射满足功率恒等式 $u^TJ^T\lambda=(Ju)^T\lambda$。接触雅可比的转置也能将摩擦力映射到刚体。滑动摩擦通常做负功，故不能沿用理想约束的零虚功假设。

### 4.2 球窝关节的三行约束

刚体 A 与 B 的锚点重合，记 $r'_A=R_Ap_A^b$、 $r'_B=R_Bp_B^b$。

$$
\mathbf{c}_{\text{ball}} = (\mathbf{r}_A + \mathbf{R}_A \mathbf{p}_A^b) - (\mathbf{r}_B + \mathbf{R}_B \mathbf{p}_B^b) = \mathbf{0}
$$

由点速度公式可得

$$
\dot{\mathbf{c}}_{\text{ball}} = \mathbf{v}_A - [\mathbf{r}_A']_\times \boldsymbol{\omega}_A - \mathbf{v}_B + [\mathbf{r}_B']_\times \boldsymbol{\omega}_B = \mathbf{0}
$$

按两刚体各自的平动和角速度排列各列，约束雅可比矩阵及其作用为

```math
J_{\rm ball}=\begin{bmatrix}I_3&-[r'_A]_\times&-I_3&[r'_B]_\times\end{bmatrix}
\in\mathbb R^{3\times12},\qquad
\dot c_{\rm ball}=J_{\rm ball}
\begin{bmatrix}v_A\\ \omega_A\\v_B\\\omega_B\end{bmatrix}\in\mathbb R^3.
```

叉积矩阵转置后变号，故对应的广义约束力为

```math
\mathbf{J}_{\text{ball}}^\top \boldsymbol{\lambda} = \begin{bmatrix} \boldsymbol{\lambda} \\ \mathbf{r}_A' \times \boldsymbol{\lambda} \\ -\boldsymbol{\lambda} \\ -\mathbf{r}_B' \times \boldsymbol{\lambda} \end{bmatrix}
```

两刚体受到大小相等、方向相反的力。各自关于质心的力矩为力臂与受力的叉积。

### 4.3 固定地面上的接触

设地面外法向 $n=(0,0,1)^T$，两个切向 $t_1=(1,0,0)^T,t_2=(0,1,0)^T$，接触点相对质心的力臂为 $r_p$。平面上任选固定点 $p_{\rm floor}$。

法向间隙为 $g_n=n^T(r_A+R_Ap^b-p_{\rm floor})$，不穿透要求 $g_n\ge0$。对固定的局部材料点求时间导数，并用标量三重积的轮换性质，得到

```math
\begin{aligned}
v_n=\dot g_n&=n^T(v_A+\omega_A\times r_p)\\[2pt]
&=n^Tv_A+(r_p\times n)^T\omega_A.
\end{aligned}
```

对两个切向分量使用同一恒等式，并按 $(t_1,t_2,n)$ 排列各行，得到

```math
\mathbf{J}_c = \begin{bmatrix} \mathbf{t}_1^\top & (\mathbf{r}_p \times \mathbf{t}_1)^\top \\ \mathbf{t}_2^\top & (\mathbf{r}_p \times \mathbf{t}_2)^\top \\ \mathbf{n}^\top & (\mathbf{r}_p \times \mathbf{n})^\top \end{bmatrix} \in \mathbb{R}^{3\times 6}
```

切向行直接描述接触点相对速度。若接触法向和接触点不断变化，需要随当前几何更新这一局部坐标架。

### 4.4 单点接触的有效逆质量

设法向冲量为 $\lambda_n$。在固定构型下，广义速度增量为 $\Delta u=M^{-1}J_n^T\lambda_n$，故法向速度增量为 $\Delta v_n=J_n\Delta u$。两者合并可知，单位法向冲量引起的法向速度增量由 $D_{nn}=J_nM^{-1}J_n^T$ 给出。

取刚体质量 $m=2\ \mathrm{kg}$，惯量 $`I^w=I_3\ \mathrm{kg\,m^2}`$，接触力臂 $r_p=(1,0,-1)^T\ \mathrm m$。由 $r_p\times n=(0,-1,0)^T$ 得

$$
J_n=[0,0,1,\ 0,-1,0],\qquad M^{-1}=\operatorname{diag}(1/2,1/2,1/2,1,1,1).
$$

$$
D_{nn}=J_nM^{-1}J_n^T
=\frac1m+(r_p\times n)^T(I^w)^{-1}(r_p\times n)
=1.5\ \mathrm{kg}^{-1}.
$$

施加 $`1\ \mathrm{N\,s}`$ 的向上冲量后，接触点法向速度增加 $1.5\ \mathrm{m/s}$，其中平移贡献 $0.5$，转动贡献 $1$。该方向的有效质量为 $1/D_{nn}=2/3\ \mathrm{kg}$。

### 4.5 约束雅可比与转置运算的并行实现

计算 $Ju$ 时，每个约束独立读取相连刚体的速度。计算 $J^T\lambda$ 时，多个接触点可能向同一刚体写入贡献。可按刚体收集贡献，或按接触点计算后经原子累加或分段归约合并。

计算 $D\lambda$ 时，先形成 $J^T\lambda$，再对各刚体分别求解 $M_i\Delta u_i=(J^T\lambda)_i$，最后求 $J\Delta u$。该次序无需显式存储可能稠密的 $D$。

## 习题

1. 对球窝关节，给出 $3\times12$ 雅可比矩阵及其与速度乘积的定义域或维数，说明如何由约束冲量求广义冲量。
2. 若 $r_p=(0,0,-1)^T$，计算第 4.4 节中的有效逆质量。
3. 设 $R$ 将局部坐标映射至世界系。写出以刚体系角速度构造的四元数增量与原姿态的乘法顺序。

<details>
<summary>参考解答</summary>

1. $J_{\rm ball}$ 将十二维速度映射为三维相对速度， $J_{\rm ball}u$ 是该映射在给定速度处的值。三维约束冲量 $\lambda$ 对应的广义冲量为 $J_{\rm ball}^T\lambda$。
2. 由 $r_p\times n=0$ 得 $D_{nn}=1/m=0.5\ \mathrm{kg}^{-1}$，法向冲量不产生关于质心的力矩。
3. 采用本节的 Hamilton 乘法约定时， $q^{n+1}=q^n\otimes\Delta q^b$。

</details>

[下一节 · 1.6 稀疏矩阵、重排序与并行归约](06-sparse-matrices-and-gpu-data-structures.md)
