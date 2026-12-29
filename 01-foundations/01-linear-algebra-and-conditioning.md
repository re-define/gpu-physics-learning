# 1.1 线性系统的可解性、条件数与矩阵分解

[目录](../README.md) · [先修 · 两质点的方程](../00-primer/02-two-particles-one-step.md)

物理仿真中的线性系统 $Ax=b$ 既可能来自时间积分，也可能来自约束消元。列空间和零空间分别决定解的存在性与唯一性，条件数刻画解对输入扰动的敏感程度。对称正定性则为 Cholesky 分解和共轭梯度法提供了理论依据。本节采用实矩阵和实向量，行列从 1 编号，与 [0.3 的数组下标](../00-primer/03-from-equations-to-gpu.md)相差一位。

## 1. 线性系统的可解性与正定性

### 1.1 列空间、零空间与解的唯一性

设 $A$ 的列向量为 $a_1,\ldots,a_n$。按矩阵乘法规则， $Ax=x_1a_1+\cdots+x_na_n$。因此 $Ax=b$ 有解的条件是 $b$ 能写成这些列的线性组合。所有线性组合构成的集合称为**列空间**，记作 $`\operatorname{span}\{a_1,\ldots,a_n\}`$。

若 $Ap=0$ 只有零解，则称 $A$ 的列向量**线性无关**。矩阵的**秩**是线性无关列向量的最大数目，满足 $Ap=0$ 的全部向量构成**零空间** $\ker A$。下述两个性质给出解的唯一性判据。

- 如果 $Ax=b$ 且存在非零 $p\in\ker A$，那么对任意实数 $t$， $A(x+tp)=b$，解不唯一。
- 若 $Ax=Ay$，则 $A(x-y)=0$。零空间只含零向量时，已有的解必定唯一。对于 $n\times n$ 方阵，此时 $n$ 个线性无关的列张成整个空间，故任意 $b\in\mathbb R^n$ 都有唯一的原像，矩阵可逆。

以两质点间的自由弹簧为例，刚度矩阵 $K$ 的两列 $(4,-4)^T$ 和 $(-4,4)^T$ 互为相反数，秩为 1。 $Kx=(1,0)^T$ 无解，因为左侧两项之和总是零。 $Kx=(1,-1)^T$ 有无穷多解，例如 $x=(1/4+t,t)^T$。自由弹簧能抵抗相对位移，无法阻止整体平移。

对实方阵 $A$，若同时满足

$$
A^T=A,\qquad p^TAp>0\quad \text{对所有 }p\ne0,
$$

则称 $A$ **对称正定**（SPD），记作 $A\succ0$。若对称且仅要求 $p^TAp\ge0$，则称**对称半正定**（PSD），记作 $A\succeq0$。正定矩阵必定可逆，因为 $Ap=0$ 会导致 $p^TAp=0$。反之，可逆矩阵未必正定，例如 $-I$。

### 1.2 质量矩阵、刚度矩阵与正定性

- 对具有正质量和非退化惯量的独立速度坐标，动能 $T=\tfrac12v^TMv$ 对所有非零速度为正，故 $M\succ0$。
- 线性弹簧链的刚度为 $K=D^T\operatorname{diag}(k_e)D$，各 $k_e\gt 0$。于是 $p^TKp=\sum_e k_e(Dp)_e^2\ge0$。自由链整体平移时所有差分为零，故 $K$ 半正定且奇异。
- 若 $M\succ0$ 且 $K\succeq0$，就有 $p^T(M+h^2K)p=p^TMp+h^2p^TKp\gt 0$（ $p\ne0$）。因而在固定对称正定预条件器下，可以对[后向欧拉](03-computational-mechanics-basics.md)线性系统使用预条件共轭梯度法（PCG）。

非线性材料和含乘子的约束系统未必满足上述条件。例如非凸势能 $\Psi(x)=(x^2-1)^2/4$ 在 $x=0$ 处有 $\Psi''=-1$。当 $m=1,h=2$ 时， $m+h^2\Psi''=-3$，质量项不足以抵消负曲率。再考虑含乘子的对称矩阵 $A$，设其两行为 $(1,1)$ 和 $(1,0)$。分别取 $(1,0)^T$ 和 $(1,-1)^T$，二次型的值为 1 和 −1，故该矩阵不定。

### 1.3 加权内积与能量范数

向量 $u,v$ 的欧氏内积为 $u^Tv$。内积为零时称两向量正交。若 $A\succ0$，则下式定义了由 $A$ 诱导的内积与范数。

$$
\langle \mathbf{u}, \mathbf{v} \rangle_{\mathbf{A}} := \mathbf{u}^\top \mathbf{A} \mathbf{v}, \qquad \Vert\mathbf{u}\Vert_{\mathbf{A}} := \sqrt{\mathbf{u}^\top \mathbf{A} \mathbf{u}}
$$

设 $Ax^\ast =b$，定义二次目标函数

$$
\phi(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{A} \mathbf{x} - \mathbf{b}^\top \mathbf{x}
$$

将 $b=Ax^\ast$ 代入，利用 $A^T=A$ 配方可得

```math
\begin{aligned}
\phi(\mathbf{x}) &= \frac{1}{2}\mathbf{x}^\top \mathbf{A} \mathbf{x} - (\mathbf{x}^\ast )^\top \mathbf{A} \mathbf{x} \\[2pt]
&= \frac{1}{2}(\mathbf{x} - \mathbf{x}^\ast )^\top \mathbf{A} (\mathbf{x} - \mathbf{x}^\ast ) - \frac{1}{2}(\mathbf{x}^\ast )^\top \mathbf{A} \mathbf{x}^\ast  \\[2pt]
&= \frac{1}{2}\Vert\mathbf{x} - \mathbf{x}^\ast \Vert_{\mathbf{A}}^2 +\phi(\mathbf{x}^\ast )
\end{aligned}
```

因此 $\phi(x)-\phi(x^\ast )=\tfrac12\Vert x-x^\ast \Vert_A^2$。正定性保证唯一极小点。共轭梯度法利用这个恒等式在逐步扩大的搜索空间中求近似解。

## 2. 谱分解、特征值与条件数

### 2.1 实对称矩阵的谱定理

若 $q\ne0$ 且 $Aq=\lambda q$，就称 $q$ 是特征向量、 $\lambda$ 是特征值。[两点弹簧](../00-primer/02-two-particles-one-step.md)的共同平移和相向运动分别对应两个特征方向。

实对称矩阵有一组由 $n$ 个特征向量构成的标准正交基。标准正交指 $q_i^Tq_j$ 在 $i=j$ 时等于 1，其余为零。将特征向量按列组成矩阵 $Q$，则 $Q^TQ=QQ^T=I$。将各列方程 $Aq_i=\lambda_i q_i$ 合写为 $AQ=Q\Lambda$，两边右乘 $Q^T$，得到

$$
A=Q\Lambda Q^T=\sum_{i=1}^n\lambda_i q_iq_i^T,\qquad
\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_n).
$$

**标准正交特征基的存在性**

在单位球面 $\Vert q\Vert_2=1$ 上，因球面紧致，连续函数 $q^TAq$ 必达到最大值。令 $q$ 是一个最大点。对任意 $p$ 满足 $p^Tq=0$，沿球面曲线 $u(t)=(q+tp)/\sqrt{1+t^2\Vert p\Vert_2^2}$ 移动，有 $u(0)=q$、 $u'(0)=p$。在最大点导数为零，故

$$
0=\left.\frac{d}{dt}\left(u(t)^TAu(t)\right)\right|_{t=0}
=p^TAq+q^TAp=2p^TAq .
$$

$Aq$ 与每一个垂直于 $q$ 的方向正交，所以 $Aq$ 只能沿 $q$，即 $Aq=\lambda q$，其中 $\lambda=q^TAq$ 为实数。对所有 $p\perp q$， $q^TAp=(Aq)^Tp=0$，故 $Ap$ 仍位于这个 $n-1$ 维正交子空间。在该子空间重复选取，直到仅剩一维，即得到整组标准正交特征向量。

对 $A\succ0$ 有 $\lambda_i=q_i^TAq_i\gt 0$。下文按 $0\lt \lambda_1\le\dots\le\lambda_n$ 排列。令 $\tilde x=Q^Tx$，由于正交变换保持长度， $\Vert x\Vert_2^2=\sum_i\tilde x_i^2$，而能量等值面为

$$
x^TAx=\tilde x^T\Lambda\tilde x=\sum_{i=1}^n\lambda_i\tilde x_i^2=1.
$$

这是一个椭球，沿 $q_i$ 的半轴长度为 $1/\sqrt{\lambda_i}$。特征值越大，该方向的能量曲率越大。在线性自由振动问题中，将试探运动 $x(t)=q\cos(\omega t)$ 代入 $M\ddot x=-Kx$。消去公共的余弦因子，得到 $Kq=\omega^2 Mq$。当 $M=I$ 时， $K$ 的特征值直接对应角频率的平方。

### 2.2 二范数条件数与谱极值

对可逆矩阵，二范数条件数定义为正向与逆向最大放大倍数的乘积。对称正定时，它化为最大、最小特征值之比，

$$
\kappa_2(\mathbf{A}) := \Vert\mathbf{A}\Vert_2 \Vert\mathbf{A}^{-1}\Vert_2 = \frac{\lambda_{\max}(\mathbf{A})}{\lambda_{\min}(\mathbf{A})} \ge 1
$$

这里矩阵二范数 $\Vert A\Vert_2=\max_{\Vert p\Vert_2=1}\Vert Ap\Vert_2$。令 $p=Qz$，则 $\Vert Ap\Vert_2^2=\sum_i\lambda_i^2z_i^2$，且 $\sum_i z_i^2=1$。最大值在最大特征值方向取得， $A^{-1}$ 的特征值为 $1/\lambda_i$。因此 $\Vert A^{-1}\Vert_2=1/\lambda_{\min}$。能量椭球最长与最短半轴的比值为 $\sqrt{\kappa_2}$。

### 2.3 右端项扰动与相对误差界

设 $b\ne0$， $A$ 固定可逆，右端从 $b$ 变为 $b+\Delta b$，解从 $x$ 变为 $x+\Delta x$。两个方程相减得 $\Delta x=A^{-1}\Delta b$。

对 $\Delta \mathbf{x} = \mathbf{A}^{-1}\Delta \mathbf{b}$ 取 2-范数并利用相容性，

$$
\Vert\Delta \mathbf{x}\Vert_2 = \Vert\mathbf{A}^{-1}\Delta \mathbf{b}\Vert_2 \le \Vert\mathbf{A}^{-1}\Vert_2 \Vert\Delta \mathbf{b}\Vert_2
$$

同时对原方程 $\mathbf{b} = \mathbf{A}\mathbf{x}$ 取 2-范数，

$$
\Vert\mathbf{b}\Vert_2 = \Vert\mathbf{A}\mathbf{x}\Vert_2 \le \Vert\mathbf{A}\Vert_2 \Vert\mathbf{x}\Vert_2 \implies \frac{1}{\Vert\mathbf{x}\Vert_2} \le \frac{\Vert\mathbf{A}\Vert_2}{\Vert\mathbf{b}\Vert_2}
$$

将以上不等式合并得到

$$
\frac{\Vert\Delta \mathbf{x}\Vert_2}{\Vert\mathbf{x}\Vert_2} \le \Vert\mathbf{A}\Vert_2 \Vert\mathbf{A}^{-1}\Vert_2 \frac{\Vert\Delta \mathbf{b}\Vert_2}{\Vert\mathbf{b}\Vert_2} = \kappa_2(\mathbf{A}) \frac{\Vert\Delta \mathbf{b}\Vert_2}{\Vert\mathbf{b}\Vert_2}
$$

近似解 $\tilde x$ 的残差为 $r=b-A\tilde x$，故它是右端扰动 $\Delta b=-r$ 所对应系统的精确解。误差界右端化为 $\kappa_2(A)\Vert r\Vert_2/\Vert b\Vert_2$。该上界考虑了最不利的扰动方向，未计入矩阵系数的舍入扰动。当 $b=0$ 时，相对残差无定义，可改用绝对残差。

### 2.4 扰动方向对误差放大的影响

取 $A=\operatorname{diag}(100,1)$， $b=(100,0)^T$， $x=(1,0)^T$。两个扰动的相对大小都是 $`1\%`$。

| $\Delta b$ | $\Delta x=A^{-1}\Delta b$ | 相对解误差 |
|---|---|---|
| $(0,1)^T$ | $(0,1)^T$ | $`100\%`$ |
| $(1,0)^T$ | $(0.01,0)^T$ | $`1\%`$ |

第一行达到 $\kappa_2(A)=100$ 的放大上界，第二行没有放大。选择精度时还需检查原始方程的残差、缩放与物理指标，见 [1.8](08-floating-point-and-numerical-stability.md)。

## 3. Cholesky 分解与三角求解

当多个右端项对应同一对称正定矩阵时，分解所得的三角因子可重复使用。稀疏系统的分解成本还受[消元填充](06-sparse-matrices-and-gpu-data-structures.md)影响。

### 3.1 存在性与唯一性

对任意实对称正定矩阵 $A$，存在唯一的下三角矩阵 $L$，使其对角元满足 $L_{ii} \gt 0$，且

$$
\mathbf{A} = \mathbf{L}\mathbf{L}^\top
$$

### 3.2 三角因子的逐列递推

写出矩阵乘法 $`(\mathbf{L}\mathbf{L}^\top)_{ij} = \sum_{k=1}^{n} L_{ik} L_{jk}`$。因为 $\mathbf{L}$ 是下三角矩阵（ $k \gt i$ 时 $L_{ik}=0$， $k \gt j$ 时 $L_{jk}=0$），求和上限自动截断为 $\min(i, j)$，

$$
A_{ij} = \sum_{k=1}^{\min(i,j)} L_{ik} L_{jk}
$$

按列 $j=1,\dots,n$ 递推时，前 $j-1$ 列均已知。

取 $i=j$，从求和式中分离末项。由对角元为正，得到

$$
A_{jj} = \sum_{k=1}^{j} L_{jk}^2 = \left(\sum_{k=1}^{j-1} L_{jk}^2\right) + L_{jj}^2 \implies L_{jj} = \sqrt{A_{jj} - \sum_{k=1}^{j-1} L_{jk}^2}
$$

对于 $i\gt j$，将本列对角元 $L_{jj}$ 代入，可依次确定其余元素。

$$
A_{ij} = \left(\sum_{k=1}^{j-1} L_{ik} L_{jk}\right) + L_{ij} L_{jj} \implies L_{ij} = \frac{1}{L_{jj}} \left( A_{ij} - \sum_{k=1}^{j-1} L_{ik} L_{jk} \right)
$$

对角元的正平方根在每一步均存在。将 $A$ 的首行与首列单独分块，消去首列对应的秩一项后有

```math
A=\begin{bmatrix}a&u^T\\u&B\end{bmatrix},
\qquad
A-\frac1a\begin{bmatrix}a\\u\end{bmatrix}
\begin{bmatrix}a&u^T\end{bmatrix}
=\begin{bmatrix}0&0\\0&B-uu^T/a\end{bmatrix}.
```

由第一标准基向量的二次型可知 $a\gt 0$。因子 $L$ 的第一列为 $(\sqrt a,u^T/\sqrt a)^T$，剩余块变成 $B-uu^T/a$。对任意非零 $y$，取向量 $(-u^Ty/a,y^T)^T$ 代入 $A$ 的正定二次型，就得到 $y^T(B-uu^T/a)y\gt 0$。由此可对剩余的正定子块作归纳，得到分解的存在性与唯一性。第 4 节给出分块消元的一般形式。

在 GPU 上，一旦第 $j$ 列的对角元对参与计算的线程均可见，该列对角元下方的各项即可并行计算。相邻列之间通常有数据依赖。对一批相互独立的小型矩阵，还可在矩阵之间并行分解。

### 3.3 运算量与前后代换

稠密分解的主要工作约为 $\sum_{j=1}^n 2(j-1)(n-j)=n^3/3+O(n^2)$ 次浮点运算，乘法和加法分别计一次。每个右端的两次代换合计约 $2n^2$ 次浮点运算。

将 $LL^Tx=b$ 拆成 $Ly=b$ 和 $L^Tx=y$。前者第 $i$ 行只用到前 $i$ 项，后者只用到第 $i$ 项及其后的项。因此两个代换方向相反，

```math
\begin{aligned}
y_i&=\frac{b_i-\sum_{k=1}^{i-1}L_{ik}y_k}{L_{ii}},
&&i=1,\ldots,n,\\[2pt]
x_i&=\frac{y_i-\sum_{k=i+1}^{n}L_{ki}x_k}{L_{ii}},
&&i=n,\ldots,1.
\end{aligned}
```

### 3.4 三阶对称正定系统算例

考虑下列三阶矩阵 $A$ 及其对应的下三角因子 $L$。

```math
A=\begin{bmatrix}4&2&0\\2&10&3\\0&3&10\end{bmatrix},
\qquad L=\begin{bmatrix}2&0&0\\1&3&0\\0&1&3\end{bmatrix}.
```

按列展开可得

```math
\begin{aligned}
L_{11}&=\sqrt4=2, & L_{21}&=2/2=1,\quad L_{31}=0/2=0,\\[2pt]
L_{22}&=\sqrt{10-1^2}=3, & L_{32}&=(3-0\cdot1)/3=1,\\[2pt]
L_{33}&=\sqrt{10-0^2-1^2}=3.
\end{aligned}
```

若 $b=(6,15,13)^T$，前代 $Ly=b$ 得 $y=(3,4,3)^T$，回代 $L^Tx=y$ 得 $x=(1,1,1)^T$。原矩阵各行的元素之和构成向量 $b$。

## 4. 分块消元与 Schur 补

在刚体接触动力学中，消去速度未知量后可得到约束空间的 Delassus 矩阵。若双边约束对应的子块可逆，进一步消元可得到只含接触变量的方程。

### 4.1 分块方程的消元

考虑分块线性方程组（设左上块 $\mathbf{A} \in \mathbb{R}^{m\times m}$ 可逆），

```math
\begin{bmatrix} \mathbf{A} & \mathbf{B} \\ \mathbf{C} & \mathbf{D} \end{bmatrix} \begin{bmatrix} \mathbf{x} \\ \mathbf{y} \end{bmatrix} = \begin{bmatrix} \mathbf{f} \\ \mathbf{g} \end{bmatrix}
```

展开为两个块方程，

$$
\text{(1)}\quad \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{y} = \mathbf{f}
$$

$$
\text{(2)}\quad \mathbf{C}\mathbf{x} + \mathbf{D}\mathbf{y} = \mathbf{g}
$$

对方程 (1) 左乘 $\mathbf{A}^{-1}$，可将 $\mathbf{x}$ 表示为 $\mathbf{y}$ 的函数。

$$
\mathbf{x} = \mathbf{A}^{-1}(\mathbf{f} - \mathbf{B}\mathbf{y})
$$

将上式代入方程 (2) 得

$$
\mathbf{C}\mathbf{A}^{-1}(\mathbf{f} - \mathbf{B}\mathbf{y}) + \mathbf{D}\mathbf{y} = \mathbf{g}
$$

合并关于 $\mathbf{y}$ 的项，得到

$$
\underbrace{\left(\mathbf{D} - \mathbf{C}\mathbf{A}^{-1}\mathbf{B}\right)}_{\text{Schur 补 } \mathbf{S}} \mathbf{y} = \mathbf{g} - \mathbf{C}\mathbf{A}^{-1}\mathbf{f}
$$

矩阵 $\mathbf{S} := \mathbf{D} - \mathbf{C}\mathbf{A}^{-1}\mathbf{B}$ 称为原分块矩阵关于 $\mathbf{A}$ 的 **Schur 补**。

### 4.2 利用 Cholesky 因子构造 Schur 补

若 $C=B^T$ 且 $A\succ0$，可以复用 Cholesky 分解，避免显式形成 $A^{-1}$。

1. 对 $\mathbf{A}$ 做一次 Cholesky 分解，得到 $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$。
2. 解三角矩阵方程 $\mathbf{L}\mathbf{Y} = \mathbf{B}$（即 $\mathbf{Y} = \mathbf{L}^{-1}\mathbf{B}$）与三角向量方程 $\mathbf{L}\mathbf{y}_0 = \mathbf{f}$（即 $\mathbf{y}_0 = \mathbf{L}^{-1}\mathbf{f}$）。
3. 代入 Schur 补公式，利用 $\mathbf{A}^{-1} = (\mathbf{L}\mathbf{L}^\top)^{-1} = \mathbf{L}^{-\top}\mathbf{L}^{-1}$，

$$
\mathbf{S} = \mathbf{D} - \mathbf{B}^\top \mathbf{L}^{-\top}\mathbf{L}^{-1}\mathbf{B} = \mathbf{D} - (\mathbf{L}^{-1}\mathbf{B})^\top (\mathbf{L}^{-1}\mathbf{B}) = \mathbf{D} - \mathbf{Y}^\top \mathbf{Y}
$$

$$
\tilde{\mathbf{g}} = \mathbf{g} - \mathbf{B}^\top \mathbf{L}^{-\top}\mathbf{L}^{-1}\mathbf{f} = \mathbf{g} - \mathbf{Y}^\top \mathbf{y}_0
$$

4. 解得 $\mathbf{y}$ 后，再解一次上三角方程即可恢复 $\mathbf{x}$。

$$
\mathbf{L}^\top \mathbf{x} = \mathbf{L}^{-1}(\mathbf{f} - \mathbf{B}\mathbf{y}) = \mathbf{y}_0 - \mathbf{Y}\mathbf{y}
$$

### 4.3 Schur 补的正定性

设对称分块矩阵满足

```math
M=\begin{bmatrix}A&B\\B^T&D\end{bmatrix}\succ0 .
```

对 $y\ne0$，令 $w=-A^{-1}By$，并取分块向量 $z=(w^T,y^T)^T$。对原矩阵计算二次型，得到

```math
Mz=\begin{bmatrix}0\\(D-B^TA^{-1}B)y\end{bmatrix},
\qquad 0<z^TMz=y^TSy .
```

若整体仅为半正定矩阵，但 $A$ 仍正定，则同一论证只能得到 $S\succeq0$。若 $A$ 奇异，上述消元公式不再适用。含冗余约束的闭环系统可能出现这种情况，参见 [4.2](../04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md)。

### 4.4 三阶系统的分块消元

将第 3 节的 $3\times 3$ 矩阵按前两个变量与最后一个变量分块，记左上 $2\times 2$ 子块为 $\mathbf{A}_{11}$，右下 $1\times 1$ 子块为 $D$。这一划分可类比双边约束与单个法向接触的分组。

```math
\mathbf{A}_{11} = \begin{bmatrix} 4 & 2 \\ 2 & 10 \end{bmatrix}, \quad \mathbf{B} = \begin{bmatrix} 0 \\ 3 \end{bmatrix}, \quad D = 10
```

左上块的 Cholesky 因子 $L_1$ 为 $L$ 的左上二阶子块，两行分别为 $(2,0)$ 和 $(1,3)$。

解下三角方程 $L_1 Y=B$。由 $2Y_1=0$ 得 $Y_1=0$，再由 $Y_1+3Y_2=3$ 得 $Y_2=1$，故 $Y=(0,1)^T$。

于是剩余的一阶 Schur 补为

$$
S = D - \mathbf{Y}^\top \mathbf{Y} = 10 - (0^2 + 1^2) = \mathbf{9}
$$

由此可见， $S=9=L_{33}^2$。逐列分解的最后一个对角元等于剩余一阶 Schur 补的正平方根。

## 习题

1. 保持第 3 节的矩阵不变，将 $b$ 换为 $(0,3,10)^T$。指出可复用的计算结果并求解新方程。
2. 设 $A$ 为可逆矩阵。证明将 $A$ 乘以 $100$ 不改变其二范数条件数。
3. 若 $J$ 有两行完全相同且 $M\succ0$，判断 $JM^{-1}J^T$ 的正定性并说明理由。

<details>
<summary>参考解答</summary>

1. 可复用 $L$，只需重新进行前后代换。新右端恰为矩阵第三列，所以解为 $(0,0,1)^T$。
2. 由 $\Vert100A\Vert_2=100\Vert A\Vert_2$ 和 $\Vert(100A)^{-1}\Vert_2=\Vert A^{-1}\Vert_2/100$，两项相乘即得 $\kappa_2(100A)=\kappa_2(A)$。
3. 两行差对应非零向量 $p$ 使 $J^Tp=0$，所以 $p^TJM^{-1}J^Tp=0$。该矩阵半正定且奇异。

</details>

[下一节 · 1.2 数值优化与约束](02-optimization-and-kkt-theory.md)
