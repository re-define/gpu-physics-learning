# 1.1 线性代数与条件数：何时能用 Cholesky 和共轭梯度

[目录](../README.md) · [先修：两质点的方程](../00-primer/02-two-particles-one-step.md)

给定 $Ax=b$，先要回答三个问题。有没有解？解是否唯一？输入出现小误差时，解会偏离多少？最后才是用哪一种求解器。以下矩阵和向量均取实数。行列从 1 编号，和 [0.3 的数组下标](../00-primer/03-from-equations-to-gpu.md)相差一位。

## 1. 从可解性到正定性

### 1.1 方程的列、零空间和正定性

把 $A$ 的列记为 $a_1,\ldots,a_n$。按矩阵乘法规则， $Ax=x_1a_1+\cdots+x_na_n$。因此 $Ax=b$ 有解的条件是 $b$ 能写成这些列的线性组合。所有线性组合构成的集合叫**列空间**，记作 $`\operatorname{span}\{a_1,\ldots,a_n\}`$。

若 $Ap=0$ 只有 $p=0$ 一个解，就称这些列**线性无关**。矩阵的**秩**是最多能选出多少个线性无关的列。使 $Ap=0$ 的全部向量构成**零空间** $\ker A$。这三个概念能直接判断解的情况。

- 如果 $Ax=b$ 且存在非零 $p\in\ker A$，那么对任意实数 $t$， $A(x+tp)=b$，解不唯一。
- 反过来，若 $Ax=Ay$，必有 $A(x-y)=0$。所以零空间只含零向量时，已有的解必定唯一。对 $n\times n$ 方阵，此时有 $n$ 个线性无关的列，可以表示任意 $b\in\mathbb R^n$，矩阵可逆。

**拿两点的刚度矩阵试一次。** $K$ 的两列 $(4,-4)^T$ 和 $(-4,4)^T$ 互为相反数，秩为 1。 $Kx=(1,0)^T$ 无解，因为左侧两项之和总是零。 $Kx=(1,-1)^T$ 有无穷多解，例如 $x=(1/4+t,t)^T$。自由弹簧能抵抗相对位移，无法阻止整体平移。

对实方阵，若同时有

$$
A^T=A,\qquad p^TAp>0\quad \text{对所有 }p\ne0,
$$

就称 $A$ **对称正定**（SPD），记作 $A\succ0$。若对称且仅要求 $p^TAp\ge0$，则称**对称半正定**（PSD），记作 $A\succeq0$。正定立即排除了非零的零空间向量，因为 $Ap=0$ 会导致 $p^TAp=0$。可逆却未必正定，例如 $-I$。

### 1.2 哪些力学矩阵满足条件

- 对具有正质量和非退化惯量的独立速度坐标，动能 $T=\tfrac12v^TMv$ 对所有非零速度为正，故 $M\succ0$。
- 线性弹簧链的刚度为 $K=D^T\operatorname{diag}(k_e)D$，各 $k_e\gt 0$。于是 $p^TKp=\sum_e k_e(Dp)_e^2\ge0$。自由链整体平移时所有差分为零，故 $K$ 只半正定。
- 若 $M\succ0$ 且 $K\succeq0$，就有 $p^T(M+h^2K)p=p^TMp+h^2p^TKp\gt 0$（ $p\ne0$）。这给出[后向欧拉](03-computational-mechanics-basics.md)中可用标准 PCG 的一个充分条件。

**两个反例。** 非凸势能 $\Psi(x)=(x^2-1)^2/4$ 在 $x=0$ 处有 $\Psi''=-1$，当 $m=1,h=2$ 时 $m+h^2\Psi''=-3$。含乘子的矩阵 $A$ 的两行若为 $(1,1)$ 和 $(1,0)$，则它在 $(1,0)^T$ 和 $(1,-1)^T$ 上的二次型分别是 $1$ 和 $-1$。前者说明要检查切线刚度，后者说明对称的约束系统可能不定。

### 1.3 SPD 矩阵的 $\mathbf{A}$-内积与能量范数

普通内积为 $u^Tv$，它等于零时称两个向量正交。若 $A\succ0$，还可用 $A$ 衡量方向和长度，定义

$$
\langle \mathbf{u}, \mathbf{v} \rangle_{\mathbf{A}} := \mathbf{u}^\top \mathbf{A} \mathbf{v}, \qquad \Vert\mathbf{u}\Vert_{\mathbf{A}} := \sqrt{\mathbf{u}^\top \mathbf{A} \mathbf{u}}
$$

设 $Ax^\ast =b$。考虑二次目标函数

$$
\phi(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{A} \mathbf{x} - \mathbf{b}^\top \mathbf{x}
$$

将 $b=Ax^\ast$ 代入，利用 $A^T=A$ 把关于 $x$ 的项配成完全平方，

```math
\begin{aligned}
\phi(\mathbf{x}) &= \frac{1}{2}\mathbf{x}^\top \mathbf{A} \mathbf{x} - (\mathbf{x}^\ast )^\top \mathbf{A} \mathbf{x} \\[2pt]
&= \frac{1}{2}(\mathbf{x} - \mathbf{x}^\ast )^\top \mathbf{A} (\mathbf{x} - \mathbf{x}^\ast ) - \frac{1}{2}(\mathbf{x}^\ast )^\top \mathbf{A} \mathbf{x}^\ast  \\[2pt]
&= \frac{1}{2}\Vert\mathbf{x} - \mathbf{x}^\ast \Vert_{\mathbf{A}}^2 +\phi(\mathbf{x}^\ast )
\end{aligned}
```

因此 $\phi(x)-\phi(x^\ast )=\tfrac12\Vert x-x^\ast \Vert_A^2$。正定性保证唯一极小点。共轭梯度法利用这个恒等式在逐步扩大的搜索空间中求近似解。

## 2. 谱分解、特征值与条件数 $\kappa(\mathbf{A})$

### 2.1 对称矩阵的谱定理（Spectral Theorem）

若 $q\ne0$ 且 $Aq=\lambda q$，就称 $q$ 是特征向量、 $\lambda$ 是特征值。[两点弹簧](../00-primer/02-two-particles-one-step.md)的共同平移和相向运动分别给出一组特征方向。

实对称矩阵有一组由 $n$ 个特征向量构成的标准正交基。标准正交指 $q_i^Tq_j$ 在 $i=j$ 时等于 1，其余为零。把它们按列拼成 $Q$，则 $Q^TQ=QQ^T=I$。把各列方程 $Aq_i=\lambda_i q_i$ 合写为 $AQ=Q\Lambda$，两边右乘 $Q^T$，得到

$$
A=Q\Lambda Q^T=\sum_{i=1}^n\lambda_i q_iq_i^T,\qquad
\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_n).
$$

**推导补充 · 为什么对称性保证能找到这组基？**

在单位球面 $\Vert q\Vert_2=1$ 上，连续函数 $q^TAq$ 能取到最大值。令 $q$ 是一个最大点。对任意 $p$ 满足 $p^Tq=0$，沿球面曲线 $u(t)=(q+tp)/\sqrt{1+t^2\Vert p\Vert_2^2}$ 移动，有 $u(0)=q$、 $u'(0)=p$。在最大点导数为零，故

$$
0=\left.\frac{d}{dt}\left(u(t)^TAu(t)\right)\right|_{t=0}
=p^TAq+q^TAp=2p^TAq .
$$

$Aq$ 与每一个垂直于 $q$ 的方向正交，所以 $Aq$ 只能沿 $q$，即 $Aq=\lambda q$，其中 $\lambda=q^TAq$ 为实数。对所有 $p\perp q$， $q^TAp=(Aq)^Tp=0$，故 $Ap$ 仍位于这个 $n-1$ 维正交子空间。在该子空间重复选取，直到仅剩一维，即得到整组标准正交特征向量。

**回到正定矩阵。** 对 $A\succ0$ 有 $\lambda_i=q_i^TAq_i\gt 0$。下文按 $0\lt \lambda_1\le\dots\le\lambda_n$ 排列。令 $\tilde x=Q^Tx$，由于正交变换保持长度， $\Vert x\Vert_2^2=\sum_i\tilde x_i^2$，而能量等值面为

$$
x^TAx=\tilde x^T\Lambda\tilde x=\sum_{i=1}^n\lambda_i\tilde x_i^2=1.
$$

这是一个椭球，沿 $q_i$ 的半轴长度为 $1/\sqrt{\lambda_i}$。特征值越大，该方向的能量曲率越大。要得到物理振动频率，把试探运动 $x(t)=q\cos(\omega t)$ 代入 $M\ddot x=-Kx$。消去公共的余弦因子，得到 $Kq=\omega^2 Mq$。当 $M=I$ 时， $K$ 的特征值直接对应角频率的平方。

### 2.2 从最大放大倍数得到条件数

对可逆矩阵，二范数条件数定义为正向与逆向最大放大倍数的乘积。对称正定时，它化为最大、最小特征值之比，

$$
\kappa_2(\mathbf{A}) := \Vert\mathbf{A}\Vert_2 \Vert\mathbf{A}^{-1}\Vert_2 = \frac{\lambda_{\max}(\mathbf{A})}{\lambda_{\min}(\mathbf{A})} \ge 1
$$

这里矩阵二范数 $\Vert A\Vert_2=\max_{\Vert p\Vert_2=1}\Vert Ap\Vert_2$。令 $p=Qz$，则 $\Vert Ap\Vert_2^2=\sum_i\lambda_i^2z_i^2$，且 $\sum_i z_i^2=1$。最大值在最大特征值方向取得， $A^{-1}$ 的特征值为 $1/\lambda_i$。这就解释了上式。能量椭球最长与最短半轴的比值为 $\sqrt{\kappa_2}$。

### 2.3 从输入扰动推导相对误差界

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

对近似解 $\tilde x$，令 $r=b-A\tilde x$，相当于 $\Delta b=-r$。右边就变为 $\kappa_2(A)\Vert r\Vert_2/\Vert b\Vert_2$。这是**最坏方向的上界**，既不预测每个问题会丢多少位，也不包含矩阵系数本身的舍入扰动。若 $b=0$，应改用绝对残差等尺度。

### 2.4 同样大小的扰动，不同的误差

取 $A=\operatorname{diag}(100,1)$， $b=(100,0)^T$， $x=(1,0)^T$。两个扰动的相对大小都是 $`1\%`$。

| $\Delta b$ | $\Delta x=A^{-1}\Delta b$ | 相对解误差 |
|---|---|---|
| $(0,1)^T$ | $(0,1)^T$ | $`100\%`$ |
| $(1,0)^T$ | $(0.01,0)^T$ | $`1\%`$ |

第一行达到 $\kappa_2(A)=100$ 的放大上界，第二行没有放大。选择精度时还需检查原始方程的残差、缩放与物理指标，见 [1.8](08-floating-point-and-numerical-stability.md)。

## 3. Cholesky 分解（ $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$）的逐步推导

若同一正定矩阵要解多个右端，可先分解，再重复三角求解。稀疏矩阵还要考虑[消元填充](06-sparse-matrices-and-gpu-data-structures.md)。

### 3.1 存在性与唯一性

任意 SPD 矩阵 $\mathbf{A} \succ \mathbf{0}$ 存在**唯一**的下三角矩阵 $\mathbf{L}$（对角元严格为正 $L_{ii} \gt 0$），满足，

$$
\mathbf{A} = \mathbf{L}\mathbf{L}^\top
$$

### 3.2 逐元素递推公式推导

写出矩阵乘法 $`(\mathbf{L}\mathbf{L}^\top)_{ij} = \sum_{k=1}^{n} L_{ik} L_{jk}`$。因为 $\mathbf{L}$ 是下三角矩阵（ $k \gt i$ 时 $L_{ik}=0$， $k \gt j$ 时 $L_{jk}=0$），求和上限自动截断为 $\min(i, j)$，

$$
A_{ij} = \sum_{k=1}^{\min(i,j)} L_{ik} L_{jk}
$$

按列 $j=1,\dots,n$ 计算，前 $j-1$ 列都已知。

令 $i=j$，分离末项，取正平方根求 $L_{jj}$。

$$
A_{jj} = \sum_{k=1}^{j} L_{jk}^2 = \left(\sum_{k=1}^{j-1} L_{jk}^2\right) + L_{jj}^2 \implies L_{jj} = \sqrt{A_{jj} - \sum_{k=1}^{j-1} L_{jk}^2}
$$

令 $i\gt j$，用刚得到的 $L_{jj}$ 求下面各行的 $L_{ij}$。

$$
A_{ij} = \left(\sum_{k=1}^{j-1} L_{ik} L_{jk}\right) + L_{ij} L_{jj} \implies L_{ij} = \frac{1}{L_{jj}} \left( A_{ij} - \sum_{k=1}^{j-1} L_{ik} L_{jk} \right)
$$

**为什么开方数为正？** 把 $A$ 的首行首列单独分块，同时写出第一列分解后的剩余块，

```math
A=\begin{bmatrix}a&u^T\\u&B\end{bmatrix},
\qquad
A-\frac1a\begin{bmatrix}a\\u\end{bmatrix}
\begin{bmatrix}a&u^T\end{bmatrix}
=\begin{bmatrix}0&0\\0&B-uu^T/a\end{bmatrix}.
```

取第一个单位向量可知 $a\gt 0$。第一列为 $(\sqrt a,u^T/\sqrt a)^T$，剩余块变成 $B-uu^T/a$。对任意非零 $y$，取向量 $(-u^Ty/a,y^T)^T$ 代入 $A$ 的正定二次型，就得到 $y^T(B-uu^T/a)y\gt 0$。重复这个过程，每一步都有唯一的正平方根。第 4 节会把这个结论推广到一般块。

**并行边界。** 同一列的对角元算出并对参与线程可见后，下面各行可独立计算。第 $j+1$ 列依赖前列，不能把所有列无序地同时推进。若有许多独立小矩阵，可在矩阵之间并行。

### 3.3 计算复杂度与前代/回代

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

### 3.4 三阶矩阵的手算与回代

下面同时列出原矩阵和待求的下三角因子，方便逐列核对。

```math
A=\begin{bmatrix}4&2&0\\2&10&3\\0&3&10\end{bmatrix},
\qquad L=\begin{bmatrix}2&0&0\\1&3&0\\0&1&3\end{bmatrix}.
```

从左到右计算每一列，

```math
\begin{aligned}
L_{11}&=\sqrt4=2, & L_{21}&=2/2=1,\quad L_{31}=0/2=0,\\[2pt]
L_{22}&=\sqrt{10-1^2}=3, & L_{32}&=(3-0\cdot1)/3=1,\\[2pt]
L_{33}&=\sqrt{10-0^2-1^2}=3.
\end{aligned}
```

若 $b=(6,15,13)^T$，前代 $Ly=b$ 得 $y=(3,4,3)^T$，回代 $L^Tx=y$ 得 $x=(1,1,1)^T$。检查原矩阵三行之和正好是 $b$。

## 4. Schur 补怎样消去一组未知量

在刚体接触中，一次消元可以从速度方程得到约束空间的 Delassus 矩阵，再一次可把双边关节与接触变量分开。两次都需要核对被消去的块是否可逆。

### 4.1 严格推导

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

方程 (1) 两边左乘 $\mathbf{A}^{-1}$，将 $\mathbf{x}$ 精确表示为 $\mathbf{y}$ 的函数，

$$
\mathbf{x} = \mathbf{A}^{-1}(\mathbf{f} - \mathbf{B}\mathbf{y})
$$

将上式代入方程 (2) 得

$$
\mathbf{C}\mathbf{A}^{-1}(\mathbf{f} - \mathbf{B}\mathbf{y}) + \mathbf{D}\mathbf{y} = \mathbf{g}
$$

整理含 $\mathbf{y}$ 的项到左侧、常数项到右侧，

$$
\underbrace{\left(\mathbf{D} - \mathbf{C}\mathbf{A}^{-1}\mathbf{B}\right)}_{\text{Schur 补 } \mathbf{S}} \mathbf{y} = \mathbf{g} - \mathbf{C}\mathbf{A}^{-1}\mathbf{f}
$$

我们称矩阵 $\mathbf{S} := \mathbf{D} - \mathbf{C}\mathbf{A}^{-1}\mathbf{B}$ 为块矩阵关于 $\mathbf{A}$ 的 **Schur 补**。

### 4.2 对称正定情形下的 Cholesky 高效计算形式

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

4. 解出 $\mathbf{y}$ 后，**反推恢复 $\mathbf{x}$** 时同样无需 $\mathbf{A}^{-1}$，只需解一次上三角方程，

$$
\mathbf{L}^\top \mathbf{x} = \mathbf{L}^{-1}(\mathbf{f} - \mathbf{B}\mathbf{y}) = \mathbf{y}_0 - \mathbf{Y}\mathbf{y}
$$

### 4.3 整体正定时，Schur 补仍正定

设对称分块矩阵满足

```math
M=\begin{bmatrix}A&B\\B^T&D\end{bmatrix}\succ0 .
```

对 $y\ne0$ 取 $z=(-A^{-1}By,y)^T$，这里用逗号表示块堆叠。直接相乘，

```math
Mz=\begin{bmatrix}0\\(D-B^TA^{-1}B)y\end{bmatrix},
\qquad 0<z^TMz=y^TSy .
```

若整体只半正定而 $A$ 仍正定，同一证明只能得到 $S\succeq0$。若 $A$ 奇异，不能照抄以上消元。闭环里的冗余约束正是一个例子，见 [4.2](../04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md)。

### 4.4 回到第 3 节的三阶矩阵

把上面例子的 $3\times 3$ 矩阵切成左上 $2\times 2$ 块（假想为“双边关节” $\mathbf{A}_{11}$）和右下 $1\times 1$ 块（假想为“接触点” $D$），

```math
\mathbf{A}_{11} = \begin{bmatrix} 4 & 2 \\ 2 & 10 \end{bmatrix}, \quad \mathbf{B} = \begin{bmatrix} 0 \\ 3 \end{bmatrix}, \quad D = 10
```

左上块的 Cholesky 因子 $L_1$ 是上面 $L$ 的左上二阶子块，两行分别为 $(2,0)$ 和 $(1,3)$。

解下三角方程 $L_1 Y=B$。由 $2Y_1=0$ 得 $Y_1=0$，再由 $Y_1+3Y_2=3$ 得 $Y_2=1$，故 $Y=(0,1)^T$。

于是剩余的一阶 Schur 补为

$$
S = D - \mathbf{Y}^\top \mathbf{Y} = 10 - (0^2 + 1^2) = \mathbf{9}
$$

这里 $S=9=L_{33}^2$。分解前两列后，最后一次开方用的正是剩余 Schur 补。

## 自测

1. 把第 3 节的 $b$ 换成 $(0,3,10)^T$，矩阵不变。应重算什么？
2. 为什么把 $A$ 乘以正数 $100$ 不能改善它的二范数条件数？
3. 若 $J$ 有两行完全相同， $M\succ0$， $JM^{-1}J^T$ 是否正定？

<details>
<summary>核对答案</summary>

1. 复用 $L$，重做两次代换。新右端恰为矩阵第三列，所以解为 $(0,0,1)^T$。
2. 最大、最小特征值同比放大，比例不变。
3. 两行差对应非零向量 $p$ 使 $J^Tp=0$，所以 $p^TJM^{-1}J^Tp=0$。该矩阵半正定且奇异。

</details>

> **下一篇**：[1.2 数值优化与约束 KKT 理论](02-optimization-and-kkt-theory.md)
