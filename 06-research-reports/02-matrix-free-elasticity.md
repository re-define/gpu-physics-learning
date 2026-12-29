# 6.2 弹簧网络的无矩阵刚度算子与并行装配

[总目录](../README.md) · [0.2 两质点系统](../00-primer/02-two-particles-one-step.md) · [1.6 稀疏结构](../01-foundations/06-sparse-matrices-and-gpu-data-structures.md)

[预条件共轭梯度法](../02-core-solvers/01-pcg-lanczos-and-deflation.md)对系统矩阵的直接访问可以归结为计算 $Ap$。在弹簧网络中，刚度矩阵由各条边的能量二阶导数组成。将矩阵乘法分解为端点取差、局部刚度作用和节点求和，即可在不组装全局刚度矩阵的条件下计算同一乘积。其中，节点求和决定了并行实现中的写入依赖。

## 1. 一维弹簧网络的能量与刚度

设 $x_i$ 为第 $i$ 个质点相对平衡位置的位移。以下采用线性弹簧模型，假定平衡位置处各边均无预应力。对有向边 $e=(i,j)$，行向量 $B_e$ 仅在第 $i$、 $j$ 列分别取 $-1$、 $+1$，故 $B_ex=x_j-x_i$。由这些行组成的 $B$ 对应于 [0.4 第 2 题](../00-primer/04-exercises.md)的差分矩阵 $D$。对依次连接的三个节点，有

```math
B=\begin{bmatrix}-1&1&0\\0&-1&1\end{bmatrix},
\qquad
Bx=\begin{bmatrix}x_2-x_1\\x_3-x_2\end{bmatrix}.
```

边刚度为 $k_e\gt 0$，记 $W=\operatorname{diag}(k_e)$。所有弹簧的总势能为

$$
\Psi(x)=\sum_e\tfrac12k_e(B_e x)^2=\tfrac12(Bx)^TW(Bx).
$$

沿任意方向 $p$ 展开势能，得

$$
\Psi(x+tp)=\Psi(x)+t(Bp)^TW(Bx)+\tfrac12 t^2(Bp)^TW(Bp).
$$

一次项系数为 $p^T\nabla\Psi(x)$。由 $p$ 的任意性可得势能梯度、刚度矩阵与内力

$$
\nabla\Psi(x)=B^TWBx,\qquad K=B^TWB,\qquad f_{\rm int}=-Kx.
$$

$B$ 为图的有向关联矩阵， $K$ 为加权图拉普拉斯矩阵。反转一条边只改变 $B$ 中相应行的符号，因此 $B^TWB$ 与边的定向无关。

## 2. 显式组装与无矩阵乘积的等价性

取 $k_{12}=2,k_{23}=3$，给定搜索方向 $p=(1,4,2)^T$。显式组装得到

```math
K=\begin{bmatrix}
 2&-2&0\\[2pt]
-2&5&-3\\[2pt]
 0&-3&3
\end{bmatrix},\qquad
Kp=\begin{bmatrix}-6\\12\\-6\end{bmatrix}.
```

按 $B^TWB$ 的因子顺序计算，则有

```math
p\xrightarrow{B}\begin{bmatrix}3\\-2\end{bmatrix}
\xrightarrow{W}\begin{bmatrix}6\\-6\end{bmatrix}
\xrightarrow{B^T}\begin{bmatrix}-6\\12\\-6\end{bmatrix}.
```

后一种计算仅需访问节点值、边的两个端点及刚度。边 $i\to j$ 产生的标量 $t_e=k_e(p_j-p_i)$ 在节点 $i$、 $j$ 上分别贡献 $-t_e$、 $+t_e$。这里计算的是刚度对搜索方向的作用 $Kp$，而物理内力为 $-Kx$。

两种实现均应满足以下恒等式，可据此检查节点索引与符号的正确性。

1. **内力平衡。** 由 $B\mathbf1=0$ 得 $\mathbf1^TKp=0$。本例中 $-6+12-6=0$。
2. **曲率。** $p^TKp=\sum_e k_e(p_j-p_i)^2=2\cdot9+3\cdot4=30\ge0$。直接点积也有 $-6+48-12=30$。
3. **对称性。** 对任意 $u,p$， $u^TKp=(Bu)^TW(Bp)=p^TKu$。

整体平移属于 $K$ 的零空间。设集中质量矩阵 $M=\operatorname{diag}(m_i)$ 的各质量均为正，时间步长为 $h$。隐式欧拉法的系统矩阵 $A=M+h^2K$ 满足

$$
p^TAp=\sum_i m_i p_i^2+h^2\sum_e k_e(p_j-p_i)^2>0\quad(p\ne0).
$$

因此 $A$ 对称正定，配合对称正定预条件器即可使用 PCG。静力学方程 $Kx=b$ 缺少质量项。对每个无支撑的连通分量，外力之和须为零才能保证解存在，位移仅在相差一个常量的意义下唯一。

## 3. GPU 上按边与按节点的并行分解

### 按边并行的分散累加

```text
阶段 1，每个节点 i 独立写 y[i] = m[i] * p[i]
等阶段 1 完成
阶段 2，每条边 e = (i,j) 独立计算
    t = h*h * k[e] * (p[j] - p[i])
    atomicAdd(y[i], -t)
    atomicAdd(y[j], +t)
等阶段 2 完成后，才允许读完整的 y
```

在三点链中，两条边都对 $y_2$ 有贡献。若两个线程分别读取同一旧值，再各自写回新的和，则后一次写入会覆盖前一次贡献。原子加法能避免两次累加之间的覆盖，初始化与累加之间仍需建立先后关系，例如在同一 CUDA 流中依次启动两个核函数。

### 按节点并行的邻域求和

在两端的邻接表中分别记录同一条无向边。以 $\mathcal N(i)$ 表示节点 $i$ 的邻域，则第 $i$ 个输出分量为

$$
(Ap)_i=m_i p_i+h^2\sum_{j\in\mathcal N(i)}k_{ij}(p_i-p_j).
$$

```text
每个节点 i 独立执行
    s = m[i] * p[i]
    对邻接表中每条 (j,e)
        s += h*h * k[e] * (p[i] - p[j])
    y[i] = s
```

按节点划分使每个输出仅由一个线程写入，代价在于每条边需从两端分别访问。若各节点度数相差悬殊，少数高阶节点的串行求和可能决定核函数的执行时间，可由一个线程束协作归约其邻域贡献。两种分解都要求输入 $p$ 在乘法期间保持不变，输入与输出共用数组会引入读写冲突。

## 4. 三维弹簧的轴向与横向曲率

在三维模型中， $x_i$ 改为节点的绝对位置。设 $r=x_j-x_i$， $\ell=\Vert r\Vert \gt 0$， $n=r/\ell$，弹簧自然长度为 $\ell_0\gt 0$。单条弹簧的势能取为

$$
\psi_e(r)=\tfrac12 k(\ell-\ell_0)^2 .
$$

对微小变化 $\mathrm dr$，由 $\ell^2=r^Tr$ 得 $\mathrm d\ell=n^T\mathrm dr$。再对 $n=r/\ell$ 求微分，得

$$
\mathrm dn=\frac{\mathrm dr}{\ell}
-\frac{r}{\ell^2}\mathrm d\ell
=\frac{I-nn^T}{\ell}\mathrm dr .
$$

因此 $\nabla_r\psi_e=k(\ell-\ell_0)n$。再求一次微分，得

```math
\begin{aligned}
\mathrm d(\nabla_r\psi_e)
&=k\,n\,\mathrm d\ell+k(\ell-\ell_0)\,\mathrm dn\\[2pt]
&=\underbrace{k\left[nn^T+
  \left(1-\frac{\ell_0}{\ell}\right)(I-nn^T)\right]}_{H_e}\mathrm dr .
\end{aligned}
```

$nn^T$ 与 $I-nn^T$ 分别为轴向投影与横向投影。由此可知，轴向特征值为 $k$，两个横向特征值均为 $k(1-\ell_0/\ell)$。后者来自方向 $n$ 的变化，在压缩状态下为负。近似 $`k\,nn^T`$ 忽略了这部分曲率。若 $\ell=0$，势能在该点不可微，对长度作正则化将改变原有模型。

局部乘积同样可以不显式存储 $H_e$。令 $z=p_j-p_i$，记轴向分量为 $z_\parallel=n(n^Tz)$，则

$$
H_e z=k\left[z_\parallel+
(1-\ell_0/\ell)(z-z_\parallel)\right].
$$

这条边对全局 Hessian 与 $p$ 之积的贡献分别为 $-H_ez$ 和 $+H_ez$。单条边的负曲率并不必然使含质量项的全局矩阵失去正定性，但一维模型的正定性证明已不再成立。若全局矩阵不定，搜索方向的选取可参见 [3.1](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)。

## 5. 单元装配与算子复用

令固定线性映射 $G_e$ 从全局向量中抽取单元或接触图元对的局部自由度。设 $\Psi(x)=\sum_e\psi_e(G_ex)$， $g_e$ 与 $H_e$ 为 $\psi_e$ 在 $G_ex$ 处的梯度与 Hessian。两次应用链式法则可得

```math
\nabla\Psi=\sum_e G_e^T g_e,\qquad
\nabla^2\Psi\,p=\sum_e G_e^T\big[H_e(G_ep)\big].
```

[有限元单元](../01-foundations/03-computational-mechanics-basics.md)与弹簧共享同一计算次序。首先由 $G_e$ 读取节点值，随后计算局部乘积，最后由 $G_e^T$ 累加至全局自由度。若局部坐标由非线性映射给出，如由旋转参数确定刚体表面位置，二阶链式法则还包含局部梯度与映射二阶导数的乘积。

设显式组装与无矩阵方法的准备成本分别为 $C_a$、 $C_f$，单次乘积成本分别为 $C_s$、 $C_m$。在同一线性化点，采用相同预条件器并计算 $K_{\rm it}$ 次乘积时，无矩阵方法的成本较低当且仅当

$$
C_f+K_{\rm it}C_m<C_a+K_{\rm it}C_s .
$$

当 $C_m\gt C_s$ 且 $C_a\gt C_f$ 时，临界次数为 $(C_a-C_f)/(C_m-C_s)$。超过这一次数，复用已组装矩阵的收益超过组装开销。无矩阵方法也可单独组装对角块或粗层矩阵用于预条件。若预条件器不同，则还需计入各自的构造成本、应用成本与迭代次数。在一次标准 PCG 求解期间，线性化点与接触模板应保持固定，以保证各次乘法作用的是同一线性算子。

## 习题

1. 计算三点链漏计第二条边对中点贡献时的 $Kp$ 分量和。
2. 证明三维弹簧在自然长度处的两个横向曲率均为零，并求横向位移引起的势能增量的最低非零阶。
3. 若按边与按节点所得结果末位不同，说明如何排查贡献遗漏与舍入误差。

<details>
<summary>参考解答</summary>

1. 中点少计 $+6$，故分量之和为 $-6$。
2. 在自然长度处 $1-\ell_0/\ell=0$。横向相对位移 $t$ 引起的伸长为 $\sqrt{\ell_0^2+t^2}-\ell_0=t^2/(2\ell_0)+O(t^4)$。势能增量为 $kt^4/(8\ell_0^2)+O(t^6)$，其首项为四次项。
3. 对同一输入，逐边核对两个端点的贡献，按固定顺序求和，并验证内力平衡、对称性与二次型恒等式。在此基础上可按 [1.8 舍入误差](../01-foundations/08-floating-point-and-numerical-stability.md)估计求和顺序的影响。单次误差较小不足以排除数据竞争。

</details>

[下一篇 · 6.3 单次落地的三种接触模型](03-one-contact-three-models.md)
