# 6.2 弹簧网的刚度矩阵能不能不存

[总目录](../README.md) · [先读 0.2 两质点](../00-primer/02-two-particles-one-step.md) · [先读 1.6 稀疏结构](../01-foundations/06-sparse-matrices-and-gpu-data-structures.md)

**问题。** [2.1 的 PCG](../02-core-solvers/01-pcg-lanczos-and-deflation.md) 每轮需要 $Ap$。若弹簧网有 $N$ 个三维节点，整个矩阵有 $3N$ 行。能否只按弹簧的局部公式算出同一个乘积？消去矩阵存储后，GPU 上的共享写入会不会也随之消失？

## 1. 把一条边的计算写成矩阵乘法

先限制为一维。这里按矩阵的列从 1 开始给节点编号， $B$ 就是 [0.4 第 2 题](../00-primer/04-exercises.md)的差分矩阵 $D$。 $x_i$ 为第 $i$ 个质点相对平衡位置的位移。把边定向为 $i\to j$，定义一行 $B_e$，在第 $i$ 列填 $-1$，第 $j$ 列填 $+1$，其余为零。于是 $B_ex=x_j-x_i$。三点链的两行合起来为

```math
B=\begin{bmatrix}-1&1&0\\0&-1&1\end{bmatrix},
\qquad
Bx=\begin{bmatrix}x_2-x_1\\x_3-x_2\end{bmatrix}.
```

边刚度为 $k_e\gt 0$，记 $W=\operatorname{diag}(k_e)$。所有弹簧的总势能为

$$
\Psi(x)=\sum_e\tfrac12k_e(B_e x)^2=\tfrac12(Bx)^TW(Bx).
$$

沿任意方向 $p$ 求方向导数。只保留展开式里关于 $t$ 的一次项，

$$
\Psi(x+tp)=\Psi(x)+t(Bp)^TW(Bx)+\tfrac12 t^2(Bp)^TW(Bp).
$$

一次项系数也等于 $p^T\nabla\Psi(x)$。对任意 $p$ 成立，故

$$
\nabla\Psi(x)=B^TWBx,\qquad K=B^TWB,\qquad f_{\rm int}=-Kx.
$$

$B$ 是图的有向关联矩阵， $K$ 是加权图 Laplacian。反转一条边使对应行变号，两次使用时负号抵消。这是检查实现中方向约定的第一个办法。

## 2. 同一个乘积，手算两次

取 $k_{12}=2,k_{23}=3$，给 PCG 的试探向量 $p=(1,4,2)^T$。先显式组装，

```math
K=\begin{bmatrix}
 2&-2&0\\[2pt]
-2&5&-3\\[2pt]
 0&-3&3
\end{bmatrix},\qquad
Kp=\begin{bmatrix}-6\\12\\-6\end{bmatrix}.
```

再按因子的作用顺序算一次，

```math
p\xrightarrow{B}\begin{bmatrix}3\\-2\end{bmatrix}
\xrightarrow{W}\begin{bmatrix}6\\-6\end{bmatrix}
\xrightarrow{B^T}\begin{bmatrix}-6\\12\\-6\end{bmatrix}.
```

第二种路线只用节点值、边端点和刚度。对边 $i\to j$，算 $t_e=k_e(p_j-p_i)$，再把 $-t_e$ 给 $i$、 $+t_e$ 给 $j$。注意我们算的是 $Kp$，求物理内力时还要加负号并用实际位移。

三条不依赖参考答案的检查可以一起做。

1. **合力。** $B\mathbf1=0$，故 $\mathbf1^TKp=0$。这里 $-6+12-6=0$。漏掉边的一端会破坏这个性质。
2. **曲率。** $p^TKp=\sum_e k_e(p_j-p_i)^2=2\cdot9+3\cdot4=30\ge0$。直接点积也有 $-6+48-12=30$。
3. **对称性。** 对任意 $u,p$， $u^TKp=(Bu)^TW(Bp)=p^TKu$。只检查一次合力不足以发现所有错误。

自由网格作整体平移时， $K$ 存在零空间。隐式欧拉的矩阵 $A=M+h^2K$ 在每个质量严格为正时满足

$$
p^TAp=\sum_i m_i p_i^2+h^2\sum_e k_e(p_j-p_i)^2>0\quad(p\ne0).
$$

所以可以对这个动力学线性系统用 PCG。若只解静力学的 $Kx=b$，还要处理平移自由度和外力相容性。

## 3. 两种 GPU 映射，谁拥有输出

### 每条边一个线程

```text
阶段 1，每个节点 i 独立写 y[i] = m[i] * p[i]
等阶段 1 完成
阶段 2，每条边 e = (i,j) 独立计算
    t = h*h * k[e] * (p[j] - p[i])
    atomicAdd(y[i], -t)
    atomicAdd(y[j], +t)
等阶段 2 完成后，才允许读完整的 y
```

在三点链中，两个边线程都要修改 $y_2$。直接执行读、改、写会丢失一个贡献。即使使用原子加，也不能让初始化和累加无序地同时进行。原子操作只保护某次更新，初始化依然可能覆盖此前的和。

### 每个节点一个线程

把每个无向邻居关系登记到两个端点的邻接表中。第 $i$ 行是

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

现在每个输出只有一个写者，代价是每条边从两端各访问一次。对度数特别大的节点，单个线程要做很长的串行循环，可以让一个线程束分担并做归约。两种映射都要求 $p$ 在本次操作内不被改写。若把输出与输入指向同一个数组，仍有读写冲突。

## 4. 三维弹簧为何多出一项曲率

现在 $x_i$ 表示三维**绝对位置**， $r=x_j-x_i$， $\ell=\Vert r\Vert \gt 0$， $n=r/\ell$，自然长度为 $\ell_0$。用真实长度写能量

$$
\psi_e(r)=\tfrac12 k(\ell-\ell_0)^2 .
$$

对微小变化 $\mathrm dr$，由 $\ell^2=r^Tr$ 得 $\mathrm d\ell=n^T\mathrm dr$。再对 $n=r/\ell$ 求微分，

$$
\mathrm dn=\frac{\mathrm dr}{\ell}
-\frac{r}{\ell^2}\mathrm d\ell
=\frac{I-nn^T}{\ell}\mathrm dr .
$$

因此 $\nabla_r\psi_e=k(\ell-\ell_0)n$。再求一次微分，

```math
\begin{aligned}
\mathrm d(\nabla_r\psi_e)
&=k\,n\,\mathrm d\ell+k(\ell-\ell_0)\,\mathrm dn\\[2pt]
&=\underbrace{k\left[nn^T+
  \left(1-\frac{\ell_0}{\ell}\right)(I-nn^T)\right]}_{H_e}\mathrm dr .
\end{aligned}
```

$nn^T$ 抽取轴向分量， $I-nn^T$ 保留垂直于轴的分量。沿轴的特征值为 $k$，两个横向特征值均为 $k(1-\ell_0/\ell)$。在压缩状态下后者为负。用 $`k\,nn^T`$ 作近似会丢掉轴向旋转带来的曲率。若 $\ell=0$，方向未定义，不能硬除一个很小的数后继续声称在用原导数。

**不存局部矩阵也能乘。** 给定 $z=p_j-p_i$，先求 $z_\parallel=n(n^Tz)$，再算

$$
H_e z=k\left[z_\parallel+
(1-\ell_0/\ell)(z-z_\parallel)\right].
$$

把这个三维向量按相反符号写回两端，就完成了该边对全局 Hessian 乘积的贡献。若全局搜索矩阵不再正定，需要按 [3.1](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) 的思路处理方向，不能直接沿用一维正定性证明。

## 5. 推广到有限元与接触模板

令 $G_e$ 从全局向量中抽取第 $e$ 个单元或图元对的局部自由度。若 $G_e$ 是固定线性选择矩阵， $\Psi(x)=\sum_e\psi_e(G_ex)$。对 $x$ 求两次导数后，

```math
\nabla\Psi=\sum_e G_e^T g_e,\qquad
\nabla^2\Psi\,p=\sum_e G_e^T\big[H_e(G_ep)\big].
```

每个单元先读自己的节点，再应用局部曲率，最后把贡献加回。把中间的矩阵换成 [1.3 的有限元单元](../01-foundations/03-computational-mechanics-basics.md) 就能沿用相同的数据依赖。若映射本身是非线性的，例如用旋转参数产生刚体表面位置，求二阶导数还会多出映射曲率项。

设显式组装的准备成本为 $C_a$，每个乘积为 $C_s$。无矩阵路线的准备成本为 $C_f$，每个乘积为 $C_m$。在同一线性化点、相同预条件与 $K_{\rm it}$ 次乘积下，无矩阵路线占优需要

$$
C_f+K_{\rm it}C_m<C_a+K_{\rm it}C_s .
$$

当 $C_m\gt C_s$ 且 $C_a\gt C_f$ 时，临界点是 $K_{\rm it}=(C_a-C_f)/(C_m-C_s)$。若两者使用不同预条件器，连迭代数也会改变。无矩阵实现仍可单独组装对角块或粗层矩阵。一次 PCG 内应冻结线性化点和接触模板，让每次乘法代表同一个线性算子。

## 自测

1. 三点链若漏掉第二条边对中点的贡献，计算出的 $Kp$ 分量和是多少？
2. 三维弹簧在自然长度处，为什么两个横向曲率为零？这是否意味着横向移动永远不费能量？
3. 两种映射算出的最后几位不同，如何区分求和次序差异与漏写？

<details>
<summary>核对答案</summary>

1. 中点少了 $+6$，总和变为 $-6$。
2. 垂直位移 $t$ 改变的长度为 $\sqrt{\ell_0^2+t^2}-\ell_0=t^2/(2\ell_0)+O(t^4)$，这里 $\ell_0\gt 0$。能量从四次项开始，故二阶曲率为零，有限位移仍会储能。
3. 固定同一输入，列出逐边贡献并按固定顺序求和，检查边的两个端点、合力、对称性和二次型。通过这些必要检查后，再结合 [1.8 舍入误差](../01-foundations/08-floating-point-and-numerical-stability.md) 评估差异。一次小误差本身不能排除数据竞争。

</details>

[下一篇 · 6.3 同一次落地的三种接触模型](03-one-contact-three-models.md)
