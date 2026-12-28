# 3.1 从增量势接触到 StiffGIPC

一块布搭在运动的硬物上。布的一个三角形有 9 个位置分量，硬物可以只用 12 个参数，但它们的表面可能产生上千个接触对。**每一对贡献什么力和矩阵块？这些贡献能否并行写入？求出方向后又能沿它走多远？**

先读 [1.3 增量势](../01-foundations/03-computational-mechanics-basics.md)、[1.7 连续碰撞检测](../01-foundations/07-collision-detection-bvh-and-ccd.md) 和 [2.2 多级预处理](../02-core-solvers/02-schwarz-multigrid-and-chebyshev.md)。本节从无摩擦、零厚度的模型出发。完整的摩擦、厚度和退化图元处理可查 [IPC](https://ipc-sim.github.io/) 与 [C-IPC](https://ipc-sim.github.io/C-IPC/)。

## 1. 把接触加进一个物理步

记 $x$ 为当前待求位置， $\hat x$ 为无内力预测， $h$ 为步长。把接触能和弹性能都放在乘 $h^2$ 的一项里，得到

$$
E(x)=\tfrac12(x-\hat x)^TM(x-\hat x)
+h^2\left[\Psi_{\rm el}(x)+\kappa\sum_{a\in\mathcal C} b(d_a(x))\right].
$$

这里 $\mathcal C$ 表示需要考虑的非相邻图元对， $d_a$ 是距离。若 $d$ 以米计，下面的 $b$ 量纲是平方米， $\kappa$ 需把它换成能量。对比其他实现时先看它采用距离还是**平方距离**，以及权重中是否已经吸收 $h^2$。

### 1.1 标量屏障与空间曲率

令 $D\gt 0$ 为激活距离。只在 $d\gt 0$ 的可行域内定义

```math
b(d)=
\begin{cases}
-(d-D)^2\ln(d/D),&0<d<D,\\[2pt]
0,&d\ge D .
\end{cases}
```

在激活区用乘积法则求导，

```math
\begin{aligned}
b'(d)&=-2(d-D)\ln(d/D)-\frac{(d-D)^2}{d},\\[2pt]
b''(d)&=-2\ln(d/D)-\frac{4(d-D)}{d}+\frac{(d-D)^2}{d^2}\\[2pt]
&=-2\ln(d/D)+\frac{(D-d)(3d+D)}{d^2}.
\end{aligned}
```

因此 $b'\lt 0$、 $b''\gt 0$。当 $d\to D^-$，函数值和前两阶导数都趋于 0，可与右支二阶连续拼接。当 $d\to0^+$， $b\to+\infty$。沿增大距离方向的排斥力由 $-\kappa b'(d)\nabla_x d$ 给出。

但 Newton 法的未知量是位置。在距离二阶可微的区域，

```math
\nabla_x^2 b(d(x))=b''(d)\nabla d\,\nabla d^T+b'(d)\nabla^2d .
```

**反例。** 固定一个点，另一个点的相对位置为 $r$，令 $d=\Vert r\Vert_2$、 $n=r/d$。由 $\partial n/\partial r=(I-nn^T)/d$ 得

$$
H=b''(d)nn^T+\frac{b'(d)}{d}(I-nn^T).
$$

径向特征值为正，两个切向特征值均为负。若 $D=1,d=1/2$，则 $b'=-\ln2-1/2$，切向曲率为 $-2\ln2-1$。因此直接把接触 Hessian 交给 PCG 有风险。常用办法是在构造搜索矩阵时对局部曲率做半正定投影，再与质量项等组装，并检查整体正定性。评估原势能和原梯度时仍使用原模型。最近点从面内切到边界时还要检查距离公式的分支。

### 1.2 为什么还要 CCD

沿一条直线让点从 $+1$ 走到 $-1$，障碍放在 0。两端距离都是 1，中途却碰到了障碍。只比较终点能量看不到这次穿越。

从可行位置 $x_j$ 出发，取下降方向 $p$，令 $x(t)=x_j+tp$， $0\le t\le1$。

1. 用**扫过整个线段**的包围盒筛选候选对，不能只检查当前已激活的对。对候选做 CCD，求保守的首次触碰时间下界 $\tau$。若已证实全程安全，允许尝试整步。否则取 $\alpha_{\max}=\sigma\tau$，其中 $0\lt \sigma\lt 1$。
2. 若材料要求 $\det F\gt 0$，还要限制到第一个可能翻转的时刻之前。几何不穿透与单元不翻转需要分别检查。
3. 从允许的步长向下回溯，直至满足 Armijo 条件 $E(x_j+\alpha p)\le E(x_j)+c\alpha\nabla E(x_j)^Tp$， $0\lt c\lt 1$。若步长退化为零，需处理退化几何或更换方向。

只要初始可行、候选完整、检测保守且数值实现维持裕量，接受的每一段都留在可行域内。逐段归纳就得到迭代路径的可行性。能量下降是另一项检查。

## 2. 仿射体把许多表面点连接到同一组未知量

[Affine Body Dynamics](https://research.adobe.com/publication/affine-body-dynamics-fast-stable-and-intersection-free-simulation-of-stiff-materials/) 用平移 $p$ 和三阶矩阵 $A$ 描述近刚性物体。按列排列 $A=[a_1,a_2,a_3]$，令 $q=(p^T,a_1^T,a_2^T,a_3^T)^T$。给定静止点 $\bar x_i$，

```math
x_i=p+A\bar x_i=J_iq,\qquad
J_i=[I_3\;\;\bar x_{i1}I_3\;\;\bar x_{i2}I_3\;\;\bar x_{i3}I_3]\in\mathbb R^{3\times12}.
```

$q(t)$ 线性变化时，所有点也走直线，可以用同一套线性 CCD。惩罚能 $\kappa_r V\Vert A^TA-I\Vert_F^2$ 抑制伸缩和剪切。有限惩罚下仍可发生形变，且反射也使此项为零。保持正定向还须排除 $\det A\le0$。

用链式法则把节点梯度 $g_i$ 和节点对 Hessian 块 $C_{ij}$ 传回仿射坐标，

```math
g_q=\sum_i J_i^Tg_i,\qquad H_{qr}=\sum_{i\in q,\,j\in r}J_i^TC_{ij}J_j .
```

这里 $i\in q$ 表示点归属该物体。因为 $J_i$ 恒定，没有二阶坐标变换项。仿射体之间的块是 $12\times12$，仿射体与一个自由节点之间是 $12\times3$。自由度减少的同时，大量接触线程会写向少数相同的块。

## 3. 布料的三次应变限制为何能直接求曲率

以下按 [StiffGIPC 第 5 节](https://arxiv.org/html/2411.06224v4#S5) 的一个纤维方向推导。膜的变形梯度是 $F\in\mathbb R^{3\times2}$。单位材料方向 $n\in\mathbb R^2$ 变为 $y=Fn$。令 $s=\Vert y\Vert_2$、 $I_5=s^2$，忽略面积和正权重，能量为 $\psi=(\max(s-1,0))^3$。它只惩罚拉长，不能强制伸长率严格小于某一阈值。

在 $s\gt 1$ 时，由 $\mathrm ds/\mathrm d I_5=1/(2s)$ 得

$$
\psi'=\frac{3(s-1)^2}{2s},\qquad
\psi''=\frac{1}{2s}\frac{\mathrm d}{\mathrm ds}
\left[\tfrac32(s-2+1/s)\right]=\frac{3(s^2-1)}{4s^3}.
$$

撇号表示对 $I_5$ 求导。按列展开 $f=\operatorname{vec}F$，令 $`B=[n_1 I_3\;\;n_2 I_3]`$，则 $Bf=y$、 $BB^T=I_3$。所以

$$
\nabla_f I_5=2B^Ty,\quad \nabla_f^2 I_5=2B^TB,\quad
H_f=2\psi'B^TB+4\psi''(B^Ty)(B^Ty)^T.
$$

将六维空间分解，便能逐项读出特征值。

| 方向 | 重数 | 特征值 |
|---|---:|---|
| $B^Ty$，改变纤维长度 | 1 | $2\psi'+4s^2\psi''=6(s-1)$ |
| $B^Tz$ 且 $z^Ty=0$，改变纤维朝向 | 2 | $2\psi'=3(s-1)^2/s$ |
| $Bv=0$，不改变这条纤维 | 3 | $0$ |

在 $s\le1$ 直接返回零梯度、零 Hessian，可避开 $s=0$ 的除法。两侧在 1 处二阶连续。单方向贡献半正定。两个正交方向都拉伸时，两组非零方向合在一起才覆盖六维。返回顶点坐标后，整体平移仍不改变应变能。

## 4. GPU 上如何完成一次 Newton 迭代

[StiffGIPC 第 4、6 节](https://arxiv.org/html/2411.06224v4)把预处理、组装和矩阵乘法分开优化。下表按数据依赖重排这些步骤。

| 阶段 | 适合并行的单位 | 共享数据与同步 |
|---|---|---|
| 局部求导 | 一个单元或接触对 | 只读位置，先写局部梯度和块 |
| 两层归约 | 相同节点对，再按物体对 | 键排序、分段求和，避免并发覆盖 |
| 连通性增强的多级加性 Schwarz（CE-MAS） | 一个子域或层次上的聚合块 | 汇总粗层贡献，处理空槽与跨子域边 |
| PCG | 一个稀疏块、行或子域 | 合并共享输出，点积需全局归约 |
| 可行步长与回溯 | 一个候选对或单元 | 对步长取最小值，对能量求和 |

**先合并再投影。** 若十个接触对都贡献到同一个节点对 $(i,j)$，利用

$$
\sum_a J_i^TC_{ij}^{(a)}J_j=J_i^T\left(\sum_a C_{ij}^{(a)}\right)J_j
$$

只需做一次 $3\times3$ 到 $12\times12$ 的变换。先按节点对合并，再按所属物体对合并。两个非负 32 位节点号可组成一个 64 位键。若对称存储时交换了行列，还必须转置相应块。

**按连通性分组。** 折叠的两层布在空间中很近，沿网格却可能相距很远。CE-MAS 先用 METIS 划分网格，把不等长分区放入定长子域，用映射和反向映射跳过补位。粗化可从 $A_c=R A R^T$ 理解， $R$ 把一组细节点聚到同一粗节点。若 $R$ 为求和型，则每个粗块就是相应细块之和。静态网格分区可以复用，当前接触贡献和矩阵数值仍要更新。

**对称按键归约乘法（SRBK）。** 只存对角和上三角。每个 $i\lt j$ 的块读一次，产生两项

$$
y_i\mathrel{+}=H_{ij}v_j,\qquad y_j\mathrel{+}=H_{ij}^Tv_i .
$$

对角只算一次。多块会同时更新 $y_j$，需分段归约或原子累加。若有 $d$ 个对角块和 $u$ 个非对角上三角块，块数由 $d+2u$ 变为 $d+u$。这个比例只计矩阵存储，向量读取、输出冲突和归约都要另外计时。

## 自测

1. 当 $s=2$，一个纤维方向对应的六个特征值是什么？
2. 若一次 Newton 试探的能量下降，起点和终点均不相交，为什么仍可能要拒绝？
3. 十个节点对属于同一物体对，能在投影前把十个块直接相加吗？

<details>
<summary>核对答案</summary>

1. $6,1.5,1.5,0,0,0$，未计面积和刚度系数。
2. 中间路径可能相交或翻转。需要覆盖整段的可行性检查。
3. 一般不行。不同节点的 $J_i$ 随静止位置改变，只能先合并共享左右映射的贡献，再对物体块求和。

</details>

[下一篇 · 3.2 如何复用相邻线性系统](02-innovation-ritz-cheb-ipc.md) · [论文与版本笔记](../06-research-reports/01-frontier-papers-survey.md) · [总目录](../README.md)
