# 6.3 同一次落地，为什么三种接触模型给出不同答案

[总目录](../README.md) · [先读 0.2 隐式欧拉](../00-primer/02-two-particles-one-step.md) · [先读 1.2 约束优化](../01-foundations/02-optimization-and-kkt-theory.md)

**问题。** 一个质点向地面落下。第一种算法让它恰好停在地面上，第二种允许它进入地面一点，第三种始终留有间隙。三个求解器都可以把各自的残差降到零。差别究竟出在哪条方程？

本节构造三个共享同一惯性项的单自由度模型。忽略摩擦、形变、旋转和恢复冲击，用它们理解 [3.1 的屏障](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)、[4.1 的互补](../04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md) 与 [5.1 的柔顺代价](../05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)。实际引擎的离散变量与接触律各有细节。

## 1. 三个模型共用的运动方程

地面为 $y=0$，向上为正，质点质量 $m\gt 0$。步长 $h\gt 0$，旧位置 $y_n\gt 0$，旧速度 $v_n$，已知外力 $f$ 在一步内保持不变。不计接触时，

$$
v_f=v_n+\frac{h}{m}f,\qquad \bar y=y_n+h v_f .
$$

设地面在这个时间步给质点向上的法向冲量 $p$。用新速度更新位置，得到

$$
m(v^+-v_f)=p,\qquad
y=y_n+hv^+=\bar y+\frac hm p .
$$

所以只要算出新位置 $y$，就能反推出接触冲量与平均接触力，

$$
p=\frac mh(y-\bar y),\qquad F=\frac ph=\frac{m}{h^2}(y-\bar y).
$$

令 $a=m/h^2$。它与弹簧刚度同量纲。把 [1.3 的增量势](../01-foundations/03-computational-mechanics-basics.md) 除以 $h^2$，共同的惯性项就是 $\tfrac12a(y-\bar y)^2$，导数是为达到该位置所需的平均接触力。

## 2. 硬约束，禁止负间隙

求解一个带不等式的最小化问题，

$$
\min_{y\ge0}\ \tfrac12a(y-\bar y)^2 .
$$

把约束写作 $-y\le0$，令乘子 $F\ge0$。拉格朗日函数为 $\mathcal L=\frac12a(y-\bar y)^2-Fy$。平稳性、可行性与互补性给出

$$
a(y-\bar y)=F,\qquad 0\le y\perp F\ge0.
$$

若 $\bar y\ge0$，无约束最优点可行， $F=0$。若 $\bar y\lt 0$，不施力就会越界，故 $F\gt 0$，从而 $y=0$。两种情况合并为

$$
y_{\rm hard}=\max(\bar y,0),\qquad p_{\rm hard}=\frac mh\max(-\bar y,0).
$$

消去 $y$，再把间隙除以 $h$，可得到同一问题的冲量形式，

$$
0\le p\ \perp\ \underbrace{v_f+\frac{y_n}{h}+\frac{p}{m}}_{y/h}\ge0 .
$$

这解释了 [2.3](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) 中的间隙偏置。若起点已经接触， $y_n=0$，此时互补对象就是 $v^+$。若起点仍有间隙，到达 $y=0$ 时本时间步的离散速度可以为负。该模型只限制步末间隙，没有在步内求碰撞时刻再应用恢复系数。

## 3. 单侧弹簧，允许有限压入

用有限刚度 $k\gt 0$ 的弹簧代替不等式，只有在 $y\lt 0$ 时施力。目标变成

$$
E_k(y)=\tfrac12a(y-\bar y)^2+\tfrac12k\min(y,0)^2 .
$$

当 $\bar y\ge0$，两项同时在 $\bar y$ 处为零。当 $\bar y\lt 0$，在负半轴求导，

$$
a(y-\bar y)+ky=0
\quad\Longrightarrow\quad
y_{\rm soft}=\frac{a}{a+k}\bar y
=\frac{\bar y}{1+kh^2/m}<0.
$$

这个候选符合分支。此时接触力 $F=-ky_{\rm soft}\gt 0$。定义无量纲刚度 $\chi=kh^2/m$，代回共同的运动方程，

$$
\frac{|y_{\rm soft}|}{|\bar y|}=\frac{1}{1+\chi},\qquad
\frac{p_{\rm soft}}{p_{\rm hard}}=\frac{\chi}{1+\chi}\quad(\bar y<0).
$$

保持 $m,h$ 不变， $k\to\infty$ 时趋近硬约束的步末位置。若只改变步长， $\bar y$ 与 $\chi$ 都会改变，不能把单个比值当作整段轨迹的误差。

**也可以从柔度看。** 当 $y\lt 0$ 时 $y+F/k=0$，分离时 $F=0$ 且 $y\ge0$。合并后除以 $h$，再代入 $F=p/h$，

$$
0\le p\ \perp\ v_f+\frac{y_n}{h}+\left(\frac1m+\frac{1}{kh^2}\right)p\ge0 .
$$

与硬模型相比多了 $1/(kh^2)$。令柔度 $\alpha=1/k$，就出现了 $\alpha/h^2$。相同的步长缩放也可在 [6.5 的 XPBD 推导](05-parallel-methods-survey.md) 中看到。这里的永久柔度改变了方程的解，与为解线性子问题暂加的近端移位要分清。

## 4. 屏障，要求严格正间隙

现在只允许 $y\gt 0$，用激活距离 $D\gt 0$ 和权重 $\kappa\gt 0$ 构造

```math
E_{\rm bar}(y)=\tfrac12 a(y-\bar y)^2+\kappa b(y),\qquad
b(y)=
\begin{cases}
-(y-D)^2\ln(y/D),&0<y<D,\\[2pt]
0,&y\ge D.
\end{cases}
```

由 [3.1 的求导](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)，激活区内 $b'\lt 0,b''\gt 0$。令

$$
g(y)=a(y-\bar y)+\kappa b'(y),\qquad
g'(y)=a+\kappa b''(y)>0 .
$$

若 $\bar y\ge D$，解仍是 $\bar y$。若 $\bar y\lt D$，则 $g(0^+)=-\infty$， $g(D)=a(D-\bar y)\gt 0$。连续且严格递增的 $g$ 在 $(0,D)$ 恰有一个零点，且

$$
F=-\kappa b'(y)>0,\qquad y_{\rm bar}=\bar y+F/a>\bar y .
$$

特别地，即使 $0\lt \bar y\lt D$，这个模型也会产生排斥力。硬约束此时仍允许自由预测。**屏障激活距离、接触厚度和求解残差容差分别控制不同现象。**

在光滑分支可以试 Newton 方向 $\Delta y=-g/g'$。若 $\Delta y\lt 0$，保持正间隙要求 $\alpha\lt y/(-\Delta y)$，可先用 $\min(1,\sigma y/(-\Delta y))$ 限制试探步长，其中 $0\lt \sigma\lt 1$，再检查下降条件。三维图元会移动，最近点也会切换，需换成覆盖整条路径的 CCD。

## 5. 把三种答案代回同一个物理步

取 $m=1\ \mathrm{kg}$， $h=0.1\ \mathrm s$， $y_n=0.05\ \mathrm m$， $v_f=-1\ \mathrm{m/s}$。自由预测为 $\bar y=-0.05\ \mathrm m$， $a=100\ \mathrm{N/m}$。软模型取 $k=100\ \mathrm{N/m}$，屏障取 $D=0.04\ \mathrm m$。

| 模型 | 新位置（米） | 向上冲量（牛顿秒） | 应检查的条件 |
|---|---:|---:|---|
| 硬约束 | $0$ | $0.5$ | $y\ge0,p\ge0,yp=0$ |
| 单侧弹簧 | $-0.025$ | $0.25$ | $F=-k\min(y,0)$ |
| 屏障 | $0\lt y\lt 0.04$ | $0.5\lt p\lt 0.9$ | $y\gt 0$ 且 $g(y)=0$ |

没有指定 $\kappa$，因此屏障一行只给可推出的范围。软模型即使求解完全准确也允许压入。把容差从 $10^{-5}$ 改为 $10^{-8}$ 不会消去模型本身的柔顺性。

## 6. 多个接触能否各自套一次标量解

若有多条法向行，写成 $u^+=u_f+M^{-1}J^Tp$。将每条间隙作一阶离散，堆叠后有

$$
\frac{g^+}{h}=\frac{g^n}{h}+Ju_f+\underbrace{JM^{-1}J^T}_{D_c}p .
$$

两个接触作用在同一个刚体上时， $(D_c)_{ij}=J_iM^{-1}J_j^T$ 往往不为零。第 $j$ 个冲量会改变第 $i$ 个间隙。于是独立解每个标量问题通常只能得到一轮局部更新。

- 硬模型可以并行做各接触的局部投影，随后必须经刚体速度或 $D_c p$ 传递耦合。
- 软模型可按行计算力和局部曲率，再归并到共享刚体的广义力和矩阵块。
- 屏障模型可按候选对计算可行步长，若所有变量共用一个搜索步长，还要取全局最小值。

**自测。** 如果两个接触分别属于不同世界，且没有跨世界的力或约束，哪些项为零？若两个接触完全重复，又会发生什么？

<details>
<summary>核对答案</summary>

不同世界的 $M^{-1}$ 为独立块，两个雅可比行的支撑互不相交，故交叉块为零。完全重复的两行则产生相同的两行和两列， $D_c$ 奇异。方程可能只约束两冲量的和。此时应检查运动和相容性，不能把乘子分配不同直接判作动力学错误。

</details>

[下一篇 · 6.4 互不接触的世界为什么会互相影响](04-batched-solves-and-stopping.md)
