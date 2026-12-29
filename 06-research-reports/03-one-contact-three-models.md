# 6.3 单次落地的三种接触模型与离散冲量

[总目录](../README.md) · [0.2 隐式欧拉](../00-primer/02-two-particles-one-step.md) · [1.2 约束优化](../01-foundations/02-optimization-and-kkt-theory.md)

对于即将穿过地面的质点，即使离散方程均已精确求解，硬约束、单侧弹簧与屏障势仍分别给出零间隙、有限压入与正间隙。三种结果的差异来自法向接触力与间隙的关系。将惯性项和时间离散固定后，这种差异可以直接用步末位置和法向冲量表示。

以下只考虑竖直平移，忽略摩擦、形变和恢复冲击。三个单自由度模型分别用于分析[刚体互补条件](../04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md)、[柔顺代价](../05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)与[屏障势](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)的作用。各仿真系统的实际离散变量与接触律仍有差别。

## 1. 法向运动的离散方程

以地面为 $y=0$，向上为正。设质点质量为 $m\gt 0$，步长为 $h\gt 0$，步初位置为 $y_n\ge0$，步初速度为 $v_n$。若外力 $f$ 在一步内恒定，则忽略接触所得的自由速度 $v_f$ 和预测位置 $\bar y$ 为

$$
v_f=v_n+\frac{h}{m}f,\qquad \bar y=y_n+h v_f .
$$

设地面在该步内施加向上的法向冲量 $p$。以步末速度 $v^+$ 更新位置，得

$$
m(v^+-v_f)=p,\qquad
y=y_n+hv^+=\bar y+\frac hm p .
$$

由此可将冲量 $p$ 和步内平均接触力 $F$ 写为步末位置 $y$ 的函数

$$
p=\frac mh(y-\bar y),\qquad F=\frac ph=\frac{m}{h^2}(y-\bar y).
$$

令 $a=m/h^2$，其量纲与弹簧刚度相同。将 [1.3 的增量势](../01-foundations/03-computational-mechanics-basics.md)除以 $h^2$ 后，三种模型的惯性项均为 $\tfrac12a(y-\bar y)^2$。它对位置的导数恰为达到该位置所需的平均接触力。

## 2. 硬约束的互补条件

硬接触要求步末间隙非负。相应的约束优化问题为

$$
\min_{y\ge0}\ \tfrac12a(y-\bar y)^2 .
$$

将约束写成 $-y\le0$，引入非负乘子 $F$。拉格朗日函数为 $\mathcal L=\frac12a(y-\bar y)^2-Fy$。平稳性、可行性与互补性给出

$$
a(y-\bar y)=F,\qquad 0\le y\perp F\ge0.
$$

若 $\bar y\ge0$，无约束极小点可行， $F=0$。若 $\bar y\lt 0$，由 $y\ge0$ 得 $F=a(y-\bar y)\gt0$，互补性进而要求 $y=0$。因此

$$
y_{\rm hard}=\max(\bar y,0),\qquad p_{\rm hard}=\frac mh\max(-\bar y,0).
$$

消去 $y$，以 $p=hF$ 代入互补条件，并将间隙除以 $h$，得

$$
0\le p\ \perp\ \underbrace{v_f+\frac{y_n}{h}+\frac{p}{m}}_{y/h}\ge0 .
$$

式中的 $y_n/h$ 即 [2.3](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md)中的间隙偏置。若 $y_n=0$，与冲量互补的是步末速度 $v^+$。若 $y_n\gt0$ 且 $y=0$，则 $v^+=-y_n/h\lt0$。后一结果反映了离散模型只约束步末间隙，未在步内定位碰撞时刻并应用恢复律。

## 3. 单侧弹簧的刚度与柔度

有限刚度 $k\gt 0$ 的单侧弹簧仅在 $y\lt0$ 时产生排斥力。对应的无约束目标函数为

$$
E_k(y)=\tfrac12a(y-\bar y)^2+\tfrac12k\min(y,0)^2 .
$$

该函数严格凸且一阶连续。若 $\bar y\ge0$，两项在 $y=\bar y$ 处同时为零。若 $\bar y\lt0$，在负半轴令导数为零，得

$$
a(y-\bar y)+ky=0
\quad\Longrightarrow\quad
y_{\rm soft}=\frac{a}{a+k}\bar y
=\frac{\bar y}{1+kh^2/m}<0.
$$

该驻点位于负半轴，故为全局唯一极小点。相应的接触力为 $F=-ky_{\rm soft}\gt 0$。引入无量纲刚度 $\chi=kh^2/m$ 并代入运动方程，得

$$
\frac{|y_{\rm soft}|}{|\bar y|}=\frac{1}{1+\chi},\qquad
\frac{p_{\rm soft}}{p_{\rm hard}}=\frac{\chi}{1+\chi}\quad(\bar y<0).
$$

在其余参数固定时， $k\to\infty$ 使步末位置与冲量同时趋于硬约束解。改变步长则会同时影响 $\bar y$ 与 $\chi$，上述比值仅描述给定时间步内的差异。

压入时有 $y+F/k=0$，分离时有 $F=0$ 且 $y\ge0$。两种状态可统一表示为 $0\le F\perp y+F/k\ge0$。代入 $F=p/h$ 并将第二个互补量除以 $h$，得到

$$
0\le p\ \perp\ v_f+\frac{y_n}{h}+\left(\frac1m+\frac{1}{kh^2}\right)p\ge0 .
$$

与硬约束相比，冲量系数增加了 $1/(kh^2)=\alpha/h^2$，其中 $\alpha=1/k$ 为柔度。[XPBD 的离散方程](05-parallel-methods-survey.md)中也有相同的步长缩放。柔度项在收敛解处依然存在，会改变冲量。近端迭代中的移位若作用于相邻迭代量之差，则在不动点处消失。

## 4. 屏障势的严格可行域

在开区间 $y\gt 0$ 上，引入激活距离 $D\gt 0$ 与权重 $\kappa\gt 0$，定义

```math
E_{\rm bar}(y)=\tfrac12 a(y-\bar y)^2+\kappa b(y),\qquad
b(y)=
\begin{cases}
-(y-D)^2\ln(y/D),&0<y<D,\\[2pt]
0,&y\ge D.
\end{cases}
```

由 [3.1 中的导数公式](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)可知，在激活区内 $b'\lt 0,b''\gt 0$。目标函数的一阶导数及其变化率为

$$
g(y)=a(y-\bar y)+\kappa b'(y),\qquad
g'(y)=a+\kappa b''(y)>0 .
$$

若 $\bar y\ge D$，解为 $\bar y$。若 $\bar y\lt D$，则 $g(0^+)=-\infty$， $g(D)=a(D-\bar y)\gt 0$。由连续性与严格单调性， $g$ 在 $(0,D)$ 恰有一个零点 $y_{\rm bar}$，满足

$$
F=-\kappa b'(y_{\rm bar})>0,\qquad y_{\rm bar}=\bar y+F/a>\bar y .
$$

特别地，当 $0\lt \bar y\lt D$ 时，硬约束允许自由预测，屏障势已经产生排斥力。激活距离决定势能开始非零的位置，接触厚度决定计算间隙的几何基准，残差容差则限定数值解对平稳性条件的满足程度。

沿 Newton 方向 $\Delta y=-g/g'$ 作线搜索。若 $\Delta y\lt 0$，严格可行性 $y+\eta\Delta y\gt0$ 要求 $\eta\lt y/(-\Delta y)$。因此可从 $\min(1,\sigma y/(-\Delta y))$ 开始试探并检验下降条件，其中 $0\lt\sigma\lt1$。三维图元运动过程中，最近点可能切换，沿搜索方向的间隙通常不再是仿射函数。此时需要连续碰撞检测（CCD）等方法确定整段路径的可行步长。

## 5. 同一初值下的步末位置与冲量

取 $m=1\ \mathrm{kg}$， $h=0.1\ \mathrm s$， $y_n=0.05\ \mathrm m$， $v_f=-1\ \mathrm{m/s}$。自由预测为 $\bar y=-0.05\ \mathrm m$， $a=100\ \mathrm{N/m}$。软模型取 $k=100\ \mathrm{N/m}$，屏障取 $D=0.04\ \mathrm m$。

| 模型 | 步末位置（米） | 向上冲量（牛顿秒） | 接触条件 |
|---|---:|---:|---|
| 硬约束 | $0$ | $0.5$ | $y\ge0,p\ge0,yp=0$ |
| 单侧弹簧 | $-0.025$ | $0.25$ | $F=-k\min(y,0)$ |
| 屏障 | $0\lt y\lt 0.04$ | $0.5\lt p\lt 0.9$ | $y\gt 0$ 且 $g(y)=0$ |

对任意 $\kappa\gt0$，由 $0\lt y\lt D$ 及 $p=m(y-\bar y)/h$ 可得表中屏障冲量的范围。确定其具体值还需指定 $\kappa$。单侧弹簧的压入深度在此例中为 $0.025\ \mathrm m$，即使残差降至零，该值仍由 $k$ 与 $a$ 的比值决定。

## 6. 多接触系统的耦合与并行分解

多接触系统中，记 $M$ 为广义质量矩阵， $J$ 为法向接触雅可比矩阵， $g^n$ 为初始间隙向量， $u_f$ 为自由广义速度。将法向冲量排列成向量 $p$，则 $u^+=u_f+M^{-1}J^Tp$。在固定接触几何的一阶近似下，步末间隙满足

$$
\frac{g^+}{h}=\frac{g^n}{h}+Ju_f+\underbrace{JM^{-1}J^T}_{D_c}p .
$$

若两个接触作用在同一刚体上，则 $(D_c)_{ij}=J_iM^{-1}J_j^T$ 往往非零。第 $j$ 个冲量会改变第 $i$ 个间隙，独立求解各行仅完成一次局部更新。三种模型在 GPU 上均需处理这一耦合，但所需的通信不同。

- 硬约束可以并行计算各接触的局部投影，随后通过刚体速度或 $D_c p$ 传递冲量的影响。
- 单侧弹簧可以按接触行计算力和局部曲率，再归并至共享刚体的广义力和矩阵块。
- 屏障模型除汇总导数外，还需按候选对计算可行步长。若所有变量共用一个搜索步长，则需对各对给出的步长上界取全局最小值。

## 习题

1. 设两个接触分别属于两个独立仿真环境，证明 $D_c$ 中对应的交叉项为零。
2. 在硬约束模型中，设两条接触行的雅可比、初始间隙与偏置完全相同。分析冲量分配的唯一性。

<details>
<summary>参考解答</summary>

1. 各环境的 $M^{-1}$ 构成相互独立的对角块，两个雅可比行的非零元分属不同块，故 $J_iM^{-1}J_j^T=0$。
2. 重复接触使 $D_c$ 出现相同的行和列，因而矩阵奇异。两行对广义冲量的贡献为 $J_i^T(p_i+p_j)$。若接触激活且总冲量为正，则任意保持总和不变的非负分配都给出同一广义速度和间隙。

</details>

[下一篇 · 6.4 批量线性求解与逐环境停止判据](04-batched-solves-and-stopping.md)
