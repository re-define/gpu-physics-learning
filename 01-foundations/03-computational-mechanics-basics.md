# 1.3 计算力学：时间积分、增量势与有限元组装

[目录](../README.md) · [先修：两质点手算](../00-primer/02-two-particles-one-step.md) · [先修：Newton 法](02-optimization-and-kkt-theory.md)

## 1. 振子揭示的稳定性与精度差别

考虑笛卡尔位置坐标、固定对称正定质量矩阵 $M$、步内给定的外力以及保守内力。连续动力学为

$$
\mathbf{M}\ddot{\mathbf{x}}(t) = -\nabla \Psi(\mathbf{x}(t)) + \mathbf{f}_{\text{ext}}
$$

其中 $\mathbf{x}(t)$ 是位置， $\mathbf{v}(t) = \dot{\mathbf{x}}(t)$ 是速度， $\Psi(\mathbf{x})$ 是总势能（如弹性势能、接触势垒）。

### 1.1 前向、后向与辛欧拉

取一维弹簧振子 $m\ddot x=-kx$， $m,k\gt 0$，固有角频率 $\omega=\sqrt{k/m}$。把位置和速度并成一个状态，

```math
\begin{bmatrix} \dot{x} \\ \dot{v} \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ -\omega^2 & 0 \end{bmatrix} \begin{bmatrix} x \\ v \end{bmatrix}
```

若离散一步写成 $s_{n+1}=G s_n$，连续 $n$ 步就是 $G^ns_0$。特征方向会乘上 $\mu^n$， $\mu$ 为 $G$ 的特征值。复数 $a+ib$ 满足 $i^2=-1$，其模为 $\sqrt{a^2+b^2}$，决定反复相乘时长度如何变化。以下三种格式的差别在取哪个时刻的力和速度。

**怎样求两行矩阵的特征值？** 由 $Gq=\mu q$ 且 $q\ne0$ 可知 $G-\mu I$ 不可逆。设 $G$ 的两行分别为 $(a,b)$ 和 $(c,d)$。两行消元得到条件

$$
\det(G-\mu I)=(a-\mu)(d-\mu)-bc
=\mu^2-(a+d)\mu+(ad-bc)=0.
$$

这里用到二阶行列式 $\det G=ad-bc$。当判别式 $(a+d)^2-4(ad-bc)$ 为负时，两个根互为复共轭，乘积就是模长的平方。

**前向欧拉**用当前时刻 $t_n$ 的力和速度，直接求 $t_{n+1}=t_n+h$ 的状态，

```math
\begin{bmatrix} x_{n+1} \\ v_{n+1} \end{bmatrix} = \begin{bmatrix} 1 & h \\ -h\omega^2 & 1 \end{bmatrix} \begin{bmatrix} x_n \\ v_n \end{bmatrix} = \mathbf{G}_{\text{exp}} \begin{bmatrix} x_n \\ v_n \end{bmatrix}
```

把 $G_{\rm exp}$ 的四个系数代入上式，得到 $(1 - \mu)^2 + h^2 \omega^2 = 0 \implies \mu = 1 \pm i h \omega$，其模长为

$$
|\mu| = \sqrt{1 + h^2 \omega^2} > 1 \quad (\forall h > 0)
$$

对此无阻尼振子，任意正步长都使非零振幅长期增长。把 $x_{n+1}=x_n+hv_n$ 和 $v_{n+1}=v_n-h\omega^2x_n$ 代入 $\tfrac m2(v^2+\omega^2x^2)$，交叉项抵消，得到每步机械能乘 $1+h^2\omega^2$。

**后向欧拉**同时使用 $t_{n+1}$ 的力和速度，因而需联立求解

$$
x_{n+1} = x_n + h v_{n+1}, \qquad v_{n+1} = v_n - h \omega^2 x_{n+1}
$$

令 $s_n=(x_n,v_n)^T$。把未知量移到左侧，得到

```math
\begin{bmatrix}1&-h\\h\omega^2&1\end{bmatrix}s_{n+1}=s_n,
\qquad G_{\rm imp}=\frac{1}{1+h^2\omega^2}
\begin{bmatrix}1&h\\-h\omega^2&1\end{bmatrix}.
```

因此 $G_{\rm imp}=G_{\rm exp}/(1+h^2\omega^2)$，其特征值也按相同比例缩小，

```math
\mu = \frac{1 \pm i h\omega}{1 + h^2\omega^2} \implies |\mu| = \frac{1}{\sqrt{1 + h^2\omega^2}} < 1 \quad (\forall h > 0,\; \forall \omega > 0)
```

对此模型，后向欧拉在任意正步长下都衰减，机械能每步乘 $1/(1+h^2\omega^2)$。大步长可能抹掉重要振动。线性弹簧只需求解线性系统，非线性势能通常需要内层迭代。

**辛欧拉**先取 $v_{n+1}=v_n-h\omega^2x_n$，再取 $x_{n+1}=x_n+h v_{n+1}$。代入得到

```math
G_{\rm sym}=\begin{bmatrix}1-h^2\omega^2&h\\-h\omega^2&1\end{bmatrix},
\qquad
\mu^2-(2-h^2\omega^2)\mu+1=0 .
```

当 $0\lt h\omega\lt 2$，判别式 $h^2\omega^2(h^2\omega^2-4)\lt 0$，两根互为共轭且乘积为一，故模长均为一。临界点 $h\omega=2$ 出现重根，通常有线性增长。超过临界值则有一根的模大于一。

**手算。** 当 $m=1,k=100,h=1/2$ 时， $h\omega=5$。从 $x_0=1,v_0=0$ 开始，前向欧拉得到 $(x_1,v_1)=(1,-50)$、 $(x_2,v_2)=(-24,-100)$。后向欧拉得到 $(1/26,-50/26)$，再一步 $x_2=-24/676$。此时解析解 $x(t)=\cos(10t)$ 振幅仍为一。因此判断稳定性后还需判断相位与耗散。

## 2. 后向欧拉与增量势

回到一般多维系统，后向隐式欧拉离散格式为

```math
\begin{cases}
\mathbf{x}^{n+1} = \mathbf{x}^n + h \mathbf{v}^{n+1} \\[2pt]
\mathbf{M}(\mathbf{v}^{n+1} - \mathbf{v}^n) = h\big(-\nabla \Psi(\mathbf{x}^{n+1}) + \mathbf{f}_{\text{ext}}\big)
\end{cases}
```

消去速度，可以只求解位置。
由第一式解出 $\mathbf{v}^{n+1} = \frac{1}{h}(\mathbf{x}^{n+1} - \mathbf{x}^n)$，代入第二式并两边同乘 $h$，

$$
\mathbf{M}(\mathbf{x}^{n+1} - \mathbf{x}^n - h\mathbf{v}^n) + h^2 \nabla \Psi(\mathbf{x}^{n+1}) - h^2 \mathbf{f}_{\text{ext}} = \mathbf{0}
$$

令内力为零，用同一种后向欧拉格式得到预测位置

$$
\hat{\mathbf{x}} := \mathbf{x}^n + h \mathbf{v}^n + h^2 \mathbf{M}^{-1}\mathbf{f}_{\text{ext}}
$$

将预测位置代回得

$$
\mathbf{M}(\mathbf{x}^{n+1} - \hat{\mathbf{x}}) + h^2 \nabla \Psi(\mathbf{x}^{n+1}) = \mathbf{0}
$$

这恰好是以下标量函数的梯度为零，

$$
E(\mathbf{x}) := \underbrace{\frac{1}{2}(\mathbf{x} - \hat{\mathbf{x}})^\top \mathbf{M} (\mathbf{x} - \hat{\mathbf{x}})}_{\text{偏离预测位置的代价}} + \underbrace{h^2 \Psi(\mathbf{x})}_{\text{按步长平方缩放的势能}}
$$

这里 $E$ 的量纲是能量乘时间平方。将整个式子除以 $h^2$ 只改变尺度，不改变驻点。因此后向欧拉方程与 $\nabla E(x^{n+1})=0$ 等价。若 $E$ 凸，驻点就是全局极小点。若 $E$ 强凸则解唯一。若 $E$ 非凸，求局部极小是选择稳定分支的一种办法，驻点也可能是鞍点。对 $E$ 再求导得到 [Newton 线性系统](02-optimization-and-kkt-theory.md)，

$$
\left(M+h^2\nabla^2\Psi(x_j)\right)d_j
=-M(x_j-\hat x)-h^2\nabla\Psi(x_j).
$$

若势能曲率有负方向，质量项未必足以使左侧正定。使用投影或正则化时，必须区别当前搜索方向用的近似矩阵和原方程的残差。随位置变化的质量、速度相关摩擦和陀螺项需要另行建模。这里的推导不能直接覆盖任意刚体引擎。

## 3. 从四面体形变到 GPU 上的节点力

### 3.1 变形梯度（Deformation Gradient） $\mathbf{F}$

将三维连续体离散为大量四面体单元（布料则为三角形单元）。以单个四面体为例，记 4 个顶点在初始无应力状态（材料空间）的坐标为 $\mathbf{X}_0, \mathbf{X}_1, \mathbf{X}_2, \mathbf{X}_3 \in \mathbb{R}^3$，在当前变形状态（世界空间）的坐标为 $\mathbf{x}_0, \mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3 \in \mathbb{R}^3$。

假设单元内部形变是仿射映射 $\mathbf{x}(\mathbf{X}) = \mathbf{F}\mathbf{X} + \mathbf{t}$，分别用 $\mathbf{X}_1-\mathbf{X}_0, \mathbf{X}_2-\mathbf{X}_0, \mathbf{X}_3-\mathbf{X}_0$ 构造 $3\times 3$ 边矩阵，

```math
\begin{aligned}
D_m&=[X_1-X_0,\ X_2-X_0,\ X_3-X_0],\\[2pt]
D_s&=[x_1-x_0,\ x_2-x_0,\ x_3-x_0].
\end{aligned}
```

由于 $\mathbf{x}_i - \mathbf{x}_0 = \mathbf{F}(\mathbf{X}_i - \mathbf{X}_0)$，立得线性四面体内的恒定**变形梯度矩阵**

$$
\mathbf{F} = \mathbf{D}_s \mathbf{D}_m^{-1} \in \mathbb{R}^{3\times 3}
$$

要求参考四面体不退化，即 $\det D_m\ne0$。 $D_m^{-1}$ 可预计算。对固定参考单元， $F$ 对当前顶点位置是线性的。 $J=\det F$ 为有向体积比。 $J=0$ 表示压扁， $J\lt 0$ 表示翻转。旋转不变性要求 $\psi(RF)=\psi(F)$，因此 $\psi(R)=\psi(I)$。通常将无应力参考态能量设为零。

**二维检查。** 取参考三角形 $(0,0),(1,0),(0,1)$，则 $D_m=I_2$。三种形变直接由当前两条边拼成。

| $F$ | $F^TF$ | $J$ | 判断 |
|---|---|---:|---|
| 两列为 $(0,1)^T$ 和 $(-1,0)^T$ | $I$ | 1 | 纯旋转 |
| $\operatorname{diag}(2,1)$ | $\operatorname{diag}(4,1)$ | 2 | 面积加倍 |
| $\operatorname{diag}(-1,1)$ | $I$ | −1 | 发生反射，单看 $F^TF$ 检不出翻转 |

### 3.2 选择材料能量并核对系数

在 $J\gt 0$ 的三维弹性体中，客观性允许用 $C=F^TF$ 描述形变。各向同性材料可用其不变量，例如 $I_1=\operatorname{tr}C$ 和 $\det C=J^2$。各向异性材料还会用材料方向 $n$，例如 $\Vert Fn\Vert^2=n^TCn$。不同论文的不变量编号有差异，先读表达式。

举一个简化的稳定型 Neo-Hookean 多项式例子。令 $E_Y$ 为杨氏模量， $\nu$ 为泊松比， $\mu=E_Y/[2(1+\nu)]$、 $\lambda_L=E_Y\nu/[(1+\nu)(1-2\nu)]$ 为小应变 Lamé 常数。取

$$
\psi(F)=\frac{\mu}{2}(\Vert F\Vert_F^2-3)-\mu(J-1)+\frac{\beta}{2}(J-1)^2,
\qquad \beta=\lambda_L+\mu .
$$

这里特意区分体积罚系数 $\beta$ 和 $\lambda_L$。用 $\partial J/\partial F=\operatorname{cof}F$（余子式矩阵），得到第一类 Piola 应力

$$
P=\frac{\partial\psi}{\partial F}
=\mu F+[\beta(J-1)-\mu]\operatorname{cof}F .
$$

在 $F=I$ 有 $P=0$。令 $F=I+H$，保留一阶项， $J\approx1+\operatorname{tr}H$， $\operatorname{cof}F=JF^{-T}\approx I+(\operatorname{tr}H)I-H^T$。代回得

$$
P\approx\mu(H+H^T)+(\beta-\mu)(\operatorname{tr}H)I.
$$

要得到线弹性系数 $\lambda_L$，需要 $\beta-\mu=\lambda_L$。这个多项式在 $J=0$ 处仍有限，不能仅靠它保证单元不翻转。可对读[稳定型材料的补充推导](https://www.tkim.graphics/NEO/stable_neo_hookean_supplement.pdf)，注意不同变体的能量和参数化。

### 3.3 为什么一个单元给出四个节点力

参考体积 $V_e=|\det D_m|/6$，单元势能 $\Psi_e=V_e\psi(F)$。对矩阵定义 $A:B=\operatorname{tr}(A^TB)$，就是对应元素乘积求和。由 $\delta F=\delta D_s D_m^{-1}$ 与迹的循环性，

$$
\delta\Psi_e=V_e P:\delta F
=\big(V_e P D_m^{-T}\big):\delta D_s .
$$

令 $G=V_e P D_m^{-T}=[g_1,g_2,g_3]$。由于 $D_s$ 的第 $i$ 列是 $x_i-x_0$，有

$$
\delta\Psi_e=\sum_{i=1}^3 g_i^T(\delta x_i-\delta x_0),
\qquad
f_i=-g_i\ (i=1,2,3),\qquad f_0=g_1+g_2+g_3 .
$$

四个力之和为零。若以 $R_e$ 从全局位置提取四个节点， $f=\sum_e R_e^Tf_e$， $K=\sum_e R_e^TK_eR_e$。每个单元独立求 $F,P,G$，回写节点时相邻单元会共享输出，正对应 [0.3 的收集与散射](../00-primer/03-from-equations-to-gpu.md)。进一步阅读[三维有限元形变与弹性](https://phys-sim-book.github.io/finite-element-method/3d-elastodynamics/elasticity.html)。

## 4. 约简坐标与最大坐标

### 4.1 约简坐标

把树状机构的关节约束编码到坐标里。以 $q$ 表示位形、 $u$ 表示独立广义速度，

$$
\dot q=N(q)u,\qquad M(q)\dot u+c(q,u)=\tau+J_c(q)^T\lambda_c .
$$

这里用连续时间的力， $c$ 含惯性偏置与按约定移到左侧的重力。纯标量关节可取 $u=\dot q$。若浮动基座用三维平移和四元数，位形有 7 个存储分量，速度只有 6 个。加 29 个单自由度关节后， $n_q=36,n_v=35$。闭环可选生成树，再对其余连接施加闭合约束，也可选择局部独立坐标。计算代价取决于树结构与求解方法。

### 4.2 最大坐标

每个刚体单独保留质心速度 $v_i$ 和世界角速度 $\omega_i$，再通过约束关联。以质心为参考，世界系质量矩阵为

```math
\mathbf{M} = \operatorname{diag}(\mathbf{M}_1, \dots, \mathbf{M}_{n_b}), \qquad \mathbf{M}_i = \begin{bmatrix} m_i \mathbf{I}_3 & \mathbf{0} \\ \mathbf{0} & \mathbf{R}_i \mathbf{I}_i^b \mathbf{R}_i^\top \end{bmatrix}
```

$R_i$ 把刚体系向量变到世界系。各个块可独立作用或求解。关节位置关系 $c_b(q)=0$ 给出速度约束 $J_bu=0$，其中 $J_b=(\partial c_b/\partial q)N(q)$。闭环与普通关节都可写成行约束，冗余行则可能使约束空间矩阵奇异。离散化后需监控位置漂移。

| 比较项 | 约简坐标 | 最大坐标 |
|---|---|---|
| 速度未知量 | 由基座和关节自由度决定 | 每刚体 6 个 |
| 主要联系 | 树上传递及附加约束 | 显式的关节和接触约束 |
| 并行机会 | 不同分支、多个独立世界 | 刚体质量块、约束行和多个世界 |
| 需要检查 | 回路闭合、雅可比和树依赖 | 秩亏、位置漂移和约束迭代代价 |

## 自测

1. $m=1,k=100,h=0.1$ 时三种欧拉法对无阻尼振子各有什么表现？
2. 为什么 $\psi(RF)=\psi(F)$ 不能单独排除反射？
3. 若两个四面体共用一个顶点，按单元并行时哪个环节可能冲突？

<details>
<summary>核对答案</summary>

1. $h\omega=1$。前向欧拉机械能每步乘 2，后向欧拉乘 $1/2$，辛欧拉的两根模长均为 1。
2. 客观性只约束正旋转。反射也可能保持 $F^TF$。须另外检查 $\det F$ 及整个更新路径。
3. 计算单元内部 $F,P$ 不冲突，累加到同一全局节点力或同一刚度块时需要归并。

</details>

> **下一篇**：[1.4 GPU 硬件微架构、Roofline 与 CUDA Graph](04-gpu-architecture-and-roofline.md)
