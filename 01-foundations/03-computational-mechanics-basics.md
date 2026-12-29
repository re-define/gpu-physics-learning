# 1.3 动力学时间离散与有限元组装

[目录](../README.md) · [先修 · 两质点手算](../00-primer/02-two-particles-one-step.md) · [先修 · Newton 法](02-optimization-and-kkt-theory.md)

## 1. 线性振子的稳定性与离散误差

考虑以笛卡尔坐标描述的质点系统。设质量矩阵 $M$ 固定且对称正定，内力由位置势能导出，外力在当前时间步内给定，则连续运动方程为

$$
\mathbf{M}\ddot{\mathbf{x}}(t) = -\nabla \Psi(\mathbf{x}(t)) + \mathbf{f}_{\text{ext}}
$$

其中 $\mathbf{x}(t)$ 是位置， $\mathbf v(t)=\dot{\mathbf x}(t)$ 是速度， $\Psi(\mathbf{x})$ 是内力对应的势能，可包括弹性势能与接触势垒。 $\mathbf f_{\rm ext}$ 表示另行给定的外力。

### 1.1 前向欧拉、后向欧拉与辛欧拉格式

取一维弹簧振子 $m\ddot x=-kx$， $m,k\gt 0$，固有角频率 $\omega=\sqrt{k/m}$。将位置和速度组成状态向量，可得一阶系统

```math
\begin{bmatrix} \dot{x} \\ \dot{v} \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ -\omega^2 & 0 \end{bmatrix} \begin{bmatrix} x \\ v \end{bmatrix}
```

若单步映射为 $s_{n+1}=G s_n$，则经过 $n$ 步后状态为 $G^ns_0$。设 $\mu$ 为 $G$ 的特征值，则对应特征方向的系数变为初值的 $\mu^n$ 倍。当特征值为复数 $a+ib$ 时， $i^2=-1$，复数的模 $\sqrt{a^2+b^2}$ 刻画了该分量的单步放大倍数。不同的欧拉格式在离散时刻的选取上有所区别。

由 $Gq=\mu q$ 且 $q\ne0$ 可知 $G-\mu I$ 不可逆。设 $G$ 的两行分别为 $(a,b)$ 和 $(c,d)$。由二阶行列式公式，特征方程为

$$
\det(G-\mu I)=(a-\mu)(d-\mu)-bc
=\mu^2-(a+d)\mu+(ad-bc)=0.
$$

其中 $\det G=ad-bc$。当判别式 $(a+d)^2-4(ad-bc)$ 为负时，两个根互为复共轭，乘积就是模长的平方。

**前向欧拉**采用当前时刻 $t_n$ 的力和速度，更新至 $t_{n+1}=t_n+h$，

```math
\begin{bmatrix} x_{n+1} \\ v_{n+1} \end{bmatrix} = \begin{bmatrix} 1 & h \\ -h\omega^2 & 1 \end{bmatrix} \begin{bmatrix} x_n \\ v_n \end{bmatrix} = \mathbf{G}_{\text{exp}} \begin{bmatrix} x_n \\ v_n \end{bmatrix}
```

将 $G_{\rm exp}$ 的四个系数代入特征方程，得到 $\mu_\pm=1\pm ih\omega$，其模长为

$$
|\mu| = \sqrt{1 + h^2 \omega^2} > 1 \quad (\forall h > 0)
$$

对此无阻尼振子，任意正步长都使非零振幅长期增长。将 $x_{n+1}=x_n+hv_n$ 和 $v_{n+1}=v_n-h\omega^2x_n$ 代入 $\tfrac m2(v^2+\omega^2x^2)$，交叉项抵消，故每步机械能变为前一步的 $1+h^2\omega^2$ 倍。

**后向欧拉**同时使用 $t_{n+1}$ 的力和速度，因而需联立求解

$$
x_{n+1} = x_n + h v_{n+1}, \qquad v_{n+1} = v_n - h \omega^2 x_{n+1}
$$

令 $s_n=(x_n,v_n)^T$。将未知量移到左侧，得到

```math
\begin{bmatrix}1&-h\\h\omega^2&1\end{bmatrix}s_{n+1}=s_n,
\qquad G_{\rm imp}=\frac{1}{1+h^2\omega^2}
\begin{bmatrix}1&h\\-h\omega^2&1\end{bmatrix}.
```

因此 $G_{\rm imp}=G_{\rm exp}/(1+h^2\omega^2)$，其特征值也按相同比例缩小，

```math
\mu = \frac{1 \pm i h\omega}{1 + h^2\omega^2} \implies |\mu| = \frac{1}{\sqrt{1 + h^2\omega^2}} < 1 \quad (\forall h > 0,\; \forall \omega > 0)
```

对无阻尼线性振子，后向欧拉在任意正步长下均引入数值耗散。每步机械能衰减至前一步的 $1/(1+h^2\omega^2)$ 倍。步长过大时，振幅衰减会掩盖实际振动。对线性弹簧，隐式更新仅需求解线性系统，而非线性势能通常需要迭代求解。

**辛欧拉**先取 $v_{n+1}=v_n-h\omega^2x_n$，再取 $x_{n+1}=x_n+h v_{n+1}$。代入得到

```math
G_{\rm sym}=\begin{bmatrix}1-h^2\omega^2&h\\-h\omega^2&1\end{bmatrix},
\qquad
\mu^2-(2-h^2\omega^2)\mu+1=0 .
```

当 $0\lt h\omega\lt 2$，判别式 $h^2\omega^2(h^2\omega^2-4)\lt 0$，两根互为共轭且乘积为一，故模长均为一。临界点 $h\omega=2$ 出现重根，通常有线性增长。超过临界值则有一根的模大于一。

### 1.2 振幅与相位误差算例

当 $m=1,k=100,h=1/2$ 时， $h\omega=5$。从 $x_0=1,v_0=0$ 开始，前向欧拉得到 $(x_1,v_1)=(1,-50)$、 $(x_2,v_2)=(-24,-100)$。后向欧拉得到 $(1/26,-50/26)$，第二步得到 $x_2=-24/676$。此时解析解 $x(t)=\cos(10t)$ 振幅仍为一。可见，稳定性仅约束误差的增长方式，相位误差与振幅衰减还须单独分析。

## 2. 后向欧拉与增量势

对第 1 节的多维动力学系统，后向欧拉离散为

```math
\begin{cases}
\mathbf{x}^{n+1} = \mathbf{x}^n + h \mathbf{v}^{n+1} \\[2pt]
\mathbf{M}(\mathbf{v}^{n+1} - \mathbf{v}^n) = h\big(-\nabla \Psi(\mathbf{x}^{n+1}) + \mathbf{f}_{\text{ext}}\big)
\end{cases}
```

两式联立后可消去速度未知量。
由第一式得到 $\mathbf{v}^{n+1} = \frac{1}{h}(\mathbf{x}^{n+1} - \mathbf{x}^n)$。代入第二式，两边同乘 $h$，得到

$$
\mathbf{M}(\mathbf{x}^{n+1} - \mathbf{x}^n - h\mathbf{v}^n) + h^2 \nabla \Psi(\mathbf{x}^{n+1}) - h^2 \mathbf{f}_{\text{ext}} = \mathbf{0}
$$

令内力为零，用同一积分格式定义预测位置

$$
\hat{\mathbf{x}} := \mathbf{x}^n + h \mathbf{v}^n + h^2 \mathbf{M}^{-1}\mathbf{f}_{\text{ext}}
$$

将预测位置代回得

$$
\mathbf{M}(\mathbf{x}^{n+1} - \hat{\mathbf{x}}) + h^2 \nabla \Psi(\mathbf{x}^{n+1}) = \mathbf{0}
$$

该方程等价于下列增量势的驻点条件。

$$
E(\mathbf{x}) := \underbrace{\frac{1}{2}(\mathbf{x} - \hat{\mathbf{x}})^\top \mathbf{M} (\mathbf{x} - \hat{\mathbf{x}})}_{\text{偏离预测位置的代价}} + \underbrace{h^2 \Psi(\mathbf{x})}_{\text{按步长平方缩放的势能}}
$$

增量势 $E$ 的量纲为能量乘时间平方。除以 $h^2$ 可恢复能量量纲，驻点保持不变。当 $E$ 为凸函数时， $\nabla E(x^{n+1})=0$ 给出全局极小点，强凸性进一步保证其唯一性。在非凸情形下，驻点也可能是鞍点或局部极大点。对驻点方程线性化，得到 [Newton 线性系统](02-optimization-and-kkt-theory.md)

$$
\left(M+h^2\nabla^2\Psi(x_j)\right)d_j
=-M(x_j-\hat x)-h^2\nabla\Psi(x_j).
$$

若势能具有负曲率，质量项未必足以保证左侧矩阵正定。采用投影或正则化时，近似矩阵用于构造搜索方向，收敛判据仍应针对原方程的残差。质量随构型变化、速度相关摩擦及陀螺项均超出上述假设的适用范围。

## 3. 四面体单元的变形梯度与节点力

### 3.1 线性四面体的变形梯度

三维实体可离散为四面体单元，布料表面则常用三角形单元。以单个四面体为例，记 4 个顶点在初始无应力状态（材料空间）的坐标为 $\mathbf{X}_0, \mathbf{X}_1, \mathbf{X}_2, \mathbf{X}_3 \in \mathbb{R}^3$，在当前变形状态（世界空间）的坐标为 $\mathbf{x}_0, \mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3 \in \mathbb{R}^3$。

设单元内的形变为仿射映射 $\mathbf{x}(\mathbf{X}) = \mathbf{F}\mathbf{X} + \mathbf{t}$。以顶点 0 为公共起点，将参考构型中的三条边 $\mathbf{X}_1-\mathbf{X}_0, \mathbf{X}_2-\mathbf{X}_0, \mathbf{X}_3-\mathbf{X}_0$ 及其变形后的对应边分别组成 $3\times 3$ 矩阵

```math
\begin{aligned}
D_m&=[X_1-X_0,\ X_2-X_0,\ X_3-X_0],\\[2pt]
D_s&=[x_1-x_0,\ x_2-x_0,\ x_3-x_0].
\end{aligned}
```

由于 $\mathbf{x}_i - \mathbf{x}_0 = \mathbf{F}(\mathbf{X}_i - \mathbf{X}_0)$，故 $D_s=FD_m$。当 $D_m$ 可逆时，单元内的变形梯度为常矩阵

$$
\mathbf{F} = \mathbf{D}_s \mathbf{D}_m^{-1} \in \mathbb{R}^{3\times 3}
$$

参考四面体不退化等价于 $\det D_m\ne0$。 $D_m^{-1}$ 可预计算。对固定参考单元， $F$ 对当前顶点位置是线性的。 $J=\det F$ 为有向体积比。 $J=0$ 表示单元退化， $J\lt 0$ 表示翻转。旋转不变性要求 $\psi(RF)=\psi(F)$，因此 $\psi(R)=\psi(I)$。通常将无应力参考态能量设为零。

二维情形可用参考三角形 $(0,0),(1,0),(0,1)$ 说明。此时 $D_m=I_2$，变形梯度的两列即变形后的两条边向量。

| $F$ | $F^TF$ | $J$ | 判断 |
|---|---|---:|---|
| 两列为 $(0,1)^T$ 和 $(-1,0)^T$ | $I$ | 1 | 纯旋转 |
| $\operatorname{diag}(2,1)$ | $\operatorname{diag}(4,1)$ | 2 | 面积加倍 |
| $\operatorname{diag}(-1,1)$ | $I$ | −1 | 反射， $F^TF$ 与纯旋转相同 |

### 3.2 材料能量密度与小应变极限

在 $J\gt 0$ 的三维弹性体中，客观性允许用 $C=F^TF$ 描述形变。各向同性材料可用其不变量，例如 $I_1=\operatorname{tr}C$ 和 $\det C=J^2$。各向异性材料还会用材料方向 $n$，例如 $\Vert Fn\Vert^2=n^TCn$。不同文献的不变量编号可能不同，比较时以定义式为准。

考虑一种简化的稳定型 Neo-Hookean 多项式模型。令 $E_Y$ 为杨氏模量， $\nu$ 为泊松比， $\mu=E_Y/[2(1+\nu)]$、 $\lambda_L=E_Y\nu/[(1+\nu)(1-2\nu)]$ 为小应变 Lamé 常数。取

$$
\psi(F)=\frac{\mu}{2}(\Vert F\Vert_F^2-3)-\mu(J-1)+\frac{\beta}{2}(J-1)^2,
\qquad \beta=\lambda_L+\mu .
$$

体积罚系数 $\beta$ 与小应变 Lamé 常数 $\lambda_L$ 的区别可由应力线性化说明。利用行列式导数 $\partial J/\partial F=\operatorname{cof}F$（余子式矩阵），可得第一类 Piola–Kirchhoff 应力

$$
P=\frac{\partial\psi}{\partial F}
=\mu F+[\beta(J-1)-\mu]\operatorname{cof}F .
$$

在 $F=I$ 有 $P=0$。令 $F=I+H$，保留一阶项， $J\approx1+\operatorname{tr}H$， $\operatorname{cof}F=JF^{-T}\approx I+(\operatorname{tr}H)I-H^T$。代回得

$$
P\approx\mu(H+H^T)+(\beta-\mu)(\operatorname{tr}H)I.
$$

与小应变线弹性模型比较可得 $\beta-\mu=\lambda_L$，这说明了体积罚系数中附加剪切模量的来源。该多项式在 $J=0$ 处仍取有限值，因而无法单独排除单元翻转。不同变体的能量和参数化见[稳定型材料的补充推导](https://www.tkim.graphics/NEO/stable_neo_hookean_supplement.pdf)。

### 3.3 势能变分与节点力组装

参考体积 $V_e=|\det D_m|/6$，单元势能 $\Psi_e=V_e\psi(F)$。对矩阵定义 $A:B=\operatorname{tr}(A^TB)$，即对应元素乘积之和。由 $\delta F=\delta D_s D_m^{-1}$ 与迹的循环性，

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

四个节点力的和为零，体现单元平移不变性。令 $R_e$ 为从全局自由度提取单元节点坐标的矩阵， $K_e$ 为单元势能的 Hessian。全局内力和刚度矩阵分别为 $f=\sum_e R_e^Tf_e$ 和 $K=\sum_e R_e^TK_eR_e$。各单元可独立计算 $F,P,G$，但相邻单元会向相同的节点写入贡献，需采用[按节点收集或按单元散射](../00-primer/03-from-equations-to-gpu.md)的方式归并。单元能量及其变分的详细推导见[三维有限元形变与弹性](https://phys-sim-book.github.io/finite-element-method/3d-elastodynamics/elasticity.html)。

## 4. 约简坐标与最大坐标

### 4.1 约简坐标中的广义速度

对于树状机构，关节约束可直接编码在广义坐标中。以 $q$ 表示位形、 $u$ 表示独立广义速度，连续运动方程可写为

$$
\dot q=N(q)u,\qquad M(q)\dot u+c(q,u)=\tau+J_c(q)^T\lambda_c .
$$

此处各项采用连续时间的广义力量纲， $c$ 含惯性偏置与按约定移到左侧的重力。纯标量关节可取 $u=\dot q$。若浮动基座用三维平移和四元数，位形有 7 个存储分量，速度只有 6 个。再引入 29 个单自由度关节后， $n_q=36,n_v=35$。闭环可选生成树，再对其余连接施加闭合约束，也可选择局部独立坐标。计算代价取决于树结构与求解方法。

### 4.2 最大坐标中的显式约束

每个刚体单独保留质心速度 $v_i$ 和世界角速度 $\omega_i$，再通过约束关联。以质心为参考，世界系质量矩阵为

```math
\mathbf{M} = \operatorname{diag}(\mathbf{M}_1, \dots, \mathbf{M}_{n_b}), \qquad \mathbf{M}_i = \begin{bmatrix} m_i \mathbf{I}_3 & \mathbf{0} \\ \mathbf{0} & \mathbf{R}_i \mathbf{I}_i^b \mathbf{R}_i^\top \end{bmatrix}
```

$R_i$ 将刚体系向量变换至世界系。各个块可独立作用或求解。关节位置关系 $c_b(q)=0$ 给出速度约束 $J_bu=0$，其中 $J_b=(\partial c_b/\partial q)N(q)$。闭环与普通关节都可写成行约束，冗余行则可能使约束空间矩阵奇异。离散化后需监控位置漂移。

| 比较项 | 约简坐标 | 最大坐标 |
|---|---|---|
| 速度未知量 | 由基座和关节自由度决定 | 每刚体 6 个 |
| 耦合来源 | 树上传递及附加约束 | 显式的关节和接触约束 |
| 可并行部分 | 不同分支、多个独立世界 | 刚体质量块、约束行和多个世界 |
| 数值与实现条件 | 回路闭合、雅可比和树依赖 | 秩亏、位置漂移和约束迭代代价 |

## 习题

1. 给定 $m=1,k=100,h=0.1$，比较三种欧拉格式对无阻尼振子的单步放大因子。
2. 说明客观性条件 $\psi(RF)=\psi(F)$ 对反射的约束范围，并给出判断单元翻转的依据。
3. 设两个四面体共享一个顶点，分析按单元并行组装时的写冲突。

<details>
<summary>参考解答</summary>

1. $h\omega=1$，三种格式的特征值模长分别为 $\sqrt2$、 $1/\sqrt2$ 和 $1$。前向欧拉的机械能每步增至原来的 2 倍，后向欧拉则降至原来的 $1/2$。辛欧拉在此步长下的机械能有界，但一般不逐步守恒。
2. 客观性只约束正旋转。反射也可能保持 $F^TF$。须另外检查 $\det F$ 及整个更新路径。
3. 计算单元内部 $F,P$ 不冲突，累加到同一全局节点力或同一刚度块时需要归并。

</details>

[下一节 · 1.4 GPU 执行模型与性能分析](04-gpu-architecture-and-roofline.md)
