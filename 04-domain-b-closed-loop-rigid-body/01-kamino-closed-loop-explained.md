# 4.1 Kamino 的闭环多刚体方程与 GPU 并行

一条腿上有两个连杆同时连接到同一块脚板。沿任一路径算出的脚板位置都应相同。这个几何要求怎样变成线性系统的一行？脚板一旦接触地面，冲量又如何经过两条路径传回驱动关节？

先读 [1.5 刚体雅可比](../01-foundations/05-3d-rotations-rigid-body-and-jacobians.md) 和 [2.3 摩擦接触](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md)。本文依据 [Kamino v2 正文与附录 A](https://arxiv.org/html/2603.16536v2)，推导中沿用本讲义的冲量正号。Newton 在本章指物理引擎，Newton 迭代则指求根算法。

## 1. 从两条路径到一行约束

考虑平面机构。在两个固定点 $a,b$ 上分别接一根长度 $l_1,l_2$ 的杆，要求活动端重合。令 $t(\theta)=(\cos\theta,\sin\theta)^T$，闭合条件为

$$
f(\theta_1,\theta_2)=a+l_1t(\theta_1)-b-l_2t(\theta_2)=0 .
$$

这是两条标量约束。为突出局部闭合，这个例子没有再加驱动自由度。求导得到

```math
\dot f=J_b\dot\theta,\qquad
J_b=\begin{bmatrix}
-l_1\sin\theta_1& l_2\sin\theta_2\\[2pt]
 l_1\cos\theta_1&-l_2\cos\theta_2
\end{bmatrix},\qquad
\det J_b=l_1l_2\sin(\theta_1-\theta_2).
```

两杆共线时行列式为零。即使约束的条数没有变，独立约束数也可能随构型变化。线性化在该姿态允许的瞬时运动，未必都能延伸成有限运动。

在三维系统中可以选一棵生成树，用约简坐标自动满足树上关节，再补闭合等式。Kamino 采用最大坐标，为每个动态刚体独立保留质心位置、单位四元数和六维速度 $u_i=(v_i,\omega_i)$，用约束描述关节。两种表示都能描述闭环，区别在于哪些条件已被坐标消去。

以世界坐标表示角速度， $N$ 个动态刚体的速度为 $u\in\mathbb R^{6N}$。在当前姿态冻结

```math
M=\operatorname{diag}(M_1,\ldots,M_N),\qquad
M_i=\begin{bmatrix}m_iI_3&0\\0&R_i I_{i,\rm body}R_i^T\end{bmatrix}.
```

$R_i$ 为旋转矩阵。四元数有四个存储分量，角速度只有三个独立分量。世界系惯量随姿态改变，陀螺项需计入动力学。固定地面等已知运动通常移到右端。

## 2. 位置误差如何进入速度方程

用 $q\oplus h u$ 表示按速度推进位姿，旋转通过指数映射或相应四元数更新。以一阶步为例，

$$
f(q\oplus h u^+)=f(q)+hJ_bu^++O(h^2).
$$

若只要求 $J_bu^+=0$，已有的位置误差会保留。令 $J_bu^+=-\beta f(q)/h$，则

$$
f(q^+)=(1-\beta)f(q)+O(h^2).
$$

这解释了 Baumgarte 稳定化。取 $h=0.01\ \mathrm s$、误差 $1\ \mathrm{mm}$、 $\beta=0.2$，目标修正速度为 $-0.02\ \mathrm{m/s}$，一阶预测剩 $0.8\ \mathrm{mm}$。若实际速度方程还残留 $r_b$，右端多出 $hr_b$。过强的修正可能引入额外动能。

除半隐式欧拉外，论文还讨论在中间构型评估的 Moreau–Jean 格式。理解中点取样可画成

$$
q^{n+1/2}=q^n\oplus\tfrac h2u^-,
\quad [J,M,\text{接触几何}]\ \longrightarrow\ u^+,
\quad q^{n+1}=q^{n+1/2}\oplus\tfrac h2u^+ .
$$

这是一种时间安排示意。取样位置变化后偏置也要按所用离散重新定义。冲击处速度不连续，不能仅凭“中点”二字断言全程二阶精度。

## 3. 驱动器怎样变成一行带对角项的方程

记单个驱动关节的位置为 $\theta$、速度为 $w=J_q u$，转子折算惯量为 $a$，黏性阻尼为 $b$。 $\lambda_q$ 表示驱动侧施加给刚体系统的冲量，驱动侧受反向冲量。参考位置和速度在一步内已知。用隐式欧拉代入 $\theta^+=\theta^-+hw^+$，

```math
\begin{aligned}
a(w^+-w^-)+hb w^+
&=-\lambda_q+h\tau_{\rm ff}\\[2pt]
&\quad +hK_p(\theta_{\rm ref}-\theta^--hw^+)\\[2pt]
&\quad +hK_d(w_{\rm ref}-w^+).
\end{aligned}
```

把所有 $w^+$ 项移到左边，定义

```math
\begin{aligned}
m_q&=a+h(b+K_d)+h^2K_p,\\[2pt]
d_q&=aw^-+h[\tau_{\rm ff}+K_p(\theta_{\rm ref}-\theta^-)+K_dw_{\rm ref}].
\end{aligned}
```

若 $m_q\gt 0$，由 $m_qw^+=d_q-\lambda_q$ 得

$$
J_qu^+ + \underbrace{m_q^{-1}}_{R_{qq}}\lambda_q
-\underbrace{d_q/m_q}_{w^\ast }=0 .
$$

这就是 [Kamino 附录 A.1.3](https://arxiv.org/html/2603.16536v2#A1.SS1.SSS3) 中消去关节速度的思路。令 $a=b=\tau_{\rm ff}=w_{\rm ref}=0$，可得 $R_{qq}=1/[h(K_d+hK_p)]$。若所有惯量、阻尼和增益均为零，不能在这里除零，已知前馈可直接作为外力处理。力矩饱和还会改变上述线性关系。

## 4. 联立双边、限位与接触条件

堆叠各约束行得到 $J$。令 $u_f=u^-+hM^{-1}f_{\rm known}$， $v_{\rm bias}$ 包含已知的稳定化、目标速度或恢复项。由

$$
u^+=u_f+M^{-1}J^T\lambda,\qquad v=Ju^++R\lambda+v_{\rm bias}
$$

消去刚体速度，得到 $v=D\lambda+v_f$，其中 $D=JM^{-1}J^T+R$、 $v_f=Ju_f+v_{\rm bias}$。 $R$ 包含上节这样的模型项。双边行允许正负冲量并要求 $v_b=0$。单边限位用互补条件，三维接触用摩擦锥与 De Saxcé 修正。后两者不能简单当作双边等式。

对 $m$ 条约束行， $J$ 是 $m\times6N$ 矩阵。若 $R=0$，则

$$
\operatorname{rank}(JM^{-1}J^T)=\operatorname{rank}(J)\le6N .
$$

证明是将其写成 $CC^T$，其中 $C=JM^{-1/2}$，由 $z^TCC^Tz=\Vert C^Tz\Vert^2$ 得到相同的左零空间。此时不同冲量若只差一个 $J^T$ 的零空间向量，就产生相同的刚体速度变化。

**用维度检查可逆性。** [Kamino v2 表 A.1](https://arxiv.org/html/2603.16536v2) 中的 DR Legs 含 31 个刚体。即使所有刚体都能自由运动，最大坐标速度维数也至多是 $31\times6=186$。若在这个速度空间上列出超过 186 条纯双边标量等式，裸双边矩阵就不可能满秩。驱动对角项和算法移位会改变所研究的矩阵。

## 5. GPU 的两种并行层次

### 5.1 一个世界内部

按 [2.3 的近端 ADMM](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md)，一轮要解移位系统 $H x=r$，其中 $H=D+(\rho+\eta)I$。 $\rho\gt 0,\eta\ge0$ 时若 $D\succeq0$ 则 $H\succ0$。这只保证当轮线性子问题可解。下面两条路线分别利用重复右端和约束稀疏性。

| 路线 | 每个物理步的准备 | 每轮迭代 | 关键代价 |
|---|---|---|---|
| 显式矩阵与分块 Cholesky | 形成 $D$，对移位矩阵分解 | 系数不变时只做前代和回代 | 稠密存储 $O(m^2)$，分解 $O(m^3)$，每次代换 $O(m^2)$ |
| 无矩阵共轭残差法（CR） | 存块稀疏 $J$ 和刚体逆质量块 | 用上一轮解热启动，多次调用 $z\mapsto Hz$ | 每次乘法与非零块数相关，仍有点积、归约和内迭代误差 |

以无矩阵路线为例， $Hz=J[M^{-1}(J^Tz)]+Rz+(\rho+\eta)z$。沿数据流看， $J^Tz$ 把约束冲量散射到刚体，同一刚体可能有多个写者。随后每个刚体独立乘 $M_i^{-1}$。最后 $J$ 按行收集相对速度。按刚体建立反向邻接或先分段归并，可以处理第一步的共享写入。局部锥投影则按接触点并行。

[论文 v1 图 7](https://arxiv.org/html/2603.16536v1) 在特定配置报告约 300 条方程附近的吞吐交点。[v2 第 3.2 节与附录 A.2](https://arxiv.org/html/2603.16536v2) 比较不同规模与求解路径。批量、硬件、非零结构、迭代精度以及罚参数是否变化都会移动交点。若 $\rho$ 更新，旧 Cholesky 因子一般不能原样复用。

### 5.2 多个世界之间

没有跨世界作用时，各世界的系统组成一个大的块对角矩阵。若世界长度是 $(3,1,4)$，前缀和得到偏移 $(0,3,4,8)$。第 $w$ 个世界的局部下标 $i$ 映到 $o_w+i$，要求 $0\le i\lt o_{w+1}-o_w$。这是异构世界的一个布局示例，分别为刚体、约束、非零块建立偏移，不能混用。

论文在图捕获时固定数组形状，使用条件循环与逐世界掩码，让已收敛的世界跳过更新。图重放减少主机发射工作。批次最后几个困难世界仍可能决定耗时。每个世界的停止标志应由自己的残差决定。若把所有点积混成一个标量，连求解步长都可能发生跨世界耦合，见 [6.4](../06-research-reports/04-batched-solves-and-stopping.md)。

## 自测

1. 31 个动态刚体、228 条纯双边行，裸双边矩阵的零空间维度至少是多少？
2. 两个约束都作用在同一只脚上，哪一步最容易出现写冲突？
3. 一个批次含 256 个世界，每世界推进一步共用 4 毫秒，吞吐是多少？单个世界走了多少物理时间？

<details>
<summary>核对答案</summary>

1. 至少 $228-186=42$。关节中的非零模型对角项会改变这个结论的适用对象。
2. $J^Tz$ 要把多个贡献写到脚的同一个速度块，需要显式归并。
3. $256/0.004=64000$ 世界步每秒。每世界只前进了一个物理步长 $h$，其数值由仿真设置给出。

</details>

[下一篇 · 4.2 Schur 补与闭环精修](02-innovation-sra-mp-ncp.md) · [版本笔记](../06-research-reports/01-frontier-papers-survey.md) · [总目录](../README.md)
