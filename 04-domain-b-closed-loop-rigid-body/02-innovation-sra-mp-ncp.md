# 4.2 双边约束的 Schur 补、保锥缩放与迭代精修

[4.1](01-kamino-closed-loop-explained.md) 将闭环关节和接触写进同一个系统。在一次物理步中，关节的双边等式通常很多，真正需要做摩擦锥投影的变量却可能很少。本章分别推导消元、缩放与精修。先读 [1.1 Schur 补](../01-foundations/01-linear-algebra-and-conditioning.md)、[2.3 接触律](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) 和 [2.4 混合精度](../02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md)。

## 1. 只消去确实是线性等式的行

把自由取值的双边冲量记为 $\lambda_b\in\mathbb R^{n_b}$，接触冲量为 $\lambda_c\in\mathcal K$， $\mathcal K$ 是三维摩擦锥的乘积。先不含关节单边限位，若有则应留在受约束部分。对固定构型和固定线性模型，

```math
\begin{bmatrix}D_{bb}&D_{bc}\\ D_{bc}^T&D_{cc}\end{bmatrix}
\begin{bmatrix}\lambda_b\\\lambda_c\end{bmatrix}
+\begin{bmatrix}v_{f,b}\\v_{f,c}\end{bmatrix}
=\begin{bmatrix}0\\v_c\end{bmatrix}.
```

右下角的 $v_c$ 是进入接触律的速度量，还需满足 $\lambda_c\in\mathcal K$、 $\hat v_c=v_c+\Gamma(v_c)\in\mathcal K^\ast$、 $\lambda_c^T\hat v_c=0$。不能预先把 $v_c$ 设为零。

### 1.1 正定双边块的消元

若 $D_{bb}\succ0$，分解 $D_{bb}=LL^T$。先同时做 $n_c+1$ 个右端的前代，

$$
LY=D_{bc},\qquad Ly=v_{f,b}.
$$

第一块行给出 $L^T\lambda_b=-(y+Y\lambda_c)$。用 $D_{bc}^T=Y^TL^T$ 代入第二行，

```math
\begin{aligned}
v_c&=Y^TL^T\lambda_b+D_{cc}\lambda_c+v_{f,c}\\[2pt]
&=\underbrace{(D_{cc}-Y^TY)}_{S}\lambda_c+
\underbrace{(v_{f,c}-Y^Ty)}_{b_c}.
\end{aligned}
```

先在接触空间对 $v_c=S\lambda_c+b_c$ 求解完整接触律，再用上式回代恢复 $\lambda_b$。全程只需解三角系统，无须显式求逆。若 $D\succeq0$，对任意 $z$ 令 $w=-D_{bb}^{-1}D_{bc}z$，则

```math
z^TSz=\begin{bmatrix}w\\z\end{bmatrix}^T D\begin{bmatrix}w\\z\end{bmatrix}\ge0 .
```

若 $D\succ0$ 可进一步推出 $S\succ0$。只有 $D_{bb}\succ0$ 并不足以推出后者。

### 1.2 一个可以完整代回的例子

取一条双边等式与一个无摩擦法向接触。令

```math
D=\begin{bmatrix}2&1\\1&2\end{bmatrix},\qquad v_f=(-1,-2)^T .
```

法向条件为 $0\le\lambda_c\perp v_c\ge0$。由第一行

$$
\lambda_b=(1-\lambda_c)/2,\qquad
v_c=\tfrac32\lambda_c-\tfrac32.
$$

若 $\lambda_c=0$，则 $v_c\lt 0$，不可行。因此 $v_c=0$，解为 $\lambda_c=1,\lambda_b=0$。直接代回原方程两行均为零。若把 $v_{f,c}$ 改为 $+1$，则 $v_c=\tfrac32\lambda_c+\tfrac32$，解改为 $\lambda_c=0,\lambda_b=1/2$。第二种情形中强行令接触速度为零会得到负冲量。

### 1.3 奇异时究竟改变了什么

若有冗余闭环， $D_{bb}$ 可能只有半正定性。先判断目标是否已含物理柔顺项。设 $d=-v_{f,b}-D_{bc}\lambda_c$。原等式要求 $d\in\operatorname{range}(D_{bb})$。相容时可以选独立行或用广义逆，并明确如何选择零空间分量。不相容时需检查约束、偏置和容差。

若直接将 $D_{bb}$ 改为 $D_{bb}+\eta I$， $\eta\gt 0$，解得的是**移位系统**。令该解为 $\lambda_b^{(0)}$，则原方程残差为

$$
d-D_{bb}\lambda_b^{(0)}=\eta\lambda_b^{(0)} .
$$

同样，消元中的 $S$ 也会随之改变。若在近端迭代中使用移位并在右端加回上一步的 $\eta\lambda_b$，固定点可恢复原等式。只做一次带移位的消元则没有这个结论。

## 2. 缩放变量时，摩擦锥也要跟着看

设一个接触点按 $(t_1,t_2,n)$ 排列。令 $\lambda=\operatorname{diag}(e_1,e_2,e_3)\tilde\lambda$，各 $e_j\gt 0$。将其代入 $\Vert\lambda_t\Vert\le\mu\lambda_n$ 得

$$
\sqrt{(e_1\tilde\lambda_{t_1}/e_3)^2+(e_2\tilde\lambda_{t_2}/e_3)^2}
\le\mu\tilde\lambda_n .
$$

取 $\mu=1$、 $(e_1,e_2,e_3)=(2,1,1)$。若继续用原圆锥投影， $\tilde\lambda=(1,0,1)^T$ 被判为可行，但还原的 $(2,0,1)^T$ 超出了摩擦上限。逐分量缩放可以配合变换后的约束使用，错误来自只改矩阵、保留原投影。

### 2.1 同一接触块共用一个尺度

对 $m$ 个接触点，令 $E=\operatorname{diag}(e_1I_3,\ldots,e_mI_3)$， $e_i\gt 0$。定义

$$
\lambda_c=E\tilde\lambda_c,\qquad
\tilde S=ESE,\qquad \tilde b_c=Eb_c,\qquad
\tilde v_c=\tilde S\tilde\lambda_c+\tilde b_c=Ev_c .
$$

逐点验证三件事。

1. 正数乘法保持锥和对偶锥的成员关系，故 $\lambda_i\in\mathcal K_i\iff\tilde\lambda_i\in\mathcal K_i$。
2. 由于 $\Gamma_i(v_i)=(0,0,\mu_i\Vert v_{t,i}\Vert)^T$ 正一次齐次， $\Gamma_i(e_iv_i)=e_i\Gamma_i(v_i)$，故修正速度同样按 $e_i$ 缩放。
3. 内积 $\tilde\lambda_i^T\widehat{\tilde v}_i=(\lambda_i/e_i)^T(e_i\hat v_i)=\lambda_i^T\hat v_i$，所以互补性不变。

这给出两组**解的对应关系**。使用同一标量罚参数、相同数值容差迭代时，每一轮的轨迹和停止时刻不一定相同。验收要还原物理量后再算残差。

### 2.2 块 Ruiz 更新

一种尺度选择是对当前 $S^{(k)}$ 的第 $i$ 个接触块取 $m_i=\max_{r\in\mathcal I_i,j}|S^{(k)}_{rj}|$， $\mathcal I_i$ 为它的三行。若 $m_i\gt 0$，令 $\delta_i=m_i^{-1/2}$，再作

$$
F_k=\operatorname{diag}(\delta_i I_3),\qquad
S^{(k+1)}=F_kS^{(k)}F_k,\qquad E_{k+1}=E_kF_k,\quad E_0=I .
$$

零行块应单独检查并避免除零。还要分清缩放与改变质量。若选定的双边行和列分别乘 $\sqrt{s}$，同时把相应右端乘 $\sqrt{s}$，对应对角元就会放大 $s$ 倍。经变量还原，原等式的解没有变。实际改变连杆质量会改变 $M$、自由速度与接触响应，不能用这种行列缩放替代。缩放能缓和量级差异，不能补回缺失的秩。取 $0\lt \epsilon\lt 1$，考虑

```math
H=\begin{bmatrix}1&1-\epsilon\\1-\epsilon&1\end{bmatrix}.
```

两行的最大绝对值都是 1。把 $(1,1)^T$ 和 $(1,-1)^T$ 分别代入，得到特征值 $2-\epsilon$ 和 $\epsilon$，故条件数为 $(2-\epsilon)/\epsilon$。接近相关的行仍然难解。

还可以试着用平衡后对角元的极值估计 ADMM 罚参数。先令 $d_j=\max(\tilde S_{jj},10^{-8})$，再取 $\rho=\operatorname{clip}(0.45\sqrt{d_{\min}d_{\max}},0.05,5)$。这是量级启发式。对角元极值一般不等于特征值极值，因而不能把该公式当作最优谱参数。

## 3. 如何分配给 GPU 线程

设接触维度 $n_c=24$，对应 8 个三维接触点。若原系统和凝聚系统的每轮计算都是稠密前后代换，其工作量主项之比约为 $((n_b+n_c)/n_c)^2$。还要为凝聚支付 $O(n_b^3)$ 分解、 $O(n_b^2n_c)$ 多右端前代、 $O(n_bn_c^2)$ 形成 $Y^TY$ 和最后的回代。稀疏结构、填充与接触点数量会改变这笔账。

在 CUDA 的一个 32 线程束内，可把一个世界的工作按下面的阶段分配。lane 指线程在线程束内的编号。

| 阶段 | 一种映射 | 不能忽略的依赖 |
|---|---|---|
| 前代 | 25 个 lane 分担 $Y$ 的 24 列和 $y$ | 每个右端内部仍按行推进 |
| 接触迭代 | 24 个 lane 算 $S\lambda_c$ 的 24 行，再按 8 个点做投影 | 每个投影要读齐同一点的三个分量 |
| Anderson 加速 | 分摊历史向量的点积，归约得到小型 Gram 矩阵 | 历史相关时应正则化、拒绝候选或重启 |
| 回代 | 由一个 lane 算新未知量，广播后分摊列更新 | 下一列依赖本轮更新完成 |

以 $L^Tx=r$ 为例，从末列向前，先求 $x_j=r_j/L_{jj}$，再让各 lane 并行更新 $r_i\leftarrow r_i-L_{ji}x_j$， $i\lt j$。广播要使用正确参与掩码，共享存储要在读写之间同步。每世界一个线程改为一个线程束后，256 个世界对应的逻辑线程束数从 8 变为 256。实际驻留量还受寄存器、共享内存与线程块配置限制。

## 4. 两种精修分别在修什么

**混合精度精修**用高精度计算原系统残差，以低精度因子近似求校正。能否收敛取决于近似逆误差，见 [2.4](../02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md)。**近端双边精修（P-BIR）** 则针对移位偏差。即便全用精确算术，后者也有意义。

固定 $\lambda_c$，令 $G=D_{bb}\succeq0$、 $A_\eta=G+\eta I$。目标是未移位的 $G\lambda_b=d$。从 $\lambda^{(0)}=A_\eta^{-1}d$ 出发，复用同一分解，

$$
r^{(k)}=d-G\lambda^{(k)},\qquad
A_\eta\Delta^{(k)}=r^{(k)},\qquad
\lambda^{(k+1)}=\lambda^{(k)}+\Delta^{(k)} .
$$

在精确求解校正方程的假设下，残差满足

$$
r^{(k+1)}=(I-GA_\eta^{-1})r^{(k)}
=\eta A_\eta^{-1}r^{(k)} .
$$

对 $G$ 的单位特征向量 $q_i$ 和特征值 $\mu_i$，初次移位求解已应用一次该因子，故

$$
q_i^T r^{(k)}
=\left(\frac{\eta}{\mu_i+\eta}\right)^{k+1}q_i^Td .
$$

- $\mu_i\gt 0$ 时收缩。若 $\mu_i=9\eta$，三次校正后残差是原右端该分量的 $10^{-4}$。若 $\mu_i=0.01\eta$，则仍约为 $0.961$。
- $\mu_i=0$ 且 $q_i^Td=0$ 时，所给初值的零空间分量为零并保持为零。相容系统在这些假设下收敛到最小范数解。任意非零的初始零空间分量则会保留。
- $\mu_i=0$ 且 $q_i^Td\ne0$ 时，残差分量不变，冲量每步增加 $q_i^Td/\eta$。继续精修可能只会放大无效内力。

最后要回到**耦合问题**。修改 $\lambda_b$ 后，接触速度量改变 $D_{bc}^T\Delta\lambda_b$。即使双边残差下降，也必须复查接触锥、互补条件与几何漂移。若 $\eta I$ 是目标物理模型本身的一部分，就应按带该项的方程验收。

## 自测

1. 设 $D$ 为所有元素均为 1 的二阶矩阵。按一个双边行、一个接触行分块，能否做消元？ $S$ 是否可逆？
2. 两个接触点的三元组分别乘 2 和 5，是否仍可用原摩擦锥？
3. 在纯单边堆叠场景中，P-BIR 是否会带来双边精度改善？

<details>
<summary>核对答案</summary>

1. $D_{bb}=1$ 可消元，但 $S=1-1=0$，不可逆。线性消元与接触解唯一性是两个问题。
2. 可以。各点内部三个分量共用正尺度，并须对应变换速度、矩阵和偏置。
3. 没有双边块，应直接跳过该步骤。任何吞吐或接触误差变化都要另找原因。

</details>

[同一次落地的三种模型](../06-research-reports/03-one-contact-three-models.md) · [研究问题三](../06-research-reports/06-research-questions.md) · [下一篇 · 5.1 多世界仿真](../05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)
