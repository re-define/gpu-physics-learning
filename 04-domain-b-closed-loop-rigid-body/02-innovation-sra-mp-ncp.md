# 4.2 双边约束的 Schur 补、保锥缩放与迭代精修

[Kamino](https://arxiv.org/html/2603.16536v2) 在全局线性子问题中同时处理关节与接触。闭环机构的双边等式可能远多于摩擦接触行。如果双边子系统在一步内保持不变，可以先消去双边冲量，仅在剩余变量上求解接触问题。以下沿用 [4.1](01-kamino-closed-loop-explained.md) 的冲量方程，讨论这一方案的代数条件和并行代价。文中的缩放、线程分配及移位校正属于可进一步研究的方案。

相关数学基础见 [1.1 Schur 补](../01-foundations/01-linear-algebra-and-conditioning.md)、[2.3 接触律](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) 和 [2.4 混合精度](../02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md)。

## 1. 双边等式消元与接触问题的约化

设 $\lambda_b\in\mathbb R^{n_b}$ 为双边冲量， $\lambda_c\in\mathcal K\subseteq\mathbb R^{n_c}$ 为接触冲量。若有 $m$ 个三维摩擦接触点，则 $n_c=3m$， $\mathcal K$ 为各点摩擦锥的笛卡尔积。为简化记号，暂不计单边限位。若存在限位，对应变量也须保留在受约束部分。固定构型、质量与约束偏置后，线性关系可分块写为

```math
\begin{bmatrix}D_{bb}&D_{bc}\\ D_{bc}^T&D_{cc}\end{bmatrix}
\begin{bmatrix}\lambda_b\\\lambda_c\end{bmatrix}
+\begin{bmatrix}v_{f,b}\\v_{f,c}\end{bmatrix}
=\begin{bmatrix}0\\v_c\end{bmatrix}.
```

其中 $v_c$ 表示包含偏置的接触相对速度。接触律要求 $\lambda_c\in\mathcal K$、 $\hat v_c=v_c+\Gamma(v_c)\in\mathcal K^\ast$、 $\lambda_c^T\hat v_c=0$。分离或滑动时， $v_c$ 可以非零。

### 1.1 正定双边块的消元

若 $D_{bb}\succ0$，分解 $D_{bb}=LL^T$。对 $n_c+1$ 个右端分别作前代，得到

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

先在接触空间对 $v_c=S\lambda_c+b_c$ 求解完整接触律，再用上式回代恢复 $\lambda_b$。消元与恢复双边冲量只需求解三角系统，无须显式求逆。若 $D\succeq0$，对任意 $z$ 令 $w=-D_{bb}^{-1}D_{bc}z$，则

```math
z^TSz=\begin{bmatrix}w\\z\end{bmatrix}^T D\begin{bmatrix}w\\z\end{bmatrix}\ge0 .
```

若 $D\succ0$，同理可得 $S\succ0$。仅有 $D_{bb}\succ0$ 则不足以保证约化矩阵正定。

### 1.2 单个法向接触的分离与闭合

取一条双边等式与一个无摩擦法向接触。令

```math
D=\begin{bmatrix}2&1\\1&2\end{bmatrix},\qquad v_f=(-1,-2)^T .
```

法向条件为 $0\le\lambda_c\perp v_c\ge0$。由第一行

$$
\lambda_b=(1-\lambda_c)/2,\qquad
v_c=\tfrac32\lambda_c-\tfrac32.
$$

若 $\lambda_c=0$，则 $v_c\lt 0$，不可行。因此 $v_c=0$，解为 $\lambda_c=1,\lambda_b=0$。直接代回原方程两行均为零。若把 $v_{f,c}$ 改为 $+1$，则 $v_c=\tfrac32\lambda_c+\tfrac32$，解改为 $\lambda_c=0,\lambda_b=1/2$。第二种情形若取 $v_c=0$，则需施加负的法向冲量，违反单边条件。

### 1.3 奇异双边块的相容条件

冗余闭环可能使 $D_{bb}$ 奇异。记 $d=-v_{f,b}-D_{bc}\lambda_c$。由于 $D_{bb}$ 对称，方程 $D_{bb}\lambda_b=d$ 有解当且仅当 $d$ 与 $\ker D_{bb}$ 正交。若整个矩阵 $D\succeq0$，还可进一步简化这一条件。取任意 $z\in\ker D_{bb}$，令 $x=(z^T,0)^T$，则

$$
0=x^TDx=\Vert D^{1/2}x\Vert^2
\quad\Longrightarrow\quad Dx=0
\quad\Longrightarrow\quad D_{bc}^Tz=0 .
$$

因此 $z^Td=-z^Tv_{f,b}$。若偏置与冗余约束相容，则可取最小范数解 $\lambda_b=D_{bb}^\dagger d$，其中 $\dagger$ 表示 Moore–Penrose 广义逆。叠加任意零空间分量都不改变 $v_c$。若偏置不相容，调整接触冲量也无法满足全部双边等式。

设 $\eta\gt0$，以 $D_{bb}+\eta I$ 替代 $D_{bb}$，记移位系统的解为 $\lambda_b^{(0)}$。代入原方程得到残差

$$
d-D_{bb}\lambda_b^{(0)}=\eta\lambda_b^{(0)} .
$$

消元后的 $S$ 一般也会改变。若移位仅用于改善求解条件，可在第 $k+1$ 轮右端补入 $\eta\lambda_b^{(k)}$。迭代若收敛，固定点处两侧移位项抵消，恢复原等式。第 4 节分析这种校正的收敛条件。

## 2. 对角缩放对摩擦锥的影响

设一个接触点按 $(t_1,t_2,n)$ 排列。令 $\lambda=\operatorname{diag}(e_1,e_2,e_3)\tilde\lambda$，各 $e_j\gt 0$。将其代入 $\Vert\lambda_t\Vert\le\mu\lambda_n$ 得

$$
\sqrt{(e_1\tilde\lambda_{t_1}/e_3)^2+(e_2\tilde\lambda_{t_2}/e_3)^2}
\le\mu\tilde\lambda_n .
$$

取 $\mu=1$、 $(e_1,e_2,e_3)=(2,1,1)$。若继续用原圆锥投影， $\tilde\lambda=(1,0,1)^T$ 被判为可行，但还原的 $(2,0,1)^T$ 超出了摩擦上限。此时截面已由圆变为椭圆，需要相应改变投影。

### 2.1 同一接触块共用一个尺度

对 $m$ 个接触点，令 $E=\operatorname{diag}(e_1I_3,\ldots,e_mI_3)$， $e_i\gt 0$。定义

$$
\lambda_c=E\tilde\lambda_c,\qquad
\tilde S=ESE,\qquad \tilde b_c=Eb_c,\qquad
\tilde v_c=\tilde S\tilde\lambda_c+\tilde b_c=Ev_c .
$$

该变换逐点保持接触律。

1. 正数乘法保持锥和对偶锥的成员关系，故 $\lambda_i\in\mathcal K_i\iff\tilde\lambda_i\in\mathcal K_i$。
2. 由于 $\Gamma_i(v_i)=(0,0,\mu_i\Vert v_{t,i}\Vert)^T$ 正一次齐次， $\Gamma_i(e_iv_i)=e_i\Gamma_i(v_i)$，故修正速度同样按 $e_i$ 缩放。
3. 内积 $\tilde\lambda_i^T\widehat{\tilde v}_i=(\lambda_i/e_i)^T(e_i\hat v_i)=\lambda_i^T\hat v_i$，所以互补性不变。

由 $E$ 可逆，两组方程的解一一对应。但在缩放前后采用相同的罚参数与数值容差，迭代序列和停止时刻仍可能不同。比较求解精度时须还原物理量，再计算残差。

### 2.2 块 Ruiz 更新

令 $S^{(0)}=S$。一种尺度选择是对当前 $S^{(k)}$ 的第 $i$ 个接触块取 $m_i=\max_{r\in\mathcal I_i,j}|S^{(k)}_{rj}|$， $\mathcal I_i$ 为它的三行。若 $m_i\gt 0$，令 $\delta_i=m_i^{-1/2}$，再作

$$
F_k=\operatorname{diag}(\delta_i I_3),\qquad
S^{(k+1)}=F_kS^{(k)}F_k,\qquad E_{k+1}=E_kF_k,\quad E_0=I .
$$

若 $m_i=0$，缩放因子无定义，需检查对应约束。对非零行块，上式在改变变量尺度的同时变换方程和右端，保持原模型的质量与惯性响应。因 $E$ 可逆， $\operatorname{rank}(ESE)=\operatorname{rank}(S)$，故缩放无法消除冗余。即使所有行的最大绝对值相等，矩阵仍可能病态。例如取 $0\lt\epsilon\lt1$，令

```math
H=\begin{bmatrix}1&1-\epsilon\\1-\epsilon&1\end{bmatrix}.
```

两行的最大绝对值均为 1。向量 $(1,1)^T$ 与 $(1,-1)^T$ 分别对应特征值 $2-\epsilon$ 和 $\epsilon$，故二范数条件数为 $(2-\epsilon)/\epsilon$。当 $\epsilon$ 趋近于零时，矩阵对角元始终为 1，条件数却趋于无穷大。若以平衡后的对角元极值估计 ADMM 罚参数，这一估计无法反映上述近线性相关性。

## 3. 约化成本与线程束内的任务分配

设原系统和约化系统每轮均采用稠密三角代换，且已完成相应分解。每轮代换的工作量之比约为 $((n_b+n_c)/n_c)^2$。约化还需分解双边块、计算多右端前代并形成 $Y^TY$，相应工作量依次为 $O(n_b^3)$、 $O(n_b^2n_c)$ 与 $O(n_bn_c^2)$。恢复双边冲量还需一次回代。若消元导致显著填充，稀疏原系统可能更有利。

以 8 个三维接触点为例， $n_c=24$，共有 25 个前代右端。若为每个世界分配一个 32 线程的 CUDA 线程束，可按下表安排计算。lane 指线程在线程束中的位置。

| 阶段 | 一种映射 | 数据依赖 |
|---|---|---|
| 前代 | 25 个 lane 分担 $Y$ 的 24 列和 $y$ | 每个右端内部仍按行推进 |
| 接触迭代 | 24 个 lane 分摊 $S\lambda_c$ 的各行，8 组线程分别处理局部投影 | 每个投影要读齐同一点的三个分量 |
| Anderson 加速 | 分摊历史向量的点积，归约得到小型 Gram 矩阵 | 历史相关时应正则化、拒绝候选或重启 |
| 回代 | 由一个 lane 算新未知量，广播后分摊列更新 | 下一列依赖本轮更新完成 |

以 $L^Tx=r$ 为例，从末列向前，先求 $x_j=r_j/L_{jj}$，再让各 lane 并行更新 $r_i\leftarrow r_i-L_{ji}x_j$， $i\lt j$。广播的参与掩码须覆盖读写相关的线程。若以共享内存传递结果，则相应读写之间需要同步。线程束内并行度的提高也受寄存器、共享内存与线程块配置限制。

## 4. 移位校正的谱收敛性

[混合精度精修](../02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md)用较高精度计算残差，以较低精度的矩阵因子近似求解校正方程，收敛性取决于近似逆误差。这里考察另一种误差来源。即使采用精确算术，一次移位求解仍会留下第 1.3 节得到的残差。以下将针对该偏差的近端双边精修简称为 P-BIR。

固定 $\lambda_c$，令 $G=D_{bb}\succeq0$、 $A_\eta=G+\eta I$。目标是未移位的 $G\lambda_b=d$。以下将双边冲量的第 $k$ 次近似简记为 $\lambda^{(k)}$。取 $\lambda^{(0)}=A_\eta^{-1}d$，复用同一分解求解校正方程，得到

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

这一结论仅针对固定 $\lambda_c$ 的双边子问题。若 $\lambda_b$ 改变 $\Delta\lambda_b$，接触速度量也会改变 $D_{bc}^T\Delta\lambda_b$。因此降低双边残差后，仍需检验摩擦锥、互补条件和几何漂移。若对角项来自驱动器或物理柔顺性，则它本来就是目标方程的一部分，应包含在 $G$ 中。

## 习题

1. 设 $D$ 为所有元素均为 1 的二阶矩阵。按一条双边等式和一条接触约束分块，求 Schur 补并讨论其可逆性。
2. 两个接触点的冲量分别按 $\lambda_1=2\tilde\lambda_1$ 和 $\lambda_2=5\tilde\lambda_2$ 缩放。写出对应的速度变换，并说明互补条件能否保持。
3. 设 $G=\operatorname{diag}(0,1)$， $d=(1,0)^T$， $\eta=1/2$。求初始移位解及一次校正后的解，并解释残差变化。

<details>
<summary>参考解答</summary>

1. $D_{bb}=1$ 可逆，消元得到 $S=1-1=0$。双边块正定并不足以保证约化矩阵可逆。
2. $\tilde v_1=2v_1$， $\tilde v_2=5v_2$。正尺度保持各自的锥约束，修正速度按相同因子缩放，故各点互补内积均保持不变。
3. $\lambda^{(0)}=(2,0)^T$， $\lambda^{(1)}=(4,0)^T$。两次残差均为 $(1,0)^T$，它位于 $G$ 的零空间，原方程不相容。

</details>

[4.3 ComFree-Sim](03-comfree-sim-analytical-contact.md) · [同一次落地的三种模型](../06-research-reports/03-one-contact-three-models.md) · [研究问题三](../06-research-reports/06-research-questions.md) · [下一篇 · 5.1 多世界仿真](../05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)
