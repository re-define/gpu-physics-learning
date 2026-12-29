# 3.2 相邻 Newton 系统的迭代求解与子空间复用

在 [3.1 的接触模型](01-ipc-and-stiff-gipc-explained.md)中，一个时间步通常包含多次 Newton 迭代。第 $j$ 次迭代需近似求解 $A_jd_j=-g_j$，其中 $g_j$ 为梯度， $A_j$ 为 Hessian 或其正定近似， $d_j$ 为搜索方向。相邻系统共享网格与部分材料信息，接触集和局部曲率则可能发生变化。旧系统的基向量可以作为候选子空间，而投影矩阵和方向的下降性均取决于当前系统。

下文以 $j$ 标记外层 Newton 迭代，以 $k$ 标记内层 Krylov 迭代。各节分别讨论非精确求解、子空间校正、两层预条件器及流水线递推。将这些方法用于接触仿真属于待验证的算法设计，其组合效果并非 StiffGIPC 论文的既有结论。

## 1. 非精确 Newton 法的停止准则

令 $g_j=\nabla E(x_j)$。若 $A_j$ 是真实 Hessian，非精确 Newton 步要求

$$
\Vert A_jd_j+g_j\Vert_2\le\eta_j\Vert g_j\Vert_2,\qquad 0\le\eta_j<1 .
$$

设迭代点位于解的邻域内，Hessian 局部 Lipschitz 连续且逆矩阵一致有界。在接受完整 Newton 步的条件下，由梯度的 Taylor 展开和上述残差界得

```math
\begin{aligned}
g_{j+1}&=g_j+A_j d_j+O(\Vert d_j\Vert^2),\\[2pt]
\Vert d_j\Vert &\le\Vert A_j^{-1}\Vert (1+\eta_j)\Vert g_j\Vert,\\[2pt]
\Vert g_{j+1}\Vert &\le\eta_j\Vert g_j\Vert+O(\Vert g_j\Vert^2).
\end{aligned}
```

因此 $\eta_j=O(\Vert g_j\Vert)$ 可使右端两项均为二阶小量，得到局部二次收敛估计。若以 $A_j$ 近似 Hessian 且接受步长为 $\alpha_j$，一阶项分解为

```math
\begin{aligned}
g_j+\alpha_j\nabla^2 E(x_j)d_j
&=(1-\alpha_j)g_j+\alpha_j(g_j+A_jd_j)\\[2pt]
&\quad+\alpha_j(\nabla^2 E(x_j)-A_j)d_j .
\end{aligned}
```

内层容差只直接控制第二项。受 CCD 限制的步长与曲率投影分别引入第一项和第三项，因此二次收敛结论还取决于这两项的衰减速度。参见 [1.2](../01-foundations/02-optimization-and-kkt-theory.md) 和 [Eisenstat–Walker 的强迫项选择](https://users.wpi.edu/~walker/Papers/forcing_terms%2CSISC_17%2C1996%2C16-32.pdf)。

### 1.1 接触集变化与容差选择

考虑按活跃接触对数量 $N_j$ 调整内层容差的方案。取基准系数 $\gamma\gt0$、变化阈值 $c_\ast\gt0$ 和容差界 $0\lt\eta_{\min}\le\eta_{\rm change}\le\eta_{\max}\lt1$，定义 $\operatorname{clip}(v,l,u)=\min(u,\max(l,v))$。当 $j\ge1$ 且上一步梯度非零时，令

```math
\begin{aligned}
c_j&=\frac{|N_j-N_{j-1}|}{\max(N_{j-1},1)},\\[2pt]
e_j&=\operatorname{clip}\left(\gamma\frac{\Vert g_j\Vert^2}{\Vert g_{j-1}\Vert^2},\eta_{\min},\eta_{\max}\right),\\[2pt]
\eta_j&=\begin{cases}
\max(\eta_{\rm change},e_j),&c_j>c_\ast,\\[2pt]
e_j,&c_j\le c_\ast .
\end{cases}
\end{aligned}
```

首次迭代单独指定 $\eta_0$。引入 $\eta_{\rm change}$ 的理由是，接触状态大幅改变时，当前局部二次模型可能仅在较小范围内有效，提高该线性系统的求解精度未必有益。例如 $\gamma=0.9$ 且梯度范数缩小至上一轮的十分之一时，若上下界均未触发，则 $e_j=0.009$。若此时 $c_j\gt c_\ast$ 且 $\eta_{\rm change}=0.02$，容差便放宽至 $0.02$。这一启发式规则含有固定下限， $\eta_j$ 不随梯度趋于零，因而无法直接援引上述二次收敛估计。

数量变化率无法区分大小相同但元素不同的接触集。若每个图元具有稳定的编号，可用集合差异率

$$
\delta_{\mathcal C}=
1-\frac{|\mathcal C_j\cap\mathcal C_{j-1}|}{|\mathcal C_j\cup\mathcal C_{j-1}|}
$$

度量接触的替换程度。两集合同时为空时定义该比率为零。该指标需要额外的排序或集合查询，且不能反映相同接触对上的曲率变化。

## 2. Ritz 子空间的复用与投影校正

由 [2.1 的 Lanczos 关系](../02-core-solvers/01-pcg-lanczos-and-deflation.md)，固定预条件器下的 PCG 系数可用于重构三对角矩阵。将较小 Ritz 值对应的特征向量与原 Lanczos 基组合，并映回物理坐标，可得旧系统的候选基 $U\in\mathbb R^{n\times r_U}$，其中 $r_U$ 为基向量数。仅保存递推标量无法恢复原空间方向，仍需存储或重新生成基向量并完成正交化。

以下省略外层下标，记当前系统为 $Ax=b$，其中 $x$ 近似 Newton 方向， $b=-g_j$。设 $A$ 对称正定且 $U$ 列满秩。在初值 $\bar x$ 的基础上取 $x_0=\bar x+Uc$。沿 $\operatorname{range}(U)$ 最小化二次型 $\tfrac12 x^TAx-b^Tx$，对 $c$ 求导，即得残差正交条件

```math
\begin{aligned}
0&=U^T(b-A\bar x-AUc),\\[2pt]
W&=AU,\qquad E_c=U^TW,\\[2pt]
E_c\,c&=U^T(b-A\bar x).
\end{aligned}
```

对非零 $z$ 有 $z^TE_c z=(Uz)^TA(Uz)\gt 0$，故小系统可用 Cholesky 分解求解。当 $r_U=6$ 时， $AU$ 包含六列，可通过多右端矩阵乘法复用矩阵数据。若沿用旧的 $E_{\rm old}$，留下的投影残差为 $(I-E_cE_{\rm old}^{-1})U^T(b-A\bar x)$，通常非零。

例如，原矩阵 $\operatorname{diag}(1,100)$ 加一个秩一更新 $200e_1e_1^T$ 后变为 $\operatorname{diag}(201,100)$。原最小特征值对应的 $e_1$ 变为最大特征值方向。即使接触更新的秩很低，旧基也可能不再近似当前较小特征值对应的子空间。复用依据包括当前二次型的下降量、基的线性无关性与投影开销。相关理论见[自伴系统的子空间复用](https://arxiv.org/abs/1208.0264)。

初值校正仅保证 $U^T(b-Ax_0)=0$。后续普通 PCG 迭代可能破坏该条件。若要求每轮更新保持正交性，可构造投影矩阵与投影后的预条件算子

$$
P=I-UE_c^{-1}W^T,\qquad U^TAP=0,\qquad B=P B_0 P^T .
$$

设 $B_0$ 为固定对称正定预条件算子。对任意 $p\in\operatorname{range}(P)$，有 $U^TAp=0$，因此 $x\leftarrow x+\alpha p$ 保持残差 $r=b-Ax$ 与 $U$ 的正交性。算子 $B$ 在全空间仅半正定，但对满足 $U^Tr=0$ 的非零残差， $P^Tr=r$，于是 $r^TBr=r^TB_0r\gt 0$。这一受限空间内的正定性是迭代可行的依据，每轮投影还需额外的点积和小系统求解。

## 3. 两层预条件器的对称性与正定性

将局部块求解、Chebyshev 平滑和粗层校正组成两层预条件器。设 $D$ 为对称正定块对角近似， $L$ 为满列秩延拓矩阵， $A_c=L^T A L$。依据 [2.2 的多项式构造](../02-core-solvers/02-schwarz-multigrid-and-chebyshev.md)确定 $\omega_i$。前平滑的误差传播算子为 $F=\prod_i(I-\omega_iD^{-1}A)$，后平滑按相反次序执行。由于每一因子关于 $A$ 内积自伴，逆序乘积即为 $F$ 关于该内积的伴随。精确求解粗层方程时，

$$
T_c=I-L A_c^{-1}L^TA,\qquad
I-B_0 A=F^{\ast_A}T_cF,\qquad F^{\ast_A}=A^{-1}F^TA .
$$

粗层校正 $T_c$ 是关于 $A$ 内积的正交投影，故 $F^{\ast_A}T_cF$ 关于该内积自伴。由此 $AB_0A$ 对称，并且

$$
v^TAB_0Av=\Vert v\Vert_A^2-\Vert T_cFv\Vert_A^2 .
$$

若对所有 $v\ne0$ 均有 $\Vert T_cFv\Vert_A\lt\Vert v\Vert_A$，则 $AB_0A\succ0$，经可逆合同变换得到 $B_0\succ0$。低估谱上界可能破坏收缩条件，粗层矩阵奇异则使精确粗校正失去定义。不同 Newton 步之间可更新层级。在同一线性系统内，若平滑次数由当前残差动态决定，则预条件作用一般不再是固定线性映射。

## 4. 流水线 PCG 的单次归约递推

本节按 Ghysels 与 Vanroose 的方法推导，参见 [PETSc 流水线 PCG 及原论文索引](https://petsc.org/release/manualpages/KSP/KSPPIPECG/)。下文假定 $B$ 是固定的对称正定预条件算子。第 2 节中的投影算子若用于此处，还需另行验证残差子空间的不变性。记 $\beta_k$ 为构造 $p_k$ 时的系数，对应 2.1 的 $\beta_{k-1}$，并以 $z_k$ 表示辅助向量。

初始化 $r_0=b-Ax_0$、 $u_0=Br_0$、 $w_0=Au_0$。初始残差达到容差时终止。对未收敛的第 $k$ 步，以下两个标量可同时计算，

$$
\gamma_k=r_k^T u_k,\qquad \delta_k=w_k^T u_k=u_k^T A u_k .
$$

每个线程产生两个局部乘积，随后使用一次二元组归约求和。为避免构造 $p_k$ 后再对 $p_k^TAp_k$ 单独归约，利用精确算术下的关系 $p_k=u_k+\beta_k p_{k-1}$ 及 $p_k^TAp_{k-1}=0$。当 $k\gt 0$ 时，有

```math
\begin{aligned}
\delta_k
&=(p_k-\beta_k p_{k-1})^TA(p_k-\beta_k p_{k-1})\\[2pt]
&=p_k^TAp_k+\beta_k^2\gamma_{k-1}/\alpha_{k-1},\\[2pt]
\beta_k&=\gamma_k/\gamma_{k-1},\\[2pt]
\alpha_k&=\frac{\gamma_k}{\delta_k-\beta_k\gamma_k/\alpha_{k-1}}.
\end{aligned}
```

首轮取 $\beta_0=0,\ \alpha_0=\gamma_0/\delta_0$。在标量归约期间，可依次计算 $m_k=B w_k$、 $n_k=A m_k$。等待标量就绪后更新

```math
\begin{aligned}
p_k&=u_k+\beta_kp_{k-1},&s_k&=w_k+\beta_ks_{k-1}=Ap_k,\\[2pt]
q_k&=m_k+\beta_kq_{k-1}=Bs_k,&z_k&=n_k+\beta_kz_{k-1}=Aq_k,\\[2pt]
x_{k+1}&=x_k+\alpha_kp_k,&r_{k+1}&=r_k-\alpha_ks_k,\\[2pt]
u_{k+1}&=u_k-\alpha_kq_k,&w_{k+1}&=w_k-\alpha_kz_k .
\end{aligned}
```

首轮由 $u_0,w_0,m_0,n_0$ 直接初始化四个方向，不访问负下标。以 $u$ 的递推为例， $Br_{k+1}=B(r_k-\alpha_ks_k)=u_k-\alpha_kq_k$ 依赖 $B$ 的线性与不变性。若每轮使用不同算子，该等式一般不再成立。单次归约仅指 $\gamma_k,\delta_k$ 这一组 PCG 标量。子空间投影和多层预条件器内部仍可能需要附加归约。

## 5. 存储需求、舍入误差与残差替换

归约能否与 $m_k,n_k$ 的计算重叠取决于设备的资源占用和流间依赖。取消主机逐轮回读后，设备端的方向更新仍须等待标量就绪。若为 $x,r,u,w,p,s,q,z,m,n$ 独立分配存储，则 $n_{\rm dof}$ 个未知量需要 $10n_{\rm dof}$ 个标量。例如 $n_{\rm dof}=135000$ 时，FP32 占 5.4 MB，FP64 占 10.8 MB。该估计不包含矩阵和索引。

步长公式的分母含有两个标量的差，接近相消时，舍入误差还会通过辅助向量递推传播。若出现非有限值、非正分母、迭代停滞或候选收敛，需由原始 $A,b$ 重新计算残差 $b-Ax$。相关误差界见[流水线 Krylov 方法的舍入误差分析](https://arxiv.org/abs/1601.07068)。

令 $\Delta r$ 为重算残差与递推残差之差。若校正前满足 $u=Br$、 $w=Au$，在精确算术下以下更新保持这两个等式

$$
r\leftarrow r+\Delta r,\qquad
u\leftarrow u+B\Delta r,\qquad
w\leftarrow w+AB\Delta r .
$$

若辅助向量本身已有累积误差，上述增量更新仍会保留这部分误差。由重算残差重新初始化可恢复各辅助量之间的关系，但须放弃已有搜索方向。残差替换修正同一线性求解的递推状态，而[混合精度迭代精修](../02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md)另解 $A\Delta x=b-Ax$，再以较高精度累加校正。多世界批量求解还需按世界分别进行归约与停止判断，以免已收敛系统继续参与除法，详见 [6.4](../06-research-reports/04-batched-solves-and-stopping.md)。

## 习题

1. 初始有 100 个接触对，其中 30 个被等量的新接触对替代。计算数量变化率和集合差异率。
2. 以一次普通迭代耗时为单位，构造校正子空间耗时 6，每轮持续投影额外耗时 0.2。若原方法需 60 轮，求改进方案缩短时间所允许的最大整数迭代次数，并分析 48 轮的情形。
3. 设主机不再逐轮读取残差。根据第 4 节递推，区分可与归约重叠的运算和必须等待归约的运算。

<details>
<summary>参考解答</summary>

1. 接触对总数不变，故数量变化率为 0。交集大小为 70，并集大小为 130，集合差异率为 $`1-70/130\approx46.2\%`$。
2. 耗时满足 $6+1.2k\lt 60$，故 $k\lt 45$，最多允许 44 轮。若迭代 48 轮，耗时为 $6+48\times1.2=63.6$，超过原方法。
3. $m_k=B w_k$ 与随后执行的 $n_k=A m_k$ 不依赖新的归约值。步长 $\alpha_k$ 依赖 $\gamma_k,\delta_k$，因此解和残差更新仍需等待归约完成。

</details>

[3.3 AGIPC](03-agipc-algebraic-coarsening.md) · [研究问题一、二](../06-research-reports/06-research-questions.md) · [4.1 闭环多体动力学](../04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md) · [总目录](../README.md)
