# 3.2 相邻 Newton 步的线性系统能复用什么

[3.1](01-ipc-and-stiff-gipc-explained.md) 给出了可行的 Newton 迭代。一次物理步可能要解一串 $A_j d_j=-g_j$。下标 $j$ 代表外层 Newton 步， $k$ 代表内层 Krylov 迭代。本章把这串方程拆成四个问题，依次讨论停止条件、子空间复用、预处理和全局归约。

| 问题 | 可用信息 | 仍须计算 |
|---|---|---|
| 内层解多准 | 外层梯度和接触集变化 | 当前真实线性残差、下降性与 CCD |
| 初值如何选 | 上一个系统的 Ritz 方向 | 用新矩阵建立小系统 |
| 如何降低迭代数 | 网格分组、粗空间、谱估计 | 当前层级系数与平滑代价 |
| 怎样降低每轮等待 | 可同时归约的两个点积 | 设备依赖、附加向量与精度检查 |

## 1. 先确定何时停止

令 $g_j=\nabla E(x_j)$。若 $A_j$ 是真实 Hessian，非精确 Newton 步要求

$$
\Vert A_jd_j+g_j\Vert_2\le\eta_j\Vert g_j\Vert_2,\qquad 0\le\eta_j<1 .
$$

在解附近，若 Hessian 局部 Lipschitz、逆有界且接受整步，Taylor 展开给出

```math
\begin{aligned}
g_{j+1}&=g_j+A_j d_j+O(\Vert d_j\Vert^2),\\[2pt]
\Vert d_j\Vert &\le\Vert A_j^{-1}\Vert (1+\eta_j)\Vert g_j\Vert,\\[2pt]
\Vert g_{j+1}\Vert &\le\eta_j\Vert g_j\Vert+O(\Vert g_j\Vert^2).
\end{aligned}
```

这解释了为什么 $\eta_j=O(\Vert g_j\Vert)$ 足以支持局部二次收敛。使用投影曲率时还要控制 $(\nabla^2E-A_j)d_j$，截断步长也会改变首阶项。参见 [1.2](../01-foundations/02-optimization-and-kkt-theory.md) 和 [Eisenstat–Walker 的强迫项选择](https://users.wpi.edu/~walker/Papers/forcing_terms%2CSISC_17%2C1996%2C16-32.pdf)。

下面是一种考虑接触数量的启发式规则，用来讨论强迫项的适用边界。设 $N_j$ 为活跃对数量， $\operatorname{clip}(v,l,u)=\min(u,\max(l,v))$。当 $j\ge1$ 且上一步梯度非零时，

```math
\begin{aligned}
c_j&=\frac{|N_j-N_{j-1}|}{\max(N_{j-1},1)},\\[2pt]
e_j&=\operatorname{clip}\left(0.9\frac{\Vert g_j\Vert^2}{\Vert g_{j-1}\Vert^2},10^{-6},0.05\right),\\[2pt]
\eta_j&=\begin{cases}
\max(0.02,e_j),&c_j>0.05,\\[2pt]
e_j,&c_j\le0.05 .
\end{cases}
\end{aligned}
```

当外层已收敛时直接停止。第一步没有前一梯度，需另给初始容差。若梯度缩小为上一轮的十分之一， $e_j=0.009$，触发门限时放宽到 $0.02$。固定下限意味着无法从这条规则推出渐近二次收敛。另一个缺陷是两组完全不同的 100 个接触对给出 $c_j=0$。若有稳定的图元编号，可另算 $1-|\mathcal C_j\cap\mathcal C_{j-1}|/|\mathcal C_j\cup\mathcal C_{j-1}|$，两集合均空时规定为零。比较集合也要付出排序或查询代价。

## 2. 带到下一步的是基向量

[2.1](../02-core-solvers/01-pcg-lanczos-and-deflation.md) 从 CG 系数还原 Lanczos 三对角矩阵。在预条件坐标中选取若干小 Ritz 值对应的向量，再映回物理坐标，得到旧基 $U\in\mathbb R^{n\times r}$。基的存储、恢复与正交化都有成本。

固定当前系统 $Ax=b$，此处 $x$ 是 Newton 方向的近似， $b=-g_j$。假设当前 $A$ 对称正定、 $U$ 列满秩。给定初猜 $\bar x$，沿旧基令 $x_0=\bar x+Uc$。强制新残差与旧基正交，

```math
\begin{aligned}
0&=U^T(b-A\bar x-AUc),\\[2pt]
W&=AU,\qquad E_c=U^TW,\\[2pt]
E_c\,c&=U^T(b-A\bar x).
\end{aligned}
```

$z^TE_c z=(Uz)^TA(Uz)\gt 0$ 对非零 $z$ 成立，故小系统可用 Cholesky 解。取 $r=6$ 时要算六列 $AU$，可用一次多右端乘法共享矩阵读取。若沿用旧的 $E_{\rm old}$，留下的投影残差为 $(I-E_cE_{\rm old}^{-1})U^T(b-A\bar x)$，通常非零。

**反例。** 原矩阵 $\operatorname{diag}(1,100)$ 加一个秩一更新 $200e_1e_1^T$ 后变为 $\operatorname{diag}(201,100)$。旧最小特征向量 $e_1$ 现在对应最大特征值。局部接触变化秩低，仍可能改变最慢方向。应检查当前能量下降、基的相关性和构建开销，参见[自伴系统的子空间复用](https://arxiv.org/abs/1208.0264)。

只做上述初值校正后，普通 PCG 可能重新引入旧方向。若要持续消元，可用

$$
P=I-UE_c^{-1}W^T,\qquad U^TAP=0,\qquad B=P B_0 P^T .
$$

这里 $B_0$ 是原来的对称正定预条件作用。 $B$ 在全空间上仅半正定，但在残差子空间 $U^Tr=0$ 内有 $P^Tr=r$，因此 $r^TBr=r^TB_0r\gt 0$。每次额外投影需要内积与小系统求解，不能把初值校正的成本代入持续消元方案。

## 3. 在一次求解内固定预条件器

将局部块求解、Chebyshev 平滑与粗层校正组合为一个两层预条件器。设 $D$ 是正定块对角近似， $L$ 是从粗到细的延拓， $A_c=L^T A L$。用 [2.2](../02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) 的根构造 $\omega_i$，先对误差施加 $F=\prod_i(I-\omega_iD^{-1}A)$。粗校正后再按相反顺序扫一遍。精确粗解时

$$
T_c=I-L A_c^{-1}L^TA,\qquad
I-B_0 A=F^{\ast_A}T_cF,\qquad F^{\ast_A}=A^{-1}F^TA .
$$

因 $T_c$ 是 $A$ 正交投影，有 $v^TA(I-B_0 A)v=\Vert T_cFv\Vert_A^2$。若对所有非零 $v$ 均有 $\Vert T_cFv\Vert_A\lt \Vert v\Vert_A$，就得到 $B_0\succ0$。谱上界估低、粗层奇异或内层按残差动态改变次数，均可能破坏所用推理。不同 Newton 步可更新层级，但下面的递推在**一次**线性求解内要求固定线性作用。

## 4. 两个点积如何合成一次归约

先只考虑固定正定预条件作用 $B$ 的情形，按 Ghysels 与 Vanroose 的方法推导，参见 [PETSc 的流水线 PCG 及原论文索引](https://petsc.org/release/manualpages/KSP/KSPPIPECG/)。这里 $\beta_k$ 指进入 $p_k$ 的系数，相当于 2.1 的 $\beta_{k-1}$。本节用 $z$ 表示另一辅助向量。

初始化 $r_0=b-Ax_0$、 $u_0=Br_0$、 $w_0=Au_0$。若残差已经达标，直接返回。在第 $k$ 步，以下两个标量都由当前向量决定，

$$
\gamma_k=r_k^T u_k,\qquad \delta_k=w_k^T u_k=u_k^T A u_k .
$$

每个线程先计算两项局部乘积，再把二元组一起求和。为什么不必再等 $p_k$ 形成后才算 $p_k^TAp_k$？精确算术下 $p_k=u_k+\beta_k p_{k-1}$ 且 $p_k^TAp_{k-1}=0$。故对 $k\gt 0$，

```math
\begin{aligned}
\delta_k
&=(p_k-\beta_k p_{k-1})^TA(p_k-\beta_k p_{k-1})\\[2pt]
&=p_k^TAp_k+\beta_k^2\gamma_{k-1}/\alpha_{k-1},\\[2pt]
\beta_k&=\gamma_k/\gamma_{k-1},\\[2pt]
\alpha_k&=\frac{\gamma_k}{\delta_k-\beta_k\gamma_k/\alpha_{k-1}}.
\end{aligned}
```

首轮取 $\beta_0=0,\ \alpha_0=\gamma_0/\delta_0$。在归约进行期间，逻辑上可并行计算 $m_k=B w_k$、 $n_k=A m_k$。等待标量就绪后更新

```math
\begin{aligned}
p_k&=u_k+\beta_kp_{k-1},&s_k&=w_k+\beta_ks_{k-1}=Ap_k,\\[2pt]
q_k&=m_k+\beta_kq_{k-1}=Bs_k,&z_k&=n_k+\beta_kz_{k-1}=Aq_k,\\[2pt]
x_{k+1}&=x_k+\alpha_kp_k,&r_{k+1}&=r_k-\alpha_ks_k,\\[2pt]
u_{k+1}&=u_k-\alpha_kq_k,&w_{k+1}&=w_k-\alpha_kz_k .
\end{aligned}
```

首轮直接用等号右边的第一项构造四个方向，不读取未初始化的数据。验证一条递推即可看清线性假设的作用， $Br_{k+1}=B(r_k-\alpha_ks_k)=u_k-\alpha_kq_k$。若 $B$ 每步变化，此等式一般失效。若持续投影或使用多层预处理，其内部还可能有额外归约。所谓单归约只指**这组 PCG 标量**。

## 5. 流水线的代价与停止条件

- **依赖。** 主机无需每轮读取标量时，设备仍要等归约完成。不同流能否重叠，取决于依赖和硬件资源。设备侧提前停止后要保护所有状态，防止已收敛世界再执行除法。
- **存储。** 上面显式列出了 $x,r,u,w,p,s,q,z,m,n$ 十个向量。若全部独立存储， $n_{\rm dof}=135000$ 时 FP32 占 $10\times135000\times4=5.4$ MB，FP64 占 10.8 MB。容量估算无法证明缓存命中率，矩阵、索引与其他工作集也会竞争缓存。
- **精度。** 递推中舍入误差会传播，分母还含两个接近量的差。出现非有限值、非正分母、停滞或候选收敛时，应从原始 $A,b$ 重算 $b-Ax$。必要时重建全部辅助量并重启。参见[舍入误差分析](https://arxiv.org/abs/1601.07068)。
- **区分两种操作。** 残差替换刷新同一次求解的状态。外层混合精度精修另解 $A\Delta x=b-Ax$，再用较高精度累加解，条件见 [2.4](../02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md)。前者的计时不能当作后者的性能。

**为什么只刷新 $r$ 不够？** 若将 $r$ 改为 $r+\Delta r$，要同时保持 $u=Br$ 和 $w=Au$，就要让 $u$ 增加 $B\Delta r$， $w$ 增加 $AB\Delta r$。旧方向是否仍与当前残差相容也须判断。从重算残差重新初始化能直接恢复这些关系，代价是放弃已有搜索方向。多个世界独立运行时，标量归约与停止也要分开，见 [6.4](../06-research-reports/04-batched-solves-and-stopping.md)。

## 自测

1. 原来有 100 对接触，其中 30 对被另外 30 对替代。数量变化率和集合差异率各是多少？
2. 若构建旧基校正耗时 6 个普通迭代单位，每轮持续投影额外花 0.2 个单位，原来需 60 轮，降到 48 轮是否值得？
3. 已经消除每步主机回读，能否让 $\alpha_k$ 在归约完成前用于更新？

<details>
<summary>核对答案</summary>

1. 数量变化为 0，交集有 70 对、并集有 130 对，集合差异为 $`1-70/130\approx46.2\%`$。
2. $6+48\times1.2=63.6\gt 60$。在误差和其他开销相同的条件下更慢。
3. 不能。 $\gamma_k,\delta_k$ 是更新的前置依赖。可以先计算不依赖这两个标量的工作。

</details>

[研究问题一、二](../06-research-reports/06-research-questions.md) · [下一篇 · 4.1 闭环刚体](../04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md) · [总目录](../README.md)
