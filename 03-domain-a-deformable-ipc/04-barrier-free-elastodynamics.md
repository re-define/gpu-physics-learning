# 3.4 无屏障无穿透弹性动力学：光滑增广拉格朗日与活跃集求解

[目录](../README.md) · [3.3 AGIPC](03-agipc-algebraic-coarsening.md) · [3.5 Divide and Truncate](05-divide-and-truncate-multiphysics.md) · [6.3 单点接触三种模型](../06-research-reports/03-one-contact-three-models.md)

基于增量势接触（IPC）的方法以对数屏障与连续碰撞检测（CCD）截断线搜索为支柱，在大变形弹性体仿真中建立了严格无穿透的数值基准。然而，在密集接触、极端压缩或高速撞击场景下，对数屏障在极小间隙处的二阶导数发散与单步全局最小撞击时间（TOI）截断构成了两重结构性效率瓶颈。

本节研读 Juntian Zheng、Zhaofeng Luo 与 Minchen Li 的工作 [*Robust and Efficient Penetration-Free Elastodynamics without Barriers*](https://arxiv.org/abs/2512.12151)（arXiv:2512.12151v3，收录于 ACM Transactions on Graphics 2026 / SIGGRAPH 2026，项目与代码见[官方主页](https://simulation-intelligence.github.io/barrier-free/)与[补充材料仓库](https://github.com/wiso-enoji/Barrier-Free-Supplementary)）。下文先剖析 IPC 对数屏障的两个结构性瓶颈，再从线性化不等式约束出发逐步推导光滑增广拉格朗日模型、CCD 活跃集更新与累积 TOI 终止准则，随后通过一维撞墙手算例题定量对比罚函数、对数屏障与增广拉格朗日的条件数及收敛特性，最后讨论其 GPU 并行结构、实验定位与适用边界。前置基础参见 [1.2 约束优化](../01-foundations/02-optimization-and-kkt-theory.md)、[1.7 碰撞检测与 CCD](../01-foundations/07-collision-detection-bvh-and-ccd.md)、[3.1 IPC 与 StiffGIPC](01-ipc-and-stiff-gipc-explained.md) 及 [6.3 单点接触三种模型](../06-research-reports/03-one-contact-three-models.md)。

## 1. 问题背景：IPC 对数屏障的两个结构性瓶颈

在后向欧拉离散下，令 $h\gt 0$ 为时间步长， $M$ 为集中质量矩阵， $U(x)$ 为包含弹性势能与半隐式平滑摩擦势能的总势能，自由预测位置为 $\tilde x=x^t+hv^t+h^2M^{-1}f_{\mathrm{ext}}^t$。对应的增量势为

$$
E(x,\tilde x)=\frac12(x-\tilde x)^TM(x-\tilde x)+h^2U(x).
$$

IPC 将无穿透约束转化为向目标函数叠加局部支撑对数屏障项 $\kappa\sum_{i\in\mathcal I}b(d_i(x),\hat d)$，并在每个 Newton 步中利用 CCD 限制搜索步长以维持严格正间隙 $d_i\gt 0$。尽管该框架在鲁棒性上表现突出，但在密集接触问题中受制于两类结构性瓶颈。

### 1.1 极近距离下的 Hessian 病态爆炸

由 [3.1 节](01-ipc-and-stiff-gipc-explained.md)可知，激活区 $0\lt d\lt \hat d$ 内的标量屏障 $b(d,\hat d)=-(d-\hat d)^2\ln(d/\hat d)$ 的前两阶导数满足

```math
\begin{aligned}
b'(d)&=-2(d-\hat d)\ln(d/\hat d)-\frac{(d-\hat d)^2}{d}\sim -\frac{\hat d^2}{d}\qquad (d\to 0^+),\\[2pt]
b''(d)&=-2\ln(d/\hat d)+\frac{(\hat d-d)(3d+\hat d)}{d^2}\sim \frac{\hat d^2}{d^2}\qquad (d\to 0^+).
\end{aligned}
```

当物体承受高接触应力被压至极小间隙 $d\ll\hat d$ 时，为平衡外部载荷 $F$，屏障一阶排斥力满足 $-\kappa b'(d)\approx \kappa\hat d^2/d\approx F$。由此可得平衡态附近的局部接触曲率为

$$
k_c=\kappa b''(d)\approx \kappa\frac{\hat d^2}{d^2}\approx \frac{F}{d}.
$$

这表明即使保持或下调屏障权重 $\kappa$，只要高应力把平衡间隙 $d$ 压小，或为减少偏移伪影而缩小 $\hat d$，接触 Hessian 的法向特征值仍按 $O(d^{-2})$（固定 $\kappa$）或 $O(F/d)$（固定应力 $F$）急剧增长。即便采用自适应刚度的三次屏障（Cubic Barrier，将 $\kappa$ 调为 $O(d^{-2}+\rho(H))$），其接触 Hessian 仍按 $O(d^{-1})$ 发散。

刚度尺度在非接触区与受压接触区之间拉开数个数量级后，全局 Newton 矩阵的条件数 $\kappa_2(H)$ 显著恶化，迫使预条件共轭梯度法（PCG）消耗大量迭代次数，或必须引入高构造开销的多级预条件器（如 [StiffGIPC](01-ipc-and-stiff-gipc-explained.md) 中的 CE-MAS）。此外，由链式法则 $\nabla_x^2 b(d)=b''(d)\nabla d\,\nabla d^T+b'(d)\nabla^2 d$，负曲率项 $b'(d)\nabla^2 d$ 还要求对每个接触局部矩阵进行半正定（PSD）投影。另一附带问题是当网格尺寸小于激活距离 $\hat d$ 时，基于无符号距离阈值的检测会在测地线邻近但未真正碰撞的三角形间产生大量虚假接触对（见原论文 §6.1 图 13）。

### 1.2 TOI 步长锁死与活跃集探索迟滞

第二个瓶颈来自 IPC 过滤线搜索与不等式活跃集探索之间的耦合冲突，称为撞击时间锁死（Time-of-Impact locking，简称 TOI locking）。在每一次 Newton 迭代中，求解二次代理模型得到可能包含穿透的试探状态 $\hat x$，随后 CCD 沿直线段 $x^{[k]}\to\hat x$ 计算全场景所有候选图元对的最小碰撞时间并截断步长：

$$
x^{[k+1]}=(1-\alpha^{[k+1]})x^{[k]}+\alpha^{[k+1]}\hat x,\qquad \alpha^{[k+1]}\in[0,1].
$$

在传统 IPC 中，系统接受截断后的无穿透状态 $x^{[k+1]}$ 并直接丢弃试探态 $\hat x$。若场景中存在成千上万处潜在碰撞，只要最早发生接触的一对图元给出了极小的 $\alpha^{[k+1]}$，整个系统的位移更新便在此处被锁死：仅有这一最先触碰的局部对进入屏障激活距离，其余在 $x^{[k]}\to\hat x$ 后半段本应撞击的大量图元对因 $\hat x$ 被丢弃而失去响应信息，不得不在后续数十乃至数百轮 Newton 迭代中被逐个发现。

```text
传统 IPC 迭代循环（丢弃试探态，产生 TOI 锁死）：
  x^[k] --(Newton 代理解)--> x_hat --(全局最小 TOI 截断)--> x^[k+1]
                                |                             |
                           直接丢弃 x_hat                 回退至 x^[k+1] 重建约束
                       （大 TOI 碰撞信息丢失）          （仅最先碰撞对进入屏障）

无屏障增广拉格朗日双态循环（保留试探态与显式活跃集）：
  x_hat^[k] --(增广拉格朗日子问题 + 对偶更新)--> x_hat^[k+1]
      |                                              |
      |                    +--(沿 x^[k]->x_hat^[k+1] 做 CCD 过滤)--> 更新活跃集 C^[k+1]
      |                    |
  x^[k] ----(按保守步长 alpha^[k+1] 插值)----------> x^[k+1] （严格无穿透路径）
```

放弃丢弃 $\hat x$、改为直接从允许穿透的试探态 $\hat x^{[k]}$ 延续优化，能够让较大 TOI 的碰撞对在早期即被纳入约束集并同步产生排斥响应。然而，一旦允许 $\hat x^{[k]}$ 发生穿透，无符号距离在穿透后梯度反向，对数屏障亦因 $d\le 0$ 失去定义；若简单改用固定刚度的二次罚函数，高应力下 $\hat x^{[k]}$ 仍会残留穿透深度，导致 CCD 反复返回近零步长 $\alpha^{[k]}\approx 0$ 而停滞。这正是引入带符号线性化约束与增广拉格朗日方法的直接动因。

## 2. 核心数学模型与逐步推导

为与原论文 [arXiv:2512.12151v3](https://arxiv.org/html/2512.12151) 第 4 节保持一致，下文在核心推导中以 $\mu\gt 0$ 表示增广拉格朗日罚系数（对应一般约束优化教材中的罚参数 $\rho$；原论文表 2 中 $\rho$ 用于表示材料质量密度，摩擦系数则记为 $\mu_f$）。在符号可能交叉之处，下文均明确区分。

### 2.1 无穿透路径与中间态解耦

算法在同一物理时间步 $t\to t+1$ 内并行维护两个状态序列与一个显式活跃接触集。

**允许穿透的优化中间态 $\{\hat x^{[k]}\}$。** 由带线性不等式约束的子问题逐轮更新，

$$
\hat x^{[k]}=\arg\min_{\hat x} E(\hat x,\tilde x)\qquad \text{s.t.}\quad c^{[k]}(\hat x)\ge 0 .
$$

**严格无穿透的分段线性路径 $\{x^{[k]}\}$。** 始于 $x^{[0]}=x^t$，每轮沿直线段 $x^{[k]}\to\hat x^{[k+1]}$ 经保守 CCD（以及体单元无翻转检测）求得最大可行步长 $\alpha^{[k+1]}\in[0,1]$，按凸组合推进，

$$
x^{[k+1]}=(1-\alpha^{[k+1]})x^{[k]}+\alpha^{[k+1]}\hat x^{[k+1]}.
$$

**显式活跃约束集 $\mathcal C^{[k]}=\{(i,\lambda_i,\gamma_i)\}_{i\in\mathcal I_{\mathcal C}}$。** 存储每个活跃点-面或边-边接触对的索引 $i$、拉格朗日乘子估计 $\lambda_i\ge 0$ 以及衰减因子 $\gamma_i\in(0,1]$。

因为初始构型 $x^{[0]}=x^t$ 无相交，且每一段直线过渡 $[x^{[k]},x^{[k+1]}]$ 均由保守加性连续碰撞检测（ACCD）确保无穿透（对 Neo-Hookean 等不可翻转材料同时保证 $\det F\gt 0$），按迭代次数 $k$ 归纳可知，无论中间态 $\hat x^{[k]}$ 是否存在穿透，最终输出的分段线性轨迹 $\{x^{[k]}\}$ 始终严格无穿透。

### 2.2 约束线性化与光滑增广拉格朗日函数

为使接触约束在穿透中间态 $\hat x$ 上依然具有一致的法向定向（并兼容余维三角形与边图元），原论文在当前无穿透状态 $x=x^{[k]}$ 处对每个活跃对 $i\in\mathcal I_{\mathcal C}$ 的无符号距离 $d_i$ 作一阶 Taylor 展开，构造带接触偏移 $\delta\gt 0$ 的线性化带符号距离约束：

$$
c_i(\hat x):=d_i(x)+\nabla d_i(x)^T(\hat x-x)-\delta\ge 0 .
$$

展开基准点 $x$ 严格无相交，因此 $d_i(x)\gt 0$ 且外法向梯度 $\nabla d_i(x)$ 指向增大分离距离的方向，不会因 $\hat x$ 发生穿透而翻转。

为在不令罚系数 $\mu$ 趋于无穷的前提下求解上述不等式约束子问题，引入非负松弛变量 $s_i\in[0,\infty)$ 将 $c_i(\hat x)\ge 0$ 化为等式 $c_i(\hat x)-s_i=0$，并在增量势上叠加带衰减权重 $\gamma_i\in(0,1]$ 的增广拉格朗日项（原论文式 (12)）：

$$
\mathcal L(\hat x,s;\lambda,\gamma)=E(\hat x,\tilde x)+\sum_{i\in\mathcal I_{\mathcal C}}\gamma_i\left[\frac{\mu}{2}\big(c_i(\hat x)-s_i\big)^2-\lambda_i\big(c_i(\hat x)-s_i\big)\right].
$$

**松弛变量的解析消去与一阶、二阶连续性分析。** 固定 $\hat x$ 与 $\lambda_i$，对单个约束项关于 $s_i\ge 0$ 配方，

$$
\frac{\mu}{2}(c_i-s_i)^2-\lambda_i(c_i-s_i)
=\frac{\mu}{2}\left[s_i-\left(c_i(\hat x)-\frac{\lambda_i}{\mu}\right)\right]^2-\frac{\lambda_i^2}{2\mu}.
$$

由此直接得到 $s_i\ge 0$ 的唯一闭式极小点（原论文式 (14)）：

$$
s_i^\ast(\hat x)=\max\left(0,\; c_i(\hat x)-\frac{\lambda_i}{\mu}\right).
$$

注意 $c_i(\hat x)-s_i^\ast(\hat x)-\lambda_i/\mu=\min(0,\, c_i(\hat x)-\lambda_i/\mu)=-\max(0,\, \lambda_i/\mu-c_i(\hat x))$。将 $s_i^\ast(\hat x)$ 回代，便等价地得到经典 Rockafellar–Wets 形式的光滑增广拉格朗日函数：

```math
\begin{aligned}
\mathcal L_\mu(\hat x,\lambda)&:=\min_{s\ge 0}\mathcal L(\hat x,s;\lambda,\gamma)\\[2pt]
&=E(\hat x,\tilde x)+\sum_{i\in\mathcal I_{\mathcal C}}\frac{\gamma_i}{2\mu}\left[\left(\max\big(0,\;\lambda_i-\mu c_i(\hat x)\big)\right)^2-\lambda_i^2\right].
\end{aligned}
```

记标量函数 $\psi(z)=\frac{1}{2\mu}\max(0,z)^2$，其中 $z_i=\lambda_i-\mu c_i(\hat x)$。其导数性质可分三点说明。

**一阶导数连续（$C^1$ 光滑性）。** $\psi'(z)=\frac{1}{\mu}\max(0,z)$ 在 $z=0$ 处左右极限均为 $0$，因此 $\mathcal L_\mu(\hat x,\lambda)$ 关于 $\hat x$ 处处一阶连续可微。由链式法则并利用 $\nabla_{\hat x}c_i(\hat x)=\nabla d_i(x)$，第 $i$ 个接触项的梯度为

```math
\begin{aligned}
g_{\mathrm{c},i}(\hat x)
&=-\gamma_i\max\big(0,\;\lambda_i-\mu c_i(\hat x)\big)\nabla d_i(x)\\[2pt]
&=\mu\gamma_i\left(c_i(\hat x)-\frac{\lambda_i}{\mu}-s_i^\ast(\hat x)\right)\nabla d_i(x).
\end{aligned}
```

当 $s_i^\ast\gt 0$（即 $c_i(\hat x)\gt\lambda_i/\mu$，约束非活跃）时，括号内恰为零，接触力自动消失；当 $s_i^\ast=0$（即 $c_i(\hat x)\le\lambda_i/\mu$，约束活跃）时，接触力沿 $+\nabla d_i(x)$ 方向提供大小为 $\gamma_i(\lambda_i-\mu c_i(\hat x))\ge 0$ 的排斥作用。

**二阶导数性质与自动半正定性。** 函数 $\psi''(z)$ 在 $z=0$ 处存在跳跃（属于 $C^{1,1}$ 分段二次、半光滑函数），在可微区域内消去松弛变量后的精确广义接触 Hessian 为

```math
\nabla_{\hat x}^2\phi_i(\hat x)=
\begin{cases}
\mu\gamma_i\,\nabla d_i(x)\nabla d_i(x)^T,&c_i(\hat x)\lt \lambda_i/\mu\ \ (s_i^\ast=0),\\[2pt]
0,&c_i(\hat x)\gt \lambda_i/\mu\ \ (s_i^\ast\gt 0).
\end{cases}
```

由于 $c_i(\hat x)$ 是 $\hat x$ 的仿射函数，其二阶导数 $\nabla_{\hat x}^2 c_i\equiv 0$。与 IPC 对数屏障相比，这里既不存在导致不定性的负切向曲率项 $b'(d)\nabla^2 d$，也不存在随间隙 $d\to 0$ 发散的 $b''(d)$ 因子：每个接触项的 Hessian 恒为秩一对称半正定矩阵，最大特征值固定受控于 $\mu\gamma_i\Vert\nabla d_i(x)\Vert_2^2$，无需对接触块执行特征分解或 PSD 投影。

**交替原始求解与算法 2 中的 Hessian 约定。** 需注意原论文 Algorithm 2（`SolveSubproblem`）采用的是关于 $(s,\hat x)$ 的交替原始更新：先按式 (14) 固定 $s_i\leftarrow\max(0,c_i(\hat x)-\lambda_i/\mu)$，再在当前固定的 $s$ 下对 $\mathcal L(\hat x,s;\lambda,\gamma)$ 组装梯度与 Hessian：

$$
G=\nabla E(\hat x,\tilde x)+\sum_{i\in\mathcal I_{\mathcal C}}\mu\gamma_i\left(c_i(\hat x)-\frac{\lambda_i}{\mu}-s_i\right)\nabla d_i(x),
$$

$$
H=\operatorname{SPDProject}\big(\nabla^2 E(\hat x,\tilde x)\big)+\sum_{i\in\mathcal I_{\mathcal C}}\mu\gamma_i\nabla d_i(x)\nabla d_i(x)^T .
$$

此处 $G$ 与消去 $s_i$ 后的精确光滑梯度完全一致；而 $H$ 对 $\mathcal C$ 中暂时处于 $s_i\gt 0$ 状态的约束仍保留了 $\mu\gamma_i\nabla d_i\nabla d_i^T$ 项。该项保证 $H$ 对称正定，且在线搜索（要求 $\mathcal L(\hat x+rp)\lt \mathcal L(\hat x)$，$r\in[0,1]$）满足单步满步 $r=1$ 时退出内循环（对线性弹性总是单次内迭代即退出；对非凸非线性弹性可防止 $\hat x$ 在不规则能量地形中停滞导致 $\lambda_i$ 异常膨胀）。为避免非活跃约束的残留 Hessian 项长期拖累收敛，论文配合引入了衰减因子 $\gamma_i$。

### 2.3 对偶乘子更新、约束衰减与 CCD 活跃集管理

在每次原始求解得到 $\hat x$ 后，重新计算 $s_i\leftarrow\max(0,c_i(\hat x)-\lambda_i/\mu)$ 并执行标准增广拉格朗日对偶更新（原论文式 (13)）：

$$
\lambda_i\leftarrow \lambda_i-\mu\big(c_i(\hat x)-s_i\big).
$$

分情况代入 $s_i$ 可立即验证它与投影对偶更新的代数等价性：

```math
\lambda_i^{[k+1]}=
\begin{cases}
\lambda_i^{[k]}-\mu c_i(\hat x^{[k+1]})\ge 0,&s_i=0\ \ (\text{即 } c_i(\hat x^{[k+1]})\le \lambda_i^{[k]}/\mu),\\[2pt]
0,&s_i\gt 0\ \ (\text{即 } c_i(\hat x^{[k+1]})\gt \lambda_i^{[k]}/\mu),
\end{cases}
```

即等价于紧凑形式

$$
\lambda_i^{[k+1]}=\max\Big(0,\;\lambda_i^{[k]}-\mu c_i(\hat x^{[k+1]})\Big).
$$

同步执行衰减因子更新（Algorithm 2 第 24–30 行）：当 $s_i=0$（约束活跃）时重置 $\gamma_i\leftarrow 1$；当 $s_i\gt 0$（约束非活跃）时按几何比例衰减 $\gamma_i\leftarrow \Gamma\gamma_i$，论文在全部实验中取 $\Gamma=0.9$。若立刻将非活跃约束删除（等价于 $\Gamma=0$），目标函数与 Hessian 会在迭代间剧烈跳变，诱发约束反复进出活跃集的振荡；若从不删除，大量历史非活跃对会持续占用装配与 PCG 开销。取 $\Gamma=0.9$ 并在 $\gamma_i\lt 0.01$ 时移出活跃集（对应连续 $44$ 轮非活跃，$0.9^{43}\approx 0.0108\gt 0.01$，$0.9^{44}\approx 0.0097\lt 0.01$），使非活跃约束平滑退场。

**CCD 驱动的逐顶点最早碰撞过滤（Algorithm 3）。** 大时间步或高速撞击下的早期试探态 $\hat x^{[k]}$ 可能一次性穿透多层表面。若把 CCD 沿 $x^{[k]}\to\hat x^{[k+1]}$ 检出的全部相交对无差别加入 $\mathcal C$，会引入大量跨越表层的冗余乃至互相冲突的线性化约束。原论文的过滤规则如下：

1. 通过线性层次包围盒（LBVH）宽相与 ACCD 窄相，收集在 $x^{[k]}\to\hat x^{[k+1]}$ 过渡中发生相交且尚不在 $\mathcal I_{\mathcal C}$ 中的新图元对 $\mathcal I'$，并记录各自碰撞时刻 $T_i\in[0,1]$。
2. 对每个网格顶点 $v$，在所有包含 $v$ 的新相交对中求最早碰撞时刻 $T_v=\min_{i\in\mathcal I',\;v\in i} T_i$。
3. 仅当某候选对 $i\in\mathcal I'$ 至少为其一个顶点的最早碰撞对，即满足 $T_i\in\{T_v\mid v\in i\}$ 时，才将其加入活跃集 $\mathcal C'$ 并初始化 $(\lambda_i,\gamma_i)=(0,1)$。
4. 遍历 $\mathcal C'$，移出所有满足 $\gamma_i\lt 0.01$ 的已衰减非活跃约束。

（注：原论文 Algorithm 1 伪代码第 10 行在调用 `UpdateActiveSet` 时印作传入 $\hat x^{[k]}$，而正文 §4.1、§4.3 与 Algorithm 3 第 4 行说明该检测针对无穿透态 $x^{[k]}$ 到最新试探态的 CCD 过渡并同步产生步长 $\alpha^{[k+1]}$；实现上二者共享同一轮 CCD 查询。）

该过滤策略既不会因漏选必要约束导致停滞——任何持续阻碍 CCD 推进的最早相交对必然通过其关联顶点的最小值筛选——又能在剧烈反弹场景（如压缩弹性球释放阶段）中将活跃约束规模压低一个数量级（原论文 §6.3 图 20 显示无过滤时约束数可达过滤方案的 $10\times$）。

### 2.4 累积 TOI 终止准则、收敛性分析与关键扩展

展开迭代递推 $x^{[k+1]}=(1-\alpha^{[k+1]})x^{[k]}+\alpha^{[k+1]}\hat x^{[k+1]}$（取 $\alpha^{[0]}=1$），第 $k$ 步的无穿透构型可写为初态 $x^t$ 与全部中间态的凸组合（原论文式 (7)–(9)）：

```math
x^{[k]}=\beta_0^{[k]}x^t+\sum_{i=1}^k\beta_i^{[k]}\hat x^{[i]},\qquad
\beta_i^{[k]}=\alpha^{[i]}\prod_{j=i+1}^k(1-\alpha^{[j]}),\quad 0\le i\le k .
```

记前 $K_{\min}$ 个状态的总权重为 $\beta^{[k]}=\sum_{i=0}^{K_{\min}-1}\beta_i^{[k]}$。在前 $K_{\min}-1$ 轮中 $\beta^{[k]}=1$，此后每轮按 $\beta^{[k+1]}=(1-\alpha^{[k+1]})\beta^{[k]}$ 递减。当满足

$$
\beta^{[k]}\lt \epsilon
$$

时，算法终止并输出 $x^{t+1}=x^{[k]}$、$v^{t+1}=(x^{[k]}-x^t)/h$（通常取 $\epsilon=10^{-3}$，无摩擦体网格取 $K_{\min}=2$，含摩擦或布料取 $K_{\min}=6$）。

**该终止准则的物理意义与理论边界。** 下述三项分析须严格区分适用假设。

**避免非接触区阻尼伪影。** 考虑一个位于非接触区、以常速度 $v$ 自由运动的质点，每轮求解均给出 $\hat x^{[i]}=x^t+hv$（$i\ge 1$）。若因远端接触区 TOI 截断而提前终止，该质点的实际净位移为 $(1-\beta_0^{[k]})hv$。要求 $\beta_0^{[k]}\le\beta^{[k]}\lt\epsilon$，可保证非接触区至少保留 $1-\epsilon$ 比例的预期速度，从而避免按固定迭代步数截断时常见的全局人工阻尼。

**有限步终止机制（线性弹性假设下）。** 若某轮 $\alpha^{[k]}$ 暂时趋近于 $0$，则 $x^{[k]}$ 几乎不动，线性化约束 $c(\hat x)$ 保持稳定，且 Algorithm 3 会将导致小 TOI 的阻碍对纳入 $\mathcal C$。依据 Nocedal 与 Wright 教材定理 17.6，在线性弹性与充分大（但有限）的 $\mu$ 条件下，增广拉格朗日迭代使原始与对偶误差关于真 KKT 解按指数衰减，从而驱动 $c_i(\hat x^{[k+1]})\to 0$。由于偏移 $\delta\gt 0$，位移方向 $\hat x^{[k+1]}-x^{[k]}$ 终将落入各阻塞对距离梯度的正半空间，使后续 $\alpha^{[k+1]}$ 恢复严格正下界，于是 $\beta^{[k]}$ 呈几何衰减并在有限步内低于 $\epsilon$。

**一阶时间积分精度（半隐式欧拉类比与假设边界）。** 在无接触且 $K_{\min}=1$ 时，记 $v^{[k]}=(x^{[k]}-x^t)/h$，单步 Newton 迭代给出（原论文式 (15)）：

```math
\begin{aligned}
v^{[k+1]}
&=v^{[k]}-\big(M+h^2\nabla^2 U(x^{[k]})\big)^{-1}\big[M(v^{[k]}-v^t)+h\nabla U(x^{[k]})\big]\\[2pt]
&=v^t-hM^{-1}\nabla U(x^t)+O(h^2),
\end{aligned}
```

其中利用了 Neumann 级数展开 $(M+O(h^2))^{-1}=M^{-1}+O(h^2)$ 与内力 $\nabla U$ 的 Lipschitz 连续性假设，单步局部截断误差为 $O(h^2)$。在有接触时，原论文给出启发式论证：在活跃集不变的时间段内，若 $\mu$ 充分大且 $\delta$ 充分小，迭代近似在约束线性子空间内执行半隐式欧拉，局部截断误差保持 $O(h^2)$；假设轨线光滑、当 $h\to 0$ 时活跃集仅发生 $O(1)$ 次切换且每次切换引入 $O(h)$ 速度误差，则全局累积误差为 $O(1)O(h)+O(h^{-1})O(h^2)=O(h)$。原论文 §4.4 明确指出，上述推导属于高层次机理分析，尚未严格纳入动量方程残差及一般非线性弹性的完整误差界；一阶收敛阶主要通过 §6.1 的一维解析算例与三维双球碰撞步长加密实验加以验证。

**三项配套机制。** 为使上述核心模型覆盖完整弹性动力学场景，原论文还设计了三项配套组件：

- **条件数感知的罚系数初始化（§5.2）。** 每时间步初取 $\mu_{\mathrm{init}}=C\max_i(\nabla^2 E)_{ii}$（全实验统一 $C=0.1$），使接触 Hessian 与弹性+惯性 Hessian 处于同一量级；同时保留兜底规则：若连续 $50$ 轮出现 $\alpha^{[k]}\lt 10^{-4}$，则令 $\mu\leftarrow 2\mu$、$\delta\leftarrow \delta/2$（原论文报告该兜底机制在全部测试算例中均未被触发，表明 $\mu_{\mathrm{init}}$ 已足够有效）。
- **无罚函数移动 Dirichlet 边界（§5.3）。** 不同于 IPC 为防移动边界直接穿入物体而引入极硬弹簧罚项，本方法允许 $\hat x^{[0]}$ 穿透，因此直接在 $\hat x^{[0]}$ 中将移动边界顶点置为目标位置，并在线性系统中清零其对应梯度与非对角 Hessian 块（保留对角块）以消去自由度。最终无穿透状态 $x^{[k]}$ 的边界位置是旧边界与目标位置的线性混合，目标权重至少为 $1-\epsilon$，从而给出显式边界位置误差上界 $e_{\mathrm{boundary}}\le\frac{\epsilon}{1-\epsilon}hv_{\mathrm{boundary}}$（原论文式 (21)，其中 $v_{\mathrm{boundary}}$ 为移动边界顶点的最大速度）。
- **半隐式平滑摩擦（附录 A）。** 沿用 IPC 的 $C^2$ 平滑摩擦势 $U_f(x)=\sum_i\mu_f F_i^t f_0(\Vert u_i\Vert;\epsilon_v)$，以上一步活跃对的法向力 $F_i^t=h^{-2}\mu(c_i(x^t)-s_i-\lambda_i/\mu)$ 与切向基作为当前步常量，其中 $h^{-2}$ 用于对齐增量势（式 (2)）与势能 $U(x)$ 之间的量纲差异。

## 3. 极简手算例题：单点撞墙中的条件数与收敛对比

本节构造一个与 [6.3 节](../06-research-reports/03-one-contact-three-models.md)完全同参的单质点撞墙例题，以逐行可手算的精确数字，定量比较“纯二次罚函数 / 对数屏障的刚度暴增”与“固定有限罚系数配合对偶乘子迭代”在 Hessian 条件数与 CCD 推进上的本质差异。

### 3.1 问题设定与单位约定

考虑平面内一个质量为 $m=1\ \mathrm{kg}$、时间步长为 $h=0.1\ \mathrm{s}$ 的自由质点（无弹性势能、无摩擦），水平刚性墙位于 $y=0$，法向可行域为 $y\ge 0$。切向坐标 $x$ 不受约束，保留它以使全局 Hessian 为 $2\times 2$ 矩阵，从而明确定义二范数条件数 $\kappa_2(H)$。

为便于与 [6.3 节](../06-research-reports/03-one-contact-three-models.md)直接对齐，将增量势除以 $h^2$，令惯性等效刚度为

$$
a=\frac{m}{h^2}=\frac{1}{0.1^2}=100\ \mathrm{N/m}.
$$

取步初法向位置 $y^t=0.05\ \mathrm{m}$、自由速度 $v_f=-1\ \mathrm{m/s}$，则法向自由预测位置为 $\tilde y=y^t+hv_f=0.05+0.1\times(-1)=-0.05\ \mathrm{m}$。忽略与法向解耦的切向常量，法向增量势（除以 $h^2$ 后）为 $\frac12 a(y-\tilde y)^2=50(y+0.05)^2$。此时系统 Hessian 为对角矩阵

$$
H=\operatorname{diag}(a,\; a+k_c)=\operatorname{diag}(100,\; 100+k_c),\qquad
\kappa_2(H)=\frac{100+k_c}{100}=1+\frac{k_c}{100},
$$

其中 $k_c\ge 0$ 为接触模型引入的法向局部曲率。下面以 $\rho\gt 0$ 记固定罚系数（单位 $\mathrm{N/m}$，对应第 2 节中的 $\mu/h^2$），乘子 $\lambda$ 的单位为牛顿（$\mathrm{N}$）。

### 3.2 零偏移基准（$\delta=0$）：罚函数、对数屏障与增广拉格朗日对照

硬接触约束 $g(y)=y\ge 0$ 的精确 KKT 解为 $y^\ast=0\ \mathrm{m}$，法向平均接触力 $\lambda^\ast=a(0-\tilde y)=100\times 0.05=5\ \mathrm{N}$。

**模型 A：纯二次罚函数（无乘子）。** 最小化 $\frac12 a(y-\tilde y)^2+\frac12\rho\min(y,0)^2$，当 $\tilde y\lt 0$ 时解唯一：

$$
y_{\mathrm{pen}}=\frac{a}{a+\rho}\tilde y=-\frac{0.05}{1+\rho/100},\qquad k_c=\rho,\qquad \kappa_2(H)=1+\frac{\rho}{100}.
$$

压入深度与条件数严格成反比：$|y_{\mathrm{pen}}|=0.05/\kappa_2(H)$。要将穿透量压至 $5\times 10^{-5}\ \mathrm{m}$，必须取 $\rho=99\,900\ \mathrm{N/m}$，条件数随之暴增至 $\kappa_2(H)=1\,000$；要压至 $5\times 10^{-6}\ \mathrm{m}$，条件数须达 $10\,000$。

**模型 B：IPC 对数屏障（激活距离 $D=0.04\ \mathrm{m}$）。** 沿用 [6.3 节](../06-research-reports/03-one-contact-three-models.md)公式 $b(y)=-(y-D)^2\ln(y/D)$，平衡条件为 $a(y-\tilde y)+\kappa b'(y)=0$，接触曲率为 $k_c=\kappa b''(y)$。当为减小平衡间隙而降低 $\kappa$（等价于在固定 $\kappa$ 下增大载荷与惯性力 $a|\tilde y|$）时，平衡点 $y_{\mathrm{bar}}$ 逼近 $0^+$，由第 1.1 节渐近关系可知 $k_c\approx F/y_{\mathrm{bar}}\approx 5/y_{\mathrm{bar}}$。下表给出数值精确解：

| 屏障权重 $\kappa$（$\mathrm{N/m}$） | 平衡间隙 $y_{\mathrm{bar}}$（$\mathrm{m}$） | 平衡接触力 $F$（$\mathrm{N}$） | 接触曲率 $k_c=\kappa b''$（$\mathrm{N/m}$） | 条件数 $\kappa_2(H)$ |
|---:|---:|---:|---:|---:|
| $100$ | $1.7356\times 10^{-2}$ | $6.7356$ | $859.08$ | $9.59$ |
| $10$ | $3.6471\times 10^{-3}$ | $5.3647$ | $1\,440.10$ | $15.40$ |
| $1$ | $3.3793\times 10^{-4}$ | $5.0338$ | $14\,254.60$ | $143.55$ |
| $0.1$ | $3.2295\times 10^{-5}$ | $5.0032$ | $153\,655.55$ | $1\,537.56$ |
| $0.01$ | $3.2041\times 10^{-6}$ | $5.0003$ | $1\,558\,736.93$ | $15\,588.37$ |

可见当 $y_{\mathrm{bar}}$ 从 $3.65\ \mathrm{mm}$ 缩至 $3.20\ \mu\mathrm{m}$ 时，IPC 的 Hessian 条件数由 $15.4$ 暴涨至 $1.56\times 10^4$，增长约三个数量级。

**模型 C：光滑增广拉格朗日（固定有限罚系数 $\rho=900\ \mathrm{N/m}$）。** 整个迭代过程中罚系数恒定不变，因此接触曲率恒为 $k_c=\rho=900\ \mathrm{N/m}$，条件数恒为

$$
\kappa_2(H)=1+\frac{900}{100}=10 .
$$

在第 $k$ 轮给定 $\lambda^{k-1}\ge 0$ 时，对 $\mathcal L_\rho(y,\lambda^{k-1})=\frac12 a(y-\tilde y)^2+\frac{1}{2\rho}[\max(0,\lambda^{k-1}-\rho y)^2-(\lambda^{k-1})^2]$ 求驻点（在活跃分支 $\lambda^{k-1}-\rho y\ge 0$ 上），得

$$
a(\hat y^k-\tilde y)-\lambda^{k-1}+\rho\hat y^k=0
\quad\Longrightarrow\quad
\hat y^k=\frac{a\tilde y+\lambda^{k-1}}{a+\rho}=\frac{-5+\lambda^{k-1}}{1000}.
$$

随后执行对偶更新 $\lambda^k=\max(0,\;\lambda^{k-1}-\rho\hat y^k)$。将 $\hat y^k$ 代入可得精确误差递推：

$$
\lambda^\ast-\lambda^k=\frac{a}{a+\rho}(\lambda^\ast-\lambda^{k-1})=0.1\,(\lambda^\ast-\lambda^{k-1}).
$$

从 $\lambda^0=0$ 出发，前四轮逐行计算结果全部为精确有限小数：

| 轮次 $k$ | 输入乘子 $\lambda^{k-1}$（$\mathrm{N}$） | 试探位置 $\hat y^k=\frac{-5+\lambda^{k-1}}{1000}$（$\mathrm{m}$） | 更新乘子 $\lambda^k=\max(0,\lambda^{k-1}-900\hat y^k)$（$\mathrm{N}$） | 乘子误差 $\lambda^\ast-\lambda^k$（$\mathrm{N}$） | 条件数 $\kappa_2(H)$ |
|---:|---:|---:|---:|---:|---:|
| $1$ | $0$ | $-0.005$ | $0-900(-0.005)=4.5$ | $0.5$ | $10$ |
| $2$ | $4.5$ | $-0.0005$ | $4.5-900(-0.0005)=4.95$ | $0.05$ | $10$ |
| $3$ | $4.95$ | $-0.00005$ | $4.95-900(-0.00005)=4.995$ | $0.005$ | $10$ |
| $4$ | $4.995$ | $-0.000005$ | $4.995-900(-0.000005)=4.9995$ | $0.0005$ | $10$ |

在第 $3$ 轮，增广拉格朗日将穿透量压至 $5\times 10^{-5}\ \mathrm{m}$，与 $\rho=99\,900\ \mathrm{N/m}$ 的纯罚函数持平，但条件数恒为 $10$（缩小 $100\times$）；在第 $4$ 轮达到 $5\times 10^{-6}\ \mathrm{m}$，条件数较同等精度的纯罚函数缩小 $1\,000\times$，较同等间隙量级的 IPC 对数屏障（$\kappa_2\approx 1.56\times 10^4$）缩小逾 $1\,500\times$。

### 3.3 正接触偏移（$\delta=0.001\ \mathrm{m}$）与 CCD 停滞消除

现在按原论文机制引入正接触偏移 $\delta=0.001\ \mathrm{m}$（$1\ \mathrm{mm}$），约束变为 $c(y)=y-0.001\ge 0$，精确 KKT 乘子为 $\lambda^\ast=a(\delta-\tilde y)=100\times 0.051=5.1\ \mathrm{N}$。仍固定 $\rho=900\ \mathrm{N/m}$（$\kappa_2(H)=10$），取保守 CCD 缩放系数 $\sigma=0.8$、$K_{\min}=1$、$\epsilon=10^{-3}$，假定墙面约束已位于活跃集（若初始 $\mathcal C^{[0]}=\emptyset$，仅多出第 $0$ 轮自由试探 $\hat y=-0.05$ 触发 CCD 并将墙面加入 $\mathcal C$，此后完全相同）。

驻点方程为 $100(\hat y^k+0.05)+900(\hat y^k-0.001)-\lambda^{k-1}=0$，即

$$
\hat y^k=\frac{-5+0.9+\lambda^{k-1}}{1000}=\frac{-4.1+\lambda^{k-1}}{1000}.
$$

**情况 1：纯二次罚函数（$\lambda\equiv 0$ 冻结，相同 $\rho=900\ \mathrm{N/m}$）。** 每轮均解得同一穿透中间态 $\hat y=-0.0041\ \mathrm{m}\lt 0$。沿 $y^{[k-1]}\to\hat y$ 做 CCD，碰撞时刻为 $T=y^{[k-1]}/(y^{[k-1]}+0.0041)$，保守步长为 $\alpha^{[k]}=0.8T$，于是

$$
y^{[k]}=(1-\alpha^{[k]})y^{[k-1]}+\alpha^{[k]}\hat y=(1-0.8)y^{[k-1]}=0.2\,y^{[k-1]}=0.05\times 0.2^k .
$$

随着 $y^{[k]}$ 呈几何衰减趋近于 $0^+$，步长 $\alpha^{[k]}=\frac{0.04\times 0.2^{k-1}}{0.05\times 0.2^{k-1}+0.0041}$ 亦以 $0.2^k$ 速度衰减至 $0$（第 $1$ 轮 $\alpha^{[1]}\approx 0.7394$，第 $4$ 轮降至 $0.0711$，第 $6$ 轮降至 $0.0031$）。更严重的是，由 $\sum_{k=1}^\infty\alpha^{[k]}\lt\infty$ 可知无穷乘积 $\beta_0^{[\infty]}=\prod_{k=1}^\infty(1-\alpha^{[k]})\approx 0.0758\gt 10^{-3}$，算法永远无法满足终止判据 $\beta_0^{[k]}\lt\epsilon$。若不引入乘子，纯罚函数至少需要 $\rho\ge a|\tilde y|/\delta=5\,000\ \mathrm{N/m}$（$\kappa_2\ge 51$）才可能避免 $\hat y\lt 0$。

**情况 2：增广拉格朗日（相同 $\rho=900\ \mathrm{N/m}$）。** 逐轮推进如下：

| 轮次 $k$ | $\lambda^{k-1}$（$\mathrm{N}$） | $\hat y^k$（$\mathrm{m}$） | $c(\hat y^k)$（$\mathrm{m}$） | $\lambda^k$（$\mathrm{N}$） | 步长 $\alpha^{[k]}$ | 无穿透位置 $y^{[k]}$（$\mathrm{m}$） | 残余权重 $\beta_0^{[k]}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $1$ | $0$ | $-0.00410$ | $-0.00510$ | $4.590$ | $0.7394$ | $0.01000$ | $0.2606$ |
| $2$ | $4.590$ | $+0.00049$ | $-0.00051$ | $5.049$ | $1.0000$ | $0.00049$ | $0.0000$ |

第 $1$ 轮虽仍穿透至 $-0.0041\ \mathrm{m}$，CCD 将无穿透状态安全推进至 $y^{[1]}=0.01\ \mathrm{m}$，同时对偶更新将乘子抬升至 $\lambda^1=4.59\ \mathrm{N}$。第 $2$ 轮试探位置随即翻转为严格正值 $\hat y^2=+0.00049\ \mathrm{m}\gt 0$，整条线段 $[0.01,\;0.00049]$ 均位于可行域内，CCD 直接返回满步 $\alpha^{[2]}=1$，使 $\beta_0^{[2]}=(1-1)\times 0.2606=0\lt 10^{-3}$，仅用 $2$ 轮即在恒定条件数 $\kappa_2(H)=10$ 下实现严格无穿透终止。这定量复现了原论文 §6.3（图 19）揭示的核心现象：并非罚刚度越大才能消除零 TOI 停滞，而是正偏移 $\delta\gt 0$ 与对偶乘子迭代的配合使中间态在有限步内跨入正间隙区域。

## 4. GPU 并行结构、活跃集动态增删与线性求解数据依赖

原论文第 5 节采用全 GPU 驻留的 CUDA 实现（配合 Thrust 与 cuBLAS），将线性系统组装为仅存对角块与上三角块的对称 $3\times 3$ 块稀疏行（BSR）矩阵。以下框图给出单个时间步内的主要数据流与同步栅栏：

```text
[时间步初始化] 计算预测位置 x_tilde、条件数感知 mu_init、置位移动边界 x_hat^[0]
      |
      v
+---> [1. 弹性局部求导] 逐四面体并行 SVD 与 9x9 解析特征分解 (存 U, V, omega_k)
|           |
|     [2. 无冲突弹性 Hessian 装配] 逐顶点对块 (i', j') 并行 + warp 级归约 -> BSR
|           |
|     [3. 活跃接触线性化与装配] 逐活跃对 i 计算 c_i, s_i, G_c, H_c (无需 PSD 投影)
|           |   (同步：归并同一节点对的接触块，构建/更新 BSR 稀疏结构)
|     [4. 线性求解] 3x3 Block-Jacobi PCG + 线程束归约对称 BSR SpMV -> 搜索方向 p
|           |   (同步：每轮 PCG 标量点积全局归约)
|     [5. 能量线搜索] 沿 x_hat + r*p 回溯直至 L 下降（活跃集 C 固定，无需重建 BVH）
|           |   (若 r < 1，回退至步骤 1；若 r = 1，完成内循环并并行更新 lambda_i, gamma_i)
|     [6. CCD 与活跃集更新] LBVH 宽相 + ACCD 窄相 -> 最小步长 alpha^[k+1] 与候选集 I'
|           |   (同步：逐顶点归约最早碰撞时间 T_v；过滤新对；流压缩删除 gamma_i < 0.01)
|     [7. 路径推进与终止判定] x^[k+1] = (1-alpha)*x^[k] + alpha*x_hat^[k+1]；更新 beta^[k]
|           |
+---- (若 beta^[k] > eps，进入下一外层迭代；否则输出 x^{t+1}, v^{t+1})
```

### 4.1 顶点块级无冲突解析 PSD 弹性 Hessian 装配

在接触求解大幅提速后，四面体弹性势能的 PSD 投影与矩阵装配成为重要耗时项（在原论文动物井基准中，经优化后该阶段仍占总运行时间的 $11.6\%$）。各向同性超弹性势能 $\Psi(F)$ 关于变形梯度 $F=U\Sigma V^T$ 的 $9\times 9$ Hessian 具有解析特征对 $(\omega_k,\operatorname{vec}(Q_k))$，其中 $Q_k=UD_k(\Sigma)V^T$（$k=0,\dots,8$），$D_k$ 在 $0\le k\le 2$ 时为对角矩阵、在 $3\le k\le 8$ 时为仅含两个非零元的反对称矩阵。

传统做法（如 GIPC）按四面体单元并行，先完整组装投影后的 $9\times 9$ 矩阵 $\left(\frac{\partial^2\Psi}{\partial F^2}\right)^+=\sum_{k=0}^8\omega_k^+\operatorname{vec}(Q_k)\operatorname{vec}(Q_k)^T$（$\omega_k^+=\max(\omega_k,0)$），再经两次稠密矩阵乘法映射为 $12\times 12$ 顶点 Hessian 并原子累加到全局矩阵。这会引发密集的原子写冲突；若改用无矩阵副本存储，又会加重后续 SpMV 访存开销。

原论文 §5.1 将该 $9\times 9$ 投影直接分解为 $3\times 3$ 子块并把顶点映射常数行向量 $A_{i'}$（满足 $dF=dx_{i'}A_{i'}$）吸收到内层求和之前（原论文式 (18)–(19)）：

```math
\begin{aligned}
\left(\frac{\partial^2\Psi}{\partial x_{i'}\partial x_{j'}}\right)^+
&=\sum_{0\le i,j\le 2}A_{i',i}A_{j',j}\sum_{k=0}^8\omega_k^+(UD_kV_i^T)(UD_kV_j^T)^T\\[2pt]
&=U\left[\sum_{k=0}^8\omega_k^+D_k(A_{i'}V)^T(A_{j'}V)D_k^T\right]U^T .
\end{aligned}
```

这一代数重排带来两重并行收益：第一，线程改为按顶点对块 $(i',j')$ 排序发射，共享同一 $(i',j')$ 键的相邻单元贡献落入同一线程束（warp），通过 warp 级归约汇总后再单次写入 BSR，大幅消除原子写冲突；第二，利用 $D_k$ 的极端稀疏性展开内层乘积，使乘法运算量减少 $2.34\times$，弹性 Hessian 装配实测提速 $3.17\times$。

### 4.2 活跃集动态增删与各阶段数据依赖汇总

与静态网格拓扑的弹性项不同，活跃接触集 $\mathcal C^{[k]}$ 在每次外层迭代后均会增删，带来动态稀疏模式与数据同步需求。下表梳理全管线各阶段的并行粒度与核心依赖：

| 计算阶段 | 并行粒度 | 主要访存与写入冲突 | 同步与结构依赖 |
|---|---|---|---|
| 弹性 SVD 与解析特征分解 | 单个四面体单元 | 只读节点位置，独立写每单元的 $U,V,\omega_k$ | 须在弹性 Hessian 装配前完成全局同步 |
| 弹性 PSD Hessian 装配 | 单元-顶点对块 $(i',j')$ | 按 $(i',j')$ 排序，warp 级归约替代跨块原子加 | 共享输出块写入全局对称 BSR |
| 接触线性化与 Hessian 装配 | 单个活跃接触对 $i\in\mathcal C$ | 读取 $x,\hat x$，生成秩一 $3\times 3$ 块；多接触共享顶点对需归约 | 依赖当前活跃集拓扑；无需局部特征分解或 PSD 投影 |
| 线性求解（Block-Jacobi PCG） | 单个 BSR 块或自由度块 | 对称 BSR SpMV 用线程束归约（同 StiffGIPC 思路）降低原子冲突 | 每轮 PCG 的内积需全局归约；依赖良态条件数抑制迭代数 |
| 能量线搜索（Algorithm 2） | 单个单元或活跃约束 | 只读静态 $\mathcal C$ 与试探位置，归约标量能量 $\mathcal L$ | 不重建 BVH，不随试探态重检接触，显著降低回溯开销 |
| 宽窄相 CCD 与活跃集过滤 | 单个图元 / 候选对 / 顶点 | LBVH 遍历存在分支发散；计算 $T_v$ 需对关联候选对原子取最小 | 宽相输出变长列表 $\mathcal I'$；去重、过滤增项、流压缩删项后须重建接触 BSR 模式 |

值得强调两项架构层面的反转效应：

1. **线搜索阶段免于 BVH 重建。** GIPC 的回溯线搜索必须针对每个试探位置重新构建或更新 BVH 并查询全部邻近屏障对，在表 1 的压缩弹性球测试中，GIPC 的线搜索耗时高达 $154.66\ \mathrm{s/step}$（占单步总时长的 $29\%$）；而本方法在 `SolveSubproblem` 内循环期间活跃集 $\mathcal C$ 固定不变，线搜索仅对固定集合求值，同场景下线搜索耗时仅 $0.134\ \mathrm{s/step}$。
2. **线性求解不再必然是第一瓶颈。** 因为接触 Hessian 恒定受控于 $\mu$，原论文在球体压缩测试（§6.4 图 27）中观察到系统条件数较 IPC 降低约两个数量级，仅用简单的 $3\times 3$ Block-Jacobi 预条件器即可使 PCG 在平均 $28\text{–}83$ 轮内收敛（多数软体与常规弹性场景）。随之而来的结构变化是：**CCD 宽相 BVH 查询反超 PCG 成为主要耗时项**——例如在压缩弹性球测试中 CCD 占 $3.124\ \mathrm{s}$（PCG 仅 $1.229\ \mathrm{s}$），在三环链条中 CCD 占 $0.499\ \mathrm{s}$（PCG 仅 $0.114\ \mathrm{s}$），在叠层布料中 CCD 耗时达到 PCG 的 $2.69\times$。

## 5. 实验定位、方法对照与适用边界

### 5.1 实验基准定位

原论文在单台桌面工作站（Intel Core i9-13900K CPU、64 GB RAM、NVIDIA GeForce RTX 4090 GPU）上采用 **FP64 双精度**完成全部主实验（PCG 相对误差容差统一为 $10^{-4}$，TOI 终止阈值 $\epsilon=10^{-3}$），涵盖三类验证：

- **单元测试（§6.1）。** 一维弹性杆撞击刚性地面（有/无重力，对比解析解）与三维双球碰撞的时间步加密收敛测试验证了一阶时间精度；梯度范数残差测试展示该方法亦可将 IPC 风格归一化残差压低至 $10^{-6}$ 以下（呈现出与一阶对偶更新一致的长尾收敛）；另有两体碰撞线动量守恒、斜面滑移摩擦阈值（$\mu_f\in[0.45,0.55]$）、砌体拱静摩擦以及高分辨率球体大 $\delta$ 稳定性测试。
- **极端应力与规模测试（§6.2）。** 包括压缩弹性球（$2.61\mathrm{M}$ 自由度、$2.25\mathrm{M}$ 四面体、峰值 $1.45\mathrm{M}$ 活跃接触对，平均 $5.37\ \mathrm{s/frame}$）、动物井（$1.29\mathrm{M}$ 自由度、$1.34\mathrm{M}$ 四面体、撞击速度 $19.7\ \mathrm{m/s}$，平均 $1.30\ \mathrm{s/frame}$）、三环嵌套链条（体积压缩导致平均密度增至 $185.2\times$，平均 $0.66\ \mathrm{s/frame}$）、$100\ \mathrm{m/s}$ 高速撞薄板、$E=1\ \mathrm{GPa}$ 近刚体堆积、$5400^\circ$ 扭转细杆、拉面筷子静摩擦以及 $10\ \mathrm{m}$ 刚性犰狳挤过半径 $0.24\ \mathrm{m}$ 小孔等。
- **消融实验（§6.3）。** 定量确认了三项关键设计缺一不可：去掉拉格朗日乘子后的纯罚函数即使将 $\mu$ 放大 $1\,000\times$ 仍在 $\hat x$ 中残留明显穿透而停滞；去掉逐顶点最早 TOI 过滤会使活跃约束数膨胀至 $10\times$ 甚至内存溢出；将衰减因子设为 $\Gamma=0$（立即删除）会引发约束振荡与迭代数激增，设为 $\Gamma=1$（永不删除）则造成非活跃约束长期滞留。

### 5.2 与 IPC / GIPC / StiffGIPC 及前沿方法的机制与实验对照

下表汇总无屏障增广拉格朗日框架与代表性无穿透接触方法的结构差异。需注意：表中关于 GIPC、Cubic Barrier 与 OGC 的实测加速比均直接引自 [arXiv:2512.12151v3](https://arxiv.org/abs/2512.12151) 表 1（相同 RTX 4090 硬件）；该论文未在同场景中直接与 [StiffGIPC](https://arxiv.org/abs/2411.06224v4) 运行基准对照，故与 StiffGIPC 的对比限于算法结构层面。

| 维度 | IPC（2020） | GIPC（2024） | StiffGIPC（2025） | Cubic Barrier（2024） | OGC（2025） | 无屏障增广拉格朗日（Zheng 等，2026） |
|---|---|---|---|---|---|---|
| 接触能量 / 约束形式 | 局部支撑 $C^2$ 对数屏障 | 对数屏障 + Gauss–Newton 近似 | 对数屏障 + ABD 仿射体与三次纤维拉伸惩罚 | 自适应刚度三次能量， $\kappa\sim O(d^{-2}+\rho(H))$ | 平滑延拓屏障 + 偏移几何距离 | 线性化带符号距离 + 松弛增广拉格朗日 + 衰减因子 $\gamma_i$ |
| 极小间隙 Hessian 行为 | 随 $d\to 0$ 按 $O(d^{-2})$ 发散；需局部 PSD 投影 | 同左（含近似曲率） | 仍含对数屏障发散项，并叠加高刚度材料耦合 | 接触 Hessian 按 $O(d^{-1})$ 发散 | 局部顶点步受安全位移界 $b_v$ 约束 | 恒为秩一 PSD 矩阵 $\mu\gamma_i\nabla d_i\nabla d_i^T$，与 $d$ 无关，无需接触 PSD 投影 |
| 活跃集与 TOI 策略 | 丢弃试探态 $\hat x$，易发 TOI 锁死；距离阈值生成接触对 | 同左；线搜索回溯中需重建 BVH | 同 IPC 过滤线搜索框架 | 全局最小 TOI 推进 + 累积 TOI 终止 | 逐顶点保守位移界 $b_v$，无全局线搜索 | 保留穿透试探态 $\hat x$，CCD 逐顶点最早 TOI 过滤入集、$\gamma_i$ 衰减出集；线搜索不重建 BVH |
| 求解器与预条件器 | 投影 Newton + 直接法（CHOLMOD 等） | 投影 Newton + GPU PCG（MAS） | 投影 Newton + CE-MAS 多级预条件 + SRBK | 投影 Newton + PCG（单精度） | 坐标下降（VBD）多子步多迭代（单精度） | 交替原始 Newton + $3\times 3$ Block-Jacobi PCG + 线程束归约对称 BSR SpMV（双精度） |
| 移动边界处理 | 极硬弹簧罚项（可加乘子）拉向目标 | 同 IPC | 仿射体约束与刚柔耦合装配 | 罚项/约束驱动 | 顶点级位置约束 | 直接置位 $\hat x^{[0]}$ 并消去自由度，无罚项；误差界 $\frac{\epsilon}{1-\epsilon}hv_{\mathrm{boundary}}$ |
| 原论文表 1 实测参照 | — | 压缩球 / 链条 / 动物井较本法慢 $98.5\times$、$103.15\times$、$88.7\times$（改用相同 TOI 终止后仍慢 $26.9\times\text{–}59.18\times$） | 未在同文直接同场景基准对比；优势侧重高刚度布料与仿射体多级预条件 | 较本法慢 $5.05\times\text{–}84.4\times$；极端压缩中单精度 PCG 出现不收敛 | 扭转布料与叠层布料中需大子步，慢 $4\times\text{–}33.1\times$（困难版甚至崩溃或无法复原） | 上述对比基准；压缩球 $5.37\ \mathrm{s/step}$、动物井 $1.30\ \mathrm{s/step}$、链条 $0.66\ \mathrm{s/step}$ |

在具体数据上，将 GIPC 也改为与本方法相同的累积 TOI 终止条件（$\epsilon=10^{-3}$）后，GIPC 在三项大型测试中的平均步长 $\alpha^{[k]}$ 仅为 $0.046\text{–}0.076$，仍需本方法 $4.4\times\text{–}10.3\times$ 的 Newton 迭代数（TOI 锁死所致）以及 $3.79\times\text{–}6.96\times$ 的 PCG 迭代数（屏障病态所致），因而综合仍慢 $26.9\times\text{–}59.18\times$。这组对照清楚剥离了“终止判据变化”与“核心算法改进”两者的贡献。

### 5.3 适用条件与局限性

依据原论文第 4.4、5、6 与 7 节的明确陈述，本方法的适用边界与尚存局限可归结为五点：

1. **CCD 宽相成为新性能瓶颈。** 由于线性求解与线搜索大幅加速，宽相 LBVH 查询在密集碰撞场景中转为主导开销（如叠层布料中 CCD 耗时为 PCG 的 $2.69\times$）。当前实现尚未利用已有活跃集 $\mathcal C^{[k]}$ 剪枝宽相查询，针对活跃集增量扩张设计专用 CCD 是明确优化空间。
2. **对偶一阶收敛与高精度残差长尾。** 尽管原始步使用二阶 Newton 迭代，增广拉格朗日的对偶乘子更新本质上仍是一阶收敛。若应用要求极严的动量残差而非 TOI 终止，收敛曲线会出现明显长尾（见原论文图 9）。对于高精度静力学平衡或可微物理伴随求解，这一收敛特征仍需配合二阶对偶加速或更紧容差审慎评估。
3. **活跃集演化与非线性弹性的理论证明尚不完备。** 原论文第 7 节指出，目前尚无针对该活跃集过滤与衰减策略的完备全局收敛性理论证明；第 4.4 节的有限步终止与一阶精度分析亦基于线性弹性、充分大 $\mu$ 与有限次活跃集切换的简化假设。
4. **高刚度各向异性材料与余维薄壳的进一步优化。** 本方法目前对布料与细杆已有支持，但在高弯曲刚度叠层布料中平均 PCG 迭代数仍升至 $252.7$（峰值 $1\,670$，表 2 图 25 困难版），说明简单 Block-Jacobi 预条件器在材料本身高度病态时仍存在瓶颈；将 CE-MAS 或代数粗化（见 [3.3 节](03-agipc-algebraic-coarsening.md)）与无屏障接触框架结合，以及开发面向余维几何的专用过滤策略，仍是开放方向。
5. **移动边界位置误差与大步长权衡。** 无罚函数移动边界的误差界 $e_{\mathrm{boundary}}\le\frac{\epsilon}{1-\epsilon}hv_{\mathrm{boundary}}$ 随时间步长 $h$ 与边界速度 $v_{\mathrm{boundary}}$ 线性增长。在高速刚性夹持或要求亚微米级边界贴合的场景下，需相应收紧 $\epsilon$ 或减小步长 $h$。

## 6. 习题

1. 在第 3.2 节的零偏移撞墙例题中（$a=100\ \mathrm{N/m}$，$\tilde y=-0.05\ \mathrm{m}$，$\delta=0$），若将增广拉格朗日的固定罚系数下调为 $\rho=400\ \mathrm{N/m}$，求每轮 Hessian 条件数 $\kappa_2(H)$、乘子误差收缩因子 $q$、前 $4$ 轮的 $(\hat y^k,\lambda^k)$，以及将穿透深度 $|\hat y^k|$ 压至不超过 $10^{-4}\ \mathrm{m}$ 所需的最小迭代轮数；并与达到相同穿透上限的纯二次罚函数条件数作比较。
2. 设时间步内每轮保守 CCD 步长均为常量 $\alpha^{[k]}=0.25$，取最小迭代数 $K_{\min}=2$、终止阈值 $\epsilon=10^{-3}$。根据第 2.4 节累积 TOI 终止准则 $\beta^{[k]}\lt\epsilon$，求算法终止所需的最小总迭代次数 $k$。若此时仿真步长 $h=0.01\ \mathrm{s}$、移动边界速度 $v_{\mathrm{boundary}}=10\ \mathrm{m/s}$，计算第 2.4 节给出的移动边界位置误差上界 $e_{\mathrm{boundary}}$。
3. 在 Algorithm 2 中，对于当前满足 $s_i\gt 0$ 的非活跃约束，其接触梯度贡献为零，但系统 Hessian 中仍保留了 $\mu\gamma_i\nabla d_i(x)\nabla d_i(x)^T$ 项。说明为何原论文不直接令衰减因子 $\Gamma=0$（立即移除）或 $\Gamma=1$（永不移除），并计算当 $\Gamma=0.9$、移除阈值为 $0.01$ 时，一条约束在变为非活跃后需要连续经历多少轮才会被移出活跃集。

<details>
<summary>参考解答</summary>

1. 当 $\rho=400\ \mathrm{N/m}$ 时，条件数恒为 $\kappa_2(H)=1+400/100=5$，误差收缩因子为 $q=\frac{a}{a+\rho}=\frac{100}{500}=0.2$。由 $\hat y^k=\frac{-5+\lambda^{k-1}}{500}$ 与 $\lambda^k=\max(0,\lambda^{k-1}-400\hat y^k)$，从 $\lambda^0=0$ 起逐轮计算得：
   - $k=1$：$\hat y^1=-0.01\ \mathrm{m}$，$\lambda^1=4.0\ \mathrm{N}$；
   - $k=2$：$\hat y^2=-0.002\ \mathrm{m}$，$\lambda^2=4.8\ \mathrm{N}$；
   - $k=3$：$\hat y^3=-0.0004\ \mathrm{m}$，$\lambda^3=4.96\ \mathrm{N}$；
   - $k=4$：$\hat y^4=-0.00008\ \mathrm{m}$，$\lambda^4=4.992\ \mathrm{N}$。
   由于 $|\hat y^3|=4\times 10^{-4}\gt 10^{-4}$ 而 $|\hat y^4|=8\times 10^{-5}\le 10^{-4}$，所需最小迭代轮数为 $4$ 轮。纯二次罚函数要满足 $|\frac{-0.05}{1+\rho/100}|\le 10^{-4}$，必须取 $\kappa_2(H)=1+\rho/100\ge 500$，条件数至少为增广拉格朗日方案的 $100$ 倍。
2. 当 $K_{\min}=2$ 时，第 $1$ 轮不衰减（$\beta^{[1]}=1$），从第 $2$ 轮起每轮乘以 $(1-\alpha)=0.75$，故对 $k\ge 1$ 有 $\beta^{[k]}=0.75^{k-1}$。求解 $0.75^{k-1}\lt 10^{-3}$ 得 $(k-1)\ln(0.75)\lt \ln(10^{-3})$，即 $k-1\gt \frac{\ln 1000}{\ln(4/3)}\approx 24.016$。核验边界整数：$0.75^{24}\approx 1.0034\times 10^{-3}\gt 10^{-3}$，$0.75^{25}\approx 7.525\times 10^{-4}\lt 10^{-3}$，因此最小总迭代次数为 $k=26$。代入移动边界误差上界公式得 $e_{\mathrm{boundary}}\le\frac{10^{-3}}{1-10^{-3}}\times 0.01\times 10=\frac{10^{-4}}{0.999}\approx 1.001\times 10^{-4}\ \mathrm{m}\approx 0.100\ \mathrm{mm}$。
3. 若取 $\Gamma=0$，刚变为非活跃的约束被立即移出 $\mathcal C$，导致接触 Hessian 与目标能量在相邻迭代间发生突变，临界接触对容易在“移除—穿透—重新检出—再移除”之间反复振荡，削弱步长 $\alpha^{[k]}$ 并增加 Newton 迭代次数。若取 $\Gamma=1$，历史非活跃约束长期滞留于 $\mathcal C$，其非零 Hessian 项 $\mu\nabla d_i\nabla d_i^T$ 会人为增加虚假刚度、拖慢子问题收敛并浪费内存与矩阵装配开销。当 $\Gamma=0.9$ 且移除阈值为 $0.01$ 时，需满足 $0.9^n\lt 0.01$。因为 $0.9^{43}\approx 0.010775\gt 0.01$ 且 $0.9^{44}\approx 0.009698\lt 0.01$，故须连续保持非活跃 $44$ 轮后才会被移出活跃集。

</details>

[3.3 AGIPC](03-agipc-algebraic-coarsening.md) · [3.5 Divide and Truncate](05-divide-and-truncate-multiphysics.md) · [总目录](../README.md)
