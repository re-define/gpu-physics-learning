# 6.4 批量线性求解与逐环境停止判据

[总目录](../README.md) · [0.3 线程与数组](../00-primer/03-from-equations-to-gpu.md) · [2.1 共轭梯度法](../02-core-solvers/01-pcg-lanczos-and-deflation.md)

在 GPU 上批量模拟多个独立环境时，线性系统具有块对角结构。各环境的精确解相互独立，但共轭梯度法（CG）的步长和停止判据都依赖点积。若跨环境归约这些标量，即使矩阵乘法完全分离，固定迭代次数下某一环境的近似解仍可能随其他环境的参数而变化。

## 1. 共同步长对二次目标的影响

设第 $w$ 个环境的线性系统为 $A_wx_w=b_w$， $A_w$ 对称正定。将 $W$ 个环境的未知量和右端向量拼接，可得

$$
A=\operatorname{diag}(A_1,\ldots,A_W),\quad
x=(x_1^T,\ldots,x_W^T)^T,\quad b=(b_1^T,\ldots,b_W^T)^T.
$$

总目标 $\phi(x)=\tfrac12 x^TAx-b^Tx$ 等于各环境目标 $\phi_w(x_w)=\tfrac12x_w^TA_wx_w-b_w^Tx_w$ 之和。记搜索方向为 $p_w$，残差为 $r_w=b_w-A_wx_w$。沿各自方向展开目标函数，得

$$
\phi_w(x_w+\alpha_w p_w)
=\phi_w(x_w)-\alpha_w p_w^Tr_w
+\tfrac12\alpha_w^2p_w^TA_wp_w .
$$

对 $\alpha_w$ 求导并令导数为零。由正定性，每个非零方向上的最优步长唯一，且

$$
\alpha_w^\ast =\frac{p_w^Tr_w}{p_w^TA_wp_w}.
$$

若将所有环境的点积归约为一个标量，则各环境共用同一步长 $\alpha$。对总目标求导可得

$$
\alpha_{\rm all}=\frac{\sum_w p_w^Tr_w}{\sum_w p_w^TA_wp_w}
=\frac{\sum_w d_w\alpha_w^\ast }{\sum_w d_w},
\qquad d_w=p_w^TA_wp_w .
$$

求和仅计入方向非零的环境。共同步长等于各环境最优步长按方向曲率加权的平均值。由 $p_w^Tr_w=d_w\alpha_w^\ast$ 对各二次式配方，得到两种步长选择产生的目标差

$$
\sum_w\left[\phi_w(x_w+\alpha_{\rm all}p_w)
-\phi_w(x_w+\alpha_w^\ast p_w)\right]
=\tfrac12\sum_w d_w(\alpha_{\rm all}-\alpha_w^\ast )^2\ge0 .
$$

由于各 $d_w\gt0$，等号成立当且仅当全部非零方向的独立步长一致。该比较以当前迭代点和搜索方向相同为前提。下一轮的残差和搜索方向随本轮步长而变，因此这个不等式不能直接用于比较两种方法经过多轮迭代后的误差。

## 2. 两个标量系统的共轭梯度迭代

取 $A_1=[1]$， $A_2=[4]$， $b_1=b_2=1$，初值均为零。第一轮各有 $p_w=r_w=1$。以下带有上标 $\mathrm{all}$ 的向量及其搜索方向以下标表示迭代次数。

独立迭代时，两个步长分别为 $1$ 和 $1/4$，一次迭代即得到精确解 $(1,1/4)^T$。若对合并系统应用 CG，则初始方向为 $p_0=(1,1)^T$，共同步长为 $(1+1)/(1+4)=2/5$，故

```math
x_1^{\rm all}=\begin{bmatrix}2/5\\2/5\end{bmatrix},\qquad
r_1^{\rm all}=b-Ax_1^{\rm all}
=\begin{bmatrix}3/5\\-3/5\end{bmatrix}.
```

此时两个残差分量均非零，但 $p_0^Tr_1^{\rm all}=0$，即总目标已经满足沿该方向的线搜索最优性条件。第二轮按 CG 递推得

```math
\begin{aligned}
\beta_0&=\frac{(3/5)^2+(-3/5)^2}{2}=\frac9{25},\\[2pt]
p_1&=r_1^{\rm all}+\beta_0p_0=(24/25,-6/25)^T,\\[2pt]
\alpha_1&=\frac{18/25}{(24/25)^2+4(6/25)^2}=\frac58,\\[2pt]
x_2^{\rm all}&=x_1^{\rm all}+\alpha_1p_1=(1,1/4)^T .
\end{aligned}
```

在精确算术下，两种方法均能求得原方程的解。若迭代预算仅为一轮，第二个环境的刚度会通过共同步长影响第一个环境的近似解。要使每个环境的迭代与单独运行一致，点积需按环境分段归约。预条件共轭梯度法（PCG）中的 $\gamma_w=r_w^Tz_w$ 和方向系数 $\beta_w$ 也应逐环境计算。

## 3. 相对残差的权重与逐环境停止条件

若每个 $b_w\ne0$，定义局部相对残差 $\epsilon_w=\Vert r_w\Vert_2/\Vert b_w\Vert_2$。合并系统的相对残差满足

$$
\epsilon_{\rm all}^2
=\frac{\sum_w \Vert r_w\Vert_2^2}{\sum_w \Vert b_w\Vert_2^2}
=\sum_w\frac{\Vert b_w\Vert_2^2}{\sum_j\Vert b_j\Vert_2^2}\epsilon_w^2 .
$$

右端范数较小的环境在总残差中权重较低。例如，取 $b=(1000,1)^T$， $r=(0,1)^T$，则 $\epsilon_{\rm all}=1/\sqrt{1000001}\lt 10^{-3}$，而第二个环境的相对残差仍为 $1$。若每个环境均有精度要求，可分别设置绝对容差与相对容差，按下式判定收敛

$$
\tau_w=\tau_{{\rm abs},w}+\tau_{\rm rel}\Vert b_w\Vert_2,\qquad
{\rm done}_w\iff \Vert b_w-A_wx_w\Vert_2\le\tau_w .
$$

正的绝对容差涵盖 $b_w=0$ 的情形。若方程各分量量纲不同，应先按相应的物理尺度归一化。整批收敛要求所有局部判定同时成立，即 $\bigwedge_w{\rm done}_w$。因此可以全局归约各环境的布尔判定结果，同时保留各自的精度要求。

## 4. GPU 分段归约与迭代状态

设连续数组的偏移表为 $o_0,\ldots,o_W$，按 $w=1,\ldots,W$ 编号时，环境 $w$ 对应半开区间 $[o_{w-1},o_w)$。矩阵乘法可按行并行。若 $B_w$ 表示固定的对称正定预条件逆作用， $z_w=B_wr_w$，则相应点积为

```math
\gamma[w]=\sum_{i=o_{w-1}}^{o_w-1} r[i]\,z[i].
```

当一个环境由一个线程块处理时，可先在线程束内求和，再在块内合并。若一个环境跨越多个线程块，则各块先写出部分和，随后按环境编号进行第二次归约。块内同步无法保证其他块已经写完部分和。即使调度队列经过重排，归约结果也应根据环境编号写回相应的标量数组。

以下伪代码中 $B=\operatorname{diag}(B_1,\ldots,B_W)$。每个环境独立维护迭代状态，同一阶段内可按行或按块并行，后继阶段须等待相应的输入就绪。

```text
各环境计算 r = b - A*x，设置状态与阈值
将真实残差已达标的环境标记为完成
对活跃环境计算 z = B*r，p = z，gamma = 分段点积(r, z)
若 gamma 非正或非有限，将相应环境标记为异常并停用

每轮对仍活跃的环境
    s = A*p
    delta = 分段点积(p, s)
    若 delta 非正或非有限，标记异常并停用该环境
    alpha[w] = gamma[w] / delta[w]
    x = x + alpha[w]*p
    r = r - alpha[w]*s
    若递推残差显示可能收敛，或到达检查间隔
        重算 r_true = b - A*x
        若达标，冻结该环境并跳过后续更新
        若需要重启
            r = r_true，z = B*r，p = z，gamma = 分段点积(r, z)
            若 gamma 非正或非有限，标记异常并停用该环境
            转入下一轮
    z = B*r
    gamma_new = 分段点积(r, z)
    若 gamma_new 非正或非有限，标记异常并停用该环境
    beta[w] = gamma_new[w] / gamma[w]
    p = z + beta[w]*p
    gamma[w] = gamma_new[w]
到达预算后重算仍活跃环境的真实残差，分别报告达标、异常或预算耗尽
```

递推残差可能因舍入误差偏离真实残差。重启时以真实残差替换递推量，并重新初始化预条件向量和搜索方向。若任一向量或标量出现非有限值，应将该环境单列为异常。停用环境时，所有参与同一块内同步的线程仍须按相同顺序到达同步点。

### 收敛状态与主机查询频率

若 $r=0$，则 $z=0$，后续方向也可能为零。继续更新可能产生 $0/0$，进而覆盖已收敛的解。采用 CUDA 图重放时，设备可根据环境状态跳过已完成环境的除法和写回。若两个缓冲区交替保存归约标量，复用前需等待对旧值的所有读取完成。采用原子累加时还需在新一轮开始前清零。

设备逐轮判定各环境的收敛状态，主机可以每隔 $B_{\rm check}$ 轮查询一次整批进度。前者决定近似解停止更新的时刻，后者影响主机同步开销。相关调度问题见 [3.2](../03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md) 与 [6.6 问题一](06-research-questions.md)。

## 5. 单步求解误差向轨迹的传播

以下 $x_n$ 表示第 $n$ 步的完整物理状态。设精确求解离散方程所得的状态转移为 $x_{n+1}=F_n(x_n)$，近似求解产生 $\tilde x_{n+1}=F_n(\tilde x_n)+e_n$。若在两条轨迹所处区域内，各 $F_n$ 满足统一的 Lipschitz 界 $\Vert F_n(u)-F_n(v)\Vert\le L\Vert u-v\Vert$，则由三角不等式得

$$
\Vert\tilde x_{n+1}-x_{n+1}\Vert
\le L\Vert\tilde x_n-x_n\Vert+\Vert e_n\Vert.
$$

若初态相同且每步均有 $\Vert e_n\Vert\le\epsilon$，反复代入上式，得到 $N$ 步后的状态误差界

```math
\Vert\tilde x_N-x_N\Vert
\le\epsilon\sum_{j=0}^{N-1}L^j
=\begin{cases}
\epsilon(1-L^N)/(1-L),&L\ne1,\\[2pt]
N\epsilon,&L=1 .
\end{cases}
```

上式中的 $e_n$ 为状态更新误差。以速度方程 $Av=b$ 为例，近似速度 $\tilde v$ 的残差为 $r=b-A\tilde v$，故 $v-\tilde v=A^{-1}r$。若位置按 $q^+=q+hv$ 更新，则在初态相同时，位置误差满足

$$
\Vert q^+-\tilde q^+\Vert_2
=h\Vert A^{-1}r\Vert_2
\le \frac{h}{\lambda_{\min}(A)}\Vert r\Vert_2 .
$$

最后一步利用了 $A$ 的对称正定性。可见，将残差界转换成状态误差界还需考虑系统谱、更新公式和物理量的尺度。若存在接触切换、控制分支或环境重置，统一的 Lipschitz 界可能不再成立，此时对给定初态的单步比较仍然有效。

## 习题

1. 若 $A_1=A_2=[3]$ 且两个非零右端大小不同，计算从零初值出发时的共同步长。
2. 分析两个独立环境共用一次核函数启动与共用一个 CG 步长的区别。
3. 说明逐环境残差均已达标后仍可能出现非有限解的原因。

<details>
<summary>参考解答</summary>

1. 两个独立步长均为 $1/3$，共同步长作为其加权平均也为 $1/3$。
2. 一次核函数启动可同时处理多个环境，分段归约仍能保留各自的步长。共用步长则限制了线搜索的自由度，只有各自最优步长相同时才得到相同的当前更新。
3. 若已收敛环境仍执行递推，分子与分母同时为零的除法会产生非有限值，后续写回将覆盖已收敛状态。缓冲区的提前复用也可能使更新读取到错误的标量。

</details>

[5.2 · 环境重排](../05-domain-c-gpu-rl-physics/02-innovation-wc-mimic.md) · [下一篇 · 6.5 扩展调研](05-parallel-methods-survey.md)
