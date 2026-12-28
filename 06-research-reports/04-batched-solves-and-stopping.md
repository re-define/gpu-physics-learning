# 6.4 互不接触的世界，为什么会在求解器里互相影响

[总目录](../README.md) · [先读 0.3 线程与数组](../00-primer/03-from-equations-to-gpu.md) · [先读 2.1 共轭梯度](../02-core-solvers/01-pcg-lanczos-and-deflation.md)

**问题。** 一台 GPU 同时模拟许多世界。没有跨世界的力，数组也正确分段。把所有向量拼成一个大数组，做一次全局点积，能否得到和每个世界单独运行 CG 相同的结果？

## 1. 方程独立，步长未必独立

世界 $w$ 有自己的正定线性系统 $A_wx_w=b_w$。堆叠后

$$
A=\operatorname{diag}(A_1,\ldots,A_W),\quad
x=(x_1^T,\ldots,x_W^T)^T,\quad b=(b_1^T,\ldots,b_W^T)^T.
$$

精确解确实可分开求。对应的二次型 $\phi(x)=\tfrac12 x^TAx-b^Tx$ 等于各世界的 $\phi_w$ 之和。给定每个世界的搜索方向 $p_w$ 和残差 $r_w=b_w-A_wx_w$，沿各自方向走一步，

$$
\phi_w(x_w+\alpha_w p_w)
=\phi_w(x_w)-\alpha_w p_w^Tr_w
+\tfrac12\alpha_w^2p_w^TA_wp_w .
$$

对每个 $\alpha_w$ 求导，非零方向上独立的最优步长为

$$
\alpha_w^\ast =\frac{p_w^Tr_w}{p_w^TA_wp_w}.
$$

若把所有点积都合并为一个标量，就强制每个世界共用同一个 $\alpha$。最小化总目标得到

$$
\alpha_{\rm all}=\frac{\sum_w p_w^Tr_w}{\sum_w p_w^TA_wp_w}
=\frac{\sum_w d_w\alpha_w^\ast }{\sum_w d_w},
\qquad d_w=p_w^TA_wp_w .
$$

此处只计非零方向。共同步长是各自最优步长按曲率加权的平均。将每个二次式配方，还可以精确写出这项限制在本轮带来的目标差，

$$
\sum_w\left[\phi_w(x_w+\alpha_{\rm all}p_w)
-\phi_w(x_w+\alpha_w^\ast p_w)\right]
=\tfrac12\sum_w d_w(\alpha_{\rm all}-\alpha_w^\ast )^2\ge0 .
$$

只有所有有效方向的独立步长相同，目标差才为零。这条结论只比较当前相同的搜索方向。再下一轮两种方法的残差和方向都可能不同。

## 2. 两个只有一个未知量的世界

取 $A_1=[1]$， $A_2=[4]$， $b_1=b_2=1$，都从零开始。第一轮 $p_w=r_w=1$。

**分开做。** 两个步长分别是 1 和 $1/4$，得到精确解 $(1,1/4)^T$。

**合成一个系统做。** 共用步长为 $(1+1)/(1+4)=2/5$，因此

```math
x_1^{\rm all}=\begin{bmatrix}2/5\\2/5\end{bmatrix},\qquad
r_1^{\rm all}=b-Ax_1^{\rm all}
=\begin{bmatrix}3/5\\-3/5\end{bmatrix}.
```

两个残差都不为零，但它们与旧方向 $(1,1)^T$ 的总内积为零。第一轮的线搜索条件在整个空间仍然成立。继续做普通 CG，

```math
\begin{aligned}
\beta_0&=\frac{(3/5)^2+(-3/5)^2}{2}=\frac9{25},\\[2pt]
p_1&=r_1^{\rm all}+\beta_0p_0=(24/25,-6/25)^T,\\[2pt]
\alpha_1&=\frac{18/25}{(24/25)^2+4(6/25)^2}=\frac58,\\[2pt]
x_2^{\rm all}&=x_1^{\rm all}+\alpha_1p_1=(1,1/4)^T .
\end{aligned}
```

精确算术下两条路线都能解出这个方程。在固定只走一轮的预算下，第二个世界的刚度却改变了第一个世界的近似解。若要求每个世界保持独立求解语义，点积必须按世界分段。标准 PCG 的 $\gamma_w=r_w^Tz_w$ 和 $\beta_w$ 也要分开保存。

## 3. 全局相对残差如何掩盖一个失败的世界

当每个 $b_w\ne0$ 时，定义 $\epsilon_w=\Vert r_w\Vert_2/\Vert b_w\Vert_2$。把所有向量拼接得到

$$
\epsilon_{\rm all}^2
=\frac{\sum_w \Vert r_w\Vert_2^2}{\sum_w \Vert b_w\Vert_2^2}
=\sum_w\frac{\Vert b_w\Vert_2^2}{\sum_j\Vert b_j\Vert_2^2}\epsilon_w^2 .
$$

若 $b=(1000,1)^T$， $r=(0,1)^T$，则 $\epsilon_{\rm all}=1/\sqrt{1000001}\lt 10^{-3}$，而世界 2 的相对残差仍为 1。希望每个世界都达标，可定义

$$
\tau_w=\tau_{{\rm abs},w}+\tau_{\rm rel}\Vert b_w\Vert_2,\qquad
{\rm done}_w\iff \Vert b_w-A_wx_w\Vert_2\le\tau_w .
$$

正的绝对容差能处理 $b_w=0$。若方程混合了不同的单位，应先对残差作物理尺度归一化。判定整批结束可归约布尔值 $\bigwedge_w{\rm done}_w$，它和“把所有残差先相加再判断”是两个操作。

## 4. 在 GPU 上保持每个世界的独立性

把 $W$ 个世界压成一个连续数组，偏移表为 $o_0,\ldots,o_W$，世界 $w$ 用半开区间 $[o_w,o_{w+1})$。世界内的按行乘法照常并行。每个局部点积应写到对应的标量数组，例如

```math
\gamma[w]=\sum_{i=o_w}^{o_{w+1}-1} r[i]\,z[i].
```

**小世界。** 如果整个世界由一个线程块负责，可以先在线程束内求和，再在块内合并。

**大世界。** 若一个世界跨多个线程块，每块先写部分和，随后按世界归并。不能让某个块仅凭本块同步就使用其他块尚未写完的结果。按原编号分段，重排执行队列时也不改变归约归属。

下面是按世界独立运行 PCG 的依赖示意。每个“对活跃世界”的步骤可以拆成多个内核，同一步内的局部并行不能越过数据依赖。

```text
初始化每个世界的 x、r = b - A*x、状态与阈值
已满足真实残差阈值的世界标记为完成
对活跃世界计算 z = B*r，p = z，gamma = 分段点积(r, z)
检查 gamma 有限且为正

每轮对仍活跃的世界
    s = A*p
    delta = 分段点积(p, s)
    若 delta 非正或非有限，标记异常，跳过后续除法
    alpha[w] = gamma[w] / delta[w]
    x = x + alpha[w]*p
    r = r - alpha[w]*s
    若递推残差显示可能收敛，或到达检查间隔
        重算 r_true = b - A*x
        若达标，冻结该世界，跳过本轮后续更新
        若需要重启，用 r_true 重建 z、p、gamma 并转到下一轮
    z = B*r
    gamma_new = 分段点积(r, z)
    检查 gamma_new 有限且为正
    beta[w] = gamma_new[w] / gamma[w]
    p = z + beta[w]*p
    gamma[w] = gamma_new[w]
到达预算后重算未完成世界的真实残差，分别报告达标、异常或预算耗尽
```

$B$ 表示固定的预条件作用。状态判定必须让参与同一块同步的线程遵守同一控制流。遇到非有限值应单独标记，不能把“退出循环”一律记作收敛。

### 为什么已经收敛的世界还需要一个标志

若 $r=0$，则 $z=0$、新搜索方向也可能为零。继续盲算下一轮有机会遇到 $0/0$。图重放可以继续发射其他世界的内核，已经完成的世界需要跳过相关除法和写回。若用两个槽轮流保存标量，下一次归约开始前必须保证旧消费者已读完，且新槽已清零。

每隔 $B_{\rm check}$ 轮才让主机查询一次整批进度，与每轮在设备上判断各世界是否达标可以同时成立。前者控制 CPU 与 GPU 的等待，后者控制近似解。详情见 [3.2](../03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md) 与 [6.6 问题一](06-research-questions.md)。

## 5. 一步的求解误差如何传到轨迹

设理想的离散物理步为 $x_{n+1}=F_n(x_n)$，近似求解产生 $\tilde x_{n+1}=F_n(\tilde x_n)+e_n$。若在两条轨迹所处区域， $F_n$ 满足 Lipschitz 界 $\Vert F_n(u)-F_n(v)\Vert\le L\Vert u-v\Vert$，则

$$
\Vert\tilde x_{n+1}-x_{n+1}\Vert
\le L\Vert\tilde x_n-x_n\Vert+\Vert e_n\Vert.
$$

重复代入，若初态相同且 $\Vert e_n\Vert\le\epsilon$，经过 $N$ 步，

```math
\Vert\tilde x_N-x_N\Vert
\le\epsilon\sum_{j=0}^{N-1}L^j
=\begin{cases}
\epsilon(1-L^N)/(1-L),&L\ne1,\\[2pt]
N\epsilon,&L=1 .
\end{cases}
```

这里 $e_n$ 是**状态更新误差**。线性系统 $Ax=b$ 的残差 $r$ 对应的解误差是 $A^{-1}r$，之后还可能经过速度积分与状态变换。两者量纲和大小一般不同。接触切换、控制分支和回合重置还可能破坏统一的 Lipschitz 假设。出现轨迹差异时，应先冻结同一个输入比较一步，再定位首次出现偏差的阶段。

## 自测

1. 若 $A_1=A_2=[3]$，两个右端大小不同，从零开始时合并步长会怎样？
2. 两个独立世界能否共用一次内核发射？能否共用一个 CG 步长？
3. 如果每个世界都已经分别通过阈值检查，为什么仍可能出现非有限解？

<details>
<summary>核对答案</summary>

1. 两个非零方向的独立步长都是 $1/3$，合并步长相同。零右端的世界应直接完成。
2. 可以共用发射。若要求独立 CG 的迭代轨迹，通常要保留各自步长，除非恰好一致。
3. 已收敛世界仍执行递推时可能出现无效除法，后续写回会覆盖原本正确的状态。还应检查异步读取、误用旧槽位和非有限值判断。

</details>

[5.2 · 世界重排](../05-domain-c-gpu-rl-physics/02-innovation-wc-mimic.md) · [下一篇 · 6.5 扩展调研](05-parallel-methods-survey.md)
