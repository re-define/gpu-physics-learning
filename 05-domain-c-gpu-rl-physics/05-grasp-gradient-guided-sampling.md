# 5.5 GRASP：面向接触丰富物理重定向的归档样本梯度引导采样

[目录](../README.md) · [5.4 MimicNow](04-mimicnow-world-model-curricula.md) · [4.4 CQDC-Warp](../04-domain-b-closed-loop-rigid-body/04-cqdc-warp-differentiable-contact.md) · [6.6 研究假设与适用条件](../06-research-reports/06-research-questions.md)

将人类操作或全身运动演示重定向到多指灵巧手与人形机器人时，运动学映射只能对齐几何姿态，往往无法满足动力学平衡与摩擦接触约束。物理动作重定向（physics-based motion retargeting）要求在真实物理仿真器中寻找控制序列，使机器人与交互物体在多点接触、碰撞与摩擦切换下复现参考轨迹。

[GRASP（arXiv:2611.05754）](https://arxiv.org/abs/2611.05754) 由 Yang Liu、Tong Wang、Yiming Bao 与 Heng Yang（Harvard Computational Robotics Group）提出，全称为 **Gradient Recovery from Archived Samples for Proposals**。该方法在非可微黑盒 GPU 物理引擎（如 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)）上，将退火序列蒙特卡洛（Tempered Sequential Monte Carlo, TSMC）的群体全局探索与基于历史归档样本的局部二次岭回归结合，在不依赖仿真器解析导数的条件下恢复平滑代理梯度，并借助 Metropolis–Hastings 校正保持真实目标分布不变。以下依次分析接触重定向的优化困境、核心数学推导、一维接触手算例题、GPU 并行与访存特征，以及方法对照与适用边界。

## 1. 问题背景：接触丰富动作重定向的优化困境

设控制参数为 $z\in\mathbb R^d$，经时域基映射为规划窗口内的控制指令序列 $u(z)$。将 $u(z)$ 输入黑盒物理引擎前向滚动，得到机器人位形、物体位姿及速度轨迹，并计算与参考演示的跟踪代价 $J(z)\ge 0$。在 GRASP 的统一表述中，代价函数采用跨任务共享的机器人与物体状态跟踪目标，即以对角位形权重矩阵 $W_q$ 度量物体位姿、机器人基座与关节误差，并配合标量速度误差权重，而不依赖针对特定任务手工设计的接触奖励或虚拟接触力。

在多指抓取、双臂协同操作和人形物体交互等接触丰富场景中，单纯依赖梯度优化或单纯依赖零阶采样均存在结构性瓶颈。

| 优化范式 | 典型方法 | 接触丰富重定向中的主要失效机制 |
|---|---|---|
| 纯局部梯度优化 | 伴随法、展开自动微分轨迹优化 | 依赖可微物理引擎；未建立接触区域真实导数为零（梯度消失），接触切换处存在尖点或跳变，单侧导数与分支切换易导致求解陷入劣质局部极小（见 [6.6 节](../06-research-reports/06-research-questions.md)） |
| 纯零阶群体采样 | CEM、MPPI、标准 TSMC | 无需仿真器导数且具备跨模态探索能力；但高维动作空间内样本效率随维度急剧下降，重要度加权均值受限于当前样本凸包，局部精细收敛缓慢 |
| 归档梯度引导采样 | GRASP-TO / GRASP-MPC | 保留黑盒仿真器与 TSMC 多模态探索，同时复用历史归档（含被拒绝样本）通过局部加权回归恢复平滑代理梯度，驱动 MCMC 局部定向迁移，并由真实仿真代价做 MH 校正 |

上述对照揭示了两个核心矛盾：其一，接触力学中真实前向映射的经典导数在碰撞建立、脱离或粘滑切换处可能不存在或剧烈振荡，直接求导未必指向跨接触模态的下降方向；其二，黑盒采样方法在每轮迭代丢弃历史评估与被拒绝轨迹，白白浪费了已由 GPU 物理引擎生成的局部代价曲面信息。GRASP 通过在低频离散余弦变换（Discrete Cosine Transform, DCT）正交时间基上压缩控制维数，并从历史归档样本中在线拟合局部代理模型，为黑盒采样补足了平滑的局部一阶（及二阶）几何信息。

## 2. 核心数学模型与逐步推导

### 2.1 低频时间基参数化与退火序列蒙特卡洛（Tempered SMC）

若规划窗口包含 $H$ 个控制步、每步控制维数为 $n_u$，直接优化全序列需面对 $H n_u$ 维搜索空间。GRASP 采用低频 DCT 正交时间基矩阵 $\Psi\in\mathbb R^{(Hn_u)\times d}$（$d\ll Hn_u$），将轨迹参数化为低维系数向量 $z\in\mathbb R^d$，对应控制序列 $u(z)=u_{\rm ref}+\Psi z$。低频正交基既过滤了高频抖动，又降低了后续局部回归的特征维数。

将轨迹优化问题转化为从集中于低代价区域的概率分布中采样。引入先验分布 $p_0(z)$、逆温尺度参数 $\beta\gt 0$ 以及退火调度序列 $0=\lambda_0\lt \lambda_1\lt\cdots\lt \lambda_K=1$，定义第 $k$ 阶段的目标分布

$$
\pi_{\lambda_k}(z)=\frac{1}{Z_{\lambda_k}}p_0(z)\exp\bigl[-\lambda_k\beta J(z)\bigr],\qquad
Z_{\lambda_k}=\int_{\mathbb R^d}p_0(z)\exp\bigl[-\lambda_k\beta J(z)\bigr]\,\mathrm dz .
$$

当 $\lambda_0=0$ 时，$\pi_{\lambda_0}=p_0$ 易于直接采样；随着 $\lambda_k$ 递增至 1，分布逐步向低代价模态收缩。

假设在阶段 $k-1$ 结束时，群体 $\{z_i\}_{i=1}^N$ 近似服从 $\pi_{\lambda_{k-1}}$ 且具有等权重 $1/N$。当退火参数由 $\lambda_{k-1}$ 增至候选值 $\lambda'\in(\lambda_{k-1},1]$ 时，由重要度采样定理，粒子 $z_i$ 的未归一化增量权重与归一化权重分别为

$$
\tilde w_i(\lambda')=\exp\bigl[-(\lambda'-\lambda_{k-1})\beta J(z_i)\bigr],\qquad
w_i(\lambda')=\frac{\tilde w_i(\lambda')}{\sum_{j=1}^N \tilde w_j(\lambda')}.
$$

增量重加权仅复用已计算出的真代价 $J(z_i)$，无需重新调用物理仿真器。为控制权重退化程度，定义有效样本量（Effective Sample Size, ESS）

$$
\mathrm{ESS}(\lambda')=\frac{1}{\sum_{i=1}^N w_i(\lambda')^2}\in[1,N].
$$

由 Cauchy–Schwarz 不等式可知，当且仅当所有 $w_i=1/N$ 时 $\mathrm{ESS}=N$；当权重集中于单个粒子时 $\mathrm{ESS}\to 1$。自适应退火策略在 $(\lambda_{k-1},1]$ 内用二分搜索选取满足 $\mathrm{ESS}(\lambda_k)\ge \gamma N$（$\gamma\in(0,1)$ 为预设阈值）的最大 $\lambda_k$。随后按权重 $\{w_i(\lambda_k)\}_{i=1}^N$ 执行系统重采样（systematic resampling），淘汰高代价粒子并复制低代价粒子，同时将权重重置为 $1/N$。重采样会降低粒子多样性，因此必须紧接 MCMC 再生（rejuvenation）步骤，使各粒子在保持 $\pi_{\lambda_k}$ 不变的条件下向局部更优区域移动。

### 2.2 归档样本的局部加权二次岭回归与线性特例

纯无梯度 TSMC 通常以随机游走 Metropolis–Hastings（RWMH）执行再生，在高维控制空间中随机扰动的接受率低且混合缓慢。GRASP 将此前全部评估过的控制—代价对（包括历次退火阶段与被拒绝的 MCMC 提议）存入归档缓冲区 $\mathcal D=\{(z_j,J_j)\}_{j=1}^M$，其中 $J_j=J(z_j)$。

设当前群体的局部中心为 $\mu\in\mathbb R^d$，尺度矩阵为正定对称矩阵 $\Sigma\succ 0$（实现中常取基于当前群体离散度的标准化坐标变换 $\xi_j=\Sigma^{-1/2}(z_j-\mu)$）。对归档中的每条样本赋予非负邻近权重 $\omega_j\ge 0$（例如高斯邻近核 $\omega_j=\exp(-\frac12\Vert \xi_j\Vert_2^2)$），以突出当前群体邻域内的历史滚动轨迹。

在标准化坐标 $\xi$ 下构造局部二次代理代价模型

$$
\widehat F(\xi)=c+g^T\xi+\frac12\xi^T H\xi ,
$$

其中 $c\in\mathbb R$、$g\in\mathbb R^d$、$H=H^T\in\mathbb R^{d\times d}$（为控制回归维数，实际中可采用对角曲率或结构化二次项；若进一步略去二次项 $H=0$，则退化为局部线性代理 $\widehat F(\xi)=c+g^T\xi$）。将待估参数拼接为向量 $\theta$，对应的基函数行向量记为 $\phi(\xi)^T$，使得 $\widehat F(\xi)=\phi(\xi)^T\theta$。GRASP 通过带正定岭惩罚（weighted ridge regression）的最小二乘问题求解 $\theta$：

$$
\min_{\theta}\; \sum_{j=1}^M \omega_j\bigl(\phi(\xi_j)^T\theta - J_j\bigr)^2 + \eta\,\theta^T R\theta ,
$$

其中 $\eta\gt 0$ 为岭正则系数，半正定对角矩阵 $R$ 仅惩罚斜率 $g$ 与曲率 $H$（常数项 $c$ 不受惩罚，即 $R_{cc}=0$，其余对角元为正）。令设计矩阵 $\Phi\in\mathbb R^{M\times p}$ 的第 $j$ 行为 $\phi(\xi_j)^T$，权重矩阵 $W=\operatorname{diag}(\omega_1,\ldots,\omega_M)$，代价向量 $y=(J_1,\ldots,J_M)^T$。对目标函数求梯度并令其为零，得到正规方程

$$
\bigl(\Phi^T W\Phi+\eta R\bigr)\widehat\theta = \Phi^T W y .
$$

当 $\sum_{j=1}^M \omega_j\gt 0$ 且 $\eta\gt 0$ 时，对任意非零 $\theta=(c,\theta_{\rm sc})^T$（$\theta_{\rm sc}$ 为斜率与曲率分量）：若 $\theta_{\rm sc}\ne 0$，则 $\eta\theta^T R\theta\gt 0$；若 $\theta_{\rm sc}=0$ 且 $c\ne 0$，则 $\theta^T\Phi^T W\Phi\theta=c^2\sum_j\omega_j\gt 0$。故矩阵 $\Phi^T W\Phi+\eta R$ 严格正定，正规方程必有唯一解，且该唯一性与底层物理仿真代价 $J(z)$ 是否连续、是否可微完全无关。

特别地，当取局部线性代理 $\widehat F(z)=c+g^T(z-\mu)$（直接记 $\Delta_j=z_j-\mu$）并仅对斜率施加岭惩罚 $\eta\Vert g\Vert_2^2$ 时，正规方程展开为如下分块线性系统：

```math
\begin{bmatrix}
\sum_{j=1}^M \omega_j & \sum_{j=1}^M \omega_j \Delta_j^T \\
\sum_{j=1}^M \omega_j \Delta_j & \sum_{j=1}^M \omega_j \Delta_j\Delta_j^T + \eta I_d
\end{bmatrix}
\begin{bmatrix}
\hat c \\ \hat g
\end{bmatrix}
=
\begin{bmatrix}
\sum_{j=1}^M \omega_j J_j \\
\sum_{j=1}^M \omega_j \Delta_j J_j
\end{bmatrix}.
```

若令加权中心偏移 $\bar\Delta=\bigl(\sum_j \omega_j\Delta_j\bigr)/\bigl(\sum_j\omega_j\bigr)$ 与加权平均代价 $\bar J=\bigl(\sum_j\omega_j J_j\bigr)/\bigl(\sum_j\omega_j\bigr)$，利用 Schur 补消去 $\hat c$，即得代理梯度的闭式解

$$
\hat g = \left[\sum_{j=1}^M \omega_j(\Delta_j-\bar\Delta)(\Delta_j-\bar\Delta)^T+\eta I_d\right]^{-1}
\sum_{j=1}^M \omega_j(\Delta_j-\bar\Delta)(J_j-\bar J).
$$

在一般二次代理模型下，回到原始控制坐标 $z=\mu+\Sigma^{1/2}\xi$，任意点 $z$ 处的代理梯度为

$$
\hat g(z)=\nabla_z\widehat F\bigl(\Sigma^{-1/2}(z-\mu)\bigr)
=\Sigma^{-1/2}\hat g+\Sigma^{-1/2}\widehat H\Sigma^{-1/2}(z-\mu).
$$

### 2.3 总体极限与高斯平滑代价导数（Proposition 1 推导）

从离散黑盒代价拟合出的局部二次模型为何能稳定指导非光滑接触优化？[GRASP 论文](https://arxiv.org/abs/2611.05754) 的 **Proposition 1（Derivatives of a Gaussian-smoothed cost）** 在总体极限下建立了局部二次回归与随机高斯平滑（Gaussian smoothing）的精确恒等式。

定义中心 $\mu$ 处、协方差为 $\Sigma\succ 0$ 的高斯平滑代价函数

$$
J_\Sigma(\mu)=\mathbb E_{\epsilon\sim\mathcal N(0,\Sigma)}\bigl[J(\mu+\epsilon)\bigr]
=\int_{\mathbb R^d} J(z)\,\phi_\Sigma(z-\mu)\,\mathrm dz ,
$$

其中 $\phi_\Sigma(u)=(2\pi)^{-d/2}(\det\Sigma)^{-1/2}\exp(-\frac12 u^T\Sigma^{-1}u)$。即使 $J(z)$ 在接触切换超曲面上存在尖点或间断，只要 $J$ 局部可积且增长受控，卷积核 $\phi_\Sigma$ 的无穷阶光滑性便保证 $J_\Sigma(\mu)$ 处处无穷次可微。在积分号下对 $\mu$ 求一阶和二阶偏导，并令 $\xi=\Sigma^{-1/2}(z-\mu)\sim\mathcal N(0,I_d)$，直接计算密度导数可得

```math
\begin{aligned}
\nabla_\mu J_\Sigma(\mu)
&=\int_{\mathbb R^d} J(z)\,\Sigma^{-1}(z-\mu)\,\phi_\Sigma(z-\mu)\,\mathrm dz
=\Sigma^{-1/2}\,\mathbb E_{\xi\sim\mathcal N(0,I_d)}\bigl[\xi\, J(\mu+\Sigma^{1/2}\xi)\bigr], \\
\nabla_\mu^2 J_\Sigma(\mu)
&=\int_{\mathbb R^d} J(z)\,\bigl(\Sigma^{-1}(z-\mu)(z-\mu)^T\Sigma^{-1}-\Sigma^{-1}\bigr)\,\phi_\Sigma(z-\mu)\,\mathrm dz \\
&=\Sigma^{-1/2}\,\mathbb E_{\xi\sim\mathcal N(0,I_d)}\bigl[(\xi\xi^T-I_d)\, J(\mu+\Sigma^{1/2}\xi)\bigr]\,\Sigma^{-1/2}.
\end{aligned}
```

另一方面，考察在理想高斯拟合测度 $\xi\sim\mathcal N(0,I_d)$ 下的无正则总体二次最小二乘问题

$$
\min_{c,\,g,\,H=H^T}\; \mathbb E_{\xi\sim\mathcal N(0,I_d)}\left[\left(J(\mu+\Sigma^{1/2}\xi)-c-g^T\xi-\frac12\xi^T H\xi\right)^2\right].
$$

令残差 $e(\xi)=J(\mu+\Sigma^{1/2}\xi)-c-g^T\xi-\frac12\xi^T H\xi$，写出对 $c$、$g$ 与对称矩阵 $H$ 的一阶最优性条件：

1. 对 $g$ 求导：$\mathbb E[e(\xi)\xi]=0$。因标准正态分布的一阶矩与三阶矩恒为零（$\mathbb E[\xi]=0$，$\mathbb E[(\xi^T H\xi)\xi]=0$）且 $\mathbb E[\xi\xi^T]=I_d$，直接解得

   $$
   g^\ast = \mathbb E\bigl[\xi\, J(\mu+\Sigma^{1/2}\xi)\bigr].
   $$

2. 对 $c$ 求导：$\mathbb E[e(\xi)]=0$，由 $\mathbb E[\xi^T H\xi]=\operatorname{tr}(H)$ 得

   $$
   c^\ast + \frac12\operatorname{tr}(H^\ast) = \mathbb E\bigl[J(\mu+\Sigma^{1/2}\xi)\bigr]=J_\Sigma(\mu).
   $$

3. 对对称矩阵 $H$ 求导：$\mathbb E[e(\xi)\xi\xi^T]=0$。利用标准正态四阶矩恒等式（Isserlis 定理）$\mathbb E[(\xi^T H\xi)\xi\xi^T]=\operatorname{tr}(H)I_d+2H$，可得

   $$
   \left(c^\ast+\frac12\operatorname{tr}(H^\ast)\right)I_d+H^\ast=\mathbb E\bigl[J(\mu+\Sigma^{1/2}\xi)\xi\xi^T\bigr].
   $$

   将第 2 步关系代入，即得

   $$
   H^\ast=\mathbb E\bigl[(\xi\xi^T-I_d)\,J(\mu+\Sigma^{1/2}\xi)\bigr].
   $$

将上述结果变换回原始坐标 $z=\mu+\Sigma^{1/2}\xi$，在拟合中心 $z=\mu$ 处恰有

$$
\nabla_z \widehat F^\ast(\mu)=\Sigma^{-1/2}g^\ast=\nabla_\mu J_\Sigma(\mu),\qquad
\nabla_z^2 \widehat F^\ast(\mu)=\Sigma^{-1/2}H^\ast\Sigma^{-1/2}=\nabla_\mu^2 J_\Sigma(\mu).
$$

这一推导说明：在标准正态基下，常数项、一次项 $\xi$ 与居中二次项 $\xi\xi^T-I_d$ 两两正交（对应二阶以内的多元 Hermite 多项式），因此未正则化的总体二次回归精确复现了高斯平滑代价 $J_\Sigma$ 在中心点处的一阶梯度与二阶 Hessian。换言之，GRASP 从黑盒滚动代价中恢复的并非容易在接触切换处爆裂或消失的逐点经典导数 $\nabla J(z)$，而是跨越局部接触不连续性的有限尺度平滑梯度 $\nabla J_\Sigma$。

### 2.4 梯度引导提议分布、Metropolis–Hastings 校正与偏差/方差分析

在阶段 $k$ 的 MCMC 再生步中，给定由当前归档构造并冻结的局部代理梯度 $\hat g(z)$，目标对数密度的代理得分函数为

$$
\hat s_k(z)=\nabla_z \log p_0(z)-\lambda_k\beta\,\hat g(z).
$$

据此构造预条件 Metropolis 调整 Langevin 算法（Metropolis-Adjusted Langevin Algorithm, MALA）提议核。设步长为 $\tau\gt 0$，对称正定预条件矩阵为 $P\succ 0$（最简情形取 $P=I_d$ 或与群体尺度匹配的协方差阵），给定当前粒子 $z$，生成候选轨迹 $z'$ 的高斯提议分布为

$$
q(z'\mid z)=\mathcal N\left(z'\;\middle|\; z+\frac{\tau}{2}P\hat s_k(z),\; \tau P\right),
\qquad
z'=z+\frac{\tau}{2}P\hat s_k(z)+\sqrt{\tau}\,P^{1/2}\zeta,\quad \zeta\sim\mathcal N(0,I_d).
$$

随后将 $z'$ 提交给**真实黑盒物理仿真器**前向滚动，获得精确代价 $J(z')$，并将 $(z',J(z'))$ 写入归档缓冲区（无论该提议最终是否被接受）。最后以真实目标密度 $\pi_{\lambda_k}$ 计算 Metropolis–Hastings 接受概率

```math
\alpha(z,z')=\min\left(1,\;
\frac{\pi_{\lambda_k}(z')\,q(z\mid z')}{\pi_{\lambda_k}(z)\,q(z'\mid z)}\right)
=\min\left(1,\;
\exp\bigl[-\lambda_k\beta\bigl(J(z')-J(z)\bigr)\bigr]
\frac{p_0(z')\,q(z\mid z')}{p_0(z)\,q(z'\mid z)}\right).
```

对于任一在本次 MH 转移期间保持固定的提议核 $q(\cdot\mid\cdot)$，直接验证可知

$$
\pi_{\lambda_k}(z)\,q(z'\mid z)\,\alpha(z,z')
=\min\bigl(\pi_{\lambda_k}(z)q(z'\mid z),\;\pi_{\lambda_k}(z')q(z\mid z')\bigr)
=\pi_{\lambda_k}(z')\,q(z\mid z')\,\alpha(z',z).
$$

细致平衡条件严格成立，故真实分布 $\pi_{\lambda_k}$ 是该转移核的精确不变分布。代理模型误差不会引入渐近稳态偏差，只会降低提议接受率与马尔可夫链混合速度；只要每轮代理模型基于再生前已有的历史归档冻结构造，这一不变性便对每个固定提议核严格保持。

在有限样本与正则化条件下，代理梯度估计误差 $\hat g - \nabla J_\Sigma$ 可分解为偏差与方差两类来源：

| 误差分量 | 数学来源 | 影响方向与权衡 |
|---|---|---|
| 平滑尺度偏差 | 高斯卷积核协方差 $\Sigma$ | $\Sigma$ 越大，跨接触不连续的引导范围越宽，但会抹平窄谷内的精细曲率；退火后期随群体收缩而自动减小 |
| 岭收缩偏差 | 正则项 $\eta R$（$\eta\gt 0$） | 在数据覆盖充分的方向误差较小，在样本稀疏方向将估计梯度向零收缩，牺牲局部无偏性以防止病态反演放大噪声 |
| 归档分布偏移偏差 | 历史归档由过往退火阶段及被拒绝提议混合生成，并非独立同分布于 $\mathcal N(\mu,\Sigma)$ | 邻近权重 $\omega_j$ 与标准化坐标可削弱远端陈旧样本的影响，但在剧烈接触模态切换时仍可能残留偏移 |
| 有限样本方差 | 单次拟合的有效邻域样本数 $M_{\rm eff}=(\sum_j\omega_j)^2/\sum_j\omega_j^2$ | 复用历史归档（含被拒绝样本）增大了 $M_{\rm eff}$；结合低频 DCT 基压缩维数 $d$，可在相同仿真预算下降低梯度方差 |

### 2.5 长时程滑动窗口规划（GRASP-MPC）

对长达数秒至数十秒的演示轨迹，一次性优化整段控制序列不仅使 DCT 维数 $d$ 增大，还会让前期微小接触误差沿时间指数放大。GRASP-MPC 采用重叠时间窗口的滑动时域策略：先在初始窗口执行完整退火的 GRASP-TO 搜索；进入后续重叠窗口时，将上一窗口已优化的控制序列与粒子群体沿时间前移作为热启动（warm start），交替执行完整搜索窗口与低开销精修窗口（refinement windows）。精修窗口不再从 $\lambda=0$ 重新完整退火，而是直接对前序窗口保留的候选方案施加局部扰动与梯度引导再生，从而将计算量线性扩展到长时程演示。

## 3. 极简手算例题：一维接触分段代价的归档梯度恢复与步长对比

本节构造一个一维接触推块问题，手工演示如何从 4 个黑盒归档样本通过局部加权线性最小二乘恢复代理梯度 $\hat g$，并定量对比纯梯度方法、纯无梯度采样均值更新与归档梯度引导提议偏移的收敛步长。

### 3.1 一维接触分段代价与 4 个黑盒归档样本

设一维机械手指通过位置控制目标 $u\in\mathbb R$ 推动静置于原点的滑块逼近目标位置 $x_{\rm ref}=2$。当 $u\le 0$ 时，手指尚未接触滑块（或未克服静摩擦），滑块位置恒为 $0$；当 $u\gt 0$ 时，建立接触并满足 $x(u)=u$。于是黑盒物理仿真器输出的跟踪代价为连续但分段非光滑函数

```math
J(u)=
\begin{cases}
4, & u\le 0\quad\text{（未接触分支，梯度恒为零）},\\
(2-u)^2, & u\gt 0\quad\text{（接触推进分支，唯一极小点 }u^\ast=2\text{）}.
\end{cases}
```

在接触切换边界 $\mu=0$ 处，左导数 $J'_-(0)=0$，右导数 $J'_+(0)=-4$，经典导数不存在；在 $u\lt 0$ 任意点处，精确导数 $J'(u)=0$，纯局部梯度下降完全停滞。

设当前粒子中心位于 $\mu=0$，归档缓冲区中已有 4 条历史黑盒滚动样本，其控制量、精确仿真代价及围绕 $\mu=0$ 的对称局部邻近权重 $\omega_j$ 如下表所示（该权重比 $\omega(\pm 0.5)/\omega(\pm 1)=2$ 对应高斯核 $\omega(u)\propto\exp(-u^2/(2\sigma^2))$ 取 $\sigma^2=3/(8\ln 2)\approx 0.5410$、$\sigma\approx 0.7355$）：

| 样本编号 $j$ | 控制量 $u_j$ | 偏移 $\Delta_j=u_j-\mu$ | 黑盒代价 $J_j=J(u_j)$ | 邻近权重 $\omega_j$ |
|---|---|---|---|---|
| 1 | $-1$ | $-1$ | $4$ | $1$ |
| 2 | $-1/2$ | $-1/2$ | $4$ | $2$ |
| 3 | $+1/2$ | $+1/2$ | $(3/2)^2=9/4=2.25$ | $2$ |
| 4 | $+1$ | $+1$ | $(1)^2=1$ | $1$ |

### 3.2 局部加权线性最小二乘恢复代理梯度

在 $\mu=0$ 附近拟合一阶局部代理 $\widehat F(u)=c+g(u-\mu)$，求解带岭惩罚的加权最小二乘问题

$$
\min_{c,\,g}\; \sum_{j=1}^4 \omega_j\bigl(c+g\Delta_j-J_j\bigr)^2 + \eta g^2 .
$$

逐项计算正规方程所需的五个加权和：

```math
\begin{aligned}
S_0 &= \sum_{j=1}^4 \omega_j = 1+2+2+1 = 6, \\
S_1 &= \sum_{j=1}^4 \omega_j\Delta_j = 1(-1)+2\left(-\frac12\right)+2\left(\frac12\right)+1(1) = -1-1+1+1 = 0, \\
S_2 &= \sum_{j=1}^4 \omega_j\Delta_j^2 = 1(1)+2\left(\frac14\right)+2\left(\frac14\right)+1(1) = 1+\frac12+\frac12+1 = 3, \\
S_y &= \sum_{j=1}^4 \omega_j J_j = 1(4)+2(4)+2\left(\frac94\right)+1(1) = 4+8+\frac92+1 = \frac{35}{2} = 17.5, \\
S_{\Delta y} &= \sum_{j=1}^4 \omega_j\Delta_j J_j
= 1(-1)(4)+2\left(-\frac12\right)(4)+2\left(\frac12\right)\left(\frac94\right)+1(1)(1)
= -4-4+\frac94+1 = -\frac{19}{4} = -4.75 .
\end{aligned}
```

由于样本与权重对称，$S_1=0$，正规方程解耦为

```math
\begin{bmatrix} 6 & 0 \\ 0 & 3+\eta \end{bmatrix}
\begin{bmatrix} \hat c \\ \hat g \end{bmatrix}
=
\begin{bmatrix} 35/2 \\ -19/4 \end{bmatrix}.
```

立即解得常数项 $\hat c = 35/12 \approx 2.9167$，以及不同岭正则系数下的代理梯度：

- 无正则（$\eta=0$）：$\hat g_{\eta=0}=\dfrac{-19/4}{3}=-\dfrac{19}{12}\approx -1.5833$；
- 岭正则（$\eta=1$）：$\hat g_{\eta=1}=\dfrac{-19/4}{3+1}=-\dfrac{19}{16}=-1.1875$。

作为理论核对，直接由第 2.3 节 Proposition 1 计算本例在 $\mu=0$ 处的精确高斯平滑梯度：将 $J(\epsilon)=4+\mathbf 1_{\{\epsilon\gt 0\}}(-4\epsilon+\epsilon^2)$ 代入 $\nabla_\mu J_\sigma(0)=\sigma^{-2}\mathbb E[\epsilon J(\epsilon)]$，利用半高斯二、三阶矩 $\int_0^\infty \epsilon^2\phi_\sigma(\epsilon)\,\mathrm d\epsilon=\sigma^2/2$ 与 $\int_0^\infty \epsilon^3\phi_\sigma(\epsilon)\,\mathrm d\epsilon=\sigma^3\sqrt{2/\pi}$，得精确闭式解

$$
\nabla_\mu J_\sigma(0)=\frac{1}{\sigma^2}\left(-4\cdot\frac{\sigma^2}{2}+\sigma^3\sqrt{\frac{2}{\pi}}\right)=-2+\sigma\sqrt{\frac{2}{\pi}}.
$$

当 $\sigma\to 0^+$ 时，$\nabla_\mu J_\sigma(0)\to -2=\frac12(J'_-(0)+J'_+(0))$；代入本例核带宽 $\sigma\approx 0.7355$，得 $\nabla_\mu J_\sigma(0)\approx -1.4131$。可见 4 个归档样本恢复出的无正则估计（$-1.5833$）与岭正则估计（$-1.1875$）恰位于精确高斯平滑梯度两侧，且准确给出了跨入接触分支的下降方向（$\hat g\lt 0$）。

### 3.3 纯无梯度采样均值更新与归档梯度引导提议偏移的步长对比

取退火终点 $\lambda=1$、逆温 $\beta=1$ 以及局部平坦先验 $p_0(u)$（在区间 $[-2,4]$ 上为常数），比较两种更新在单步内的位移与代价下降量。

**路径 A：纯无梯度采样重要度均值更新（MPPI / TSMC 重加权中心）。**
仅基于当前 4 个样本的指数权重 $\tilde w_j=\exp[-\beta(J_j-J_{\min})]$（其中 $J_{\min}=J_4=1$）：

```math
\begin{aligned}
\tilde w_1 &= e^{-(4-1)}=e^{-3}\approx 0.04979,\qquad
\tilde w_2 = e^{-3}\approx 0.04979,\\
\tilde w_3 &= e^{-(2.25-1)}=e^{-1.25}\approx 0.28650,\qquad
\tilde w_4 = e^{0}=1.
\end{aligned}
```

归一化因子 $Z_w=\sum_{j=1}^4\tilde w_j\approx 1.38608$，归一化权重为

$$
w\approx(0.0359,\; 0.0359,\; 0.2067,\; 0.7215),\qquad
\mathrm{ESS}=\frac{1}{\sum_{j=1}^4 w_j^2}\approx 1.7674.
$$

纯无梯度加权平均更新得到的中心位置与真实代价为

$$
u_{\rm MPPI}=\sum_{j=1}^4 w_j u_j
\approx 0.0359(-1)+0.0359(-0.5)+0.2067(0.5)+0.7215(1)
\approx 0.7709,\qquad
J(u_{\rm MPPI})\approx (2-0.7709)^2\approx 1.5106.
$$

更本质的是，任何基于当前样本重要度加权的均值更新均满足凸组合约束 $\min_j u_j\le \sum_j w_j u_j\le \max_j u_j$。即便将逆温推向极限 $\beta\to\infty$（此时 $\mathrm{ESS}\to 1$，完全退化到单一最优样本），纯采样均值步长至多推进至 $u=1$，代价至多降至 $J(1)=1$，无法越出样本凸包 $[-1,1]$。

**路径 B：归档梯度引导 MALA 提议偏移（GRASP）。**
取 $\eta=1$ 的正则化代理梯度 $\hat g=-19/16=-1.1875$、单位预条件 $P=1$、步长 $\tau=2$。从当前粒子 $u=\mu=0$ 出发，MALA 提议分布为

$$
q(u'\mid u)=\mathcal N\left(u'\;\middle|\; u-\frac{\tau}{2}\lambda\beta\hat g,\; \tau\right)
=\mathcal N\left(u'\;\middle|\; u+\frac{19}{16},\; 2\right).
$$

考察提议中心（零噪声实现）$u'_{\rm prop}=0+\frac{19}{16}=1.1875$：

1. **越出凸包的定向外推**：单步推进距离为 $+1.1875$，越过当前样本上界 $u_4=1$，直接向最优解 $u^\ast=2$ 靠拢；
2. **真实物理仿真代价验证**：代入真代价函数，得

   $$
   J\left(\frac{19}{16}\right)=\left(2-\frac{19}{16}\right)^2=\left(\frac{13}{16}\right)^2=\frac{169}{256}\approx 0.6602,
   $$

   较初始代价 $J(0)=4$ 下降了 $3.3398$（大于路径 A 在 $\beta=1$ 时的下降量 $2.4894$ 及凸包上限 $3.0000$）；
3. **Metropolis–Hastings 接受检验**：在固定线性代理（斜率恒为 $\hat g=-19/16$）下，正向提议位移为 $0$，反向提议从 $u'=19/16$ 回到 $u=0$ 所需的偏移为 $0-(19/16+19/16)=-19/8$。因此对数目标比与对数提议比分别为

   ```math
   \begin{aligned}
   \ln\frac{\pi(u'_{\rm prop})}{\pi(u)}
   &=-\beta\bigl(J(u'_{\rm prop})-J(u)\bigr)
   =4-\frac{169}{256}=\frac{855}{256}\approx +3.3398, \\
   \ln\frac{q(u\mid u'_{\rm prop})}{q(u'_{\rm prop}\mid u)}
   &=-\frac{(-19/8)^2}{2\tau}
   =-\frac{361/64}{4}=-\frac{361}{256}\approx -1.4102.
   \end{aligned}
   ```

   合并得对数接受比 $\ln r = \frac{855-361}{256}=\frac{494}{256}=\frac{247}{128}\approx +1.9297\gt 0$，故 $\alpha(0,19/16)=\min(1,e^{247/128})=1$，该外推步以概率 1 通过真实物理仿真校验。

| 方法（初值 $\mu=0,\ J(0)=4$） | 单步目标位置 | 单步推进量 | 真实代价 $J$ | 相对 $u^\ast=2$ 剩余距离 | 机制特征 |
|---|---|---|---|---|---|
| 纯梯度下降（$u_0\lt 0$ / $u_0=0$） | 停滞 / 无定义 | $0$ / 无定义 | $4.0000$ | $2.0000$ | 接触前零梯度，边界不可微 |
| 纯无梯度均值（$\beta=1$） | $0.7709$ | $+0.7709$ | $1.5106$ | $1.2291$ | 受限于凸包 $[-1,1]$，$\mathrm{ESS}\approx 1.77$ |
| 纯无梯度均值极限（$\beta\to\infty$） | $1.0000$ | $+1.0000$ | $1.0000$ | $1.0000$ | 样本坍缩至单点，$\mathrm{ESS}\to 1$ |
| GRASP 代理梯度提议中心（$\eta=1,\tau=2$） | $1.1875$ | $+1.1875$ | $0.6602$ | $0.8125$ | 复用归档样本外推，经 MH 核验精确接受 |

若某次随机噪声 $\zeta$ 导致候选 $u'$ 过度越界或退回未接触区，MH 校验会依据真实仿真代价拒绝该步，但仍把 $(u',J(u'))$ 写入归档，为下一阶段提供新的边界斜率与曲率约束。

## 4. GPU 大规模并行滚动与归档计算结构

与 [5.1 节](01-mujoco-warp-and-instantmimic-explained.md) 中的大规模 RL 采样类似，GRASP 的单轮计算建立在独立多世界并行仿真之上，但外层控制流由策略梯度替换为退火权重更新、归档缓冲区读写、小规模岭回归求逆与并行 MH 校验。在 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 等设备驻留物理引擎上，全流程数据应驻留在 GPU 显存，避免像早期管线那样在每轮迭代中将粒子轨迹与代价回传主机。

```text
初始化：从先验 p0 采样 N 个 DCT 参数 z_i，清空设备端归档缓冲区 D
  ├── 并行滚动阶段（N 个独立物理世界）
  │     对控制步 t = 0, ..., H-1 串行推进，每个世界内部执行 D 个物理子步
  │     累计共享状态跟踪代价 J(z_i)，批量追加 (z_i, J_i) 至设备端归档 D
  │
  └── 退火循环（lambda_k 从 0 推进至 1）
        1. 自适应退火与重采样（纯设备端向量运算）
             依据当前 J(z_i) 二分求解满足 ESS(lambda_k) >= gamma * N 的步长
             计算前缀和执行系统重采样，重排粒子状态索引，权重重置为 1/N
        2. 归档样本代理梯度拟合（跨 M 条归档样本归约 + 稠密小矩阵求解）
             计算当前群体中心 mu 与尺度 Sigma，标准化归档坐标 xi_j 与权重 omega_j
             通过加权矩阵乘法累加正规矩阵 A = Phi^T W Phi + eta R 与右端 b = Phi^T W y
             对 p x p 对称正定矩阵 A 执行 Cholesky 分解，求得代理系数 theta_hat
        3. 梯度引导 MCMC 再生（多步或单步 MALA）
             并行生成 N 个候选轨迹 z'_i ~ q(. | z_i; theta_hat)
             触发新一轮 N 世界并行物理滚动，评估真实代价 J(z'_i)
             将全部 (z'_i, J(z'_i)) 追加写入归档 D（含后续被拒绝样本）
             按元素并行计算 MH 接受概率 alpha_i，按设备端掩码写回新粒子与新代价
```

结合 [1.4 节的 Roofline 模型](../01-foundations/04-gpu-architecture-and-roofline.md)，可将 GRASP 单轮退火阶段中四个核心算子的计算量、显存访问量与并行瓶颈归纳如下。设并行粒子数为 $N$，规划时域步数为 $H$，每控制步物理子步数为 $D$，当前活跃归档样本数为 $M$，代理模型回归特征维数为 $p$（一阶线性代理 $p=1+d$，对角二次代理 $p=1+2d$，满二次代理 $p=1+d+d(d+1)/2$）：

| 计算阶段 | 计算复杂度 | 主存读写特征 | 并行粒度与瓶颈分析 |
|---|---|---|---|
| 批量黑盒物理滚动 | $O(N H D C_{\rm step})$ | 随接触对与刚体自由度动态读取约束数据 | 跨 $N$ 个世界完全并行，单世界内时间步与约束求解串行；接触分支数差异会引发线程束尾部负载不均（见 [6.6 节第 4 节](../06-research-reports/06-research-questions.md)） |
| 归档缓冲区追加与邻近权重计算 | $O(Md)$ | 线性写入新批次 $O(Nd)$；扫描归档读取 $O(Md)$ | 典型访存受限（memory-bound）流式算子；若采用循环环形缓冲区限制最大归档容量 $M_{\max}$ 或仅保留近期/邻近子集，可使带宽开销保持有界 |
| 正规方程矩阵装配 $\Phi^T W\Phi$ | $O(Mp^2)$ | 读 $\Phi$（$Mp$），写 $A$（$p^2$） | 等价于带列缩放的稠密矩阵乘法（SYRK / GEMM），算术强度约为 $O(p)$；随 $p$ 增大逐步由访存受限转为计算受限，高度契合 GPU Tensor Core |
| 正规方程 Cholesky 求解与 MH 校验 | $O(p^3/3)+O(N p)$ | 读写 $p\times p$ 小矩阵与 $N$ 维粒子状态 | 当 DCT 压缩使 $p$ 维持在数十至数百量级时，单次 Cholesky 耗时远低于一次 $N$ 世界多步物理滚动；但若在未降维空间拟合满二次项，$p=O(d^2)$ 将使 $O(p^3)=O(d^6)$ 迅速失控 |

在实际 GPU 调度中，并行滚动阶段占据绝大部分墙钟时间，因此**复用被拒绝的归档样本**具有双重的系统意义：它没有增加任何额外的物理仿真调用，仅以极低的设备端流式读与小矩阵 GEMM 开销，就把本应丢弃的滚动结果转化为下一轮 MALA 提议的局部曲率与斜率信息，从而减少达到相同跟踪精度所需的总物理滚动次数。

## 5. 实验定位、方法对照、适用条件与局限性

### 5.1 GRASP 论文的实验定位与实证结果

根据 [arXiv:2611.05754](https://arxiv.org/abs/2611.05754) 的实验报告，作者在 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 上使用统一的机器人与物体状态跟踪代价（无任务专用接触奖励或虚拟接触力引导），系统检验了 GRASP-TO 与 GRASP-MPC 在多指灵巧手与全身人形机器人上的表现：

- **双臂灵巧操作大规模重定向**：在 OakInk2 数据集的 1,352 条双臂操作演示上取得 **94.2%** 的重定向成功率，覆盖多类手型（包括 Sharpa、XHand 与 Wuji）。
- **全身人形与人机物体交互**：在 Unitree G1、Unitree H2 与 Booster T1 等人形平台上，针对 LAFAN1、AMASS 与 OMOMO 等全身及物体交互演示实现物理可行重定向。
- **下游强化学习策略提升与真机部署**：将 GRASP 精修得到的物理一致参考轨迹用于下游 PPO 策略训练，在转笔（pen spinning，Sharpa 灵巧手）与人形物体交互任务中提升了跟踪性能；同时论文在真实硬件上演示了灵巧操作与全身人形运动执行。

### 5.2 与可微接触物理及纯 GPU 强化学习的对照

将 GRASP 置于本书第 3–5 章的整体技术谱系中，可从梯度来源、探索能力、计算结构与输出形态四个维度与可微物理（[DiffGIPC](https://arxiv.org/abs/2610.19091v2)、[4.4 CQDC-Warp](../04-domain-b-closed-loop-rigid-body/04-cqdc-warp-differentiable-contact.md)）及大规模并行强化学习（[5.1 InstantMimic](01-mujoco-warp-and-instantmimic-explained.md)）并列比较：

| 比较维度 | GRASP（arXiv:2611.05754） | 可微接触物理（DiffGIPC / CQDC-Warp） | 端到端 GPU 强化学习（InstantMimic / PPO） |
|---|---|---|---|
| 物理引擎要求 | 任意黑盒 GPU 批量仿真器（如 MuJoCo Warp），无需反向传播 | 须具备可微接触求解与伴随/隐式求导（屏障势或准动态凸接触） | 任意黑盒 GPU 批量仿真器，强调环境步与策略更新的内核融合 |
| 梯度性质 | 由归档样本回归恢复的高斯平滑代理梯度 $\approx\nabla J_\Sigma$，天然平滑接触跳变 | 特定接触分支或平滑接触模型下的解析/隐式导数，局部分支内精度高 | 策略参数上的蒙特卡洛策略梯度（高方差，依赖大批量环境采样） |
| 跨接触模态能力 | 依托 TSMC 退火多粒子群体与低频基探索，具备跨模态跳跃能力 | 易受初始猜测与局部接触分支限制，跨越离散接触切换常需松弛或外部搜索 | 依赖随机策略探索与奖励塑形，在稀疏接触任务中易受参考轨迹物理不可行干扰 |
| 输出形态与在线成本 | 单条演示的开环/滑动时域控制轨迹，适合离线高质量数据生成与 MPC | 轨迹优化或参数辨识解，反向计算需保存或重算前向状态 | 摊销后的闭环反馈策略网络，训练贵而在线推理极快 |
| 协同定位 | 可作为前端物理重定向器，将运动学演示转化为物理一致参考轨迹，提升下游 PPO 跟踪上限 | 在接触模型精确且光滑分支明确时局部收敛更快，可与采样全局初始化互补 | 吸收 GRASP 生成的物理可行参考与状态分布，赋予真机执行所需的闭环抗扰能力 |

### 5.3 适用条件与局限性

综合数学模型结构与 [arXiv:2611.05754](https://arxiv.org/abs/2611.05754) 的讨论，GRASP 的有效性受以下四类条件制约：

1. **维度诅咒与回归特征维数边界**：局部二次回归的样本需求随有效特征维数 $p$ 增长。虽然低频 DCT 正交基与结构化二次项将 $d$ 压低，但当动作自由度极高（例如双手高自由度联合全身长窗口）且需刻画高频瞬间撞击（要求保留更多 DCT 基函数）时，局部邻域内有限的归档样本难以张成全部方向，岭惩罚 $\eta R$ 会将欠采样方向的代理梯度强烈压缩至零，使 MALA 逐步退化为各向同性随机游走。
2. **归档样本陈旧与分布偏移**：Proposition 1 要求拟合样本服从以当前中心为均值的高斯分布，但实际归档由历史退火阶段、旧接触模态及被拒绝提议混合构成。若邻近核带宽过宽，陈旧模态的代价会污染当前分支的局部斜率；若带宽过窄，有效邻域样本数 $M_{\rm eff}$ 骤降，导致回归方差剧增。有限正则归档所恢复梯度的可靠性仍是论文明确指出的后续研究重点。
3. **极端多模态失稳与接触彻底丢失**：在长时间灵巧操作中，一旦物体滑脱或倾倒进入不可逆的失稳流域，当前窗口内所有邻近粒子可能同时陷入高代价平台，局部代理梯度失去指向有效抓取模式的信号，须依赖滑动窗口重搜、合理参考初值或更强先验分布。
4. **仿真—现实动力学失配**：GRASP 依赖仿真器真代价 $J(z')$ 完成 MH 接受校验与轨迹筛选，其开环轨迹质量直接受限于仿真模型中的物体几何、质量分布与摩擦系数精度。面对真实硬件的接触参数不确定性，仍需结合闭环反馈控制或将其重定向结果作为下游强化学习（如 PPO）的训练参考。

## 6. 习题

1. **自适应退火与有效样本量**：设当前 TSMC 阶段起始于 $\lambda_0=0$，共有 $N=4$ 个等权粒子，其黑盒物理仿真代价依次为 $J=(2,\,2,\,0,\,0)$，逆温尺度 $\beta=1$。若要求下一阶段的有效样本量满足 $\mathrm{ESS}(\lambda_1)\ge \gamma N$ 且 $\gamma=0.8$，求允许选取的最大退火参数 $\lambda_1$ 以及此时各粒子的归一化权重。
2. **归档秩亏缺与岭正则化的几何作用**：在二维控制空间（$d=2$）中，围绕中心 $\mu=(0,0)^T$ 仅有 2 条归档样本，且恰好共线于 $\Delta_2=\Delta_1$：$\Delta^{(1)}=(1,1)^T$ 对应 $J_1=2$，$\Delta^{(2)}=(-1,-1)^T$ 对应 $J_2=6$，权重 $\omega_1=\omega_2=1$。
   （a）验证在无岭正则（$\eta=0$）时局部加权线性最小二乘的正规矩阵奇异，并写出全部最优斜率解集；
   （b）加入岭惩罚 $\eta\Vert g\Vert_2^2$（取 $\eta=2$），求唯一代理梯度 $\hat g$，并证明 $\hat g$ 与未采样方向 $(1,-1)^T$ 正交，解释其在高维动作重定向中的数值意义。
3. **非光滑跳变的高斯平滑与错误代理梯度下的 MH 不变性**：考虑一维间断接触跳变代价 $J(u)=\mathbf 1_{\{u\lt 0\}}$（$u\lt 0$ 时取 $1$，$u\ge 0$ 时取 $0$）。
   （a）利用第 2.3 节 Proposition 1 的积分恒等式，求高斯平滑代价 $J_\sigma(\mu)$ 在 $\mu=0$ 处的一阶导数 $\nabla_\mu J_\sigma(0)$ 与二阶导数 $\nabla_\mu^2 J_\sigma(0)$；
   （b）若在某一固定 MALA 再生步中，归档拟合出的代理梯度符号完全相反（$\hat g\gt 0$），该步 Metropolis–Hastings 转移核是否仍以真实分布 $\pi_\lambda$ 为精确不变分布？会带来什么实际后果？

<details>
<summary>参考解答</summary>

1. 令 $a=e^{-2\lambda_1}\in(0,1]$。四粒子的未归一化权重为 $(a,a,1,1)$，总和为 $2(1+a)$，归一化权重为

   $$
   w=\left(\frac{a}{2(1+a)},\;\frac{a}{2(1+a)},\;\frac{1}{2(1+a)},\;\frac{1}{2(1+a)}\right).
   $$

   于是

   $$
   \sum_{i=1}^4 w_i^2=\frac{2a^2+2}{4(1+a)^2}=\frac{1+a^2}{2(1+a)^2},
   \qquad
   \mathrm{ESS}(\lambda_1)=\frac{2(1+a)^2}{1+a^2}.
   $$

   由 $\mathrm{ESS}(\lambda_1)=0.8\times 4=3.2=\frac{16}{5}$，化简得 $5(1+2a+a^2)=8(1+a^2)$，即 $3a^2-10a+3=(3a-1)(a-3)=0$。因 $a\le 1$，取 $a=1/3$，故最大退火步长为

   $$
   \lambda_1=\frac12\ln 3\approx 0.5493,
   $$

   对应的精确归一化权重为 $(1/8,\;1/8,\;3/8,\;3/8)$（核验：$(1/64+1/64+9/64+9/64)^{-1}=64/20=3.2$）。

2. （a）由 $\sum_j\omega_j=2$、$\sum_j\omega_j\Delta^{(j)}=(0,0)^T$、$\sum_j\omega_j J_j=8$，得 $\hat c=4$。样本协方差矩阵与右端向量分别为

   ```math
   G=\sum_{j=1}^2 \Delta^{(j)}(\Delta^{(j)})^T
   =\begin{bmatrix} 2 & 2 \\ 2 & 2 \end{bmatrix},
   \qquad
   b=\sum_{j=1}^2 (J_j-\hat c)\Delta^{(j)}
   =(-2)\begin{bmatrix} 1 \\ 1 \end{bmatrix}+2\begin{bmatrix} -1 \\ -1 \end{bmatrix}
   =\begin{bmatrix} -4 \\ -4 \end{bmatrix}.
   ```

   显然 $\det G=0$，方程 $Gg=b$ 退化为单一方程 $2(g_1+g_2)=-4$，无穷多解为 $g_1+g_2=-2$（沿零空间方向 $(1,-1)^T$ 可任意漂移）。

   （b）加入 $\eta=2$ 后求解 $(G+2I_2)g=b$：

   ```math
   \begin{bmatrix} 4 & 2 \\ 2 & 4 \end{bmatrix}
   \begin{bmatrix} g_1 \\ g_2 \end{bmatrix}
   =
   \begin{bmatrix} -4 \\ -4 \end{bmatrix}
   \quad\Longrightarrow\quad
   \hat g=\begin{bmatrix} -2/3 \\ -2/3 \end{bmatrix}.
   ```

   显然 $\hat g^T(1,-1)^T=0$，即代理梯度严格正交于未采样零空间。几何上，岭正则化在有样本覆盖的特征方向（特征值 $4$）仅施加温和收缩因子 $4/(4+2)=2/3$，而在缺乏样本约束的方向将梯度分量强制置零，避免 MALA 提议沿未探索的 DCT 坐标产生剧烈噪声漂移。

3. （a）记标准正态密度与分布函数为 $\phi,\Phi$。令 $\epsilon\sim\mathcal N(0,\sigma^2)$，由 Proposition 1 在 $\mu=0$ 处有

   ```math
   \begin{aligned}
   \nabla_\mu J_\sigma(0)
   &=\frac{1}{\sigma^2}\int_{-\infty}^{0}\epsilon\,\frac{1}{\sqrt{2\pi}\sigma}e^{-\epsilon^2/(2\sigma^2)}\,\mathrm d\epsilon
   =\frac{1}{\sqrt{2\pi}\sigma}\left[-e^{-\epsilon^2/(2\sigma^2)}\right]_{-\infty}^{0}
   =-\frac{1}{\sqrt{2\pi}\sigma}, \\
   \nabla_\mu^2 J_\sigma(0)
   &=\frac{1}{\sigma^2}\int_{-\infty}^{0}\left(\frac{\epsilon^2}{\sigma^2}-1\right)\frac{1}{\sqrt{2\pi}\sigma}e^{-\epsilon^2/(2\sigma^2)}\,\mathrm d\epsilon
   =\frac{1}{\sigma^2}\left(\frac12-\frac12\right)=0.
   \end{aligned}
   ```

   也可直接由 $J_\sigma(\mu)=\mathbb P(\mu+\epsilon\lt 0)=\Phi(-\mu/\sigma)$ 求导验证相同结果。尽管 $J(u)$ 在 $u=0$ 间断且在 $u\ne 0$ 处经典导数恒为零，高斯平滑仍给出跨跳变点的平滑负梯度 $-\frac{1}{\sqrt{2\pi}\sigma}$。

   （b）**是**。对任一固定提议密度 $q(\cdot\mid\cdot)\gt 0$，无论其中嵌入的代理梯度 $\hat g$ 符号是否正确，Metropolis–Hastings 转移核均满足细致平衡 $\pi_\lambda(z)q(z'\mid z)\alpha(z,z')=\min(\pi_\lambda(z)q(z'\mid z),\pi_\lambda(z')q(z\mid z'))$，从而严格保持真实目标分布 $\pi_\lambda$ 不变。实际后果是性能退化而非分布偏移：错误符号会使 MALA 提议向高代价区域漂移，导致真实物理仿真校验的接受率骤降、马尔可夫链停滞与样本混合效率恶化。

</details>

[上一篇 · 5.4 MimicNow](04-mimicnow-world-model-curricula.md) · [4.4 CQDC-Warp](../04-domain-b-closed-loop-rigid-body/04-cqdc-warp-differentiable-contact.md) · [6.6 研究假设与适用条件](../06-research-reports/06-research-questions.md) · [总目录](../README.md)
