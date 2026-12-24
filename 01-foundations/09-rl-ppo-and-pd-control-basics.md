# 1.9 物理强化学习与机器人控制入门：MDP、GAE、PPO 裁剪、隐式 PD 控制与 Decimation

> **阅读目标**：如果此前只了解图形学/力学而不熟悉强化学习（RL），读到方向 C（`MuJoCo Warp / InstantMimic / WC-Mimic`）时的 `PPO`、`GAE`、`PD 控制器`、`Decimation = 4`、`Substep 0 动作跳变` 可能会一头雾水。本篇从零打通**人工智能策略训练**与**底层物理引擎**之间的接口，并用具体公式和手算例子讲清：为什么 RL 要把几千个机器人塞进同一张 GPU 并行跑？隐式 PD 控制为什么绝不爆炸？以及为什么 `decimation = 4` 会直接制造出 `BA-WarmStart / Sub0-TriGuard` 的核心优化机会！

---

## 1. 强化学习（RL）与 GPU 物理引擎的闭环全貌

传统机器人控制靠工程师手写几百行 `if-else` 平衡公式；**强化学习（Reinforcement Learning）** 让机器人通过数百万甚至数亿次“试错摔倒 $\to$ 拿奖励/扣分 $\to$ 更新神经网络”自己学会走路、后空翻、侧踢！

```mermaid
flowchart LR
    ENV["GPU 物理引擎 (并行 2,048 ~ 4,096 个世界)<br/>输出当前状态 s_t (关节角/角速度/朝向) 与奖励 r_t"] -->|"观测 s_t"| POL["策略神经网络 π_θ(a|s)<br/>(Actor MLP, 消费级 GPU 毫秒级推理)"]
    POL -->|"输出目标关节角动作 a_t (每 50 Hz 发 1 次)"| PD["PD 关节控制器 + Decimation=4<br/>将 1 个 RL 动作转成连续 4 个 200 Hz 物理子步力矩"]
    PD --> ENV
    ENV -->|"攒满 T 步轨迹 (Rollout Buffer)"| PPO["PPO 策略梯度更新<br/>用 GAE 评估动作好坏，梯度上升更新权重 θ"]
    PPO -.->|"更新权重 θ"| POL
```

**为什么要把物理引擎搬到 GPU 上同时跑 4,096 个机器人？**
- 学会一个拟人侧踢或后空翻往往需要 **1,000 万 – 10 亿帧** 交互经验；
- 如果用 CPU 单核跑 1,000 FPS，1 亿帧要跑 **28 小时**；
- 在 GPU 上同时跑 4,096 个环境（如 `InstantMimic` + 我们的 `WC-Mimic`），吞吐高达 **`260,000 – 1,100,000 FPS`**——**几分钟就能练完！** 而且观测、奖励、神经网络全部留在同一块显存里，零 CPU-GPU 数据拷贝！

---

## 2. 马尔可夫决策过程（MDP）、价值函数与广义优势估计（GAE）

把机器人交互抽象成一个**马尔可夫决策过程（Markov Decision Process, MDP）** 五元组 $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$：
- **状态 $s_t \in \mathcal{S}$**：机器人当前身体高度、朝向四元数、各关节角度 $q$ 和速度 $\dot{q}$、参考动作目标；
- **动作 $a_t \in \mathcal{A}$**：策略网络输出的一组连续数字（通常是各关节的目标角度偏移量）；
- **状态转移 $P(s_{t+1} | s_t, a_t)$**：**这就是物理引擎干的事！** 给定当前状态和动作，算出下一帧状态；
- **奖励 $r_t = R(s_t, a_t) \in \mathbb{R}$**：标量打分（例如动作贴合参考轨迹给正分、能耗太大扣小分、摔倒立即终止回合）；
- **折扣因子 $\gamma \in (0, 1)$**（典型取 `0.99`）：今天的 1 分比 100 步后的 1 分更值钱，定义从时刻 $t$ 开始的**折扣累积回报**：
  $$G_t := r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots = \sum_{k=0}^{\infty} \gamma^k r_{t+k}$$

### 2.1 价值函数 $V(s)$ 与优势函数 $A(s, a)$ 的直觉
如果直接拿总分 $G_t$ 来奖惩动作，会有个大问题：哪怕机器人这一步瞎踢了一脚，只要之前站得稳，总分还是正的，神经网络就会误以为“刚才瞎踢是好动作”！
为此引入 **Actor-Critic（演员-评论家）** 架构：
- **状态价值函数（Critic）** $V_\phi(s_t) \approx \mathbb{E}[G_t \mid s_t]$：站在状态 $s_t$ 时的**平均预期得分（及格线）**；
- **优势函数（Advantage）** $A_t$：实际选的动作 $a_t$ **比平均水平高出多少分**！
  - $A_t > 0$：这一步出奇地好 $\implies$ 提高选中动作 $a_t$ 的概率！
  - $A_t < 0$：这一步拉胯了 $\implies$ 压低选中动作 $a_t$ 的概率！

### 2.2 广义优势估计（GAE, Schulman et al. 2016）推导
如何准确估算 $A_t$？定义单步**时序差分残差（TD Error）**：

$$\delta_t := r_t + \gamma V(s_{t+1}) - V(s_t)$$

- 只用 1 步 $\delta_t$ 估计 $A_t$：方差极低，但如果评论家 $V$ 还不准，偏差（Bias）很大；
- 用整条轨迹的 Monte-Carlo 回报 $G_t - V(s_t) = \sum_{l=0}^\infty \gamma^l \delta_{t+l}$：无偏，但几百步累积噪声导致方差极大！

**GAE($\lambda$) 的优雅折中**：用衰减权重 $\lambda \in [0, 1]$（典型取 `0.95`）对未来所有步的 TD 残差做指数加权平均：

$$\hat{A}_t^{\text{GAE}} := \sum_{l=0}^{T-t-1} (\gamma \lambda)^l \delta_{t+l}$$

只需从轨迹末尾倒着扫一遍（$O(T)$ 一行递推）：
$$\hat{A}_t = \delta_t + (\gamma\lambda)\hat{A}_{t+1}$$
就能极低方差、极低偏差地给每一个动作打分！

---

## 3. PPO 裁剪目标函数（Proximal Policy Optimization）直觉拆解

拿到一批轨迹的优势 $\hat{A}_t$ 后，怎么更新策略网络 $\pi_\theta(a_t | s_t)$？
定义新旧策略对同一动作的概率比值（**重要性采样比率**）：

$$r_t(\theta) := \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$

- 刚更新前 $\theta = \theta_{\text{old}}$，所以 $r_t = 1$；
- 朴素策略梯度直接最大化 $r_t(\theta)\hat{A}_t$：但如果学习率稍大，单次更新可能把策略权重拉飞（$r_t$ 飙到 50），机器人瞬间忘记怎么走路，再也爬不起来！

**PPO（Schulman et al. 2017）的天才一剪刀**：把比率 $r_t(\theta)$ 强行截断在 $[1-\epsilon,\; 1+\epsilon]$（典型 $\epsilon = 0.2$，即单步概率变化不超过 $\pm 20\%$）内，并取悲观下界：

$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\Big(r_t(\theta)\hat{A}_t,\;\; \operatorname{clip}\big(r_t(\theta),\; 1-\epsilon,\; 1+\epsilon\big)\hat{A}_t\Big) \right]$$

#### 🧮 手算两种情况（立刻看懂 `min` 和 `clip` 的配合！）
取 $\epsilon = 0.2$（裁剪区间 $[0.8,\; 1.2]$）：
1. **好动作（$\hat{A}_t = +2.0 > 0$）**：我们想增大 $r_t$（提高该动作概率）。
   - 当 $r_t = 1.1$（还在安全区内）：$\min(2.2,\; 2.2) = 2.2$，梯度正常鼓励增大 $r_t$；
   - 当 $r_t = 1.5$（冲太猛了！）：$\operatorname{clip}(1.5)=1.2$，$\min(3.0,\; 2.4) = \mathbf{2.4}$（变成常数平台，梯度为 0！）——**强行刹车，防止更新过头！**
2. **坏动作（$\hat{A}_t = -2.0 < 0$）**：我们想减小 $r_t$（降低该动作概率）。
   - 当 $r_t = 0.9$：$\min(-1.8,\; -1.8) = -1.8$，梯度正常鼓励压低 $r_t$；
   - 当 $r_t = 0.5$（压太狠了！）：$\operatorname{clip}(0.5)=0.8$，$\min(-1.0,\; -1.6) = \mathbf{-1.6}$（平台截断，梯度为 0！）——**同样安全刹车！**

> **为什么物理仿真精度直接影响 PPO 奖励？（回顾方向 C 的惨痛教训！）**
> 在我们的方向 C 实验中，暴力把 MuJoCo 牛顿迭代从 10 步截断到 4 步后，虽然速度变快了，但 PPO 奖励从 `0.0096` 暴跌到 `0.0017`！原因在于：接触求解不收敛时，物理状态转移 $P(s_{t+1}|s_t, a_t)$ 在脚着地瞬间注入了剧烈的虚假弹跳噪声，导致 Critic 算出的 $\delta_t$ 与 $\hat{A}_t$ 满是错乱信号，PPO 彻底学歪！**因此 RL 物理引擎加速必须坚守“零物理精度退化”的底线！**

---

## 4. PD 关节控制器：为什么显式 PD 易炸、而隐式 PD 无条件稳定？

在像 Unitree G1 这样的双足机器人中，神经网络通常不直接输出电机力矩（太难学稳），而是输出**目标关节角度 $q_{\text{target}}$**，由底层高频 **PD 控制器（Proportional-Derivative Control，本质是一根虚拟弹簧 + 阻尼器！）** 转换成电机力矩：

$$\tau = \underbrace{K_p (q_{\text{target}} - q)}_{\text{比例项：偏离目标越远，拉回越猛}} - \underbrace{K_d \dot{q}}_{\text{微分项：速度越快，刹车阻尼越大}}$$

### 🧮 1D 单关节手算对比：显式 PD 爆炸 vs 隐式 PD 稳如泰山！
设单关节转动惯量 $m = 1$、高刚度舵机 $K_p = 400$、阻尼 $K_d = 40$、时间步 $h = 0.05\text{ s}$，初始 $q_0 = 0,\; \dot{q}_0 = 0$，突然下达目标 $q_{\text{target}} = 1.0$：

1. **显式 PD（用旧状态算力矩）**：
   $$\tau_0 = 400(1 - 0) - 40(0) = 400 \implies \dot{q}_1 = 0 + 0.05 \times 400 = 20,\quad q_1 = 0 + 0.05 \times 20 = 1.0$$
   看起来刚好到 1.0？看下一步！
   $$\tau_1 = 400(1 - 1) - 40(20) = \mathbf{-800} \implies \dot{q}_2 = 20 + 0.05(-800) = \mathbf{-20},\quad q_2 = 1.0 + 0.05(-20) = \mathbf{0.0}$$
   关节在 $0$ 和 $1$ 之间以 $\pm 20\text{ rad/s}$ 剧烈高频狂震，只要 $K_d$ 再大一点（如 $K_d = 50$）直接指数炸飞！

2. **隐式 PD（MuJoCo / Isaac / Kamino 的标准做法）**：
   用力矩表达式里的**下一瞬间未知位置和速度** $q_{n+1} = q_n + h\dot{q}_{n+1}$ 与 $\dot{q}_{n+1}$ 写方程：
   $$m\frac{\dot{q}_{n+1} - \dot{q}_n}{h} = K_p\big(q_{\text{target}} - (q_n + h\dot{q}_{n+1})\big) - K_d \dot{q}_{n+1}$$
   把所有含未知数 $\dot{q}_{n+1}$ 的项全部移到方程左侧！

   $$\underbrace{\big(m + h K_d + h^2 K_p\big)}_{\text{等效隐式质量 } \tilde{m}} \dot{q}_{n+1} = m\dot{q}_n + h K_p(q_{\text{target}} - q_n)$$

   代入同一组数字算一遍：$\tilde{m} = 1 + 0.05(40) + 0.05^2(400) = 1 + 2 + 1 = \mathbf{4.0}$！
   $$\dot{q}_1 = \frac{0 + 0.05 \times 400 \times 1}{4.0} = \mathbf{5.0}, \qquad q_1 = 0.05 \times 5.0 = \mathbf{0.25}$$
   一步平稳逼近目标，**绝不超调、绝不爆炸**！
   > **核心洞见**：隐式 PD 在多体动力学方程里只是往质量矩阵对角线 $\mathbf{M}$ 上优雅地加上了 $+h\mathbf{K}_d + h^2\mathbf{K}_p$（MuJoCo 中的 `armature + implicit damping/stiffness`），既保持 SPD 又无条件稳定！

---

## 5. Decimation（控制分频）与 `Substep 0` 动作跳变之谜

最后，用一张时间轴彻底打通方向 C 原创算法 **`BA-WarmStart` / `Sub0-TriGuard`** 的物理起源！

在机器人强化学习中，神经网络策略通常运行在 **50 Hz**（每 `20 ms` 思考决策一次新目标动作 $\mathbf{a}_t$），但刚体接触物理引擎需要运行在 **200 Hz**（每 `5 ms` 积分一次）才不会穿透或失稳。因此每次 RL 调用 `env.step(action)`，物理引擎内部会固定连续执行 **`decimation = 4` 个子步（Substep 0, 1, 2, 3）**：

```mermaid
flowchart LR
    A0["旧策略动作 a_{t-1} (Sub 3 收尾)<br/>已收敛加速度 qacc_{t-1}^*"] -->|"新 RL 动作 a_t 突然下达!<br/>PD 力矩发生不连续阶跃 Δτ = K_p(a_t - a_{t-1})!"| S0["Substep 0 (控制边界!)<br/>平滑加速度 qacc_smooth 剧烈跳变<br/>盲目热启动 qacc_{t-1}^* 反而更差 (+10.6% 迭代!)"]
    S0 -->|"动作 a_t 保持恒定"| S1["Substep 1 (连续平滑)<br/>热启动极其准确!"]
    S1 -->|"动作 a_t 保持恒定"| S2["Substep 2 (连续平滑)<br/>热启动极其准确!"]
    S2 -->|"动作 a_t 保持恒定"| S3["Substep 3 (连续平滑)<br/>热启动极其准确!"]
```

**一眼看穿 MuJoCo Warp 源码里的性能暗坑**：
- 在 `Substep 1, 2, 3`，外部控制目标 $\mathbf{a}_t$ 纹丝不动，物理轨迹极其光滑，拿上一步解 `qacc_warmstart` 当牛顿法初值能省掉大量迭代；
- 唯独在 **`Substep 0`**，因为 RL 探索策略刚刚注入了全新随机动作（或者某环境刚好摔倒重置！），力矩发生突变，旧解 `qacc_warmstart` 对应的原始能量代价 $\Phi(\mathbf{a}_{\text{ws}})$ 常常**远高于**从零接触力平滑解 $\mathbf{a}_{\text{smooth}}$ 出发的代价！
- 而我们提出的 **`Sub0-TriGuard`（三候选原始代价精确择优）** 正是在 `Substep 0` 以 $<2\;\mu\text{s}$ 精确比较“旧热启动 / 新冷启动 / 重置清零”的真实目标能量，只选最优起跑点，**数学上严格保证初值永不退化**！

---

## ✅ 本章自检清单
1. 请结合 `min` 与 `clip` 说明：在 PPO 目标函数中，当优势 $\hat{A}_t > 0$ 且概率比 $r_t(\theta)$ 已经超过 $1+\epsilon$ 时，梯度会变成什么？为什么这样能防止训练崩盘？
2. 隐式 PD 控制器是如何把高刚度弹簧 $K_p$ 和强阻尼 $K_d$ 合并到等效质量矩阵 $\tilde{\mathbf{M}} = \mathbf{M} + h\mathbf{K}_d + h^2\mathbf{K}_p$ 里实现无条件稳定的？
3. 为什么在 `decimation = 4` 的 RL 训练中，热启动在 `Substep 1, 2, 3` 表现极佳，却唯独在 `Substep 0` 常常比冷启动还慢？

> **地基模块全部通关！进入第二模块核心求解器**：[2.1 共轭梯度 PCG、Lanczos 三对角化与谱消元](../02-core-solvers/01-pcg-lanczos-and-deflation.md)
