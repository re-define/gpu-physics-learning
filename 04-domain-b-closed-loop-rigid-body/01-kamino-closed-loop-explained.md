# 4.1 Kamino 闭环多刚体动力学与大规模并行架构解析

> **前置要求**：已掌握 [1.3 最大坐标 vs 约简坐标](../01-foundations/03-computational-mechanics-basics.md)、[1.4 GPU 架构与 CUDA Graph](../01-foundations/04-gpu-architecture-and-roofline.md)、[1.5 三维刚体运动学与雅可比](../01-foundations/05-3d-rotations-rigid-body-and-jacobians.md) 及 [2.3 摩擦接触 NCP 与 PADMM](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md)。
> **💡 零基础一句话直觉**：普通机器人像一棵树（躯干分出四肢，互不打结），所以约简坐标很快；但精密仿生腿/并联机械臂里有大量“首尾相连的闭合铁环（闭环连杆）”，`Kamino` 让每个零件各自拥有 6 自由度、把所有关节一视同仁写成代数约束，再在 GPU 上同时精确求解上千个闭环机器人的硬接触！
> **阅读目标**：深入理解 **Kamino（Tsounis et al., 2026，Disney Research & NVIDIA，集成于开源 Newton 引擎）** 如何将含几十个闭环运动链的复杂机器人搬上 GPU 实现数千异构世界并行，并剖析实测的 9 种 Newton 求解器“速度 × 精度”帕累托前沿。

---

## 1. 为什么含“闭环运动链”的机器人难倒了几乎所有主流 RL 引擎？

在传统人形或四足机器人仿真中，身体结构大多被建模成一棵无环的**运动学树（Kinematic Tree）**（例如躯干 → 大腿 → 小腿 → 足端）。约简坐标算法（如 Featherstone ABA / CRBA）只需沿着树从叶到根扫描两遍就能以 $O(n)$ 复杂度精确算出广义惯量与动力学。

但现实中的高精密工程机器人大量使用**闭环连杆（Closed Kinematic Loops）**：
- **串并联混合腿部传动**（如双足机器人 **DR Legs**：两条腿共包含 **6 个嵌套四连杆闭环**，12 个驱动关节 + 24 个被动连杆关节，把沉重电机移至髋部以减小腿部转动惯量）；
- **复杂仿生人偶与并联机械臂**（如含 **45 个独立闭环**、151 个刚体、955 维约束方程的 **Iron Man** 机电人偶）。

当树状引擎（MuJoCo / PhysX）硬要仿真闭环时，只能人为“剪断”连杆，再把断口写成一条软等式约束：
- 破坏对称性（同一闭环上的关节被分成“树内绝对硬关节”和“断口软约束”）；
- 极易出现**过约束（Over-constrained）奇异矩阵**与闭环脱臼漂移（Loop Drift）。

---

## 2. Kamino 的核心数学框架

### 2.1 最大坐标与 Moreau-Jean 中点时间离散
Kamino 放弃树状假设，采用**最大坐标（Maximal Coordinates）**：每个刚体独立持有 $SE(3)$ 位姿 $\mathbf{q}_i = (\mathbf{r}_i, \mathfrak{q}_i) \in \mathbb{R}^3 \times S^3$ 与 6D 空间旋量速度 $\mathbf{u}_i = (\mathbf{v}_i, \boldsymbol{\omega}_i)$，质量矩阵恒为 $6\times 6$ 块对角矩阵 $\mathbf{M} = \operatorname{diag}(\mathbf{M}_1, \dots, \mathbf{M}_{n_b})$。

为抑制长时程仿真中的闭环几何漂移，Kamino 在半隐式欧拉之外支持二阶精度更高的 **Moreau-Jean 中点格式**：
1. **半步位姿外推**（姿态四元数沿 $SO(3)$ 李群指数映射更新）：
   $$\mathbf{q}^{n + \frac{1}{2}} = \mathbf{q}^n \oplus \frac{\Delta t}{2}\mathbf{u}^n$$
2. **在中点构型 $\mathbf{q}^{n+\frac{1}{2}}$ 处评估**所有双边闭环约束雅可比 $\mathbf{J}_b$、碰撞检测与接触雅可比 $\mathbf{J}_c$，加入 **Baumgarte 位置稳定化偏置** $\mathbf{v}_b^* = -\frac{\beta}{\Delta t}\mathbf{f}(\mathbf{q}^{n+\frac{1}{2}})$（自动把微小的闭环位置误差拉回零！）；
3. **求解速度级 KKT / 对偶 Delassus NCP 系统**得到新速度 $\mathbf{u}^{n+1}$ 与约束冲量 $\boldsymbol{\lambda}$；
4. **后半步位姿推进**：
   $$\mathbf{q}^{n+1} = \mathbf{q}^{n + \frac{1}{2}} \oplus \frac{\Delta t}{2}\mathbf{u}^{n+1}$$

### 2.2 隐式 PD 驱动与转子折算惯量（Armature）的代数吸收
高增益 PD 控制器 $\tau = K_p(q_{\text{des}} - q) - K_d \dot{q}$ 若用显式力施加，时间步长稍大就会数值震荡。Kamino 将驱动关节的隐式 PD 阻尼与电机转子折算惯量直接吸收到约束系统方程中！

对驱动关节约束行 $j$，隐式力矩为 $\tau_j^{n+1} = K_p(q_{\text{des}} - q_j^n - \Delta t\,u_j^{n+1}) - K_d u_j^{n+1}$。令 $\lambda_j = \Delta t\,\tau_j^{n+1}$ 为约束冲量，整理得：

$$\underbrace{(\Delta t\,K_p + K_d)^{-1} \cdot \frac{1}{\Delta t}}_{R_{jj} \text{（等效合规矩阵对角元！）}} \lambda_j + u_j^{n+1} = \frac{K_p(q_{\text{des}} - q_j^n)}{\Delta t\,K_p + K_d}$$

**神奇的结果**：高增益隐式 PD 控制器直接化作 Delassus 矩阵 $\mathbf{D} = \mathbf{J}\mathbf{M}^{-1}\mathbf{J}^\top + \mathbf{R}$ 对角线上的一个正合规项 $R_{jj} > 0$——**无条件稳定且无需修改求解器主循环**！

---

## 3. Kamino 的 GPU 大规模并行工程：300 约束维相变与异构世界

回顾 [2.3 节](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md)，Kamino 在每时间步利用 **Proximal-ADMM（PADMM）** 求解对偶 Delassus NCP，核心瓶颈在于每次迭代的线性方程：

$$\big(\mathbf{D} + (\eta + \rho)\mathbf{I}\big)\mathbf{x}^{k+1} = \mathbf{r}^k$$

Kamino 依据约束总维数 $n_c^{\text{tot}}$ 发现了精准的**硬件相变分界线（约 300 约束方程）**：

| 规模区间 | 代表机器人 | Kamino 线性求解策略 | 内存复杂度 | 关键 GPU 优化 |
| :--- | :--- | :--- | :---: | :--- |
| **中小型 ($< 300$ 约束)** | BDX (84), Olaf (168), **DR Legs (192–252)** | 显式组装 $\mathbf{D}_{\eta,\rho}$ + **每步 1 次 Block-Cholesky ($LL^\top$)** | $O(n^2)$ | 稀疏 BSR 雅可比加速组装；ADMM 内循环仅做极轻量前代/回代 |
| **超大型 ($> 300$ 约束)** | **Iron Man (45 闭环, 955 约束)** | **Matrix-Free 共轭残差法（CR）**（绝不显式构造 $\mathbf{D}$！） | **$O(n)$** | 链式执行 $\mathbf{J}(\mathbf{M}^{-1}(\mathbf{J}^\top \mathbf{v}))$；**预烘焙雅可比**合并 $\mathbf{P},\mathbf{M}^{-1}$；热启动 + **固定 9 步 CR** 保证确定性时序以启用 CUDA Graph！ |

此外，Kamino 在 NVIDIA Warp 上实现了两项极佳的系统特性：
1. **原生异构世界（Heterogeneous Worlds）**：允许同一个 GPU 批次里同时仿真不同连杆尺寸甚至不同拓扑的机器人，按所有世界维度之和紧凑分配数组（记录 `block_offset` 与 `block_size`），用 2D 网格 `(num_worlds, max_dim)` + SoA 布局保证合并访存；
2. **整循环 CUDA Graph（`wp.capture_while`）**：将含收敛早停的整个 PADMM 循环录成单一 CUDA Graph，消除 Python/CUDA 逐迭代启动延迟。

---

## 4. 真实闭环实测：Newton 1.10 全套求解器“速度 × 精度”帕累托前沿

Newton 1.10 中除了原论文 `PADMM`，还引入了 `SCC-PGS`、`SCC-APGD` 和实验性分裂求解器 `LOX`（`Nesterov` / `Anderson(1)`）。我们在真实 **DR Legs（6 嵌套闭环，256 并行活跃多接触世界）** 上完整测出了它们的帕累托前沿：

| 求解器配置 | 吞吐 (sps) | 步耗 (ms) | 迭代 (均值/P99) | 对偶残差 `r_dual` | **闭环漂移 (mm)** | 穿透 (mm) | 帕累托定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `PADMM`（默认热启） | `8,314` | `30.79` | `19.3 / 20` | **`3.64e-06`** | **`0.011`** | `0.008` | 精度最高，但吞吐最低 |
| `SCC-PGS`（激进 RL 档, 12 sweeps） | **`108,400`** | **`2.36`** | `12.0 / 12` | `1.29e-03` | `0.061` | `0.002` | 极速端（13× 快），但闭环漂移大 5.5× |
| `SCC-PGS`（精细档, 96 sweeps） | `81,595` | `3.14` | `96.0 / 96` | `1.30e-03` | `0.059` | `0.000` | 对偶残差依然卡死在 `1.3e-3` |
| `SCC-APGD`（1/10 次 De Saxcé） | `1.5k–10.3k` | `25–168` | `64 / 341` | `1.3e-3–2.3e-3` | `0.06` | `0.002–0.73` | **被全面帕累托支配** |
| **`LOX-Nesterov`** | **`56,765`** | **`4.51`** | `16.0 / 16` | `4.78e-05` | **`0.027`** | `0.026` | 现有最优折中点（较 PADMM 快 6.8×） |
| `LOX-Anderson(1)` | `50,930` | `5.03` | `16.0 / 16` | `4.69e-05` | **`0.186`（恶化 6.9×!）** | `0.028` | **反常退化**：rank-1 割线破坏闭环精度 |

**留给我们的 SOTA 机会呼之欲出**：
- 能否造出一个新求解器，**速度追平甚至超越 `LOX`/`PADMM` 数倍，同时精度碾压 `SCC-PGS` 两个数量级、并在 1000:1 极端质量比下打破 FP32 数值墙**？
- 答案将在下一篇 [4.2 原创 SOTA：Warp-Parallel SRA-MP-NCP](02-innovation-sra-mp-ncp.md) 彻底揭晓！
