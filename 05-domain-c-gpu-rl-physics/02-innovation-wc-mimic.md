# 5.2 原创 SOTA：WC-Mimic（BA-WarmStart + $O(W)$ LPT 持久工作窃取 Newton）

> **前置要求**：已掌握 [1.4 GPU 尾波效应与 LPT 调度](../01-foundations/04-gpu-architecture-and-roofline.md)、[1.6 桶装前缀和散射原语](../01-foundations/06-sparse-matrices-and-gpu-data-structures.md)、[1.9 强化学习 PPO 与 Decimation 子步机制](../01-foundations/09-rl-ppo-and-pd-control-basics.md) 与 [5.1 MuJoCo Warp 原始空间高斯-牛顿推导](01-mujoco-warp-and-instantmimic-explained.md)。
> **💡 零基础一句话看懂本篇两大招数**：① 每次强化学习刚换新动作（`Substep 0`）时，别盲目抄上一帧旧答案当起跑点，而是先比对新旧起点能量择优出发（`BA-WarmStart / Sub0-TriGuard`）；② 同时跑几千个机器人时，别按编号排队，而是花 3 微秒按“接触有多重 + 离收敛有多远”把最慢的世界排最前面先算、轻世界最后填缝（`WC-Newton`），算出的每一个浮点数与原版**一比特不差（`0.00e+00`）**，却能消灭 GPU 收尾空转！
> **查新去重结论**：2024–2026 文献检索确认，目前尚无任何 GPU RL 物理引擎揭示并修复 **MuJoCo Warp 缺失热启动代价守卫导致控制边界（Substep 0）退化 10.6%** 的问题（`BA-WarmStart`），也无任何多体物理求解器将 **$O(W)$ 零排序 4 桶 LPT 分桶派发 + 持久工作窃取 Newton 核（`WC-Newton`）** 引入 100% 比特精确的大规模 RL 仿真。

---

## 1. 深度画像与第一个反直觉教训：为什么绝不能暴力截断牛顿迭代？

我们在真实 Unitree G1（2048 并发环境，完整 CUDA Graph）上记录了全过程牛顿迭代次数 `solver_niter` 与约束行数 `nefc` 的真实统计分布：
- **牛顿迭代严重右偏长尾**（上限 `iterations = 10`）：
  $$\text{mean} = 3.04, \quad \mathbf{p_{50} = 3}, \quad p_{90} = 6, \quad \mathbf{p_{95} = 6}, \quad p_{99} = 8, \quad \text{max} = 10, \quad \text{达上限比例} = \mathbf{0.06\%}$$
- **约束缓冲区严重超配**：活跃 `nefc` 均值 `31.9`、最大值 `117` vs 默认 `njmax = 250`（**53.2% 始终为空**）；活跃接触数均值 `8.08` vs 默认 `nconmax = 35`（**75% 超配**）。

### 诚实的负向实验：暴力砍 `maxiter` 为什么惨败？
看到 `p95 = 6`，直觉很容易想把 `iterations` 截断到 `4`、`ls_iterations` 截断到 `6`。但真实端到端 PPO 消融实验给出严厉警告：
- **官方精确物理基线**（`it=10, ls=20`）：`201.6 kFPS`，早期 `best_mean_reward = 0.0096`；
- **启用 Blackwell `BF16` 策略 + 紧缩缓冲（`njmax=128, nconmax=16`）**：**`217.8 kFPS`（+8.0%，Humanoid `walk_pd` +12.1%）**，物理 100% 精确，省 49% 约束显存；
- **暴力截断牛顿（`it=4, ls=6`）**：奖励骤降至 **`0.0063`**（叠加极限配置更是暴跌至 **`0.0017`**！）——因为那 5% 需要 6–10 步迭代的瞬间，**恰恰是人形机器人足掌高速着地撞击与支撑腿切换的最关键动力学样本**！暴力截断注入的接触冲量噪声直接摧毁了 RL 信用分配！

**由此确立方向 C 的铁律：一切加速必须在 100% 保证牛顿求解收敛精度（零物理失真！）的前提下完成！**

---

## 2. 创新 C-1：从源码定位热启动退化机理，提出 `BA-WarmStart`

### 2.1 数学机理推导：控制边界（Substep 0）的力矩阶跃
回顾 [5.1 节](01-mujoco-warp-and-instantmimic-explained.md)：RL 策略每 `decimation = 4` 个物理子步切换一次动作 $\mathbf{a}_{t-1} \to \mathbf{a}_t$。
- **在 Substep 1, 2, 3（同一控制步内部）**：目标动作 $\mathbf{a}_t$ 保持恒定，关节状态平滑演化，前一子步的收敛加速度 $\mathbf{a}_{t-1}^*$ 极其贴近新解 $\mathbf{a}_t^*$，热启动效果极佳。
- **在 Substep 0（新 RL 动作生效瞬间！）**：PD 力矩发生不连续阶跃 $\Delta \boldsymbol{\tau} = K_p(\mathbf{a}_t - \mathbf{a}_{t-1})$，导致无约束平滑加速度瞬间跳变：
  $$\Delta \mathbf{a}_{\text{smooth}} = \mathbf{M}^{-1}\Delta \boldsymbol{\tau} = \mathbf{M}^{-1}K_p(\mathbf{a}_t - \mathbf{a}_{t-1})$$

回顾 MuJoCo 原始目标函数：
$$\Phi_t(\mathbf{a}) = \frac{1}{2}(\mathbf{a} - \mathbf{a}_{\text{smooth}, t})^\top \mathbf{M}(\mathbf{a} - \mathbf{a}_{\text{smooth}, t}) + \sum_i \psi_i\big(\mathbf{J}_i^\top \mathbf{a} - a_{\text{ref}, i}\big)$$

当 $\Delta \mathbf{a}_{\text{smooth}}$ 很大时，评估旧解 $\mathbf{a}_{\text{ws}} = \mathbf{a}_{t-1}^*$ 处的新目标值 $\Phi_t(\mathbf{a}_{\text{ws}})$：第一项惯性惩罚 $\frac{1}{2}\|\mathbf{a}_{t-1}^* - \mathbf{a}_{\text{smooth}, t}\|_{\mathbf{M}}^2$ 会因动作剧烈跳变而**暴涨**，完全可能远高于直接从新鲜无约束解冷启动的代价 $\Phi_t(\mathbf{a}_{\text{smooth}, t})$！

### 2.2 关键源码实锤与诚实的探索迭代
- **CPU 版经典 MuJoCo 的做法**：在启动牛顿迭代前，会计算原问题代价 $\Phi_t(\mathbf{a}_{\text{ws}})$ 与 $\Phi_t(\mathbf{a}_{\text{smooth}, t})$，仅当 $\Phi_t(\mathbf{a}_{\text{ws}}) < \Phi_t(\mathbf{a}_{\text{smooth}, t})$ 时才采纳热启动（**Cost Guard**）；
- **MuJoCo Warp 的源码实锤**：审计 `mujoco_warp._src.solver._solve_init_dof` 发现，为了省算力，GPU 版直接删掉了代价守卫——只要 `nefc > 0` 就**盲目拷贝 `qacc = qacc_warmstart`**！
- **探索过程中的诚实负向验证（`AD-WarmStart`）**：我们最初尝试前馈补偿 $\hat{\mathbf{a}}_{\text{ws}} = \mathbf{a}_{t-1}^* + \alpha_{\text{ff}}\Delta \mathbf{a}_{\text{smooth}}$，但在真实 Unitree G1 上实测反而使迭代微增（`3.58 → 3.62–3.72`）。**原因清晰**：① 在接触支撑腿自由度上，地面反作用力增量 $\mathbf{M}^{-1}\mathbf{J}^\top \Delta \boldsymbol{\lambda}$ 会部分抵消 $\Delta \mathbf{a}_{\text{smooth}}$，无守卫直接叠加会推错活跃接触集；② CUDA Graph 内部 episode 自动重置时 `prev_qacc_smooth` 残留旧轨迹历史尖峰。
- **反杀发现与 `BA-WarmStart`（Boundary-Aware Action-Jump Warm-Start）**：在对比消融中我们赫然发现——在探索工况下，**Substep 0 盲目热启动（`4.19` 步）竟然比彻底关闭热启动（`3.78` 步）慢了整整 10.6%！** 而在 Substeps 1–3，热启动（`3.36` 步）则大幅领先冷启动（`3.69` 步）！

据此，我们提出仅需 **1 个 $<2\;\mu\text{s}$、100% 兼容 CUDA Graph、零物理精度损失** 的极简 GPU 内核 **`BA-WarmStart`**：
- **极简零状态版（`Sub0-Cold / Sub1-3 Warm`）**：在 `Substep 0` 控制边界将活跃接触世界的初始猜测直接置为新鲜的 $\mathbf{a}_{\text{smooth}, t}$，在连续平滑的 `Substep 1–3` 完整保留时间热启动；
- **自适应跳变门控版（`Jump-Gated BA-WarmStart`）**：对每个世界 $w$ 计算跳变范数 $\Delta_w = \|\mathbf{a}_{\text{smooth}, t}^{(w)} - \mathbf{a}_{\text{smooth}, t-1}^{(w)}\|_2$（或动作空间跳变 $\|\mathbf{a}_t^{(w)} - \mathbf{a}_{t-1}^{(w)}\|_2$），当且仅当 $\Delta_w > \tau_{\text{jump}}$（发生大动作探索或 episode 自动重置！）时回退至 $\mathbf{a}_{\text{smooth}, t}^{(w)}$。

### 2.3 真实 Unitree G1（2048 envs, 完整 CUDA Graph）端到端实测

| 动作策略工况 | 热启动方案 | 全部迭代 | **Substep 0** | Sub1–3 | 端到端 Step (ms) | **吞吐 (kFPS)** | 相对标准版（全步 / Sub0） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **工况 A: 探索期** (`std=0.60, ρ=0.50`) | 1. Cold-Start (关闭热启动) | `3.71` | `3.78` | `3.69` | `9.038` | `226.6` | `+3.9%` / `-9.8%` |
| 工况 A | 2. MuJoCo Warp 标准盲目热启动 | `3.57` | **`4.19`（退化!）** | `3.36` | `9.167` | `223.4` | `+0.0%` / `+0.0%` |
| 工况 A | *(诚实负向)* Naive `AD-WarmStart` ($\alpha=0.5$) | `3.62` | `4.24` | `3.41` | `8.644` | `236.9` | `+1.1%` / `+1.0%` |
| **工况 A** | **3. Ours `BA-WarmStart` (Sub0-Cold/S1-3 Warm)** | **`3.45`** | **`3.74`** | **`3.36`** | **`8.611`** | **`237.8` (+6.4%!)** | **`-3.3%` / `-10.7%`** |
| **工况 A** | **5. Ours `BA-WarmStart` (Jump-Gate $\tau=30$)** | **`3.44`** | **`3.73`** | **`3.35`** | `9.092` | `225.3` | **`-3.5%` / `-10.9%`** |
| **工况 B: 平滑期** (`std=0.15, ρ=0.85`) | 2. MuJoCo Warp 标准盲目热启动 | `3.37` | `3.74` | `3.25` | `9.239` | `221.7` | `+0.0%` / `+0.0%` |
| **工况 B** | **3. Ours `BA-WarmStart` (Sub0-Cold/S1-3 Warm)** | `3.39` | `3.86` | `3.24` | **`8.848`** | **`231.5` (+4.4%!)** | `+0.6%` / `+3.1%` *(裁剪重置尾波)* |

---

## 3. 创新 C-2：$O(W)$ 4 桶 LPT 持久工作窃取 Newton（`WC-Newton`，100% 比特精确）

### 3.1 静态派发与无序窃取的双重失效机理
在 MuJoCo Warp / InstantMimic 的持久化牛顿核中，采用静态 **1 CTA (32 threads) = 1 World** 派发（$W = 2048$ 或 $4096$ 个 CTA，单卡 48 SM 并发容量约 $K_{\text{cta}} = 12 \times 48 = 576$ CTAs）：
- 单个世界的计算量正比于 $T_w \approx \text{iter}_w \cdot (c_1 \cdot \text{nefc}_w \cdot n_v^2 + c_2 n_v^3)$，其中 `nefc_w` 在牛顿求解开始前**早已精确已知**！
- **静态派发**：若最后 100 个世界里混入若干高接触慢尾世界，尾波阶段 90% 的 SM 干等这几个慢世界。
- **为什么“无序工作窃取”依然不行（实测 `0.96×–0.99×`）？**
  当 `work_cursor` 按原 ID 顺序吐出世界时，高 `nefc` 重世界依然会均匀散布到任务队列的最尾端！某个 SM 在队列只剩最后 10 个世界时不小心“窃取”到一个 20 步重世界，结果**照样拖死尾波**！

### 3.2 `WC-Newton` 算法设计：3 微秒 $O(W)$ 4 桶 LPT + 持久工作窃取
无需任何 $O(W\log W)$ GPU 排序！利用极轻的 **3 步 $O(W)$ 桶装排布（总耗时 $<3\;\mu\text{s}$，100% CUDA Graph 捕获）**：
1. **统计直方图（`bucket_bin_count`）**：按接触行数 `nefc[w]` 将全部 $W$ 个世界并行原子归入 4 个由重到轻的桶：
   - 桶 0：`nefc >= 80`（最重慢尾世界 $\to$ **第 1 波最先发射！**）
   - 桶 1：`48 <= nefc < 80`
   - 桶 2：`24 <= nefc < 48`
   - 桶 3：`nefc < 24`（极轻世界 $\to$ **最后用来填满全部 48 个 SM 的尾部空隙！**）
2. **4 元素前缀和 + 并行散射（`bucket_prefix_4` + `bucket_scatter_lpt`）**：一次性生成严格按重→轻排列的调度队列 `world_order[0..W-1]`；
3. **持久化工作窃取网格（`K_cta = 12 × SM_count = 576`）**：每个 CTA 不断循环执行：
   ```text
   while True:
       if lane == 0: slot = atomicAdd(work_cursor, 1); wid = world_order[slot] if slot < W else -1
       __syncthreads()
       if wid < 0: break
       solve_newton_exact_for_world(wid)   // 计算流程与原核一字不差，100% 比特精确！
   ```

**双重硬件加速机理**：
1. **消除尾波（Graham LPT 边界）**：最重世界全在第 1 波消化完毕，收尾阶段全都是 1–3 步极轻世界，48 个 SM 几乎在最后几微秒同时完工；
2. **波内负载同质化（Wave Homogeneity）**：同桶内世界具有相近的 `nefc` 循环长度，同一 SM 上常驻的 12 个 CTA 步调高度一致，大幅提高 Warp 调度效率与 L2 缓存局部性！

### 3.3 原生 Warp CUDA Graph 实测（`nv = 35`, `K_cta = 576`, 消费级 Blackwell GPU）

| 测试场景 | $W$ | 1. 静态 1-CTA/World (基线) | 2. 无序持久工作窃取 (消融) | **3. Ours: $O(W)$ 4 桶 LPT 持久工作窃取** | 加速比 | 物理精度差 `max\|Δqacc\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **真实 Unitree G1 实采分布** | 2,048 | `5.154 ms` | `5.191 ms` (0.99×) | **`4.087 ms`** | **1.26×** | **`0.00e+00`（比特精确）** |
| **真实 Unitree G1 缩放规模** | 4,096 | `8.713 ms` | `9.059 ms` (0.96×) | **`7.151 ms`** | **1.22×** | **`0.00e+00`（比特精确）** |
| **高多接触 RL**（5% 慢尾, `nefc=120, it=20`） | 2,048 | `15.456 ms` | `15.097 ms` (1.02×) | **`12.791 ms`** | **1.21×** | **`0.00e+00`（比特精确）** |
| **高多接触 RL 4096 环境**（5% 慢尾, `it=20`） | 4,096 | `19.173 ms` | `17.887 ms` (1.07×) | **`13.632 ms`** | **1.41×** | **`0.00e+00`（比特精确）** |
| *(诚实边界)* 极端集中慢尾（尾部 2% = 40 超重世界） | 2,048 | `16.253 ms` | `15.937 ms` (1.02×) | `15.926 ms` | **1.02×** | `0.00e+00` *(Amdahl 极限)* |

> **诚实边界剖析（Amdahl 单 CTA 延迟墙）**：
> 在最后一个极端压力场景中，40 个 25 步超重世界同时占满 48 个 SM 中的 40 个，总墙钟时间已经逼近**单个重世界在单个 32-lane Warp 上的串行求解下限**——此时任何跨世界调度都无法突破单世界延迟壁垒（必须引入跨多 CTA 协同求解单世界）。而在所有真实 Unitree G1 与多接触 RL 负载下，**$O(W)$ 4 桶 LPT `WC-Newton` 稳定交付 `1.21×–1.41×` 的 100% 比特精确加速**！

---

## 4. 阶段三实机引擎延伸：`8-Bucket (nefc+grad_dot) LPT`、`Sub0-TriGuard` 与 11 项真实 PPO 任务
在实机 `InstantMimic` 生产级 PPO 管线中，我们将上述方法进一步升级为 **`WC-Newton v2`（8 桶 `nefc+grad_dot` 联合评分，同时兼容 `block_dim=32` 单 Warp 与 `block_dim=64` 双 Warp）** 与 **`Sub0-TriGuard`（三候选原始代价支配择优）**，横跨 **4 类机器人形态 × 11 项真实 RL/特技任务**：
- 跨 **Unitree G1 (`32`)**、**Isaac-Ant (`32`)**、**SNU 284-Muscle (`64` 双 Warp)** 全部实现 **`max|Δqacc| = 0.00e+00`** 100% IEEE-754 位精确；
- **真实端到端 PPO 训练**：Unitree G1 `side_kick` 提速 **`1.16×`**（`225.0 → 261.9 kFPS`），`Isaac-Ant-Direct-v0` 稳态提速 **`1.31×`** 突破 **`1.10M FPS`**，SNU 284 肌肉后空翻提速 **`1.05×`**，轻接触 1-iter 任务严格保持 `1.00×–1.01×` 零回归。

完整证明、自适应部署律与 11 项任务总表见 [阶段三 33 数据集实机 SOTA 报告](../06-research-reports/04-phase3-live-engine-33-dataset-sota.md)。

---

> **进入第六模块（完整研究与实证总报告归档）**：
> - [6.1 前沿论文全景深度调研报告](../06-research-reports/01-frontier-papers-survey.md)
> - [6.2 阶段一：前沿优化思路与基准实证报告](../06-research-reports/02-phase1-bottleneck-experiments.md)
> - [6.3 阶段二：三大方向原创 SOTA 创新研究总报告](../06-research-reports/03-phase2-three-sota-innovations.md)
> - [6.4 阶段三：跨 33 数据集实机引擎 SOTA 突破总报告](../06-research-reports/04-phase3-live-engine-33-dataset-sota.md)
