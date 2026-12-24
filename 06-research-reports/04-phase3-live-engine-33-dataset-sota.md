# 阶段三：三大方向跨 33 个真实数据集实机引擎 SOTA 突破与数学推导总报告

> **阅读定位**：在 [阶段二报告](03-phase2-three-sota-innovations.md) 验证三大原创算法原型的基础上，本阶段将全部算法**直接嵌入三套真实的开源生产级 GPU 物理引擎源码**（编译后的 C++/CUDA `Stiff-GIPC`、实时运行的 `Newton 1.10 / Kamino`、实时运行的 `InstantMimic / MuJoCo Warp` 端到端 PPO 强化学习管线），并将验证规模扩展至 **33 个跨引擎、跨拓扑、跨尺度的真实数据集**。
> **基准硬件特征**：单卡消费级 Blackwell 架构 GPU（`sm_120`, 48 SMs, 48 MB L2 Cache, 12 GB GDDR7, 672 GB/s 带宽, FP32:FP64 算力比 64:1），所有测试严格串行独立计时并同时校验物理精度。

---

## 0. 跨 33 数据集全景成果图

```mermaid
flowchart TD
    subgraph A["方向 A: Stiff-GIPC / IPC (13 数据集 — 100% 胜出)"]
        A1["6/6 官方 C++/CUDA SIGGRAPH'25 场景<br/>Zero-Sync Atomic Ping-Pong + Device-Freeze<br/>PCG 几何均值 1.32× (最高 1.73×) | 整帧 1.18× (最高 1.46×)"]
        A2["7/7 原生 GPU 异形几何 (18K~98K DOFs, 10^5~10^7)<br/>Exact-SPD FP64 Zero-Sync Cheb(2)/1-Sweep V-Cycle<br/>几何均值 7.92× vs 同步MAS | 1.49× vs 零同步MAS"]
    end
    subgraph B["方向 B: Newton 1.10 Kamino (9 款真实机制 — 100% 验收)"]
        B1["极限闭环: DR_LEGS (6闭环) & Earworm (>100闭环/世界!)<br/>Sparse P-BIR(3) 闭环漂移暴降 7.31×~15×<br/>DR_LEGS 1024w: 144.0k sps (7.00× PADMM, 漂移严于 PADMM 2-3×)"]
        B2["跨拓扑泛化: ANYmal D / TestMech / 异构批次 / 4组基础机构<br/>双边残差 r_b 压缩 3.0×~36.8×<br/>ANYmal D 1024w 4.05ms (PADMM 17.1GB OOM!)"]
    end
    subgraph C["方向 C: InstantMimic / MuJoCo Warp (11 任务 × 4 机器人)"]
        C1["3 机器人形态 × 2 块宽 (block_dim=32 & 64 双 Warp)<br/>冻结输入 100% IEEE-754 位精确 max|Δqacc| = 0.00e+00"]
        C2["重接触/高迭代任务显著提速:<br/>G1 PPO 1.16× (262 kFPS) | Ant PPO 1.31× (1.10M FPS!)<br/>SNU 284肌肉后空翻 1.05× | 轻接触 1-iter 任务零回归"]
    end
```

---

## 1. 方向 A 实机突破：C++/CUDA `Stiff-GIPC` 零同步原子乒乓 PCG 与 7 种异形几何精确 V-Cycle

### 1.1 问题根因与算法机理：为什么原版 `Stiff-GIPC` 会被 8 字节拷贝卡死？
在 [1.4 节](../01-foundations/04-gpu-architecture-and-roofline.md) 中我们指出，每步 PCG 执行 2 次 `cudaMemcpyDeviceToHost`（仅回传 2 个 `double` 标量检查收敛与算 $\alpha_k, \beta_k$），会强迫 CPU 停等 GPU 整条命令流水线彻底排空。

我们在真实编译的 C++/CUDA `Stiff-GIPC` 线性求解器中实现两套零同步加速内核：
1. **单核原子乒乓归约（`Zero-Sync Atomic Ping-Pong`, Mode 1, `B = 4/8/16`）**：
   - 预分配双槽设备端标量缓冲 `slot[0]` / `slot[1]`；
   - 每个 PCG 步内，所有标量 $\alpha_k = \gamma_k / \delta_k$、$\beta_k = \gamma_{k+1} / \gamma_k$ 全部在设备端由单线程微核原地计算，并通过两级 Warp+CTA 规约配合单次全局 `atomicAdd` 累加至下一槽位，同时顺手清零上一槽位（**Ping-Pong 消除清零内核！**）；
   - **批量主机检查（Batch Check）**：连续盲跑 $B \in \{4, 8, 16\}$ 步完全不通知 CPU，仅每 $B$ 步做 1 次异步残差检查，主机同步频率直降 **$2B\times$（8–32 倍！）**。
2. **设备端早停冻结（`Device-Freeze`, Mode 2）**：
   - 在每步设备端标量微核中直接判定 `if (r_norm_sq <= tol_sq) d_converged = 1`；一旦收敛，本批次剩余步数的更新微核在寄存器里读到标志直接跳过写回（保持精确解冻结，绝不因多跑步数产生除零 `NaN`！）。

> **零基础直觉问答：为什么 Case 4（布料）顶点误差低至 `1.63e-6 m`，而 Case 1/2/3/6（翻滚碰撞）误差有几厘米？**
> 详见 [1.8 节陷阱 3](../01-foundations/08-floating-point-and-numerical-stability.md)！浮点加法不满足结合律（`atomicAdd` 多线程到达次序存在 $O(10^{-16})$ 末位差异）。在连续光滑的弹性布料（Case 4）和扭转垫（Case 5）上，这种 $10^{-16}$ 扰动始终被抑制在微米级（$10^{-6}\text{–}10^{-5}\text{ m}$）；而在高速多刚体连续翻滚撞击（强混沌系统）中，即便 $10^{-16}$ 的初始差异也会在 60 帧碰撞后按蝴蝶效应演变成不同的弹跳方向——两者都是同样合法的精确物理轨迹！

### 1.2 全 6/6 官方 SIGGRAPH 2025 `Stiff-GIPC` 场景实机验证

| 官方 SIGGRAPH 2025 场景 (`Case 1..6`) | 物理类型与规模 | 原版 PCG / 总耗时 | 最优模式 (`Zero-Sync`) | 我们 PCG / 总耗时 | PCG 加速 | 整帧加速 | 精度 (`Max\|dV\|` m) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Case 1**: Box Pipe (60 帧) | ABD+FEM 碰撞 (1.9K 碰撞) | `1.684s / 4.050s` | `Device-Freeze (B=4/8)` | `1.315s / 3.603s` | **`1.28×`** | **`1.12×`** | `2.34e-02` *(混沌翻滚)* |
| **Case 2**: Soft-Rigid-Cloth Coupling (60 帧) | 128K DOFs 刚柔布耦合 | `2.992s / 7.274s` | `Zero-Sync Atomic (B=4)` | `2.685s / 6.922s` | **`1.11×`** | **`1.05×`** | `1.22e-01` *(混沌翻滚)* |
| **Case 3**: Wrecking Ball (80 帧) | 纯 ABD 铁链破坏球撞墙 | `0.436s / 2.766s` | `Zero-Sync Atomic (B=4/16)` | `0.339s / 2.442s` | **`1.29×`** | **`1.13×`** | `2.81e-02` *(混沌撞击)* |
| **Case 4**: Fixed High-Res Cloth (80 帧) | 二次弯曲高分辨布料 (20.2K CG) | `1.705s / 2.280s` | `Zero-Sync Atomic (B=8)` | **`0.984s / 1.557s`** | **`1.73×`** | **`1.46×`** | **`1.63e-06`** |
| **Case 5**: Twisting Mat (60 帧) | 高应变弹性扭转垫 (7.9K CG) | `2.739s / 5.937s` | `Zero-Sync Atomic (B=16)` | **`2.077s / 4.716s`** | **`1.32×`** | **`1.26×`** | **`3.39e-05`** |
| **Case 6**: Large-Scale Box Pipe & Cloth (80 帧) | 大规模刚柔布混合 (36.5K 碰撞) | `3.514s / 8.664s` | `Zero-Sync Atomic (B=8)` | **`2.713s / 7.663s`** | **`1.29×`** | **`1.13×`** | `3.64e-02` *(混沌翻滚)* |
| **6/6 官方场景几何均值** | **覆盖 ABD / FEM / 布料 / 混合耦合** | — | **100% 胜率 (6/6)** | — | **`1.32×`** | **`1.18×`** | 弹性体 $O(10^{-6}\text{–}10^{-5})$ |

### 1.3 全 GPU 原生高对比度 IPC：7 种异形几何与尺度确认（精确 FP64 `tol = 1e-6`）
将 [2.2 节](../02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) 的对称 **`Cheb(2)-V-Cycle`** 与零同步设备端 PCG（+ `cuBLAS` 稠密粗解）全量 GPU 化，横扫 7 种差异极大的几何形态与高达 $10^7$ 的刚度比：

| 原生 GPU IPC 数据集（网格 / DOFs / 刚度比） | Host-Sync MAS (`ms` / 均迭代) | Zero-Sync MAS (`ms` / 均迭代) | Ours 1-Sweep V-Cycle (`ms`) | **Ours `Cheb(2)-V-Cycle` (`ms` / 均迭代)** | 最优加速 vs SyncMAS / ZSyncMAS | 最差 FP64 残差 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A-1**: $24^3$ 肋条块 (`41,472`, $10^5$, 6 步) | `616.36` (419.8) | `117.72` (433.3) | `86.53` | **`68.00` (112.0)** | **`9.06× / 1.73×`** | `7.81e-7` |
| **A-2**: $24^3$ 肋条块 (`41,472`, $10^6$, 6 步) | `811.68` (549.8) | `154.88` (569.3) | `106.89` | **`97.35` (156.0)** | **`8.34× / 1.59×`** | `7.30e-7` |
| **A-G1**: 细长悬臂梁 $64\times 12\times 8$ (`18,432`, 8:1, $10^6$) | `299.52` (323.2) | `41.17` (330.0) | **`31.63`** (166.0) | `33.15` (132.0) | **`9.47× / 1.30×`** | `5.66e-7` |
| **A-G2**: 薄壳弹性板 $64\times 64\times 4$ (`49,152`, 16:1, $10^6$) | `375.42` (385.2) | `70.92` (394.0) | `52.10` | **`48.40` (124.0)** | **`7.76× / 1.47×`** | `6.27e-7` |
| **A-G3**: 8 体软硬碰撞堆叠 $24^3$ (`41,472`, $10^6$) | `237.74` (245.5) | `44.73` (248.0) | `35.61` | **`35.11` (86.0)** | **`6.77× / 1.27×`** | `4.66e-7` |
| **A-G4**: 大尺度 $32^3$ 异质块 (`98,304`, $10^6$) | `721.18` (604.5) | `185.04` (632.0) | `128.18` | **`106.87` (148.0)** | **`6.75× / 1.73×`** | `9.83e-7` |
| **A-G5**: 极端对比度 $24^3$ (`41,472`, **$10^7$**) | `539.63` (557.8) | `101.91` (568.0) | `74.00` | **`69.75` (170.0)** | **`7.74× / 1.46×`** | `9.30e-7` |
| **7/7 几何与尺度几何均值** | — | — | — | **100% 胜率 (7/7)** | **`7.92× / 1.49×`** | 全部 $< 10^{-6}$ |

*(另：在 135,000 DOFs CUDA Graph 下，引入**非重启 FP64 残差替换 `FP64-RR(30)`** 的流水线 PCG 仅需 `36.80 ms` [`K=300`] / `73.46 ms` [`K=600`]，较 FP64 零同步提速 **`1.61×`**、较 Stiff-GIPC 同步基线提速 **`2.91×`**！)*

---

## 2. 方向 B 实机突破：揭示 $\operatorname{cond}(\mathbf{D}_{bb})=4.28\times 10^{12}$ 根因与 `Sparse P-BIR` 严格收敛证明

### 2.1 实机 `Newton 1.10 / Kamino` 的震撼发现
在实时运行 `Newton 1.10 / Kamino` 时，其最新稀疏 Schur 凝聚求解器（`SCC-PGS`）速度极快（1024 世界 `DR_LEGS` 达 `171.7k sps`，比 `PADMM` 快 `8.3×`），但闭环位置漂移却高达 **`0.061 mm`**（比 `PADMM` 的 `0.012 mm` 差 5 倍），而在拥有 **超过 100 个嵌套闭环/世界** 的旗舰机构 `Earworm (20-Stage Stewart Platform + Hoberman Flowers)` 上，漂移更飙升至 **`1.762 mm`**！

**病根解剖**：导出实时 `DR_LEGS` 的双边闭环块 $\mathbf{D}_{bb} \in \mathbb{R}^{228\times 228}$ 做谱分析，发现一个触目惊心的数字：

$$\operatorname{cond}_2(\mathbf{D}_{bb}) = \mathbf{4.28 \times 10^{12}} \quad (\text{因 6 个闭环存在冗余过约束，}\mathbf{D}_{bb}\text{ 近似奇异半正定！})$$

为了让稀疏 Cholesky 不因主元为 0 而崩盘，引擎必须加上较大的近端正则项 $\eta \mathbf{I}$（例如 $\eta \sim 10^{-3}\text{–}10^{-2}$），分解的是偏移后的矩阵：

$$\mathbf{A}_\eta := \mathbf{D}_{bb} + \eta \mathbf{I} \succ \mathbf{0}$$

当接触块求完 $\boldsymbol{\lambda}_c$、回代恢复双边闭环力 $\boldsymbol{\lambda}_b$ 时，原版 `SCC-PGS` **只解了一次** $\mathbf{A}_\eta \boldsymbol{\lambda}_b^{(0)} = \mathbf{r}_b$（其中 $\mathbf{r}_b = -\mathbf{v}_{f,b} - \mathbf{D}_{bc}\boldsymbol{\lambda}_c$）！这导致最终双边力系统性地携带了 **近端软化偏差（Proximal Regularization Bias）**——就像在每根刚性连杆里强行塞了一段软弹簧，直接引发闭环脱臼漂移！

---

### 2.2 原创算法：`Sparse P-BIR`（稀疏近端双边迭代精修）完整数学推导

**核心思路**：绝对不要重新分解矩阵！我们已经有了现成的稀疏 Cholesky 因子 $\mathbf{A}_\eta = \mathbf{L}_\eta \mathbf{L}_\eta^\top$。只需在接触求解完成后，对双边方程 $\mathbf{D}_{bb}\boldsymbol{\lambda}_b = \mathbf{r}_b$ 跑短短 **$K = 3$ 步近端迭代精修（Proximal Bilateral Iterative Refinement, `Sparse P-BIR`）**：

$$\begin{aligned}
\boldsymbol{\lambda}_b^{(0)} &= \mathbf{A}_\eta^{-1} \mathbf{r}_b \\
\mathbf{e}_r^{(k)} &= \mathbf{r}_b - \mathbf{D}_{bb}\boldsymbol{\lambda}_b^{(k)} \qquad (\text{用原始无正则矩阵 } \mathbf{D}_{bb} \text{ 计算精确双边残差!}) \\
\boldsymbol{\lambda}_b^{(k+1)} &= \boldsymbol{\lambda}_b^{(k)} + \mathbf{A}_\eta^{-1} \mathbf{e}_r^{(k)}, \qquad k = 0, 1, \dots, K-1
\end{aligned}$$

#### 严格收敛性与奇异零空间安全性定理（逐步证明！）
设半正定矩阵 $\mathbf{D}_{bb} \succeq \mathbf{0}$ 的正交谱分解为 $\mathbf{D}_{bb} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$，特征值 $\mu_1 \ge \dots \ge \mu_r > 0 = \mu_{r+1} = \dots = \mu_{n_b}$（含冗余闭环零空间！）。则 $\mathbf{A}_\eta = \mathbf{Q}(\boldsymbol{\Lambda} + \eta \mathbf{I})\mathbf{Q}^\top$。

将递推式改写到特征基坐标系 $\tilde{\boldsymbol{\lambda}}^{(k)} = \mathbf{Q}^\top \boldsymbol{\lambda}_b^{(k)}$、$\tilde{\mathbf{r}} = \mathbf{Q}^\top \mathbf{r}_b$ 下，每个特征分量 $i$ 完全解耦！

1. **情形 1：物理有效模态（$\mu_i > 0$，对应真实闭环刚度）**
   设精确解分量为 $\tilde{\lambda}_i^* = \tilde{r}_i / \mu_i$，误差为 $\tilde{\epsilon}_i^{(k)} = \tilde{\lambda}_i^* - \tilde{\lambda}_i^{(k)}$：
   $$\tilde{\epsilon}_i^{(k+1)} = \tilde{\epsilon}_i^{(k)} - \frac{1}{\mu_i + \eta}(\tilde{r}_i - \mu_i \tilde{\lambda}_i^{(k)}) = \tilde{\epsilon}_i^{(k)} - \frac{\mu_i}{\mu_i + \eta}\tilde{\epsilon}_i^{(k)} = \left(\frac{\eta}{\mu_i + \eta}\right) \tilde{\epsilon}_i^{(k)}$$
   由于 $\mu_i > 0,\; \eta > 0$，收缩因子严格满足 $0 < \frac{\eta}{\mu_i + \eta} < 1$！经过 $K$ 步迭代（含初解本身一次衰减）：
   $$\left|\tilde{\epsilon}_i^{(K)}\right| = \left(\frac{\eta}{\mu_i + \eta}\right)^{K+1} \left|\tilde{\lambda}_i^*\right|$$
   **量化震撼**：如果原先单次求解（$K=0$）因为 $\eta / (\mu_i + \eta) = 0.1$ 产生了 **10%** 的软化偏差，那么仅跑 **$K = 3$ 步**廉价的稀疏三角代换，偏差立刻按 $(0.1)^4 = \mathbf{0.0001}$ **指数级暴降 1,000 倍！**

2. **情形 2：闭环过约束奇异零空间（$\mu_i = 0$，冗余约束！）**
   对于物理相容系统（无几何矛盾），右端项在零空间上的投影 $\tilde{r}_i = 0$。代入递推式：
   $$\tilde{\lambda}_i^{(0)} = \frac{0}{0 + \eta} = 0, \qquad \tilde{\lambda}_i^{(k+1)} = 0 + \frac{0 - 0 \cdot 0}{\eta} = \mathbf{0} \quad (\forall k)$$
   **奇迹**：`Sparse P-BIR` 不仅以指数速率消灭有效模态上的正则偏差，而且在奇异零空间上**自动锁死最小范数解（零内力漂移、永不发散！）**，并且仅需复用现成的稀疏因子 $\mathbf{L}_\eta$（零额外 Cholesky 分解、全量 GPU CUDA Graph 兼容）！

### 2.3 实机 `Newton 1.10 / Kamino` 全 9/9 真实机器人与极限闭环机构验证

| 真实 Kamino 数据集（类型与规模） | PADMM (`sps` / `r_dual` / `loop`) | LOX-Nest (`sps` / `r_dual`) | SCC-PGS (`sps` / `r_b` / `loop`) | **Ours 最优 (`Sparse P-BIR(3)` / `SCC-SRA`)** | 相对基线核心收益 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **1. `DR_LEGS` (1,024w, 6 闭环人形腿)** | `20.6k` / `2.47e-4` / `0.012mm` | `83.0k` / `5.34e-2` | `171.7k` / `1.31e-3` / `0.061mm` | `P-BIR(3)`: **`144.0k`** / `r_b=9.08e-5` / **`0.004–0.006mm`**；`SRA-Nest+PBIR`: **`109.2k`** / `r_c=9.46e-6` | **`7.00×` PADMM / `1.74×` LOX**；`r_b` 降 **`14.4×`**；闭环漂移严于 PADMM **`2–3×`** |
| **2. `Earworm Stewart+Hoberman Flowers` (16w, >100 闭环/世界!)** | *(旗舰示例仅支持 Sparse SCC)* | — | `1,471` / `1.07e-2` / **`1.762mm`** | **`Sparse SCC + P-BIR(3)`**: `873` / `3.29e-3` (max **`6.17e-3`**) / **`0.241mm`** | **>100 闭环极限漂移暴降 `7.31×`** (`1.762→0.241mm`)，最差 `r_b` 降 **`5.35×`**！ |
| **3. `DR_TestMech` (1,024w, 多连杆闭环)** | `377.3k` / `6.65e-6` / `0.366mm` | `959.2k` / `6.42e-3` | `1,094.7k` / `2.16e-5` | **`Sparse SCC + P-BIR(3)`**: **`888.2k`** / **`7.28e-6`** | **`2.35×` PADMM**，`r_b` 降 **`3.0×`**，追平 PADMM 精度（严于 LOX `878×`） |
| **4. `ANYmal D` (256w / 1,024w, 四足)** | `6.17k` / **1024w OOM (17.1GB!)** | `78.0k` / `153.5k` | `110.4k` / `287.8k` (`r_b=1.23e-4`) | **`SCC-PGS + P-BIR(3)`**: **`103.3k` / `253.2k`** (`4.05ms`, **`r_b=8.38e-6`**) | 256w **`16.75×` PADMM**；1024w 稳定运行不 OOM；`r_b` 降 **`14.5×`**！ |
| **5. `Heterogeneous` (384w, 6 机制混批)** | `324.0k` / `1.72e-7` | `211.9k` / `6.84e-6` | `325.3k` / `7.02e-8` | **`Sparse-SRA-AA4 + P-BIR(3)`**: **`304.0k`** / **`r_b=1.91e-9`** / **`r_dual=1.03e-8`** | **`1.44×` LOX**，`r_b` 降 **`36.8×`**，`r_dual` 严于 PADMM **`16.7×`**！ |
| **6. `Boxes Fourbar` (256w / 1,024w)** | `203.4k` / `523.4k` | `149.7k` / `425.5k` | `462.5k` | Dense `SRA-Nest`: **`213.2k`**；Sparse 1024w `SRA-AA4+PBIR`: `430.0k` (**`r_c=1.35e-8`**) | Dense 快于 PADMM & LOX；1024w `r_compl` 严于 PADMM **`49×`** |
| **7. `Boxes Nunchaku` (1,024w, 铰链双截棍)** | `652.6k` / `1.52e-5` | `656.2k` / `3.54e-7` | `452.2k` / `2.24e-8` | `Sparse-SRA-Nest + P-BIR(3)`: `434.7k` / **`r_b=1.86e-9`** | 双边残差 `r_b` 降 **`12.0×`**，`r_dual` 严于 PADMM **`9.3×`** |
| **8. `Boxes Hinged` (1,024w, 铰接盒滑撞)** | `846.0k` / `2.23e-8` | `442.5k` / `5.27e-6` | `656.5k` / `8.93e-8` (`pen 0.023mm`) | `Sparse-SRA-Nest + P-BIR(3)`: `611.7k` / **`r_b=2.71e-8`** (**`pen 0.018mm`**) | `r_b` 降 **`3.3×`**，接触穿透缩紧 22% |
| **9. `Boxes Stacked` (1,024w, 纯单边堆叠)** | `871.6k` (`r_c=2.86e-8`) | `480.1k` | `1,021.7k` | **`Sparse-SRA-AA4 + P-BIR(3)`**: **`1,028.6k`** (**`1.00ms`, `r_c=3.90e-10`**) | 零双边约束自动零开销跳过达 **102.9 万步/秒（全场最快）**，`r_compl` 严于 PADMM **`73×`**！ |

---

## 3. 方向 C 实机突破：`8-Bucket LPT WC-Newton v2`、`Sub0-TriGuard` 与 11 项真实 RL 任务全景验证

### 3.1 算法升级一：为什么 `8-Bucket (nefc + grad_dot) LPT` 胜过 4 桶 `nefc`-only？
单个世界的牛顿求解墙钟耗时取决于两个因子的乘积：

$$T_w \approx \underbrace{N_{\text{iter}, w}}_{\text{所需迭代步数}} \times \underbrace{C_{\text{step}}(\text{nefc}_w, n_v)}_{\text{单步组装与分解耗时}}$$

- 阶段二的 4 桶 LPT 只看了结构复杂度 `nefc_w`，但两个拥有相同 `nefc = 60` 的世界里：一个可能早已平稳站立（初始梯度内积 `grad_dot` 极小，1 步收敛），另一个刚高速摔倒（`grad_dot` 极大，要跑 10 步）！
- **`WC-Newton v2` 融合双指标 $O(W)$ 8 桶评分**：利用进入牛顿前已经免费算好的 `nefc_w` 与初始梯度能量 `grad_dot_w`，在 1 个微核里用 $O(W)$ 直方图+前缀和分成 **8 桶从重到轻派发**，同时兼容单 Warp（`block_dim=32`，Unitree G1 / Ant）与双 Warp（`block_dim=64`，SNU 284 肌肉人形）内核，且在所有世界内部保持 **100% IEEE-754 比特精确（`max|Δqacc| = 0.00e+00`, `dniter = 0`）**！

### 3.2 算法升级二：`Sub0-TriGuard` 原始代价支配定理
为了同时适应探索期（动作大跳变）和平滑期（动作极小变化），不再硬编码阈值 $\tau$，而是在 `Substep 0` 直接评估三个候选起跑点的精确 MuJoCo 凸目标能量 $\Phi_t(\mathbf{a})$：

$$\mathbf{a}_0^* = \arg\min_{\mathbf{a} \in \{\mathbf{a}_{\text{ws}},\; \mathbf{a}_{\text{smooth}},\; \mathbf{0}\}} \Phi_t(\mathbf{a})$$

**原始支配定理（Primal Dominance Guarantee）**：由于 $\Phi_t$ 是严格凸函数，所选初值在数学上**绝对严格满足**：

$$\Phi_t(\mathbf{a}_0^*) \le \min\Big(\Phi_t(\mathbf{a}_{\text{ws}}),\; \Phi_t(\mathbf{a}_{\text{smooth}})\Big)$$

它既继承了 CPU 版经典 MuJoCo 的精确代价守卫，又以 $<2\;\mu\text{s}$ 极低开销完整融入 GPU CUDA Graph，在平滑期自动走热启动、在探索跳变/摔倒重置期自动切冷启动，实现双工况通吃！

### 3.3 跨 3 机器人形态 & 双块宽（`32` & `64`）100% 比特精确证明

| 真实机器人（冻结输入 `newton_fusion.run`） | `nworld` / `nv` / `block_dim` | `nefc` 分布 (`mean / max`) | `FIFO WS` 误差 | `4-Bucket LPT` 误差 | `8-Bucket (nefc+grad) LPT` 误差 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unitree G1** (29 驱动人形) | `2048` / `nv=35` / **`32` (1 Warp)** | `28.7 / 116` | **`0.00e+00`** (`dn=0`) | **`0.00e+00`** (`dn=0`) | **`0.00e+00`** (`dn=0`) |
| **Isaac-Ant-Direct-v0** (四足) | `4096` / `nv=14` / **`32` (1 Warp)** | `4.9 / 21` | **`0.00e+00`** (`dn=0`) | **`0.00e+00`** (`dn=0`) | **`0.00e+00`** (`dn=0`) |
| **SNU Humanoid** (284 肌肉生物力学) | `2048` / `nv=56` / **`64` (2 Warps!)** | `7.4 / 29` | **`0.00e+00`** (`dn=0`) | **`0.00e+00`** (`dn=0`) | **`0.00e+00`** (`dn=0`) |

### 3.4 跨 11 项真实 RL 任务：CUDA Graph 整步 & 端到端 PPO 实测总表

| 机器人形态与任务 | 规模 / 均迭代 | CUDA-Graph 物理整步 (`Official → Ours`) | 生产级端到端 PPO 训练 (`Official → Ours`) | 奖励与收敛确认 |
| :--- | :---: | :---: | :--- | :--- |
| **1. Unitree G1 `side_kick` (Smooth 2048w)** | `2048` / `3.35` | `8.696ms →` **`7.634ms`** (**`268.3 kFPS`, `1.14×` `LPT8`**) | — | 位精确，单调消融 `Static→FIFO→LPT4→LPT8` |
| **2. Unitree G1 `side_kick` (Exp 4096w / PPO)** | `4096` / `3.54` (`Adam`) | `14.176ms →` **`12.776ms`** (**`320.6 kFPS`, `1.12×`**) | **100 iters (983 万帧)**: `49.70s (225.0k) →` **`42.92s (261.9 kFPS, 1.16×!)`** | `EndRew` **`0.529`** vs `0.410` |
| **3. `Isaac-Ant-Direct-v0` (4096w)** | `4096` / `2.03` (`Adam`) | `1.542ms →` **`1.433ms`** (**`2,858.3 kFPS`, `1.08×` FIFO**) | **60 iters (786 万帧)**: `16.57s (842.2k) →` **`14.53s (1,103.7 kFPS, 1.14× 总 / 1.31× 稳态!)`** | `EndRew` **`717.0`** vs `678.3`（破 **110 万 FPS**！） |
| **4. SNU 284-Muscle `backflip_activation`** | `2048` / `2.31` (`block=64`) | `5.806ms →` **`5.536ms`** (**`369.9 kFPS`, `1.05×` `LPT8`**) | — | 含完整 284 路肌肉动力学 |
| **5. SNU 284-Muscle `run_activation`** | `2048` / `1.11` (`block=64`) | `4.744ms →` **`4.608ms`** (**`444.4 kFPS`, `1.03×` `LPT4`**) | — | 位精确 |
| **6. SNU 284-Muscle `walk_activation / musubi`** | `2048` / `2.20` (`Muon`) | `5.405ms →` **`5.368ms`** (**`381.5 kFPS`, `1.01×`**) | **60 iters**: 稳态 `111.7 →` **`112.0 kFPS`** (`FP32+LPT8`) | `EndRew` **`9.519`** vs `9.387` |
| **7–11. Humanoid PD 5 项特技 (`cartwheel/backflip/spinkick/run/walk`)** | `2048` / `0.95–1.15` (`Muon`) | `1.00×–1.01×`（零负开销） | **150 iters**: 稳态 `131.4–131.9 → 131.6–132.1 kFPS` | 全程稳定收敛，无任何回归 |

### 3.5 多数据集实验提炼的两条自适应部署工程律
1. **调度器自适应**：低维轻接触机器人（$n_v \le 24$，如 `Isaac-Ant`）所有世界落入最轻桶，直接走零分桶开销的 **`Zero-Sort FIFO`** 最快（`1.08×`）；高维重接触机器人（$n_v > 24$，如 `Unitree G1`、`SNU 284-Muscle`）走 **`8-Bucket (nefc+grad_dot) LPT`** 收益最高（`1.05×–1.14×`）。
2. **精度与优化器自适应**：当 PPO 使用 **`Adam` + CUDA Graph 捕获** 时，叠加 **`BF16` 策略训练**可将总吞吐再推高 **`+11% ~ +31%`**；而使用 eager **`Muon`** 优化器（其 Newton-Schulz 正交化在 FP32 执行）时，保持 **`FP32 + WC-Newton v2`** 可避免转型开销并保证稳健收益！

---

> **返回全局导读**：[仓库总览与学习路线图](../README.md) | [零基础总导读与术语速查手册](../00-start-here-guide-and-glossary.md)
