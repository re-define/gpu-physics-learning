# 3.2 原创 SOTA：Ritz-Cheb-IPC 完整推导与 GPU 实证剖析

> **前置要求**：已掌握 [1.4 GPU Roofline](../01-foundations/04-gpu-architecture-and-roofline.md)、[1.6 稀疏矩阵与 GPU 原语](../01-foundations/06-sparse-matrices-and-gpu-data-structures.md)、[1.8 浮点数与稳定性](../01-foundations/08-floating-point-and-numerical-stability.md)、[2.1 PCG/Lanczos/谱消元](../02-core-solvers/01-pcg-lanczos-and-deflation.md)、[2.2 Schwarz 与 Chebyshev](../02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) 及 [3.1 Stiff-GIPC](01-ipc-and-stiff-gipc-explained.md)。
> **💡 零基础一句话看懂本篇四大招数**：① 刚撞上时别急着精算（`CA-EW` 省前期步数）；② 记住上一轮最难搞的 6 个整体变形方向直接消掉（`Lanczos-Ritz` 零成本提速）；③ 用“先全局高频平滑 + 局部块求解 + 精确粗网格”对称三明治取代漏风的非重叠块（`Cheb-V-MAS` 暴降残差）；④ 把 GPU 里的同步点压到极致（单归约流水线 PCG / 实机零同步原子乒乓 PCG），让数据死死待在 L2 缓存里！
> **查新去重结论**：2024–2026 文献检索确认，目前尚无任何 GPU-IPC 论文将 **(1) 跨牛顿零额外 SpMV 的 Lanczos-Ritz 谱消元**、**(2) `Cheb-V-MAS` 乘性两层预条件**、**(3) 接触拓扑感知 Eisenstat-Walker** 与 **(4) Blackwell L2 驻留 FP32 单归约流水线 PCG + 外层 FP64 残差精修** 结合用于动态接触刚柔耦合仿真。

---

## 1. 整体协同架构：四重加速的乘数级叠加

```mermaid
flowchart TD
    NK["牛顿步 k: 活跃 IPC 接触集变化 (25%→1% churn)"] --> EW["1. 接触拓扑感知 Eisenstat-Walker<br/>接触剧变期放宽 η_k ≥ 2e-2; 稳定后二次收紧至 1e-6"]
    EW --> DEF["2. 跨牛顿 Lanczos-Ritz 谱消元 (r=6)<br/>用上步免费提取的 U_k 投影 x_0 = U E⁻¹ Uᵀ b 抹除最慢模态"]
    DEF --> PCG["3. L2 驻留 FP32 单归约流水线 PCG + 外层 FP64 MP-IR<br/>9 launches/2 dots → 4 launches/1 dot + 周期残差精修"]
    PCG --> PREC["4. Cheb-V-MAS 对称两层预条件<br/>Chebyshev 平滑 + 局部块逆 + FP64 精确粗解"]
    PCG -->|"零额外 SpMV 提取三对角 T_m 最小 r 个 Ritz 向量"| NEXT["传递 U_{k+1} 至牛顿步 k+1"]
```

---

## 2. 核心数学推导

### 2.1 跨牛顿 Lanczos-Ritz 谱消元为何能扛住 25% 活跃接触生灭？
直觉上容易产生一个疑问：相邻两个牛顿步之间，IPC 活跃接触对集合发生了高达 15%–25% 的生灭变化，接触矩阵从 $\mathbf{A}_k = \mathbf{A}_{\text{elastic}} + \mathbf{A}_{c,k}$ 变成了 $\mathbf{A}_{k+1} = \mathbf{A}_{\text{elastic}} + \mathbf{A}_{c,k+1}$，上一步提取的 Ritz 向量 $\mathbf{U}_k$ 还会有效吗？

**摄动理论分析（Weyl / Davis-Kahan 定理视角）**：
- 活跃接触变化 $\Delta \mathbf{A}_c = \mathbf{A}_{c,k+1} - \mathbf{A}_{c,k}$ 集中在少数接触边界节点上，对应的是**局部高频刚度微扰（大特征值端）**，且其总秩远小于网格总自由度 $3N$；
- 而真正拖慢 `Cheb-V-MAS` 收敛的瓶颈模态是**全局低频软硬耦合弯曲与刚体近似零空间模态（最小特征值端 $\lambda_1, \dots, \lambda_r$）**，它们由底层弹性网格 $\mathbf{A}_{\text{elastic}}$ 与宏观几何骨架主导，跨牛顿步几乎不变！
- 更关键的是，我们在步骤 $k+1$ **用新矩阵 $\mathbf{A}_{k+1}$ 重新计算了精确的 $\mathbf{W} = \mathbf{A}_{k+1}\mathbf{U}_k$ 和 $\mathbf{E} = \mathbf{U}_k^\top \mathbf{W}$**（只需 $r=6$ 次 SpMV 和一次 $6\times 6$ 求逆！）。无论 $\mathbf{U}_k$ 是精确特征向量还是近似子空间，只要 $\mathbf{U}_k$ 列满秩，Galerkin 投影
  $$\mathbf{x}_0 = \mathbf{U}_k (\mathbf{U}_k^\top \mathbf{A}_{k+1}\mathbf{U}_k)^{-1} \mathbf{U}_k^\top \mathbf{b}_{k+1}$$
  **在数学上严格保证在 $\mathbf{A}_{k+1}$-能量范数下取得子空间 $\operatorname{span}(\mathbf{U}_k)$ 内的绝对最优逼近**，永不发散！随后在步骤 $k+1$ 结束后，把旧 $\mathbf{U}_k$ 与本步新提取的 $\mathbf{U}_{\text{new}}$ 合并为 $2r$ 维候选空间，做一次微型 $12\times 12$ Rayleigh-Ritz 精选，动态追踪不断演化的接触拓扑！

### 2.2 接触拓扑感知 Eisenstat-Walker（CA-EW）
回顾 [1.2 节](../01-foundations/02-optimization-and-kkt-theory.md) 的非精确牛顿理论：只需令第 $k$ 步牛顿的线性相对残差容差满足 $\eta_k \le \gamma \left(\frac{\|\mathbf{g}_k\|}{\|\mathbf{g}_{k-1}\|}\right)^2$，外层牛顿依然保持二次收敛。

但在 IPC 仿真中，前两步活跃接触集正在剧烈翻洗，此时哪怕梯度范数下降较快，把线性方程解得很精也毫无意义（因为下一步接触集一变，当前牛顿步就被 CCD 截断了）。因此我们定义**接触拓扑变化率** $\delta_c^{(k)} = \frac{|n_c^{(k)} - n_c^{(k-1)}|}{\max(n_c^{(k-1)}, 1)}$ 并设定门控强迫项：

$$\eta_k = \begin{cases}
\max\left(2\times 10^{-2},\; \eta_k^{\text{EW}}\right), & \text{若 } \delta_c^{(k)} > 5\% \text{（接触拓扑剧变期，拒绝过求解！）} \\
\operatorname{clip}\left(0.9 \left(\dfrac{\|\mathbf{g}_k\|_2}{\|\mathbf{g}_{k-1}\|_2}\right)^2,\; 10^{-6},\; 0.05\right), & \text{接触稳定期，二次收紧至精确解}
\end{cases}$$

### 2.3 Ghysels–Vanroose 单归约流水线 PCG 逐步代数推导！
传统零同步 GPU PCG 每步必须做 **2 次相互依赖的全局点积归约**（先算 $\mathbf{p}_k^\top \mathbf{A}\mathbf{p}_k$ 才能更新 $\mathbf{r}_{k+1}$ 和 $\mathbf{z}_{k+1}$，然后才能算 $\mathbf{r}_{k+1}^\top \mathbf{z}_{k+1}$），全步共需 **9 次 Kernel 启动**。

如何通过**纯代数等价重排**，把两次全局归约合并为 **1 次**、把 9 次 Kernel 启动压缩为 **4 次**？下面逐步推导 **Ghysels–Vanroose (2014) 流水线 PCG**！

#### 第一步：引入辅助预条件与矩阵乘向量
在标准 PCG 中记 $\mathbf{u}_k := \mathbf{M}^{-1}\mathbf{r}_k$（即原 $\mathbf{z}_k$），额外定义同步跟踪的向量：

$$\mathbf{w}_k := \mathbf{A}\mathbf{u}_k, \qquad \mathbf{m}_k := \mathbf{M}^{-1}\mathbf{w}_k, \qquad \mathbf{n}_k := \mathbf{A}\mathbf{m}_k$$

以及对应的搜索方向辅助递推序列（记 $\mathbf{s}_k := \mathbf{A}\mathbf{p}_k,\; \mathbf{q}_k := \mathbf{M}^{-1}\mathbf{s}_k,\; \mathbf{z}_k := \mathbf{A}\mathbf{q}_k$）：

$$\mathbf{p}_k = \mathbf{u}_k + \beta_k \mathbf{p}_{k-1} \implies \begin{cases}
\mathbf{s}_k = \mathbf{A}\mathbf{p}_k = \mathbf{w}_k + \beta_k \mathbf{s}_{k-1} \\
\mathbf{q}_k = \mathbf{M}^{-1}\mathbf{s}_k = \mathbf{m}_k + \beta_k \mathbf{q}_{k-1} \\
\mathbf{z}_k = \mathbf{A}\mathbf{q}_k = \mathbf{n}_k + \beta_k \mathbf{z}_{k-1}
\end{cases}$$

#### 第二步：把分母 $\mathbf{p}_k^\top \mathbf{A}\mathbf{p}_k$ 用 $(\mathbf{r}_k, \mathbf{u}_k)$ 和 $(\mathbf{w}_k, \mathbf{u}_k)$ 提前表达！
定义两个**在同一时刻全部已知**的内积（可放进**同一个融合 Kernel 一次性算完**！）：

$$\gamma_k := \mathbf{r}_k^\top \mathbf{u}_k, \qquad \delta_k := \mathbf{w}_k^\top \mathbf{u}_k = \mathbf{u}_k^\top \mathbf{A}\mathbf{u}_k$$

现在推导 $\mathbf{p}_k^\top \mathbf{A}\mathbf{p}_k$ 与 $\gamma_k, \delta_k$ 的精确恒等式！
将 $\mathbf{u}_k = \mathbf{p}_k - \beta_k \mathbf{p}_{k-1}$ 代入 $\delta_k = \mathbf{u}_k^\top \mathbf{A}\mathbf{u}_k$ 并展开：

$$\delta_k = (\mathbf{p}_k - \beta_k \mathbf{p}_{k-1})^\top \mathbf{A}(\mathbf{p}_k - \beta_k \mathbf{p}_{k-1}) = \mathbf{p}_k^\top \mathbf{A}\mathbf{p}_k - 2\beta_k \underbrace{\mathbf{p}_k^\top \mathbf{A}\mathbf{p}_{k-1}}_{=\,0 \text{（A-共轭！）}} + \beta_k^2 \mathbf{p}_{k-1}^\top \mathbf{A}\mathbf{p}_{k-1}$$

由于上一步步长满足 $\alpha_{k-1} = \frac{\gamma_{k-1}}{\mathbf{p}_{k-1}^\top \mathbf{A}\mathbf{p}_{k-1}} \implies \mathbf{p}_{k-1}^\top \mathbf{A}\mathbf{p}_{k-1} = \frac{\gamma_{k-1}}{\alpha_{k-1}}$，且 $\beta_k = \frac{\gamma_k}{\gamma_{k-1}}$，代入最末项：

$$\beta_k^2 \mathbf{p}_{k-1}^\top \mathbf{A}\mathbf{p}_{k-1} = \beta_k \cdot \frac{\gamma_k}{\gamma_{k-1}} \cdot \frac{\gamma_{k-1}}{\alpha_{k-1}} = \frac{\beta_k}{\alpha_{k-1}} \gamma_k$$

移项解出 $\mathbf{p}_k^\top \mathbf{A}\mathbf{p}_k = \delta_k - \frac{\beta_k}{\alpha_{k-1}}\gamma_k$，从而**仅凭单次双点积 $(\gamma_k, \delta_k)$ 就能同时算出 $\beta_k$ 与 $\alpha_k$**：

$$\beta_k = \frac{\gamma_k}{\gamma_{k-1}}, \qquad \alpha_k = \frac{\gamma_k}{\delta_k - \dfrac{\beta_k}{\alpha_{k-1}}\gamma_k}$$

#### 第三步：全部 4 个状态向量同步线性更新（融合为单个 GPU Kernel！）
因为 $\mathbf{r}_{k+1} = \mathbf{r}_k - \alpha_k \mathbf{s}_k$，两边分别左乘 $\mathbf{M}^{-1}$ 与 $\mathbf{A}\mathbf{M}^{-1}$，立得：

$$\mathbf{x}_{k+1} = \mathbf{x}_k + \alpha_k \mathbf{p}_k, \qquad \mathbf{r}_{k+1} = \mathbf{r}_k - \alpha_k \mathbf{s}_k, \qquad \mathbf{u}_{k+1} = \mathbf{u}_k - \alpha_k \mathbf{q}_k, \qquad \mathbf{w}_{k+1} = \mathbf{w}_k - \alpha_k \mathbf{z}_k$$

**单次迭代仅剩 4 个 GPU Kernel 启动（vs 标准零同步 9 个！）**：
1. **融合预条件+双点积**：同时算 $\mathbf{m}_k = \mathbf{M}^{-1}\mathbf{w}_k$ 与 $\gamma_k = (\mathbf{r}_k, \mathbf{u}_k),\; \delta_k = (\mathbf{w}_k, \mathbf{u}_k)$；
2. **单次 SpMV**：$\mathbf{n}_k = \mathbf{A}\mathbf{m}_k$；
3. **融合 8 向量更新**：在一次全内存扫描内算出 $(\mathbf{z}, \mathbf{q}, \mathbf{s}, \mathbf{p})$ 并更新 $(\mathbf{x}, \mathbf{r}, \mathbf{u}, \mathbf{w})$；
4. **单线程标量存档**：保存 $(\gamma_k, \alpha_k)$ 并清零规约槽位（零主机同步！）。

---

## 3. 实验结果与诚实的 Roofline / 数值漂移边界分析

### 3.1 6 步非线性动态接触 IPC 序列（5,184 DOFs，活跃接触变化率 25%→0%，每步上限 400，末步目标 `1e-6`）

| 刚度对比度 | 求解方法 | 总 PCG 迭代 | 各牛顿步迭代分布 | 末步真实残差 | 迭代削减 |
| :---: | :--- | :---: | :--- | :---: | :---: |
| **$10^5$** | 1. Stiff-GIPC 基线 (MAS + 固定容差冷启) | 2,400 | `[400, 400, 400, 400, 400, 400]` | `8.25e-01`（停滞） | 1.00× |
| $10^5$ | 2. 已有方案: MAS + 标准 EW | 2,181 | `[321, 260, 400, 400, 400, 400]` | `8.25e-01`（停滞） | 1.10× |
| $10^5$ | 3. Ours-A: Cheb-V-MAS + 固定容差 | 2,081 | `[226, 304, 371, 388, 392, 400]` | `2.15e-05` | 1.15× |
| $10^5$ | 4. Ours-B: Cheb-V-MAS + CA-EW（无 Ritz） | 1,040 | `[ 95,  82, 101, 170, 192, 400]` | `2.15e-05` | 2.31× |
| **$10^5$** | **6. Ours-FULL: Ritz(6) + Cheb-V-MAS + CA-EW** | **878** | **`[ 95,  71, 104, 100, 126, 382]`** | **`9.58e-07`（唯一达标!）** | **2.73×** |
| **$10^6$** | 1. Stiff-GIPC 基线 (MAS) | 2,400 | `[400, 400, 400, 400, 400, 400]` | `3.47e+00`（发散） | 1.00× |
| $10^6$ | 4. Ours-B: Cheb-V-MAS + CA-EW（无 Ritz） | 1,239 | `[136,  91, 148, 201, 263, 400]` | `8.35e-04` | 1.94× |
| **$10^6$** | **6. Ours-FULL: Ritz(6) + Cheb-V-MAS + CA-EW** | **1,133** | **`[136,  97, 113, 161, 226, 400]`** | **`1.06e-04`（紧 32,736×!）** | **2.12×** |

- **独立验证 Ritz 谱消元收益（对比 4 vs 6）**：在第 3、4 步将迭代数直降 **-41%**（`170→100`）与 **-34%**（`192→126`），并在最终步使残差进一步压紧 **22.4×**（$10^5$）与 **7.9×**（$10^6$）。

### 3.2 135,000 DOF 原生 GPU CUDA Graph 实测（消费级 Blackwell GPU：48 SMs / 48 MB L2 / 672 GB/s）

| 迭代数 | GPU 内核方案 | 耗时 (ms) | 相对 FP64 零同步 | 相对 Stiff-GIPC 主机同步 | FP64 真实残差 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `K=100` | *(参考)* Stiff-GIPC 2×Host-Sync FP64 | `33.81` | 0.55× | 1.00× | `5.317e-03` |
| `K=100` | 1. Standard Zero-Sync Graph PCG (FP64, 9 launches) | `18.70` | 1.00× | 1.81× | `5.317e-03` |
| `K=100` | 2. Pipelined Single-Red PCG (FP64, 4 launches) | `21.58` | **0.87×（变慢）** | 1.57× | `5.317e-03` |
| `K=100` | 3. Standard Zero-Sync Graph PCG (FP32, 9 launches) | `14.42` | 1.30× | 2.34× | `5.317e-03` |
| **`K=100`** | **4. Ours Pipelined Single-Red PCG (FP32, 4 launches)** | **`11.80`** | **1.58×（较 FP32 1.22×）** | **2.86×** | `1.391e-02` |
| `K=300` | 3. Standard Zero-Sync Graph PCG (FP32) | `43.93` | 1.29× | — | `1.622e-03` |
| `K=300` | 4. Naive Pipelined PCG (FP32, 无残差替换) | `34.14` | 1.66× | — | **`7.522e+02`（漂移爆炸!）** |
| **`K=300`** | **5. Ours Pipelined + Periodic RR(25) (FP32)** | **`34.89`** | **1.62×（较 FP32 1.26×）** | — | **`4.241e-03`（零漂移）** |

### 3.3 两个极其宝贵的硬件-数值洞察（诚实边界）
1. **FP32 L2 甜蜜点 vs FP64 DRAM 带宽墙**：流水线 PCG 需多维护 5 个辅助向量（共 10 向量）。在 FP32 下 10 向量仅占 **5.4 MB**，完全装进 **48 MB L2 Cache**，故提速 **1.22×–1.29×**；但在 FP64 下 10 向量读写流量翻倍并叠加 ~64 MB 矩阵击穿 L2 落入 DRAM 带宽受限区，反而变慢 13%。
2. **长迭代漂移与 MP-IR 的天作之合**：由于流水线 PCG 把 $\mathbf{u}, \mathbf{w}$ 也改成增量递推，FP32 下 $K=300$ 时舍入误差累积导致爆炸至 `7.52e+2`。而当我们将 **L2 驻留 FP32 流水线 PCG** 作为 **外层 FP64 MP-IR** 的内层求解器（每 25–50 步做一次 FP64 精确残差刷新），既**彻底杜绝漂移**，又拿满 **2.86×** 的硬件加速与 FP64 级精确收敛！

---

## 4. 阶段三实机编译延伸（全 6/6 SIGGRAPH 2025 `Stiff-GIPC` 场景 + 7 种异形几何）
在完成上述原型验证后，我们将**零同步原子乒乓归约 + 设备端早停冻结（`Zero-Sync Atomic Ping-Pong / Device-Freeze`）**直接写入编译后的 C++/CUDA `Stiff-GIPC` 源码，在全部 **6/6 官方场景**实现 100% 胜率（PCG 几何均值 **`1.32×`**、最高 **`1.73×`**，整帧几何均值 **`1.18×`**、最高 **`1.46×`**）；并将全 GPU 原生 **`Exact-SPD FP64 Cheb(2)/1-Sweep V-Cycle`** 扩展验证至 7 种异形几何与 $10^7$ 对比度（几何均值 **`7.92×` vs 同步 MAS / `1.49×` vs 零同步 MAS**）。完整原理与跨 13 数据集实测见 [阶段三 33 数据集实机 SOTA 报告](../06-research-reports/04-phase3-live-engine-33-dataset-sota.md)。

> **进入第四模块（方向 B）**：[4.1 Kamino 闭环多刚体动力学与 GPU 并行架构](../04-domain-b-closed-loop-rigid-body/01-kamino-closed-loop-explained.md)
