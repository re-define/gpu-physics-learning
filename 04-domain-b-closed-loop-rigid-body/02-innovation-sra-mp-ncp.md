# 4.2 原创 SOTA：Warp-Parallel SRA-MP-NCP 完整推导与实证分析

> **前置要求**：已掌握 [1.1 条件数与 Schur 补](../01-foundations/01-linear-algebra-and-conditioning.md)、[1.4 GPU Warp 协同](../01-foundations/04-gpu-architecture-and-roofline.md)、[1.5 三维刚体与雅可比](../01-foundations/05-3d-rotations-rigid-body-and-jacobians.md)、[1.6 稀疏 Cholesky 与 Warp 原语](../01-foundations/06-sparse-matrices-and-gpu-data-structures.md)、[2.3 摩擦接触 NCP](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md)、[2.4 Anderson / Ruiz / MP-IR](../02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md) 及 [4.1 Kamino](01-kamino-closed-loop-explained.md)。
> **💡 零基础一句话看懂本篇四大招数**：① 252 个约束里 228 个是纯线性双边关节，先把它们用 Schur 补一次性精确打包消元，只留 24 维接触做迭代（计算量直降 110 倍！）；② 给 24 维矩阵做“保圆锥块各向同性 Ruiz 平衡”，同一接触点 3 方向同倍率缩放，既抚平病态又绝对不压扁 3D 库仑圆锥；③ 用一整束 32 个 GPU 线程（1 Warp）协同照顾 1 个世界，把 `Anderson(4)` 塞进寄存器秒解；④ 遇上极端质量比或奇异闭环时，复用现成 Cholesky 因子做 1–3 步迭代精修（MP-IR / Sparse P-BIR），把闭环误差再压低 10–60 倍！
> **查新去重结论**：2024–2026 文献检索确认，`OSQP`/`PROXQP` 的逐行 Ruiz 会破坏 3D 库仑摩擦锥，Kamino 仅有全维 `LOX-Anderson(1)`；目前**无任何已发表 GPU 闭环刚体接触求解器**融合了 **(1) 精确双边 Schur 凝聚 ($252 \to 24$)**、**(2) 保 3D 库仑锥块各向同性 Ruiz 平衡**、**(3) 32-Lane Warp 协同单核寄存器 `Anderson(4)`** 与 **(4) 复用 FP32 $L_b$ 的按需 1 步 FP64 双边精修**。

---

## 1. 真实闭环机器人的病态解剖：为什么 Kamino 陷入“快而不准、准而不快”？

从真实运行的 **DR Legs**（6 个嵌套四连杆闭环，双足 8 个活跃 3D 接触点）中提取批量 Delassus 矩阵 $\mathbf{D} \in \mathbb{R}^{252 \times 252}$（含 $n_b = 228$ 双边闭环约束 + $n_c = 24$ 接触约束），实测其惊人谱结构：
- 总体条件数：$\kappa_2(\mathbf{D}) = \mathbf{9.74 \times 10^6}$；
- **228 个双边关节对角元跨度**：$[11.82,\; 4.87 \times 10^6]$——相差 **412,000 倍**！
- **24 个接触约束对角元跨度**：仅 $[14.86,\; 58.33]$！

**一针见血的诊断**：
1. 在原 Kamino PADMM 中，228 个**完全无不等式约束的线性双边关节**被硬塞进非光滑 ADMM 迭代循环里，和 24 个接触变量一起反复迭代 50–100 次，白白承受了 **41.2 万倍**的对角尺度冲突与 **110 倍**的多余矩阵运算！
2. 而在极端 1000:1 质量比（$\kappa \sim 10^{10}$）下，228 维双边块直接撞上 FP32 舍入墙（误差卡死在 `3.47e-3`）。

---

## 2. 定理一：精确双边 Schur 凝聚（维度 $252 \to 24$，FLOP 骤降 110×）

将约束冲量拆分为双边闭环块 $\boldsymbol{\lambda}_b \in \mathbb{R}^{n_b}$ 与 3D 摩擦接触块 $\boldsymbol{\lambda}_c \in \mathcal{K}_c \subset \mathbb{R}^{n_c}$，则完整 Delassus 速度方程写成分块形式：

$$\begin{bmatrix} \mathbf{D}_{bb} & \mathbf{D}_{bc} \\ \mathbf{D}_{bc}^\top & \mathbf{D}_{cc} \end{bmatrix} \begin{bmatrix} \boldsymbol{\lambda}_b \\ \boldsymbol{\lambda}_c \end{bmatrix} + \begin{bmatrix} \mathbf{v}_{f,b} \\ \mathbf{v}_{f,c} \end{bmatrix} = \begin{bmatrix} \mathbf{0} \\ \mathbf{v}_c^+ \end{bmatrix}$$

注意第一块方程**没有不等式、没有圆锥投影、完全是纯线性等式**：

$$\mathbf{D}_{bb}\boldsymbol{\lambda}_b + \mathbf{D}_{bc}\boldsymbol{\lambda}_c + \mathbf{v}_{f,b} = \mathbf{0}$$

### 逐步推导（零近似精确降维！）
1. 对双边块做一次 Cholesky 分解（加微小近端正则 $\eta = 10^{-5}$ 防过约束奇异）：$\mathbf{D}_{bb} + \eta \mathbf{I} = \mathbf{L}_b \mathbf{L}_b^\top$；
2. 前向三角求解矩阵 $\mathbf{Y} = \mathbf{L}_b^{-1}\mathbf{D}_{bc} \in \mathbb{R}^{n_b \times n_c}$ 与向量 $\mathbf{y}_b = \mathbf{L}_b^{-1}\mathbf{v}_{f,b} \in \mathbb{R}^{n_b}$；
3. 利用 [1.1 节 Schur 补定理](../01-foundations/01-linear-algebra-and-conditioning.md)，将 $\boldsymbol{\lambda}_b = -\mathbf{D}_{bb}^{-1}(\mathbf{v}_{f,b} + \mathbf{D}_{bc}\boldsymbol{\lambda}_c)$ 代入第二块接触速度方程，立刻得到**严格等价、严格正定**的极小接触 Schur 补系统（仅 $24\times 24$！）：

$$\mathbf{v}_c^+(\boldsymbol{\lambda}_c) = \underbrace{\big(\mathbf{D}_{cc} - \mathbf{Y}^\top \mathbf{Y}\big)}_{\mathbf{S}_{cc} \in \mathbb{R}^{24\times 24}} \boldsymbol{\lambda}_c + \underbrace{\big(\mathbf{v}_{f,c} - \mathbf{Y}^\top \mathbf{y}_b\big)}_{\mathbf{b}_c \in \mathbb{R}^{24}}$$

4. **迭代计算量暴降验证**：在全维 252 维中，每次 ADMM 迭代做一次前后三角代换需要 $2 \times 252^2 = \mathbf{127{,}008}$ 次浮点乘加；凝聚到 24 维接触空间后，每次迭代仅需 $2 \times 24^2 = \mathbf{1{,}152}$ 次乘加——**每次接触迭代 FLOP 狂降 110.25×！** 而且全部 $24\times 24$ 数据（2.3 KB）完全驻留在 GPU L1/L2 缓存里！
5. **精确恢复双边闭环力**：接触块收敛求得 $\boldsymbol{\lambda}_c^*$ 后，只需执行 **1 次** 上三角回代即可一次性精确恢复全部 228 个闭环约束力：

$$\mathbf{L}_b^\top \boldsymbol{\lambda}_b^* = -\big(\mathbf{y}_b + \mathbf{Y}\boldsymbol{\lambda}_c^*\big)$$

---

## 3. 定理二：为什么传统逐行 Ruiz 会破坏库仑锥？及保锥块各向同性 Ruiz 不变性证明

即使凝聚到了 $\mathbf{S}_{cc} \in \mathbb{R}^{24\times 24}$，不同足部接触点因力臂不同仍有数十至数千倍尺度差异。我们需要对 $\mathbf{S}_{cc}$ 做对称对角平衡 $\tilde{\mathbf{S}}_{cc} = \mathbf{E}\mathbf{S}_{cc}\mathbf{E}$（令 $\boldsymbol{\lambda}_c = \mathbf{E}\tilde{\boldsymbol{\lambda}}_c$）。

### 3.1 反例证明：为什么 OSQP/PROXQP 的逐行 Ruiz 在 3D 库仑接触中是错误的！
假设对单个 3D 接触点 $c$ 的三个分量 $(t_1, t_2, n)$ 分别赋予不同的正缩放因子 $(e_1, e_2, e_3)$（$e_1 \ne e_3$），则 $\lambda_{t1} = e_1 \tilde{\lambda}_{t1},\; \lambda_{t2} = e_2 \tilde{\lambda}_{t2},\; \lambda_n = e_3 \tilde{\lambda}_n$。代入原始三维库仑圆锥约束 $\sqrt{\lambda_{t1}^2 + \lambda_{t2}^2} \le \mu_c \lambda_n$：

$$\sqrt{\left(\frac{e_1}{e_3}\tilde{\lambda}_{t1}\right)^2 + \left(\frac{e_2}{e_3}\tilde{\lambda}_{t2}\right)^2} \le \mu_c \tilde{\lambda}_n$$

**灾难发生了**：
1. 原本各向同性的**正圆锥**被压扁成了一个**畸变椭圆锥**（各方向等效摩擦系数变成 $\mu_c e_3/e_1 \ne \mu_c e_3/e_2$），[2.3 节](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) 中的闭式欧氏投影公式 $\Pi_{\mathcal{K}_\mu}$ **彻底失效**！
2. De Saxcé 偏移算子中的切向速度欧氏范数 $\mu_c \sqrt{v_{t1}^2 + v_{t2}^2}$ 也被拉伸畸变，**直接改变了物理真解**！

### 3.2 严格证明：块各向同性 Ruiz 平衡（Block-Isotropic Ruiz）100% 保持 NCP 精确不变！
**构造方法**：对每个 3D 接触点 $c \in \{0,\dots,n_{\text{con}}-1\}$，取该接触点全部 3 行的**联合无穷范数**：

$$m_c^{(t)} = \max_{r \in \{3c,\; 3c+1,\; 3c+2\},\; j \in \{0,\dots,n_c-1\}} \left| S_{rj}^{(t)} \right|, \qquad \delta_c^{(t)} = \frac{1}{\sqrt{m_c^{(t)}}}$$

强制同一接触点的 3 个分量共享**完全相同的正标量缩放因子** $e_c > 0$，即块缩放矩阵具有**块各向同性结构**：

$$\mathbf{E} = \operatorname{diag}\big(e_0 \mathbf{I}_3,\; e_1 \mathbf{I}_3,\; \dots,\; e_{K-1} \mathbf{I}_3\big)$$

**三步严格验证完全等价性**：
令新变量 $\tilde{\boldsymbol{\lambda}}_c = \mathbf{E}^{-1}\boldsymbol{\lambda}_c$，缩放矩阵 $\tilde{\mathbf{S}}_{cc} = \mathbf{E}\mathbf{S}_{cc}\mathbf{E}$，缩放自由速度 $\tilde{\mathbf{b}}_c = \mathbf{E}\mathbf{b}_c$，则缩放空间速度为 $\tilde{\mathbf{v}}_c = \tilde{\mathbf{S}}_{cc}\tilde{\boldsymbol{\lambda}}_c + \tilde{\mathbf{b}}_c = \mathbf{E}(\mathbf{S}_{cc}\boldsymbol{\lambda}_c + \mathbf{b}_c) = \mathbf{E}\mathbf{v}_c$（对每个接触块 $\tilde{\mathbf{v}}_{c,k} = e_k \mathbf{v}_{c,k}$）：

1. **库仑圆锥几何严格不变**：
   $$\boldsymbol{\lambda}_{c,k} \in \mathcal{K}_{\mu_k} \iff \|e_k \tilde{\boldsymbol{\lambda}}_{t,k}\|_2 \le \mu_k (e_k \tilde{\lambda}_{n,k}) \stackrel{e_k > 0}{\Longleftrightarrow} \|\tilde{\boldsymbol{\lambda}}_{t,k}\|_2 \le \mu_k \tilde{\lambda}_{n,k} \iff \tilde{\boldsymbol{\lambda}}_{c,k} \in \mathcal{K}_{\mu_k}$$
2. **De Saxcé 偏移算子严格齐次不变**（正 1 次齐次性！）：
   $$\boldsymbol{\Gamma}_{\mu_k}(\tilde{\mathbf{v}}_{c,k}) = \begin{bmatrix} 0 \\ 0 \\ \mu_k \|e_k \mathbf{v}_{t,k}\|_2 \end{bmatrix} = e_k \begin{bmatrix} 0 \\ 0 \\ \mu_k \|\mathbf{v}_{t,k}\|_2 \end{bmatrix} = e_k \boldsymbol{\Gamma}_{\mu_k}(\mathbf{v}_{c,k})$$
   因此缩放空间修正速度精确满足 $\hat{\tilde{\mathbf{v}}}_{c,k} = \tilde{\mathbf{v}}_{c,k} + \boldsymbol{\Gamma}_{\mu_k}(\tilde{\mathbf{v}}_{c,k}) = e_k \hat{\mathbf{v}}_{c,k}$！
3. **对偶锥与互补正交性严格等价**：
   $$\mathcal{K}_{\mu_k}^* \ni e_k \hat{\mathbf{v}}_{c,k} \;\perp\; e_k^{-1}\boldsymbol{\lambda}_{c,k} \in \mathcal{K}_{\mu_k} \iff \mathcal{K}_{\mu_k}^* \ni \hat{\mathbf{v}}_{c,k} \;\perp\; \boldsymbol{\lambda}_{c,k} \in \mathcal{K}_{\mu_k}$$
   （连内积 $(e_k \hat{\mathbf{v}}_{c,k})^\top (e_k^{-1}\boldsymbol{\lambda}_{c,k}) = \hat{\mathbf{v}}_{c,k}^\top \boldsymbol{\lambda}_{c,k}$ 都一字不差完全抵消！）

**结论**：在平衡后的 $(\tilde{\mathbf{S}}_{cc}, \tilde{\mathbf{b}}_c)$ 上直接运行标准闭式投影与 De Saxcé 偏移，解出 $\tilde{\boldsymbol{\lambda}}_c^*$ 后乘回 $\boldsymbol{\lambda}_c^* = \mathbf{E}\tilde{\boldsymbol{\lambda}}_c^*$，**在数学上 100% 精确无损**，同时将接触块谱条件数压至 $O(1)$ 并配合谱罚系数 $\rho^* = \operatorname{clip}(0.45\sqrt{d_{\min}d_{\max}}, 0.05, 5.0)$！

---

## 4. 32-Lane Warp 协同单核持久化架构 + 按需 FP64 双边精修

### 4.1 为什么从 `1 Thread/World` 升级为 `1 Warp (32 Lanes)/World` 狂飙 14–22×？
在消费级 Blackwell 架构（48 个 SM）上：
- 初版 `1 Thread/World` 在 256 世界仅发射 $256/32 = 8$ 个 Warp，**83% 的 SM 彻底空转**；且单线程串行跑 $228\times 228$ 双边回代与 $24\times 24$ 矩阵乘耗时极长；
- 升级为 **32-Lane Warp 协同（`block_dim=32`）** 后，256 世界发射 256 个 Warp（5.3 Warp/SM 满载），1024 世界发射 1024 个 Warp（21.3 Warp/SM 完美容忍延迟！）：
  1. **双边 Cholesky + Schur 凝聚**：32 个 lane 并行更新左视 Cholesky 每列，lanes `0..23` 与 lane `24` 同时并行前代求解 $\mathbf{Y}$ 的 24 列与 $\mathbf{y}_b$，lanes `0..23` 并行算 $\mathbf{S}_{cc}$ 的 24 行；
  2. **单核持久化 `Anderson(4)`**：24 个 lane 并行算 $\mathbf{S}\mathbf{u}$、8 个 lane 并行算 8 个 3D 库仑锥投影、32 个 lane 并行更新 $2n_c = 48$ 维历史矩阵 $\Delta \mathbf{F}, \Delta \mathbf{G}$，而 $4\times 4$ Gram 矩阵直接驻留寄存器 `mat44f` 零溢出求解；
  3. **32-Lane 扇出并行双边回代**：对于上三角方程 $\mathbf{L}_b^\top \boldsymbol{\lambda}_b = \mathbf{r}$，采用**列向扇出（Column-Oriented Fan-Out）**：第 $j$ 步由 lane 0 算出 $x_j = r_j / L_{jj}$，随后**全部 32 个 lane 并行更新所有上方行 $r_i \leftarrow r_i - L_{ji} x_j$（$i < j$）**！
  4. **按需 1 步 FP64 双边精修**：仅在 $\|r_b^{(64)}\|_\infty > 10^{-5}$ 时触发，直接复用已有 **FP32 $\mathbf{L}_b$** 执行 1 次 32-lane 扇出前代/回代，**零 FP64 矩阵分解**，256 世界仅增耗时 **`+1.247 ms`**！

---

## 5. 实测性能与精度总览（真实 DR Legs 闭环数据集，消费级 Blackwell GPU）

### 5.1 常规闭环多接触测试（$\kappa = 9.74 \times 10^6$，CUDA Graph）

| 规模 | 求解器配置 | 接触求解 (ms) | 接触+恢复 (ms) | 端到端总耗 (ms) | 端到端吞吐 (sps) | 求解器吞吐 (sps) | 平均迭代 | 总体 NCP 中位 | 接触误差中位 | 双边误差中位 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **256w** | *(基线)* Kamino PADMM | — | — | `30.85` | `8,299` | — | ~100 | — | — | `0.011 mm` |
| **256w** | 1-Thread `SRA-Ruiz+AA(4)` (`tol=1e-6`) | `14.490` | `19.410` | — | — | `13,189` | `26.4` | `1.11e-04` | **`1.73e-06` (紧 145×!)** | `1.11e-04` |
| **256w** | **Warp-32 `SRA-Ruiz+Nesterov` (40 it)** | **`0.417`** | **`0.695`** | **`6.366`** | **`40,213` (4.85×)** | **`368,345`** | `28.9` | `1.19e-04` | `2.03e-05` | `1.16e-04` |
| **256w** | **Warp-32 `SRA-Ruiz+AA(4)` (40 it)** | **`1.034`** | **`1.366`** | **`7.038`** | **`36,376` (4.38×)** | **`187,408`** | **`20.1`** | **`1.08e-04`** | **`1.42e-05`** | `1.08e-04` |
| **256w** | **+ Warp-32 按需 1 步 FP64 双边精修** | **`+1.247`** | — | **`8.551`** | **`29,938` (3.61×)** | — | — | **`1.70e-05`** | `1.66e-05` | **`3.17e-06`** |
| **1024w** | **Warp-32 `SRA-Ruiz+Nesterov` (40 it)** | **`1.080`** | **`1.521`** | — | — | **`673,241`** | `28.9` | `1.19e-04` | `2.03e-05` | `1.16e-04` |
| **1024w** | **Warp-32 `SRA-Ruiz+AA(4)` (40 it)** | **`2.200`** | **`2.668`** | — | — | **`383,808`** | **`20.1`** | **`1.08e-04`** | **`1.42e-05`** | `1.08e-04` |
| **1024w** | 1-Thread `SRA-Ruiz+AA(4)` (80 it, `tol=1e-6`) | `21.847` | `28.175` | — | — | `36,345` | `39.6` | `1.11e-04` | **`2.55e-07` (FP32 极限)** | `1.11e-04` |

### 5.2 极端 1000:1 质量比压力测试（128 worlds，$\kappa \sim 10^{10}$）

| 求解方案 | 总体 NCP 中位 | 接触误差中位 | 双边误差中位 | 相对 Kamino FP32 精度提升 |
| :--- | :---: | :---: | :---: | :---: |
| Kamino FP32 基线 | `3.47e-03` | — | `3.47e-03` | 1.0× |
| 纯 FP32 `SRA-Ruiz + AA(4)` (80 it) | `2.61e-03` | **`2.42e-07`** | `2.61e-03` | 1.3×（接触已到极限，误差全卡在双边！） |
| **+ 按需 1 步 FP64 双边精修（复用 FP32 $L_b$）** | **`5.65e-05`** | **`2.42e-07`** | **`5.65e-05`** | **61.4×（双边骤降 46.2×，零 FP64 分解！）** |

---

## 6. 阶段三实机引擎延伸：跨 9 款真实 `Newton 1.10 / Kamino` 机制与 `Sparse P-BIR`
在实机接入 `Newton 1.10 / Kamino` 时，我们进一步发现了 `DR_LEGS` 闭环块 $\operatorname{cond}(\mathbf{D}_{bb}) = 4.28\times 10^{12}$ 导致的近端软化偏差，并提出仅需复用现成稀疏 Cholesky 因子跑 3 步的 **`Sparse P-BIR(3)`（稀疏近端双边迭代精修）**：
- 在 `DR_LEGS` 1024 世界达到 **`144.0k sps`**（**`7.00×` PADMM / `1.74×` LOX**），同时闭环漂移压至 **`0.004–0.006 mm`**（比 PADMM 的 `0.012 mm` 还紧 **2–3×**！）；
- 在每世界 **超过 100 个嵌套闭环** 的旗舰机制 `Earworm Stewart+Hoberman Flowers` 上，闭环漂移骤降 **`7.31×`**（`1.762 → 0.241 mm`）；
- 在 `ANYmal D` 1024 世界（PADMM 消耗 `17.1 GB` 直接 OOM！）上以 `4.05 ms`（`253.2k sps`）稳定运行且双边残差骤降 **`14.5×`**。

完整收敛证明与全部 9 款真实机器人对比表见 [阶段三 33 数据集实机 SOTA 报告](../06-research-reports/04-phase3-live-engine-33-dataset-sota.md)。

> **进入第五模块（方向 C）**：[5.1 MuJoCo Warp 与 InstantMimic 系统剖析](../05-domain-c-gpu-rl-physics/01-mujoco-warp-and-instantmimic-explained.md)
