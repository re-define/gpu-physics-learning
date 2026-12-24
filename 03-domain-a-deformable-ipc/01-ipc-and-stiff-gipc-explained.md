# 3.1 IPC 与 Stiff-GIPC 核心算法与完整数学推导

> **前置要求**：已掌握 [1.2 牛顿法](../01-foundations/02-optimization-and-kkt-theory.md)、[1.3 隐式欧拉变分等价与 FEM](../01-foundations/03-computational-mechanics-basics.md)、[1.6 稀疏矩阵与 BSR](../01-foundations/06-sparse-matrices-and-gpu-data-structures.md)、[1.7 碰撞检测与 CCD](../01-foundations/07-collision-detection-bvh-and-ccd.md)、[2.1 PCG](../02-core-solvers/01-pcg-lanczos-and-deflation.md) 与 [2.2 Schwarz 预条件](../02-core-solvers/02-schwarz-multigrid-and-chebyshev.md)。
> **💡 零基础一句话直觉**：IPC 把物体之间加上一层“越贴近斥力越趋近无穷大”的光滑空气垫（对数屏障），再配上“沿轨迹严查不许瞬移穿墙”的雷达（CCD），从而在数学上绝对杜绝穿模；而 `Stiff-GIPC` 把极硬刚体、布料、软体全部统一到同一套 GPU 矩阵求解框架里。
> **阅读目标**：透彻理解现代无穿透接触仿真的基石 **IPC（Li et al., SIGGRAPH 2020）** 以及 GPU 高刚度刚柔耦合标杆 **Stiff-GIPC（Huang et al., SIGGRAPH 2025）** 的全部核心方程与证明，包括对数屏障的 $C^2$ 连续性验证、ABD 仿射体动力学、CE-MAS、**三次应变限制的 6 个解析特征值与天然全局凸性完整推导**，以及对称 SRBK SpMV。

---

## 1. IPC（增量势接触）为什么能“绝对不穿模”？

传统接触求解器（罚函数法、冲量法）在高速度碰撞或极端挤压下，常常出现一个物体直接“穿进”另一个物体的网格内部。**IPC（Incremental Potential Contact）** 通过两大核心机制在数学上**严格证明 100% 无穿透、无翻转**：

### 1.1 紧支 $C^2$ 对数屏障势（Log Barrier Potential）的导数推导
设第 $k$ 对接触图元（点-三角形或边-边）之间的无符号欧氏距离为 $d_k(\mathbf{x}) > 0$，预设接触激活阈值（安全气垫厚度）为 $\hat{d} > 0$。IPC 定义分段屏障函数：

$$b(d) = \begin{cases}
-(d - \hat{d})^2 \ln\left(\dfrac{d}{\hat{d}}\right), & 0 < d < \hat{d} \\
0, & d \ge \hat{d}
\end{cases}$$

我们来**逐行求一阶导数和二阶导数**，验证其为何同时具备三大神级性质：

1. **一阶导数（接触排斥力大小）**：
   $$b'(d) = -2(d - \hat{d})\ln\left(\frac{d}{\hat{d}}\right) - (d - \hat{d})^2 \cdot \frac{1}{d} = -(d - \hat{d})\left[2\ln\left(\frac{d}{\hat{d}}\right) + \frac{d - \hat{d}}{d}\right]$$
   - 当 $d \to \hat{d}^-$：$d - \hat{d} \to 0$，故 $b'(\hat{d}^-) = 0$（接触力在临界边界光滑归零，无跳跃！）；
   - 当 $0 < d < \hat{d}$：$d - \hat{d} < 0$ 且 $\ln(d/\hat{d}) < 0$，括号内两项均为负，前面再乘 $-(d-\hat{d}) > 0$，故 **$b'(d) < 0$**（排斥力 $-b'(d) > 0$ 严格把两物体推开！）；
   - 当 $d \to 0^+$：$b(d) \to +\infty$ 且 $-b'(d) \to +\infty$（无限高能量势垒，任何有限能量都不可能越过 $d=0$ 发生穿透！）。

2. **二阶导数（接触刚度）**：对 $b'(d)$ 再求导：
   $$\begin{aligned}
   b''(d) &= -\left[2\ln\left(\frac{d}{\hat{d}}\right) + 1 - \frac{\hat{d}}{d}\right] - (d - \hat{d})\left[\frac{2}{d} + \frac{\hat{d}}{d^2}\right] \\
   &= -2\ln\left(\frac{d}{\hat{d}}\right) - 3 + \frac{2\hat{d}}{d} + \frac{\hat{d}^2}{d^2} - \frac{\hat{d}}{d} \dots \text{整理合并同次项：} \\
   &= -2\ln\left(\frac{d}{\hat{d}}\right) + \frac{(\hat{d} - d)(3d + \hat{d})}{d^2}
   \end{aligned}$$
   **检验边界 $d \to \hat{d}^-$**：$\ln(1) = 0$ 且 $\hat{d} - d = 0 \implies b''(\hat{d}^-) = 0$！
   这证明了 $b(d)$ 在整个 $(0, +\infty)$ 上**二阶连续可微（$C^2$）**且在 $(0, \hat{d})$ 上**严格凸（$b''(d) > 0$）**！

### 1.2 连续碰撞检测（CCD）过滤线搜索：为何绝不会“一步跨过势垒”？
仅有无限高势垒还不够——在离散牛顿更新 $\mathbf{x} \leftarrow \mathbf{x} + \alpha \mathbf{d}$ 中，如果步长 $\alpha$ 太大，节点可能从墙的左边一瞬间“瞬移”到墙的右边，跨过 $d=0$ 的奇点！

**IPC 的严格无穿透闭环**：
1. 给定当前无穿透构型 $\mathbf{x}_k$ 与牛顿搜索方向 $\mathbf{d}_k$，对所有可能相交的点-面、边-边对运行 **连续碰撞检测（CCD）**，求最小首次碰撞时刻（Time of Impact, TOI）$t_{\text{TOI}} \in (0, 1]$，截断最大允许步长 $\alpha_{\max} = 0.8 \cdot t_{\text{TOI}}$；
2. 从 $\alpha = \alpha_{\max}$ 开始做 Armijo 回溯线搜索，直到增量势 $E(\mathbf{x}_k + \alpha \mathbf{d}_k) < E(\mathbf{x}_k)$。

**归纳证明**：初始构型无穿透 $\xrightarrow{\alpha \le 0.8\,t_{\text{TOI}}}$ 整条线段轨迹 $\mathbf{x}_k + t\mathbf{d}_k$ ($t\in[0,\alpha]$) 严格无穿透 $\xrightarrow{\text{能量单调降}}$ 能量有界 $\implies$ 距离永远严格大于 0！

---

## 2. 仿射体动力学（ABD）：如何把刚体无缝融进 IPC？

模拟齿轮、积木等极刚性物体时，如果用 FEM 网格需要给它设 $E = 10^{10}\text{ Pa}$ 的杨氏模量（条件数灾难！）；如果用传统 $SE(3)$ 刚体旋转，轨迹是弯曲的，非线性 CCD 极其昂贵。

**ABD（Affine Body Dynamics, Lan et al. 2022）的绝妙妥协**：
将第 $j$ 个刚体的所有顶点运动约束为一个**12 自由度线性仿射变换** $\mathbf{q}_j = [\mathbf{p}_j^\top,\; \mathbf{a}_{j1}^\top,\; \mathbf{a}_{j2}^\top,\; \mathbf{a}_{j3}^\top]^\top \in \mathbb{R}^{12}$（3 平移 + $3\times 3$ 仿射矩阵 $\mathbf{A}_j$）：

$$\mathbf{x}_i(\mathbf{q}_j) = \mathbf{A}_j \bar{\mathbf{x}}_i + \mathbf{p}_j = \underbrace{\begin{bmatrix} \mathbf{I}_3 & \bar{x}_{i,1}\mathbf{I}_3 & \bar{x}_{i,2}\mathbf{I}_3 & \bar{x}_{i,3}\mathbf{I}_3 \end{bmatrix}}_{\text{恒定雅可比 } \mathbf{J}_{ij} \in \mathbb{R}^{3\times 12}} \mathbf{q}_j$$

同时施加**正交弹性势**迫使 $\mathbf{A}_j$ 近似保持刚体旋转矩阵（$\mathbf{A}_j^\top \mathbf{A}_j = \mathbf{I}_3$）：

$$\Psi_r(\mathbf{A}_j) = \kappa V_j \left\|\mathbf{A}_j^\top \mathbf{A}_j - \mathbf{I}_3\right\|_F^2$$

**巨大红利**：因为 $\mathbf{x}_i(\mathbf{q}_j)$ 是 $\mathbf{q}_j$ 的**纯线性函数**，刚体表面所有顶点在牛顿步内都走直线！这意味着可以直接复用与 FEM 柔体完全相同的线性 CCD 与 IPC 屏障，将柔体（$\mathbf{x}_s$）与刚体（$\mathbf{q}$）写进同一个统一增量势 $E(\mathbf{q}, \mathbf{x}_s)$ 中耦合求解！

---

## 3. Stiff-GIPC（SIGGRAPH 2025）三大核心创新推导

### 创新一：连通性增强 GPU 多级加性 Schwarz（CE-MAS）
- **原 GPU-MAS 痛点**：用空间 Morton 码分组（子域大小 $N=32$）忽视网格拓扑连通性，容易把相邻但互不相连的多层布料/复杂触手塞进同一个子域，导致聚合粗化失败且 $96\times 96$ 稠密块求逆极贵。
- **CE-MAS 解法**：
  1. 离线用 **METIS 图划分** 按拓扑连通性将网格划分为 $M = \lceil V / (N - N_o) \rceil$ 个高连通子域，并引入对齐映射表 `map / remap`（空槽填 `-1`），使子域尺寸安全缩半至 **$N = 16$**（$48\times 48$ 块求逆计算量按 $O(N^3)$ 骤降 **8×**！）；
  2. 每步在 GPU 上用单个 `uint32` 位掩码编码同子域内网格边与**动态 IPC 接触边**，通过 Shared Memory 迭代位运算（`visited ^= conMask; __ffs(todo)`）极速求连通分量生成粗层映射；
  3. 组装粗层矩阵 $\mathbf{A}_{(l)} = \mathbf{C}_{(l)}\mathbf{A}\mathbf{C}_{(l)}^\top$ 时，因同子域节点几乎全归属同一超节点，先在寄存器用 **Warp Reduction** 合并整个子域，再极少次 `atomicAdd` 写回粗层，预计算提速高达 **7.17×**。

### 创新二：具备解析特征系统的 $C^2$ 连续三次应变限制（完整凸性证明！）
模拟布料时，降低膜刚度避免“膜锁定”会导致布料过度拉长。前作 C-IPC 使用对数屏障应变限制，但缺乏解析特征系统（每单元必须跑昂贵数值 SVD）且必须做 GPU 敌意的回溯线搜索过滤。

Stiff-GIPC 基于各向异性第五不变量 $I_5(\mathbf{F}, \mathbf{n}) = \mathbf{n}^\top \mathbf{F}^\top \mathbf{F}\mathbf{n} = \|\mathbf{F}\mathbf{n}\|_2^2$（即沿经/纬方向 $\mathbf{n}$ 的拉伸比平方），提出**截断三次应变限制能**：

$$\Psi_{\text{SL}}^*(\mathbf{F}) = \lambda' a_t \, S(I_5) \left(\sqrt{I_5} - 1\right)^3, \qquad S(I_5) = \begin{cases} 1, & I_5 > 1 \text{（拉伸）} \\ 0, & I_5 \le 1 \text{（压缩）} \end{cases}$$

**下面我们逐行求导并证明其 6 个特征值严格为正（天然全局凸，零 SVD！）**：

令 $s = \sqrt{I_5} > 1$（即 $I_5 = s^2,\; \frac{ds}{dI_5} = \frac{1}{2s}$），省略正常数因子 $\lambda' a_t$，记 $\psi(I_5) = (s - 1)^3$：

1. **求一阶导数 $\frac{\partial \psi}{\partial I_5}$**：
   $$\frac{\partial \psi}{\partial I_5} = 3(s - 1)^2 \cdot \frac{1}{2s} = \frac{3(s - 1)^2}{2s}$$
   *(检验 $s \to 1^+$：$\psi'(1^+) = 0$！)*

2. **求二阶导数 $\frac{\partial^2 \psi}{\partial I_5^2}$**：
   $$\begin{aligned}
   \frac{\partial^2 \psi}{\partial I_5^2} &= \frac{d}{ds}\left(\frac{3(s-1)^2}{2s}\right) \cdot \frac{1}{2s} \\
   &= \frac{3}{2} \cdot \frac{2(s-1)s - (s-1)^2}{s^2} \cdot \frac{1}{2s} \\
   &= \frac{3(s - 1)(s + 1)}{4 s^3} = \frac{3(I_5 - 1)}{4 I_5^{3/2}}
   \end{aligned}$$
   *(检验 $s \to 1^+$：$\psi''(1^+) = 0$！**严格 $C^2$ 连续！**)*

3. **代入 $I_5$ 类各向异性势能的解析特征值通式**（Smith et al. 2019 / Kim 2020）：
   对 $3\times 2$ 膜变形梯度 $\mathbf{F}$（共 6 个自由度），单方向 $\mathbf{n}_*$ 贡献 3 个非零特征值：
   - 沿拉伸主方向的特征值 $e_1 = 4 I_5 \frac{\partial^2 \psi}{\partial I_5^2} + 2 \frac{\partial \psi}{\partial I_5}$：
     $$e_1 = 4 s^2 \cdot \frac{3(s-1)(s+1)}{4s^3} + 2 \cdot \frac{3(s-1)^2}{2s} = \frac{3(s-1)\big[(s+1) + (s-1)\big]}{s} = \frac{3(s-1)\cdot 2s}{s} = \mathbf{6(\sqrt{I_5} - 1) > 0}$$
   - 垂直于拉伸主方向的两个重根特征值 $e_{2,3} = 2 \frac{\partial \psi}{\partial I_5}$：
     $$e_{2,3} = \mathbf{\frac{3(\sqrt{I_5} - 1)^2}{\sqrt{I_5}} > 0}$$

**辉煌的数学推论**：
由于经纬方向 $\mathbf{n}_u \perp \mathbf{n}_v$，全部 6 个特征值在拉伸态（$I_5 > 1$）下**恒严格大于 0**，在压缩态（$I_5 \le 1$）下恒为 0！因此 $\Psi_{\text{SL}}$ **天然全局凸，Hessian 处处严格半正定（PSD），根本不需要做任何特征分解或 PSD 截断**，直接按闭式向量外积写出 Hessian：

$$\mathbf{H}_{\text{SL},*} = 3S(I_5)\left(1 - \frac{1}{\sqrt{I_5}}\right)\left(\sqrt{I_5} - 1\right)(\mathbf{n}_*\mathbf{n}_*^\top \otimes \mathbf{I}_3) + \frac{3S(I_5)(I_5 - 1)}{I_5^{3/2}}\,\mathbf{f}_*\mathbf{f}_*^\top$$

### 创新三：两层哈希规约组装与对称 SRBK SpMV
- **两层规约**：在 ABD-ABD 接触组装中，先按节点对 64-bit 哈希 `(r<<32)|c` 合并共享同一节点对的所有 $3\times 3$ 接触块，**仅执行一次** $\mathbf{J}_r^\top \tilde{\mathbf{C}}\mathbf{J}_c$ 投影到 $12\times 12$ 仿射块，再拆成 16 个 $3\times 3$ 块统一走第二层哈希规约，避开海量冗余矩阵乘与原子写冲突（较单层规约提速 ~5×）。
- **对称 SRBK SpMV**：全局矩阵仅存储**上三角 + 对角**的有序 $3\times 3$ 块。一次读取块 $\mathbf{H}_{bj}$ 到寄存器后，既按行用 Warp 分段规约累加 $\mathbf{H}_{bj}\mathbf{v}_j \to \mathbf{y}_b$，又在寄存器内直接复算转置乘 $\mathbf{H}_{bj}^\top \mathbf{v}_b \to \mathbf{y}_j$！**显存读取量直接砍半**，比通用 cuSparse BSR 快 **1.85×–2.0×**！

---

## 4. Stiff-GIPC 尚未解决的四大痛点（引出我们的原创 SOTA）

尽管 Stiff-GIPC 极其出色，但通过源码审计与极限刚度测试，我们发现了四个尚未攻克的瓶颈：
1. **PCG 每步 2 次阻塞主机同步**（回传 `p^T A p` 与 `r^T z`），在中等规模网格上白白吃掉超过 50% 墙钟耗时；
2. **非重叠 MAS 在 $10^5\text{–}10^6$ 异质刚度与跨簇接触下失速**（残差停滞在 $10^{-1}\text{–}10^0$）；
3. **跨牛顿步永远冷启动且固定死磕高精度容差**，无视相邻牛顿步间大量刚性模态高度相似、且前期活跃接触集剧烈变化；
4. **未利用 FP32 L2 驻留单归约流水线 + FP64 外层精修** 的现代 GPU 微架构红利。

这些痛点将在下一篇 [3.2 原创 SOTA：Ritz-Cheb-IPC](02-innovation-ritz-cheb-ipc.md) 中逐一攻破！
