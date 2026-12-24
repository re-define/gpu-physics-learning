# 0.0 零基础总导读：物理引擎 1 帧全流程、数学记号速成与全书术语速查手册

> **给零基础读者的定心丸**：如果你看到 $\mathbf{J}\mathbf{M}^{-1}\mathbf{J}^\top$、$\nabla^2 \Psi(\mathbf{x})$、`KKT`、`Warp`、`Schur 补` 这些词感到发怵，完全正常——**任何专家在第一天看到它们时都一样**。本手册专门作为全书的“第 0 课”和“随身字典”：用 15 分钟先帮你建立**物理仿真到底在算什么**的全局画面，再把全书用到的数学记号和专有名词逐一翻译成直白语言。以后读任何章节卡壳时，随时翻回这里查表即可！

---

## 1. 先看全景：GPU 物理引擎在“1 帧画面”里到底干了什么？

当你玩游戏或看机器人仿真视频时，屏幕每秒刷新 60 帧（每帧约 `16.7 ms`）。在这短短十几毫秒内，物理引擎会把时间切成更小的**时间步（Time Step / Substep）** $\Delta t$（例如 $\Delta t = 1/200\text{ s} = 5\text{ ms}$），在每一个时间步里循环执行一条高度统一的“五段式流水线”：

```mermaid
flowchart LR
    S1["1. 自由预测<br/>只看惯性和重力/控制力<br/>算出“没有碰撞时”物体想去哪"] --> S2["2. 碰撞检测<br/>Broad-Phase (LBVH) 粗筛<br/>Narrow-Phase / CCD 精算接触点"]
    S2 --> S3["3. 组装数学方程<br/>把弹性、关节、摩擦写成<br/>线性系统 Ax=b 或约束优化问题"]
    S3 --> S4["4. GPU 核心求解器 (最耗时!)<br/>PCG / V-Cycle / ADMM / Newton<br/>算出每个物体的位移或接触反力"]
    S4 --> S5["5. 状态积分更新<br/>更新位置 x、四元数 q、速度 v<br/>输出下一帧画面或 RL 奖励"]
```

**用一句大白话概括物理仿真的本质**：
> 第 1 步先假装世界里没有障碍物、没有关节拉扯，让所有物体按牛顿惯性各自飞一小步；第 2 步检查“哎呀，谁撞到地板了？谁的关节快脱臼了？布料是不是要穿模了？”；第 3 步把这些“不能穿模、不能拉断、要遵守摩擦力”的规则写成数学方程；**第 4 步（全书最核心的战场！）** 在 GPU 上以微秒/毫秒级速度把方程解出来，求出刚好能顶住碰撞、拉住关节的力或位移；第 5 步把物体挪到新位置，一帧结束！

### 本仓库三大前沿方向分别对应哪一类“难啃的骨头”？
| 方向 | 典型物理对象 | 最难的数学/计算痛点 | 代表基线与我们的原创 SOTA |
| :--- | :--- | :--- | :--- |
| **方向 A** | 极硬塑料/金属与软硅胶、高密布料混合碰撞 | 刚度相差 $10^5\text{–}10^7$ 倍 + 绝对不允许穿模 $\implies$ 超大型稀疏病态方程 $\mathbf{A}\mathbf{x}=\mathbf{b}$ | `Stiff-GIPC` $\to$ `Ritz-Cheb-IPC` + `Zero-Sync Atomic PCG` + `Cheb(2)-V-Cycle` |
| **方向 B** | 带闭环连杆的双足/四足/并联机器人硬接触 | 闭环过约束（矩阵条件数达 $10^7\text{–}10^{12}$）+ 非光滑三维库仑摩擦锥 | `Kamino (Newton)` $\to$ `Warp-Parallel SRA-MP-NCP` + `Sparse P-BIR` |
| **方向 C** | 同时跑 2,048–4,096 个并发机器人的强化学习训练 | 每步只耗时几毫秒，CPU 启动延迟与“少数重接触世界拖慢整张 GPU”成主瓶颈 | `MuJoCo Warp / InstantMimic` $\to$ `WC-Mimic` (`BA-WarmStart / TriGuard` + `LPT WC-Newton`) |

---

## 2. 零基础数学记号 10 分钟速成

只要读懂下面这 5 张卡片，后面所有章节的公式都能逐项拆解、不再发怵。

### 卡片 1：标量、向量与矩阵的排版约定
全书严格遵守统一的视觉排版规则，一眼就能分清变量的维度：
- **普通斜体字母**（如 $a, h, \alpha, \lambda, m, \mu$）：**标量**（单个实数，例如质量 $m=2.5\text{ kg}$、时间步 $h=0.005\text{ s}$）；
- **加粗小写字母**（如 $\mathbf{x}, \mathbf{v}, \mathbf{g}, \boldsymbol{\lambda}$）：**列向量**（一竖排实数，默认维度为 $n \times 1$）。例如 3D 空间里的一个点坐标 $\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} \in \mathbb{R}^3$；
- **加粗大写字母**（如 $\mathbf{A}, \mathbf{M}, \mathbf{J}, \mathbf{H}$）：**矩阵**（二维数表）。例如 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 表示有 $m$ 行、$n$ 列的实矩阵，第 $i$ 行第 $j$ 列元素记作 $A_{ij}$；
- **转置（Transpose）** $\mathbf{x}^\top, \mathbf{A}^\top$：把竖排变成横排，或把矩阵行列互换（$(A^\top)_{ij} = A_{ji}$）。

> **必记两条转置与求逆穿脱法则**（“穿鞋先穿袜，脱鞋先脱鞋”）：
> $$(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top \mathbf{A}^\top, \qquad (\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}$$

### 卡片 2：内积、外积、二次型与向量范数
设两个 $n$ 维列向量 $\mathbf{u} = [u_1, \dots, u_n]^\top$ 和 $\mathbf{v} = [v_1, \dots, v_n]^\top$：

| 记号 | 名称 | 展开定义 | 几何/物理直觉 |
| :---: | :--- | :--- | :--- |
| $\mathbf{u}^\top \mathbf{v}$ 或 $\langle \mathbf{u}, \mathbf{v} \rangle$ | **内积（点积）** | $\sum_{i=1}^n u_i v_i$（结果是 **1 个标量**） | 衡量两向量的对齐程度；$=0$ 表示严格垂直（正交）；力 $\mathbf{f}^\top \mathbf{v}$ 是功率！ |
| $\mathbf{u}\mathbf{v}^\top$ | **外积（秩-1 矩阵）** | 第 $(i,j)$ 元为 $u_i v_j$（结果是 **$n\times n$ 矩阵**） | 常见于谱分解 $\sum \lambda_i \mathbf{q}_i \mathbf{q}_i^\top$ 与增量更新（如 BFGS/Hessian） |
| $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ | **二次型** | $\sum_{i=1}^n \sum_{j=1}^n A_{ij} x_i x_j$（结果是 **1 个标量**） | 物理上几乎永远对应**能量**！如动能 $\frac{1}{2}\mathbf{v}^\top \mathbf{M}\mathbf{v}$、弹簧弹性势能 $\frac{1}{2}\mathbf{x}^\top \mathbf{K}\mathbf{x}$ |
| $\|\mathbf{x}\|_2$ | **欧氏 2-范数** | $\sqrt{x_1^2 + x_2^2 + \dots + x_n^2}$ | 向量在几何空间中的真实长度（勾股定理推广） |
| $\|\mathbf{x}\|_\infty$ | **无穷范数（最大范数）** | $\max_{i} |x_i|$ | 衡量“最差的那一个分量偏了多少”（常用来检查最严苛的接触残差！） |
| $\|\mathbf{A}\|_F$ | **Frobenius 范数** | $\sqrt{\sum_{i,j} A_{ij}^2}$ | 把矩阵所有元素拉直成一维向量后的 2-范数（FEM 变形梯度能量常用） |
| $\|\mathbf{x}\|_{\mathbf{A}}$ | **$\mathbf{A}$-能量范数** | $\sqrt{\mathbf{x}^\top \mathbf{A} \mathbf{x}}$（要求 $\mathbf{A} \succ \mathbf{0}$） | 用物理刚度/能量作为“尺子”来量误差，PCG 的核心度量 |

### 卡片 3：多元微积分三剑客——梯度、雅可比与 Hessian
在高中我们学过一元函数 $f(x)$ 的一阶导数 $f'(x)$（斜率）和二阶导数 $f''(x)$（凹凸曲率）。进入多维物理世界（例如一块布有 $n = 30{,}000$ 个坐标变量），它们对应升级为三个核心概念：

1. **梯度（Gradient）** $\nabla f(\mathbf{x}) \in \mathbb{R}^n$：把标量函数 $f(\mathbf{x})$ 对每个变量 $x_i$ 的偏导数排成一列向量：
   $$\nabla f(\mathbf{x}) = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix}$$
   - **直觉**：如果你站在能量山坡上，$\nabla f$ 指向**上坡最陡**的方向，$-\nabla f$ 指向**下坡最陡**的方向。在物理学里，**保守力等于势能的负梯度** $\mathbf{f} = -\nabla \Psi(\mathbf{x})$（物体永远想往势能更低的地方滚！）。

2. **雅可比矩阵（Jacobian）** $\mathbf{J}(\mathbf{x}) \in \mathbb{R}^{m \times n}$：当函数输出本身也是向量 $\mathbf{c}(\mathbf{x}) = [c_1(\mathbf{x}), \dots, c_m(\mathbf{x})]^\top$（比如同时检查 $m$ 个关节或接触点的间隙）时，把每个分量的梯度横着排成 $m$ 行：
   $$J_{ij} = \frac{\partial c_i}{\partial x_j}$$
   - **直觉**：它把“物体怎么动（速度 $\dot{\mathbf{x}}$）”线性翻译成“约束间隙怎么变（$\dot{\mathbf{c}} = \mathbf{J}\dot{\mathbf{x}}$）”；反过来，它的转置 $\mathbf{J}^\top \boldsymbol{\lambda}$ 把“接触点上的推力 $\boldsymbol{\lambda}$”自动翻译成“施加在各个物体质心上的力和力矩”（详见 [1.5 节](01-foundations/05-3d-rotations-rigid-body-and-jacobians.md)）！

3. **Hessian 矩阵（黑塞矩阵）** $\mathbf{H}(\mathbf{x}) = \nabla^2 f(\mathbf{x}) \in \mathbb{R}^{n \times n}$：标量函数 $f(\mathbf{x})$ 的全部二阶偏导数排成的方阵：
   $$H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$$
   - **直觉**：它是高维空间的**弯曲程度（切线刚度矩阵）**。你可以把二次函数 $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{A}\mathbf{x} - \mathbf{b}^\top \mathbf{x}$ 记住作为“万能求导模板”：
     $$\nabla\!\left(\frac{1}{2}\mathbf{x}^\top \mathbf{A}\mathbf{x} - \mathbf{b}^\top \mathbf{x}\right) = \mathbf{A}\mathbf{x} - \mathbf{b}, \qquad \nabla^2\!\left(\frac{1}{2}\mathbf{x}^\top \mathbf{A}\mathbf{x} - \mathbf{b}^\top \mathbf{x}\right) = \mathbf{A} \quad (\text{当 } \mathbf{A}=\mathbf{A}^\top)$$
   *(动手验证：当 $n=1$ 时就是 $\frac{d}{dx}(\frac{1}{2}a x^2 - bx) = ax - b$，二阶导就是 $a$！矩阵求导本质上就是把高中一元求导优雅地写成向量形式。)*

### 卡片 4：优化与力学里高频出现的“神秘符号”翻译表
| 符号 | 怎么读 / 什么意思 | 一句话大白话例子 |
| :---: | :--- | :--- |
| $\arg\min_{\mathbf{x}} f(\mathbf{x})$ | 使 $f(\mathbf{x})$ 取最小值的那个**自变量 $\mathbf{x}$** | $\min (x-3)^2 = 0$（最小值是 0），而 $\arg\min (x-3)^2 = 3$（在 $x=3$ 处取到） |
| $\text{s.t.}$ | subject to（受约束于……） | $\min x^2\;\text{s.t.}\; x \ge 2$ 表示“在 $x \ge 2$ 的前提下求 $x^2$ 最小值” |
| $\mathbf{A} \succ \mathbf{0}$ / $\mathbf{A} \succeq \mathbf{0}$ | 矩阵 $\mathbf{A}$ 对称正定（SPD）/ 对称半正定（PSD） | 能量碗开口严格向上（有唯一碗底）/ 碗底可能是平的 |
| $0 \le a \perp b \ge 0$ | **互补条件**：$a \ge 0,\; b \ge 0$ 且 $a \cdot b = 0$ | 盒子与地板：要么离地（间隙 $b>0$，地板推力 $a=0$），要么贴地（$b=0$，$a \ge 0$） |
| $\Pi_{\mathcal{K}}(\mathbf{z})$ | 把向量 $\mathbf{z}$ **欧氏投影**到集合 $\mathcal{K}$ 上 | 在允许集合 $\mathcal{K}$ 中找一个离 $\mathbf{z}$ 欧氏距离最近的点 |
| $\operatorname{diag}(d_1,\dots,d_n)$ | 对角矩阵 | 主对角线放 $d_1,\dots,d_n$，其余位置全为 0 |
| $\operatorname{tr}(\mathbf{A})$ | 矩阵的**迹（Trace）** | 主对角线元素之和 $\sum_i A_{ii}$，恒等于所有特征值之和 $\sum_i \lambda_i$ |
| $\det(\mathbf{A})$ | 矩阵的**行列式（Determinant）** | 矩阵线性变换后的**体积缩放倍数**（$=0$ 表示被压扁降维、矩阵不可逆！） |
| $O(n^2)$ | 算法渐近时间/空间复杂度 | 当问题规模 $n$ 放大 10 倍，计算量大致放大 $10^2 = 100$ 倍 |
| $SO(3)$ / $S^3$ | 三维旋转群 / 四维单位球面（单位四元数） | 分别用 $3\times 3$ 旋转矩阵或 4 个数描述刚体在 3D 空间中的朝向 |

### 卡片 5：怎么高效地阅读后面的数学推导？
1. **永远先抓维度（Shape Check）**：看到任何一行矩阵乘积（如 $\mathbf{J}\mathbf{M}^{-1}\mathbf{J}^\top$），先在心里标维度：若 $\mathbf{J}$ 是 $m\times n$、$\mathbf{M}^{-1}$ 是 $n\times n$，那乘出来一定是 $m\times m$ 的方阵！维度对上了，公式就已经懂了一半。
2. **用 $n=1$ 或 $2\times 2$ 退化法检验**：任何高维矩阵公式，把矩阵想象成普通数字 $a$、转置忽略、逆矩阵写成 $1/a$，看它退化成标量后是不是一眼就能看懂（例如 Schur 补 $D - C A^{-1} B$ 在 $1\times 1$ 下就是高中二元一次方程消元！）。
3. **亲手算完每章的“手算小例子”**：我们在每一章核心推导旁都配了可以直接拿纸笔 1 分钟验算的 $2\times 2$ / $3\times 3$ 数值小例子，亲手算一遍胜过空看十遍证明！

---

## 3. 全书核心专有名词与缩写速查表（按首字母 / 模块分类）

### A. 数学与数值优化类
| 缩写/术语 | 英文全称 | 通俗含义 | 精讲文档 |
| :--- | :--- | :--- | :--- |
| **AA($m$)** | Anderson Acceleration | 用最近 $m$ 步历史残差做最小二乘线性组合，把慢速一阶迭代提速成拟牛顿法 | [2.4 节](02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md) |
| **Chebyshev 平滑** | Chebyshev Polynomial Smoother | 无需串行依赖、100% GPU 并行的高频误差最优多项式消除器 | [2.2 节](02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) |
| **Cholesky ($\mathbf{L}\mathbf{L}^\top$)** | Cholesky Factorization | 把 SPD 矩阵拆成“下三角 $\times$ 上三角”，求解只需 $O(n^2)$ 前代/回代 | [1.1 节](01-foundations/01-linear-algebra-and-conditioning.md) |
| **Deflation（谱消元）** | Spectral Deflation | 提前把最拖后腿的几个极小特征值模态投影清零，压缩有效条件数 | [2.1 节](02-core-solvers/01-pcg-lanczos-and-deflation.md) |
| **EW / CA-EW** | (Contact-Aware) Eisenstat-Walker | 根据外层牛顿进度和接触拓扑变化动态调整内层线性求解容差，拒绝前期过度求解 | [1.2 节](01-foundations/02-optimization-and-kkt-theory.md), [3.2 节](03-domain-a-deformable-ipc/02-innovation-ritz-cheb-ipc.md) |
| **KKT 条件** | Karush-Kuhn-Tucker Conditions | 带等式和不等式约束的优化问题最优解必须满足的四条充要规律 | [1.2 节](01-foundations/02-optimization-and-kkt-theory.md) |
| **Lanczos** | Lanczos Tridiagonalization | 利用 PCG 每步已经算出的标量 $(\alpha_k, \beta_k)$ 零成本构造三对角阵 $\mathbf{T}_m$ 估算特征值 | [2.1 节](02-core-solvers/01-pcg-lanczos-and-deflation.md) |
| **MAS / V-Cycle** | Multilevel Additive Schwarz / V-Cycle | 把大网格切成小块并行求解（细层）+ 打包成粗网格全局求解（粗层）的多级预条件器 | [2.2 节](02-core-solvers/02-schwarz-multigrid-and-chebyshev.md) |
| **MP-IR / P-BIR** | Mixed-Precision / Proximal Bilateral Iterative Refinement | 复用便宜的 FP32 分解，靠极少数高精度残差修正把误差压低 1–2 个数量级 | [2.4 节](02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md), [6.4 节](06-research-reports/04-phase3-live-engine-33-dataset-sota.md) |
| **PCG** | Preconditioned Conjugate Gradient | 求解大型稀疏 SPD 线性方程组 $\mathbf{A}\mathbf{x}=\mathbf{b}$ 的标准王者迭代法 | [2.1 节](02-core-solvers/01-pcg-lanczos-and-deflation.md) |
| **Ruiz 平衡** | Ruiz Matrix Equilibration | 给矩阵行列乘以对角缩放因子，把悬殊 $10^6$ 倍的数值拉齐到 $O(1)$ 附近 | [2.4 节](02-core-solvers/04-anderson-ruiz-and-mixed-precision-ir.md), [4.2 节](04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md) |
| **Schur 补** | Schur Complement | 线性代数里的“精确打包消元术”，可把 252 维闭环问题无损降到 24 维接触问题 | [1.1 节](01-foundations/01-linear-algebra-and-conditioning.md), [4.2 节](04-domain-b-closed-loop-rigid-body/02-innovation-sra-mp-ncp.md) |
| **SPD / $\kappa(\mathbf{A})$** | Symmetric Positive Definite / Condition Number | 对称正定矩阵；条件数 $\lambda_{\max}/\lambda_{\min}$ 衡量方程有多“病态/难解” | [1.1 节](01-foundations/01-linear-algebra-and-conditioning.md) |

### B. 物理仿真、碰撞与机器人控制类
| 缩写/术语 | 英文全称 | 通俗含义 | 精讲文档 |
| :--- | :--- | :--- | :--- |
| **AABB / LBVH** | Axis-Aligned Bounding Box / Linear BVH | 给每个物体套轴对齐长方体盒子，在 GPU 上按 Morton 码排序建树快速粗筛碰撞 | [1.7 节](01-foundations/07-collision-detection-bvh-and-ccd.md) |
| **ABD** | Affine Body Dynamics | 用 12 个仿射自由度（平移+线性矩阵）模拟极硬刚体，可无缝融入 IPC 框架 | [3.1 节](03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) |
| **CCD / ACCD** | (Additive) Continuous Collision Detection | 连续碰撞检测：沿整段位移轨迹找最早撞击时刻 $t_{\text{TOI}}$，杜绝高速薄布穿模 | [1.7 节](01-foundations/07-collision-detection-bvh-and-ccd.md), [3.1 节](03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) |
| **De Saxcé 双势** | De Saxcé Bipotential | 给接触法向速度加一项 $+\mu\|\mathbf{v}_t\|_2$，精准消除凸化摩擦导致的“贴地滑行自动起飞”假象 | [2.3 节](02-core-solvers/03-contact-ncp-coulomb-and-admm.md) |
| **Delassus 矩阵 $\mathbf{D}$** | Delassus Operator ($\mathbf{J}\mathbf{M}^{-1}\mathbf{J}^\top$) | 约束空间里的“有效逆质量矩阵”：某接触点推 1 单位冲量，会引起所有接触点多少速度变化 | [2.3 节](02-core-solvers/03-contact-ncp-coulomb-and-admm.md) |
| **FEM** | Finite Element Method（有限元法） | 把连续软体切成四面体/三角形网格，逐单元算变形梯度 $\mathbf{F}$ 与弹性势能 | [1.3 节](01-foundations/03-computational-mechanics-basics.md) |
| **IPC** | Incremental Potential Contact | 用对数屏障势能 $b(d)$ + CCD 线搜索保证物理仿真**绝对零穿透**的现代范式 | [3.1 节](03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md) |
| **NCP / PADMM** | Nonlinear Complementarity Problem / Proximal ADMM | 非线性互补问题（精确库仑摩擦接触的数学形式）及其抗奇异交替方向求解器 | [2.3 节](02-core-solvers/03-contact-ncp-coulomb-and-admm.md) |
| **PD 控制 / Decimation** | Proportional-Derivative Control / Substep Ratio | 弹簧-阻尼关节控制器 $\tau = K_p(q^*-q) - K_d\dot{q}$；RL 每发 1 次动作、物理连走 $D$ 个子步 | [1.9 节](01-foundations/09-rl-ppo-and-pd-control-basics.md) |
| **PPO / GAE** | Proximal Policy Optimization / Generalized Advantage Est. | 机器人训练最主流的强化学习算法：限制单步策略更新幅度防止训练崩溃 | [1.9 节](01-foundations/09-rl-ppo-and-pd-control-basics.md) |
| **最大坐标 vs 约简坐标** | Maximal vs Reduced Coordinates | 每个刚体独立给 6 自由度+关节约束（擅长闭环）vs 只存关节角（擅长树状 RL） | [1.3 节](01-foundations/03-computational-mechanics-basics.md), [1.5 节](01-foundations/05-3d-rotations-rigid-body-and-jacobians.md) |

### C. GPU 架构与高性能数据结构类
| 缩写/术语 | 英文全称 | 通俗含义 | 精讲文档 |
| :--- | :--- | :--- | :--- |
| **CSR / BSR / SpMV** | Compressed Sparse Row / Block Sparse Row / Sparse Mat-Vec | 只存非零元素的压缩矩阵格式，及 GPU 上最核心的稀疏矩阵乘向量操作 | [1.6 节](01-foundations/06-sparse-matrices-and-gpu-data-structures.md) |
| **CUDA Graph** | CUDA Execution Graph | 把几百个小 GPU 内核录成一张静态图，CPU 只需发 1 次指令，消除微秒级发射墙 | [1.4 节](01-foundations/04-gpu-architecture-and-roofline.md) |
| **FP64 / FP32 / BF16** | Double / Single / Brain Float 16 | 64/32/16 位 IEEE 浮点数：精度、显存带宽占用与消费级 GPU 算力差异悬殊 | [1.8 节](01-foundations/08-floating-point-and-numerical-stability.md) |
| **LPT / 尾波效应** | Longest Processing Time First / Tail-Wave Effect | 把最重的物理世界排最前、轻世界最后填缝，避免收尾时 90% 的 GPU 核心干等少数慢世界 | [1.4 节](01-foundations/04-gpu-architecture-and-roofline.md), [5.2 节](05-domain-c-gpu-rl-physics/02-innovation-wc-mimic.md) |
| **RCM 重排** | Reverse Cuthill-McKee | 重新给网格/约束节点编号，把非零元紧压到主对角线附近，防止稀疏 Cholesky 填满内存 | [1.6 节](01-foundations/06-sparse-matrices-and-gpu-data-structures.md) |
| **Roofline 模型** | Roofline Performance Model | 用“算术强度 FLOP/Byte”一眼判断程序是被算力卡死还是被显存带宽卡死 | [1.4 节](01-foundations/04-gpu-architecture-and-roofline.md) |
| **SM / Warp / CTA** | Streaming Multiprocessor / 32-Thread Lockstep Unit / Thread Block | GPU 三级硬件并行架构：32 个线程打包成 1 个 Warp 同步走同一条指令 | [1.4 节](01-foundations/04-gpu-architecture-and-roofline.md), [1.6 节](01-foundations/06-sparse-matrices-and-gpu-data-structures.md) |

---

> **准备好了吗？现在从地基第一篇正式启程**：[1.1 线性代数与数值病态分析](01-foundations/01-linear-algebra-and-conditioning.md)
