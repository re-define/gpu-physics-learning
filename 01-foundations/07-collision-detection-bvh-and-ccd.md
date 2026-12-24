# 1.7 碰撞检测全链路：AABB、LBVH 宽相、点面/GJK 窄相与连续碰撞检测（CCD）

> **阅读目标**：在任何物理求解器（IPC、Kamino、MuJoCo）开始解方程之前，必须先回答一个问题：**“这一步到底哪两个物体撞上了？接触点和法线在哪？高速薄布会不会一帧直接穿墙？”** 本篇从零讲清现代 GPU 碰撞检测的完整三级管道：**宽相（AABB + Morton 码 + LBVH）$\to$ 窄相（点面/边边距离与 GJK）$\to$ 连续碰撞检测（CCD 与 ACCD）**，并亲手推导出无穿透仿真的数学核心！

---

## 1. 为什么要分成“宽相 + 窄相”两阶段？（一笔组合账）

假设一块精细布料有 $N = 50{,}000$ 个三角形（或者复杂场景里有几万个物体）。如果暴力两两检查每对三角形是否相撞，需要检查：

$$\binom{50{,}000}{2} = \frac{50{,}000 \times 49{,}999}{2} \approx \mathbf{12.5\text{ 亿对}} \text{（每 1 帧！）}$$

而实际上，真正靠得很近、可能相撞的三角形对往往只有 **几千对**（不到百万分之一！）。因此所有现代物理引擎都将碰撞检测拆为两步：
1. **宽相（Broad-Phase）**：用极粗略但极快的几何包围盒，在 $O(N\log N)$ 内过滤掉 99.999% 显然相距十万八千里的物体对，只吐出极少量“潜在碰撞候选对”；
2. **窄相（Narrow-Phase）**：只对这极少量候选对，运行精确几何数学公式，算出精准的最近距离 $d$、接触点坐标 $\mathbf{p}$、接触法线 $\mathbf{n}$ 和穿透深度（或 IPC 屏障势能 $b(d)$）。

---

## 2. 宽相碰撞检测：AABB、Morton Z 序码与 GPU LBVH

### 2.1 AABB（轴对齐包围盒）—— 6 次比较搞定粗筛！
给每个三角形或刚体套一个边与坐标轴 $(x,y,z)$ 平行的最小长方体盒子，只需存 6 个浮点数：最小角 $(\underline{x}, \underline{y}, \underline{z})$ 和最大角 $(\overline{x}, \overline{y}, \overline{z})$。

两个盒子 $A$ 和 $B$ **有重叠**的充要条件极其简单（三个轴同时有交集，仅需 6 次浮点比较！）：

$$(\underline{x}_A \le \overline{x}_B \;\land\; \overline{x}_A \ge \underline{x}_B) \;\;\land\;\; (\underline{y}_A \le \overline{y}_B \;\land\; \overline{y}_A \ge \underline{y}_B) \;\;\land\;\; (\underline{z}_A \le \overline{z}_B \;\land\; \overline{z}_A \ge \underline{z}_B)$$

### 2.2 BVH（层次包围盒树）直觉
把空间里相邻的物体 AABB 打包成一个更大的父 AABB，层层向上合并成一棵二叉树（**Bounding Volume Hierarchy, BVH**）。查询某个物体 $q$ 的碰撞对象时，从树根往下走：
- 如果 $q$ 的 AABB 和某个大分支的父 AABB **根本不重叠**，直接**整棵子树全部跳过**（一刀砍掉几万个无关物体！）；
- 只有重叠时才继续往下钻，直到叶节点。查询复杂度从 $O(N)$ 暴降至 $O(\log N)$！

### 2.3 GPU 上怎么完全并行建树？—— Morton 码与 LBVH（Karras 2012）
在 CPU 上建树常用自顶向下的递归切分，很难在 GPU 上并行。现代 GPU 引擎（`Stiff-GIPC`、NVIDIA Warp `wp.Bvh`、PhysX）采用极其巧妙的 **LBVH（Linear BVH）**：

**核心神技：Morton Z 序空间填充曲线（把 3D 空间坐标压成 1 个整数，同时保持空间局部性！）**
将每个物体 AABB 中心归一化到 $[0, 2^{10}-1]$ 的 10 位整数坐标 $(x, y, z)$，然后把它们的二进制位**交替插空（Bit Interleaving）**拼成一个 30 位无符号整数 $M(x, y, z)$！

#### 🧮 手算 2D Morton 码例子（一眼看穿魔法！）
假设 2D 网格上某物体的整数坐标是 $x = 5$（二进制 `101`）、$y = 3$（二进制 `011`）：
- 把 $x$ 的位放在奇数位、$y$ 的位放在偶数位（或交替交错 $x_2 y_2 x_1 y_1 x_0 y_0$）：
  $$x = \mathbf{1}\;\mathbf{0}\;\mathbf{1}, \qquad y = \underline{0}\;\underline{1}\;\underline{1} \implies \text{Morton 码 } M = \mathbf{1}\underline{0}\mathbf{0}\underline{1}\mathbf{1}\underline{1}_2 = 39$$
- **神奇性质**：空间里靠得很近的两个物体，它们的高位二进制前缀几乎完全相同！
- 因此在 GPU 上只需用极快的 **并行基数排序（Radix Sort）** 按 Morton 码排一遍序：空间上相邻的物体在内存里自动排成一排，而且**相邻叶节点的二进制最长公共前缀（LCP）长度直接唯一决定了整棵二叉树的父子拓扑结构**——几万个树节点可以在 **1 个完全并行的 GPU Kernel** 中瞬间建完（Karras 2012 算法）！

---

## 3. 窄相碰撞检测：点面/边边距离与 GJK 算法

宽相筛出少量候选对后，窄相负责算出精确接触几何。不同物理领域有不同的窄相主力：

### 3.1 可变形体/网格（IPC / `Stiff-GIPC`）：为什么只需点-面（PT）与边-边（EE）？
两个三维三角形网格即将发生碰撞时，几何拓扑学保证：最先接触的几何原语必然归属于且仅归属于以下两种情形之一：
1. **点-三角形（Point-Triangle, PT）**：网格 A 的一个顶点 $\mathbf{p}$ 撞上网格 B 的一个三角形面 $(\mathbf{t}_0, \mathbf{t}_1, \mathbf{t}_2)$；
2. **边-边（Edge-Edge, EE）**：网格 A 的一条棱边 $(\mathbf{e}_0, \mathbf{e}_1)$ 像两根交叉的筷子一样撞上网格 B 的一条棱边 $(\mathbf{e}_2, \mathbf{e}_3)$。

**怎么算点 $\mathbf{p}$ 到三角形 $(\mathbf{t}_0, \mathbf{t}_1, \mathbf{t}_2)$ 的精确最短距离？**
这本质上是一个极其小巧的**带约束二维凸二次规划**！三角形内任意一点都可以写成**重心坐标（Barycentric Coordinates）**形式：

$$\mathbf{q}(u, v) = (1 - u - v)\mathbf{t}_0 + u\,\mathbf{t}_1 + v\,\mathbf{t}_2, \qquad u \ge 0,\; v \ge 0,\; u + v \le 1$$

求最短距离等价于解：

$$\min_{u \ge 0,\; v \ge 0,\; u+v \le 1} \frac{1}{2}\big\|\mathbf{q}(u, v) - \mathbf{p}\big\|_2^2$$

几何上，先将 $\mathbf{p}$ 垂直投影到三角形所在平面：
- 如果垂足落在三角形内部（$u,v \ge 0, u+v \le 1$），最短距离就是**点到面垂距**；
- 否则垂足落在三角形外侧的 6 个 Voronoi 区域之一，最近点必然退化到**某条边或某个顶点**上（直接套用点-线段 / 点-点闭式公式即可！）。

在 IPC 中，求出这个精确最短距离 $d$ 后，直接代进对数屏障势能 $b(d) = -(d - \hat{d})^2 \ln(d / \hat{d})$（当 $d < \hat{d}$ 时激活！），就能自动产出光滑的斥力梯度和正定 Hessian！

### 3.2 凸刚体（Kamino / MuJoCo）：GJK 算法核心直觉
当机器人由胶囊、凸包、盒子、圆柱等凸多面体组成时，怎么快速判断两个任意凸体 $A, B$ 是否相撞并求最近距离？工业界标准答案是 **GJK 算法（Gilbert–Johnson–Keerthi）**。

**神来之笔：闵可夫斯基差（Minkowski Difference）**
定义两个集合的差集：

$$A \ominus B := \{ \mathbf{a} - \mathbf{b} \mid \mathbf{a} \in A,\; \mathbf{b} \in B \}$$

1. **凸性保持**：若 $A, B$ 都是凸集，则 $A \ominus B$ 也必然是凸集；
2. **碰撞等价定理**：$A$ 与 $B$ 相交（存在公共点 $\mathbf{x} \in A \cap B$）$\iff \mathbf{0} = \mathbf{x} - \mathbf{x} \in A \ominus B$！
   更进一步，$A$ 与 $B$ 之间的**最短欧氏距离**恰好等于**原点 $\mathbf{0}$ 到凸体 $A \ominus B$ 的最短距离**！
3. **免显式构造（支撑函数 Support Function）**：我们根本不需要把 $A \ominus B$ 的所有顶点算出来！只要对任意搜索方向 $\mathbf{d}$，分别找 $A$ 沿 $+\mathbf{d}$ 最远的点与 $B$ 沿 $-\mathbf{d}$ 最远的点相减：
   $$S_{A\ominus B}(\mathbf{d}) = \arg\max_{\mathbf{a}\in A}(\mathbf{a}^\top \mathbf{d}) - \arg\max_{\mathbf{b}\in B}(\mathbf{b}^\top (-\mathbf{d}))$$
   GJK 只需在 $A\ominus B$ 内部维护一个最多包含 4 个点的**单纯形（点/线段/三角形/四面体）**，每步朝原点方向拉一个新支撑点逼近原点，通常 **4–6 步迭代**就能判定是否包含原点并求出精确接触点！

---

## 4. 离散碰撞（DCD）为何会“穿墙”？以及连续碰撞检测（CCD / ACCD）推导

### 4.1 隧道穿透现象（Tunneling）
想象一颗高速飞行的子弹或一层厚仅 `0.5 mm` 的高速甩动布料：
- 在 $t = 0$ 时刻，顶点在墙左边 $x = -2\text{ cm}$；
- 在 $t = 1$ 时刻（一步之后），顶点跑到了墙右边 $x = +2\text{ cm}$；
- **离散碰撞检测（Discrete Collision Detection, DCD）** 只检查起点 $t=0$ 和终点 $t=1$ 的静态快照——它看到 $t=0$ 没撞、$t=1$ 也没撞，于是开心地宣布“完全安全！”——**布料直接瞬移穿墙，并且再也扯不回来了！**

```mermaid
flowchart LR
    T0["t = 0: 顶点在墙左侧 (-2cm)<br/>静态检查: 未穿透"] -->|"CCD 连续扫掠轨迹 (0 ≤ t ≤ 1)"| W["中间墙壁 (x = 0)<br/>精准截获撞击时刻 t_TOI = 0.5!"]
    T0 -.->|"DCD 仅查起终点: 直接瞬移穿墙漏检!"| T1["t = 1: 顶点在墙右侧 (+2cm)<br/>静态检查: 未穿透!"]
```

### 4.2 连续碰撞检测（CCD）的精确数学方程：三次共面求根！
假设在单步线搜索位移 $\mathbf{d}$ 内，4 个相关顶点沿直线轨迹匀速插值运动（$t \in [0, 1]$）：

$$\mathbf{x}_i(t) = \mathbf{x}_i^0 + t\,\Delta \mathbf{x}_i, \qquad i \in \{0, 1, 2, 3\}$$

无论是**点-面碰撞**（点 $\mathbf{x}_0$ 撞三角形 $\mathbf{x}_1\mathbf{x}_2\mathbf{x}_3$），还是**边-边碰撞**（边 $\mathbf{x}_0\mathbf{x}_1$ 撞边 $\mathbf{x}_2\mathbf{x}_3$），在撞击瞬间 $t^*$，**这 4 个点必然严格共面（四面体有向体积等于 0）！**

写成行列式方程：

$$f(t) := \det\Big[\mathbf{x}_1(t) - \mathbf{x}_0(t),\;\; \mathbf{x}_2(t) - \mathbf{x}_0(t),\;\; \mathbf{x}_3(t) - \mathbf{x}_0(t)\Big] = 0$$

展开这个 $3\times 3$ 行列式，由于每一列都是 $t$ 的一次线性函数，乘积恰好是一个关于时间 $t$ 的**一元三次多项式**：

$$a t^3 + b t^2 + c t + d = 0, \qquad t \in [0, 1]$$

找到最小的实根 $t^* \in [0, 1]$ 后，再验证该时刻 4 点确实落在三角形内部（点-面）或两条线段内部（边-边），即得精确撞击时刻（Time of Impact, $t_{\text{TOI}}$）！

### 4.3 为什么经典三次求根会在 FP32/FP64 下“漏检”？以及 ACCD 如何拯救 IPC？
直接用求根公式解 $at^3+bt^2+ct+d=0$ 在计算机浮点下有个致命风险：**系数 $a,b,c,d$ 发生浮点舍入误差（见下篇 [1.8 节](08-floating-point-and-numerical-stability.md)），可能把本该等于 0 的擦边接触误判为“无实根”**，只要漏检一次，整个 IPC 的无穿透不变量就永久破功！

**Additive CCD（ACCD，Li et al. 2021 —— `Stiff-GIPC` 标配算法）** 换了一个绝妙的保守思路——**绝不解三次方程，只算“安全前进下界”！**
1. 设当前时刻 $t$，两几何原语（PT 或 EE）之间的精确最短距离为 $d(t) > 0$；
2. 算出这一对原语在 $t \in [0, 1]$ 内的相对运动速度上界 $v_{\max}$（例如点-面时 $v_{\max} = \|\Delta \mathbf{x}_0 - \bar{\Delta}\|_2 + \max_{j=1,2,3}\|\Delta \mathbf{x}_j - \bar{\Delta}\|_2$，其中 $\bar{\Delta}$ 是四点平均位移，扣掉刚体整体平移以极度收紧上界！）；
3. **物理常识保证**：距离还有 $d(t)$、相对接近速度绝不超过 $v_{\max}$，那么在接下来这段安全时间步长内：
   $$\Delta t_{\text{safe}} = s \cdot \frac{d(t)}{v_{\max}} \qquad (\text{保守缩放因子 } s = 0.9)$$
   **两个原语在数学上绝对不可能撞上！**
4. 于是迭代推进 $t \leftarrow t + \Delta t_{\text{safe}}$，直到 $t \ge 1$（整步安全）或 $d(t)$ 逼近预设最小安全间隙 $\xi$（停止并返回 $t_{\text{TOI}} = t$）！

**ACCD 的三大工程奇迹**：
- **零漏检（Zero False Negatives）**：哪怕有浮点误差，保守下界永远早于真实撞击停下；
- **天然支持厚壳与安全间隙 $\xi$**：只需提前停在 $d = \xi$ 处即可；
- **纯简单算术、零分支复杂求根**：极其适合 GPU 百万级碰撞对并行发射！

> **衔接到方向 A（[3.1 节](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)）**：在 IPC 的每一次牛顿迭代中，求出搜索方向 $\mathbf{d}_k$ 后，对全场景所有候选对并行跑一遍 ACCD，取全局最小撞击时刻 $\alpha_{\max} = \min_{\text{all pairs}} t_{\text{TOI}}$，然后强行限制线搜索步长 $\alpha \le 0.8\,\alpha_{\max}$——这就是 IPC 能够向全世界承诺 **“无论刚度多高、速度多快，永远 0 穿透！”** 的全部底层逻辑！

---

## ✅ 本章自检清单
1. 为什么在 GPU 上建 BVH 要把 3D 坐标编码成 Morton Z 序码再做基数排序？
2. 请用一句话解释 GJK 算法是如何借助闵可夫斯基差 $A \ominus B$，把“两物体是否碰撞”转化为“原点是否在一个凸集内部”的。
3. 为什么直接求三次共面方程 $at^3+bt^2+ct+d=0$ 的根在浮点下可能漏检，而 ACCD 的保守推进步长 $\Delta t_{\text{safe}} = 0.9\,d(t)/v_{\max}$ 永远不会让物体穿模？

> **下一篇**：[1.8 计算机浮点数（IEEE-754 FP64/FP32/BF16）、舍入误差与数值稳定性直觉](08-floating-point-and-numerical-stability.md)
