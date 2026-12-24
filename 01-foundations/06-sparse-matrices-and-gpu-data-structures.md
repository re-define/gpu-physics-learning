# 1.6 稀疏矩阵存储（COO/CSR/BSR）、RCM 重排、图着色与 GPU 并行原语

> **阅读目标**：当我们在论文里看到 `CSR`、`BSR 3×3`、`SpMV`、`RCM 重排减少 Cholesky 填充`、`图着色`、`atomicAdd`、`Warp Shuffle` 时，它们听起来像一堆黑话。本篇用**具体的 $4\times 4$ / $5\times 5$ 手算数字例子**，彻底揭开 GPU 物理引擎底层数据结构与并行原语的神秘面纱。读完这篇，你就能一眼看透 `Stiff-GIPC` 的对称块矩阵乘、`Kamino` 的稀疏闭环 Cholesky 和 `WC-Newton` 的 $O(W)$ 桶排布是如何写进 GPU 显存的！

---

## 1. 为什么要费劲搞“稀疏矩阵”？（一笔显存账）

假设你在仿真一件有 $N = 33{,}000$ 个顶点的精细布料或软体网格，每个顶点有 $(x, y, z)$ 3 个坐标，总自由度 $n = 3N \approx 100{,}000$。
- **如果存成普通二维稠密数组**（`float A[100000][100000]`）：需要 $10^{10}$ 个 FP64 浮点数 = **80 GB 显存**！消费级 12 GB GPU 当场崩溃，而且做一次矩阵向量乘 $\mathbf{A}\mathbf{x}$ 要算 $2\times 10^{10}$ 次浮点运算！
- **物理世界的稀疏真相**：在有限元网格中，每个顶点只通过三角形/四面体边和周围大约 **6–15 个邻居顶点**相连。也就是说，矩阵每行 100,000 个位置里，**超过 99.95% 都是 0**！
- **只存非零元素**：总共只需要存约 $15 \times 100{,}000 \times 3 \approx 4.5\times 10^6$ 个数 = 仅 **36 MB**（放得进 L2 缓存！），运算量狂降 **2,000 倍**！

---

## 2. 三种主流稀疏矩阵格式（手算 $4\times 4$ 实例彻底懂！）

考虑下面这个只有 10 个非零元的 $4\times 4$ 稀疏对称矩阵（0 索引，从第 0 行第 0 列开始）：

$$\mathbf{A} = \begin{bmatrix}
10 & 0 & 2 & 0 \\
0 & 20 & 0 & 5 \\
2 & 0 & 30 & 7 \\
0 & 5 & 7 & 40
\end{bmatrix}$$

### 2.1 COO 格式（Coordinate 三元组）—— 最适合“组装”
直接记录每个非零元的 `(行号 row, 列号 col, 数值 val)` 三个平行数组（共 10 个非零元）：
- `row = [0, 0, 1, 1, 2, 2, 2, 3, 3, 3]`
- `col = [0, 2, 1, 3, 0, 2, 3, 1, 2, 3]`
- `val = [10, 2, 20, 5, 2, 30, 7, 5, 7, 40]`

- **优点**：GPU 组装每个四面体/接触点贡献时，随便往数组末尾塞三元组就行，允许重复坐标最后再排序合并；
- **缺点**：做矩阵向量乘 `SpMV` 时不知道“第 $i$ 行从哪开始到哪结束”，不方便并行按行分配线程。

### 2.2 CSR 格式（Compressed Sparse Row，压缩稀疏行）—— `SpMV` 的黄金标准
把 COO 按行排好序，然后发现 `row` 数组里有大量重复的 `0,0,1,1,2,2,2,3,3,3`！CSR 把它压缩成一个长度为 $n+1 = 5$ 的指针数组 `row_ptr`，记录**每一行在 `col` 和 `val` 中的起始下标**：

| 数组名 | 具体内容（对应上面的 $4\times 4$ 矩阵） | 含义 |
| :--- | :--- | :--- |
| `row_ptr` | `[0, 2, 4, 7, 10]` | 第 0 行占 `[0..2)`，第 1 行占 `[2..4)`，第 2 行占 `[4..7)`，第 3 行占 `[7..10)` |
| `col_idx` | `[0, 2,  1, 3,  0, 2, 3,  1, 2, 3]` | 每个非零元所在的列号 |
| `values`  | `[10, 2,  20, 5,  2, 30, 7,  5, 7, 40]` | 每个非零元的真实数值 |

**在 GPU 上做 CSR `SpMV` ($\mathbf{y} = \mathbf{A}\mathbf{x}$) 只需 5 行极简代码！**
让第 `i` 号 GPU 线程独立负责算第 `i` 行：
```text
start = row_ptr[i],  end = row_ptr[i + 1]
sum = 0.0
for k in range(start, end):
    sum += values[k] * x[col_idx[k]]
y[i] = sum
```
所有 $n$ 行彼此**零数据冲突、100% 并行**！

### 2.3 BSR-$3\times 3$ 格式（Block Sparse Row）—— 3D 物理引擎的专属加速器！
在 3D 弹性力学（`Stiff-GIPC`、FEM）中，每个顶点天然有 $(x, y, z)$ 3 个坐标，任意两个相连顶点之间的刚度耦合必然是一个完整的 **$3\times 3$ 稠密小块**！
如果用标量 CSR 存每个元素，9 个数要配 9 个 4 字节列索引（共 36 B 索引开销）；而 **BSR-$3\times 3$** 把每个 $3\times 3$ 小块打包成一个原子块，**9 个浮点数只共享 1 个 4 字节列索引**！
- **索引显存狂降 9×**（每块只需读 1 个列索引，而非 9 个）；
- **向量 `x` 寄存器复用 3×**：读一次 3D 向量 `(x_j, y_j, z_j)` 可以同时乘遍 $3\times 3$ 块的全部 3 行，算术强度直接提升；
- **对称压缩（`Stiff-GIPC` 的 SRBK SpMV）**：因为物理刚度矩阵严格对称（$\mathbf{A}_{ij} = \mathbf{A}_{ji}^\top$），只需存上三角非零块，显存读取量再砍近一半！

---

## 3. 稀疏 Cholesky 填充（Fill-In）与 RCM 节点重排直觉

在方向 B 的大规模闭环机器人（如 `Earworm` >100 闭环、或 `Kamino` 的 Sparse SCC）中，我们要对稀疏双边矩阵 $\mathbf{D}_{bb}$ 做 Cholesky 分解 $\mathbf{L}\mathbf{L}^\top$。这时会遇到一个惊人现象：**原本很稀疏的矩阵 $\mathbf{A}$，分解出的因子 $\mathbf{L}$ 却可能变成 100% 稠密（称为填充 Fill-In）！**

### 🧮 手算 $5\times 5$ “箭头矩阵”魔术：仅调换编号，填充从 100% 降至 0%！

对比下面两个**物理完全等价**（只是把第 0 号节点改名为第 4 号节点）的 $5\times 5$ 稀疏矩阵（`×` 表示非零元，`0` 表示零元）：

**编号方案 A（星形中心排在最前第 0 号 —— 灾难！）**：
$$\mathbf{A}_{\text{bad}} = \begin{bmatrix}
\times & \times & \times & \times & \times \\
\times & \times & 0 & 0 & 0 \\
\times & 0 & \times & 0 & 0 \\
\times & 0 & 0 & \times & 0 \\
\times & 0 & 0 & 0 & \times
\end{bmatrix} \xrightarrow{\text{Cholesky 消去第 0 列}} \mathbf{L}_{\text{bad}} = \begin{bmatrix}
\times & & & & \\
\times & \times & & & \\
\times & \mathbf{\bullet} & \times & & \\
\times & \mathbf{\bullet} & \mathbf{\bullet} & \times & \\
\times & \mathbf{\bullet} & \mathbf{\bullet} & \mathbf{\bullet} & \times
\end{bmatrix}$$
为什么全部 0 都变成了非零填充 `•`？回顾 [1.1 节](01-linear-algebra-and-conditioning.md) Cholesky 公式 $L_{ij} = \frac{1}{L_{jj}}(A_{ij} - \sum_{k<j} L_{ik}L_{jk})$：因为第 0 列全是非零元，在算 $L_{21}$ 时出现了 $-L_{20}L_{10} \ne 0$，**第 0 列把所有原本不相连的节点全污染成了两两相连！**

**编号方案 B（把星形中心挪到最后第 4 号 —— 零填充奇迹！）**：
$$\mathbf{A}_{\text{good}} = \begin{bmatrix}
\times & 0 & 0 & 0 & \times \\
0 & \times & 0 & 0 & \times \\
0 & 0 & \times & 0 & \times \\
0 & 0 & 0 & \times & \times \\
\times & \times & \times & \times & \times
\end{bmatrix} \xrightarrow{\text{Cholesky 分解}} \mathbf{L}_{\text{good}} = \begin{bmatrix}
\times & & & & \\
0 & \times & & & \\
0 & 0 & \times & & \\
0 & 0 & 0 & \times & \\
\times & \times & \times & \times & \times
\end{bmatrix}$$
检查 $L_{21}$：此时 $L_{20} = 0$，所以 $L_{21} = 0$——**零填充！内存和算力直接省了几个数量级！**

### RCM（Reverse Cuthill-McKee）重排算法做什么？
在通用复杂机器人/网格图上，如何自动找到像“方案 B”一样的优秀编号？
1. **宽度优先搜索（BFS）**：从图边缘度最小的节点出发，一层一层按邻居度数从小到大编号（Cuthill-McKee 顺序），把所有非零元压缩到**紧贴主对角线的窄带（Small Bandwidth）**内；
2. **整体倒序（Reverse）**：把编号彻底反转（对应把度数高的中心枢纽节点推到末尾，就像上面的方案 B！）。

在方向 B 的 `Newton 1.10 / Kamino` 稀疏闭环求解中，对双边块 $\mathbf{D}_{bb}$ 做一次预计算重排（AMD / RCM），就让超过 100 个闭环的 `Earworm` 与 `ANYmal D` 1024 世界无需消耗 17.1 GB 显存，毫秒级完成精确稀疏 Cholesky！

---

## 4. 图着色（Graph Coloring）vs 为什么 GPU 偏爱无着色算法？

假设你想并行更新网格上所有节点（比如 Gauss-Seidel 迭代：算节点 $i$ 的新值需要用到邻居 $j$ 的**最新值**）。如果线程 0 正在写节点 0，线程 1 同时在读/写相邻的节点 1，就会发生**数据竞争（Race Condition）**导致崩溃或结果错乱！

- **经典解法：图着色（Graph Coloring）**：给相邻的节点涂上不同颜色（例如二维规则网格像国际象棋棋盘一样只需红/黑 **2 种颜色**；一般三维四面体网格通常需 **8–16 种颜色**）。同颜色的节点互不相邻，可以 100% 安全并行更新；但不同颜色之间必须**串行等待全局同步**（12 种颜色就得发 12 次 Kernel / 12 次同步，且如果碰撞动态生成新接触边，每步还得重新染色！）。
- **无着色（Coloring-Free）并行哲学**：
  - **Jacobi / Chebyshev 多项式平滑**（方向 A）：所有线程只读**上一轮旧向量** $\mathbf{x}^{(k)}$，把结果写进新向量 $\mathbf{x}^{(k+1)}$——**读写彻底分离，零数据竞争、零图着色、1 次 Kernel 刷遍全网！**
  - **两层哈希规约（`Stiff-GIPC`）**：多个接触对同时向同一个顶点累加刚度时，通过排序分组 + Warp 级局部规约大幅减少原子冲突。

---

## 5. 必须看懂的三个 GPU 并行底层原语

读懂下面三个底层操作，你就能看懂本仓库三大方向所有原创 GPU 内核的加速秘密：

### 5.1 原子操作（`atomicAdd`）与零同步归约
当 1,000 个线程都要把各自算出的局部点积加到全局总和 `sum` 里时，不能写 `sum = sum + val`（多线程同时读写会互相覆盖丢数据），必须用硬件支持的不可分割指令 `atomicAdd(&sum, val)`。
- **双刃剑**：如果 10 万个线程同时冲向**同一个地址**做 `atomicAdd`，硬件会排队串行化导致严重拥堵；
- **正确姿势（两级归约）**：先在 32 线程 Warp 内和 CTA 共享内存里归约成 **1 个数**，最后每个 CTA 只派 0 号线程执行 **1 次** 全局 `atomicAdd`！这正是我们在实机 `Stiff-GIPC` 里实现 **`Zero-Sync Atomic Ping-Pong PCG`**（彻底消灭 CPU 同步，提速 1.32×–1.73×）的硬件核心！

### 5.2 Warp Shuffle（`__shfl_xor_sync`）—— 5 个时钟周期合并 32 个线程！
同一个 Warp 的 32 个线程之间**根本不需要经过慢速全局显存，甚至不需要共享内存**，可以直接通过寄存器交叉开关互相读取彼此的寄存器值！用蝴蝶树形规约把 32 个数求和只需 $\log_2 32 = \mathbf{5}$ 条指令：

```mermaid
flowchart LR
    S0["初始: 32 个 Lane 各自持有 1 个数"] --> S1["第 1 步 (offset=16)<br/>Lane i += Lane (i⊕16)"]
    S1 --> S2["第 2 步 (offset=8)<br/>Lane i += Lane (i⊕8)"]
    S2 --> S3["第 3-5 步 (offset=4, 2, 1)<br/>最终 32 个 Lane 同时拿到完整总和!"]
```

在方向 B 的 **`Warp-Parallel SRA-MP-NCP`** 中，32 个 Lane 协同算 $24\times 24$ 矩阵向量乘、算 `Anderson(4)` 的 $4\times 4$ Gram 内积，全部靠这 5 条指令在十几纳秒内直接放进寄存器完成！

### 5.3 直方图计数 + 前缀和 + 并行散射（$O(W)$ 桶装排布）
在方向 C 的 **`WC-Newton`** 中，我们有 $W = 4096$ 个世界，想按接触数量 `nefc` 从重到轻排成 4 桶或 8 桶，但不想花时间做 $O(W\log W)$ 完整排序。怎么用 $O(W)$ 在 3 微秒内干完？

**🧮 手算 6 个世界分 3 桶的完整过程**：
设 6 个世界的桶号为 `bucket = [2, 0, 1, 0, 2, 0]`（0 号桶最重、2 号桶最轻）：
1. **直方图统计（并行 `atomicAdd`）**：`count = [3, 1, 2]`（0 桶 3 个、1 桶 1 个、2 桶 2 个）；
2. **独占前缀和（Exclusive Prefix Sum）**：算出每个桶在输出队列里的起始位置 `offset = [0, 3, 4]`；
3. **并行散射（Scatter）**：每个世界 `w` 拿自己的桶号 `b`，执行 `pos = atomicAdd(&offset[b], 1)`，然后把自己写进 `world_order[pos] = w`！
   - 最终得到 `world_order = [1, 3, 5,  2,  0, 4]`——**最重的世界 1, 3, 5 完美排在最前面第 1 波发射！** 整个过程零排序、仅扫一遍数组、100% 兼容 CUDA Graph！

---

## ✅ 本章自检清单
1. 为什么在 3D 有限元仿真中，BSR-$3\times 3$ 格式比标量 CSR 格式节省 9 倍列索引带宽？
2. 请用上面的 $5\times 5$ “箭头矩阵”说明，为什么仅仅重新给矩阵节点编号，就能决定 Cholesky 分解是 100% 填满显存还是 0 填充？
3. 在 `WC-Newton` 中，只用直方图计数 + 前缀和 + 并行散射，为什么能在 $O(W)$ 时间内完成按重到轻的 LPT 排布而无需做完整排序？

> **下一篇**：[1.7 碰撞检测全链路：AABB、LBVH 宽相、点面/GJK 窄相与连续碰撞检测（CCD）](07-collision-detection-bvh-and-ccd.md)
