# 1.6 稀疏矩阵与 GPU 原语：从非零元到并行归约

[目录](../README.md) · [先修：按行计算](../00-primer/03-from-equations-to-gpu.md) · [先修：执行模型](04-gpu-architecture-and-roofline.md)

## 1. 先算存储量

有 $n=100000$ 个标量未知量时，稠密矩阵有 $10^{10}$ 个位置。FP32 占 40 GB，FP64 占 80 GB，均按十进制计。若每行平均只有 45 个非零标量，则 $s=\operatorname{nnz}(A)=4500000$。使用 32 位下标和 FP64 数值，压缩行存储需要

```math
8s+4s+4(n+1)=54\,400\,004\ \mathrm{B}.
```

三项依次为数值、列下标、行起点。这里尚未计入向量、临时空间与分解填充。若最后一个偏移量无法用所选下标类型表示，应扩大下标类型。

## 2. 同一矩阵的三种布局

考虑下面这个只有 10 个非零元的 $4\times 4$ 稀疏对称矩阵（0 索引，从第 0 行第 0 列开始），

```math
\mathbf{A} = \begin{bmatrix}
10 & 0 & 2 & 0 \\[2pt]
0 & 20 & 0 & 5 \\[2pt]
2 & 0 & 30 & 7 \\[2pt]
0 & 5 & 7 & 40
\end{bmatrix}
```

### 2.1 COO 记录三元组

直接记录每个非零元的 `(行号 row, 列号 col, 数值 val)` 三个平行数组（共 10 个非零元），
- `row = [0, 0, 1, 1, 2, 2, 2, 3, 3, 3]`
- `col = [0, 2, 1, 3, 0, 2, 3, 1, 2, 3]`
- `val = [10, 2, 20, 5, 2, 30, 7, 5, 7, 40]`

有限元组装时，不同单元可向相同坐标 $(i,j)$ 贡献数值。先按单元预留不重叠的输出槽，再按坐标分组求和。若每个单元产生的条数不固定，可用第 5 节的前缀和分配起点。COO 能表达重复坐标，转交给库函数前要检查它是否要求去重或排序。

### 2.2 CSR 用两个行起点界定一段数据

按行分组，行长为 $[2,2,3,3]$。从零开始做前缀和，末尾再保留总数，就得到 `row_ptr`。第 $i$ 行对应半开区间 `[row_ptr[i], row_ptr[i+1])`，空行两个起点相同。

| 数组名 | 具体内容（对应上面的 $4\times 4$ 矩阵） | 含义 |
| :--- | :--- | :--- |
| `row_ptr` | `[0, 2, 4, 7, 10]` | 第 0 行占 `[0..2)`，第 1 行占 `[2..4)`，第 2 行占 `[4..7)`，第 3 行占 `[7..10)` |
| `col_idx` | `[0, 2,  1, 3,  0, 2, 3,  1, 2, 3]` | 每个非零元所在的列号 |
| `values`  | `[10, 2,  20, 5,  2, 30, 7,  5, 7, 40]` | 每个非零元的真实数值 |

令一个线程负责一行。以下伪代码中 `i` 已通过范围检查，输入 `x` 与输出 `y` 不重叠。

```text
start = row_ptr[i],  end = row_ptr[i + 1]
sum = 0.0
for k in range(start, end):
    sum += values[k] * x[col_idx[k]]
y[i] = sum
```

取 $x=(1,2,3,4)^T$。第 2 行访问偏移 $4,5,6$，列号为 $0,2,3$，所以 $y_2=2\cdot1+30\cdot3+7\cdot4=120$。完整结果为 $(16,60,120,191)^T$。各行可同时算，但若某行很长，可以让一束线程分担这一行，再归约局部和。过短的行按束分工会浪费通道。

### 2.3 BSR 按小矩阵保存

先把上例切成 $2\times2$ 的块。四个块均含非零项，所以块行起点为 `[0,2,4]`，块列号为 `[0,1,0,1]`。按行列出各块，

```math
\begin{aligned}
A_{00}&=\begin{bmatrix}10&0\\0&20\end{bmatrix},&
A_{01}&=\begin{bmatrix}2&0\\0&5\end{bmatrix},\\[2pt]
A_{10}&=A_{01}^T,&
A_{11}&=\begin{bmatrix}30&7\\7&40\end{bmatrix}.
\end{aligned}
```

BSR 把整块存下，共 16 个数，其中 6 个为零。若数值和下标均为 4 B，CSR 需要 $(10+10+5)4=100$ B，BSR 需要 $(16+4+3)4=92$ B。改用 8 B 数值，CSR 为 140 B，BSR 为 156 B。块内填零的成本会改变选择。

在三维网格中，每顶点有三个分量。一个完整的 $3\times3$ 块用 BSR 只需一个列号，标量 CSR 需要九个。相邻三行还可以复用同一个输入向量块。若矩阵对称，存上三角可减少数据，却要同时产生 $y_i\mathrel{+}=A_{ij}x_j$ 和 $y_j\mathrel{+}=A_{ij}^Tx_i$。新的共享写入需要归并，详见 [3.1](../03-domain-a-deformable-ipc/01-ipc-and-stiff-gipc-explained.md)。

## 3. 重新编号为什么影响 Cholesky

把对称矩阵看成图，顶点代表未知量，非对角非零元表示相连。若先消去一行一列，剩余块由 [Schur 补](01-linear-algebra-and-conditioning.md) 更新为 $B-uu^T/a$。凡是都与被消元点相连的两个顶点，都可能因此产生新非零元，称为填充。

考虑一个中心连接四个叶子的正定星形矩阵。符号 $\times$ 表示已有非零元， $\bullet$ 表示填充，假定没有数值抵消。

**先消去中心。** 四个叶子两两建立连接，因子下三角额外出现 $\binom42=6$ 个位置。

```math
\mathbf{A}_{\text{bad}} = \begin{bmatrix}
\times & \times & \times & \times & \times \\[2pt]
\times & \times & 0 & 0 & 0 \\[2pt]
\times & 0 & \times & 0 & 0 \\[2pt]
\times & 0 & 0 & \times & 0 \\[2pt]
\times & 0 & 0 & 0 & \times
\end{bmatrix} \xrightarrow{\text{Cholesky 消去第 0 列}} \mathbf{L}_{\text{bad}} = \begin{bmatrix}
\times & & & & \\[2pt]
\times & \times & & & \\[2pt]
\times & \mathbf{\bullet} & \times & & \\[2pt]
\times & \mathbf{\bullet} & \mathbf{\bullet} & \times & \\[2pt]
\times & \mathbf{\bullet} & \mathbf{\bullet} & \mathbf{\bullet} & \times
\end{bmatrix}
```

**先消去叶子。** 每次只有一个尚未消去的邻居，更新只涉及中心的对角元，没有新边。

```math
\mathbf{A}_{\text{good}} = \begin{bmatrix}
\times & 0 & 0 & 0 & \times \\[2pt]
0 & \times & 0 & 0 & \times \\[2pt]
0 & 0 & \times & 0 & \times \\[2pt]
0 & 0 & 0 & \times & \times \\[2pt]
\times & \times & \times & \times & \times
\end{bmatrix} \xrightarrow{\text{Cholesky 分解}} \mathbf{L}_{\text{good}} = \begin{bmatrix}
\times & & & & \\[2pt]
0 & \times & & & \\[2pt]
0 & 0 & \times & & \\[2pt]
0 & 0 & 0 & \times & \\[2pt]
\times & \times & \times & \times & \times
\end{bmatrix}
```

用置换矩阵 $P$ 改编号，解 $(PAP^T)y=Pb$ 后用 $x=P^Ty$ 还原。 $P^TP=I$，所以矩阵谱不变，消元顺序与访存顺序会变。

**RCM 和 AMD 的区别。** 反向 Cuthill–McKee（RCM）按度数组织广度优先遍历，再逆序，目标是减小带宽或轮廓。近似最小度（AMD）更直接关注消元图中的度数和填充。上面的两种顺序说明顺序重要，不能据此保证 RCM 一定把中心放到最后。比较时同时检查因子非零数、三角求解依赖层数和重排成本。

## 4. 着色要对准发生冲突的对象

若每个任务更新一个顶点，两个任务读写同一变量且至少有一个写者，就在冲突图中连边。同色点可同时更新，不同颜色按阶段执行。若每个任务处理一条弹簧，则共享端点的两条边相互冲突，此时要给边任务着色。二维四邻域方格可用红黑两色，加上对角连接后两色可能不足。

Jacobi 通过读取旧数组、写入新数组来消除迭代中的原地依赖。着色 Gauss–Seidel 会读到前一颜色的新值，两者每轮产生的结果与收敛率可能不同。碰撞拓扑变化时还要考虑重建冲突图的代价。

## 5. 三个常见并行原语

### 5.1 原子累加与分层归约

以点积 $s=\sum_i a_ib_i$ 为例。可把每个局部乘积原子累加到全局地址，也可先做束内、块内归约，每块只写一个部分和。后者减少对同一地址的竞争。下一内核可按固定顺序归约部分和。若改用每块一次 `atomicAdd`，要事先清零，完成后再消费结果，且浮点加法顺序仍可能改变。

### 5.2 束内交换

对于一维块、块宽为 32 的整数倍、全部 32 条通道均到达下列代码的情形，越界线程贡献零，不能在集合操作前擅自离开。

```cpp
float s = (id < n) ? a[id] * b[id] : 0.0f;
for (int delta = 16; delta > 0; delta /= 2) {
    s += __shfl_xor_sync(0xffffffffu, s, delta);
}
// 每个完整线程束内的 s 为该束的和，由一个通道写出
if ((threadIdx.x % 32) == 0) partial[id / 32] = s;
```

这里 `id = blockIdx.x * blockDim.x + threadIdx.x`，`partial` 为每个已启动的线程束留一个槽位。异或掩码依次是 $16,8,4,2,1$，每轮把覆盖范围翻倍，五轮得到 32 个输入的和。这是五轮交换和加法，不能等同于五个时钟周期。若只有部分通道参与，必须保证源通道有效，按参与集合重设归约算法。参见 [CUDA 束内操作](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)。

### 5.3 从计数到前缀和，再到散射

给六个世界的桶号 `[2,0,1,0,2,0]`，桶号越小越优先。要构造一个按桶排列的任务队列。

1. 直方图计数为 `count = [3,1,2]`。每个桶的独占前缀和为 $o_b=\sum_{j\lt b}\mathrm{count}_j$，即 `offset = [0,3,4]`。
2. 将起点复制成可写的 `cursor`。每个世界 `w` 令 `b = bucket[w]`，以 `pos = atomicAdd(&cursor[b], 1)` 领取一个唯一位置，再写 `order[pos] = w`。
3. `[1,3,5,2,0,4]` 是一个合法输出。原子领取不保证桶内稳定排序。若必须保持原顺序，可另算各元素在本桶之前的同桶元素个数。

$W$ 个世界、 $B$ 个桶的总工作量为 $O(W+B)$，固定桶数时为 $O(W)$。直方图、前缀和、散射之间有先后关系。复杂度不意味着所有阶段一次发射就能完成。见 [5.2 的调度应用](../05-domain-c-gpu-rl-physics/02-innovation-wc-mimic.md)。

## 自测

1. 某两行长度为 $0,3$，起始偏移为 5。这三项行指针是什么？
2. 给中心度数为 5 的星形矩阵，先消中心最多产生多少条新边？
3. 若 $n=35$，块宽为 64，使用上面的束内归约，要分配多少个部分和？第二束哪些通道贡献零？

<details>
<summary>核对答案</summary>

1. `[5,5,8]`。
2. $\binom52=10$。
3. 两个。第二束通道 0、1、2 读取元素 32、33、34，其余 29 条通道贡献零。两个部分和还需合并。

</details>

> **下一篇**：[1.7 碰撞检测全链路：AABB、LBVH 宽相、点面/GJK 窄相与连续碰撞检测（CCD）](07-collision-detection-bvh-and-ccd.md)
