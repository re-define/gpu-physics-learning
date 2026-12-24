# 1.4 GPU 硬件微架构、Roofline 模型与 CUDA Graph

> **阅读目标**：很多纯数学上看“迭代更少、FLOP 更低”的算法，搬到 GPU 上反而更慢——原因几乎全部出在**硬件微架构**上。本篇从零讲清 GPU 是如何执行线程的、什么是 Warp / SM / L2 Cache / 带宽墙，并用 **Roofline 模型** 定量解释：为什么我们的流水线 PCG 在 FP32 快 29% 而在 FP64 反慢 13%？为什么 1-Thread/World 改成 32-Lane Warp 协同能飙升 14–22 倍？以及为什么 CUDA Graph 和 LPT 负载均衡如此关键？

---

## 1. GPU 的硬件层次与 SIMT 执行模型

> **💡 零基础生活类比：把一张 GPU 想象成一所“48 间超级大教室”的流水线工厂**
> - **SM（流式多处理器）** = 48 间独立大教室；
> - **Warp（32 个线程）** = 每排 32 名穿着统一制服的工人，**听同一声哨子同时做完全一样的动作**（如果哨子吹“左边 16 人拧螺丝、右边 16 人贴标签”，只能先让左边做、右边干等，再换右边做——这就是 **Warp 分支发散**！）；
> - **四级存储速度差（为什么“搬数据”比“算数”贵 100 倍！）**：
>
> | 存储层级 | 生活类比 | 典型访问延迟 | 典型等效带宽 | 典型容量（消费级 Blackwell GPU） |
> | :--- | :--- | :---: | :---: | :---: |
> | **寄存器 (Registers)** | 工人手里拿的草稿纸 | **~1 周期** | **> 50 TB/s** | 256 KB / SM |
> | **Shared Memory / L1** | 本教室的公共黑板 | **~20 周期** | **~10+ TB/s** | 100–128 KB / SM |
> | **L2 Cache** | 全校共享阅览室 | **~200 周期** | **~3–5 TB/s** | **48 MB（全卡共享）** |
> | **全局显存 (GDDR7 DRAM)** | 城郊的大型总仓库 | **~400–500 周期** | **672 GB/s** | **12 GB** |
>
> 一眼看穿全书硬件优化的终极奥义：**一切优化的本质，就是尽量把数据留在“草稿纸（寄存器）/ 黑板（Shared Memory）/ 阅览室（48 MB L2）”里，死活不跑去城郊总仓库（672 GB/s DRAM）！**

现代 NVIDIA GPU（以 Blackwell 架构消费级单卡为例：48 个 SM、48 MB L2 Cache、12 GB GDDR7 显存、672 GB/s 显存带宽）并不是“一万个独立 CPU”，而是高度结构化的三级并行机器：

```mermaid
flowchart TD
    GPU["整张 GPU（例如 48 个 SM + 48 MB 共享 L2 Cache + 672 GB/s 显存）"]
    GPU --> SM1["SM 0 (流式多处理器)<br/>独立调度器 + 寄存器堆 + Shared Memory"]
    GPU --> SM2["SM 1 ... SM 47"]
    SM1 --> CTA["线程块 CTA / Block<br/>块内线程可通过 __syncthreads() 极速同步与共享内存"]
    CTA --> W1["Warp 0（32 个线程锁步执行 SIMT）"]
    CTA --> W2["Warp 1 ..."]
```

### 四个必须烂熟于心的概念
1. **Warp（线程束 = 32 个线程）**：GPU 硬件调度的**最小原子单位**。同属一个 Warp 的 32 个线程在同一时钟周期执行**同一条指令**（SIMT: Single Instruction, Multiple Threads）。
   - 如果 `if/else` 导致同一个 Warp 内一半线程走分支 A、一半走分支 B，硬件必须串行执行两遍（**Warp 分支发散**）；
   - 如果一个 Kernel 只启动 256 个总线程（如 1 thread/world 处理 256 个物理世界），总共只有 $256 / 32 = 8$ 个 Warp——**48 个 SM 里有 40 个 SM 完全闲置（83% 算力白白浪费！）**。这正是方向 B 将 `1 thread/world` 升级为 **`1 Warp (32 lanes) / world`** 后接触求解瞬间暴涨 **14–22×** 的硬件本质！
2. **CTA / Thread Block（线程块）**：若干 Warp 组成一个 CTA，被整体调度到同一个 SM 上执行。同块线程可以：
   - 使用片上 **Shared Memory**（带宽高达数 TB/s，延迟仅 ~20 周期）；
   - 使用极低开销的块内栅栏同步 `__syncthreads()`（而跨不同 CTA 的全局同步必须等整个 Kernel 退出重新 Launch！）。
3. **占用率（Occupancy）与延迟隐藏（Latency Hiding）**：访问全局显存一次需要约 300–500 个时钟周期。GPU 靠在同一个 SM 上同时驻留多个 Warp（例如每个 SM 驻留 12 个 CTA）：当 Warp 0 等待显存数据时，SM 调度器零开销切去执行 Warp 1 的指令，把访存延迟彻底“藏”起来。但如果单个线程用了太多局部变量（**寄存器溢出 Register Spilling**），SM 塞不下足够多 Warp，性能会断崖下跌！
4. **合并访存（Memory Coalescing）**：同一 Warp 的 32 个线程如果访问连续对齐的内存地址（如 `A[lane]`），硬件会合并成 1 次 128 字节事务；若跨步随机访问，带宽利用率会暴跌 8–32 倍！因此多世界仿真普遍采用 **SoA（Struct-of-Arrays）** 布局而非 AoS。

---

## 2. Roofline 模型与“内存带宽墙”定量分析

为什么现代 GPU 物理仿真几乎都是**内存受限（Memory-Bound）**而非算力受限（Compute-Bound）？用 **Roofline 模型**（Williams et al. 2009）一行公式就能算明白。

定义某算法内核的**算术强度（Arithmetic Intensity, AI）**：

$$I := \frac{\text{总浮点运算量 (FLOPs)}}{\text{全局显存总读写字节数 (Bytes)}} \qquad [\text{单位：FLOP/Byte}]$$

设 GPU 的峰值算力为 $P_{\text{peak}}$（单位 FLOP/s），显存峰值带宽为 $B_{\text{peak}}$（单位 Byte/s），则该内核能达到的**绝对理论最高性能**为：

$$P_{\text{attainable}}(I) = \min\Big(P_{\text{peak}},\;\; B_{\text{peak}} \cdot I\Big)$$

拐点处的临界算术强度称为**机器平衡点（Ridge Point）**：

$$I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{peak}}}$$

### 用真实数字算一笔账（消费级 Blackwell GPU 示例）
- FP32 峰值算力 $P_{\text{FP32}} \approx 30\text{ TFLOP/s}$，显存带宽 $B_{\text{DRAM}} = 672\text{ GB/s}$：
  $$I_{\text{ridge, FP32}} = \frac{30{,}000\text{ GFLOP/s}}{672\text{ GB/s}} \approx 44.6\text{ FLOP/Byte}$$
- 而物理仿真中 90% 的核心操作（向量加法 `axpy`、点积 `dot`、稀疏矩阵向量乘 `SpMV`）的算术强度有多低？
  - 向量更新 `x = x + alpha * p`（FP32）：读 8 B、写 4 B 共 12 B，仅做 2 FLOPs $\implies I = 0.167\text{ FLOP/Byte}$！
  - BSR-3×3 稀疏矩阵向量乘 `SpMV`（FP32）：读一个 $3\times 3$ 块（36 B）+ 列索引（4 B）共 40 B，做 18 FLOPs $\implies I = 0.45\text{ FLOP/Byte}$！
  - **0.45 远小于 44.6（差了整整 100 倍！）** —— GPU 99% 的浮点计算单元都在空等显存把数据搬过来！

### 这一计算直接解释了本研究中的三大反直觉硬件现象！
1. **为什么单精度（FP32）往往比双精度（FP64）快 2× 甚至更多？**
   消费级 GPU 上 FP64 硬件单元极少（FP32:FP64 算力比高达 **64:1**！），更重要的是 **FP64 数据体积翻倍（8 B vs 4 B）**，直接把显存带宽流量翻倍，且极易把工作集挤出 **48 MB L2 Cache**！
2. **为什么方向 A 的单归约流水线 PCG 在 FP32 快 1.29×，但在 FP64 反慢 0.87×？**
   - 标准 PCG 每步维护 5 个向量；流水线 PCG 为消除同步多维护 5 个辅助向量（共 10 个向量）。
   - 在 135K DOF 规模下：FP32 的 10 个向量仅占 $135{,}000 \times 4\text{ B} \times 10 = \mathbf{5.4\text{ MB}}$，**完整装进 48 MB L2 Cache**（L2 带宽达数 TB/s！），此时带宽不再卡脖子，减少 Kernel 启动（9→4）和归约（2→1）直接赚到 **+29%** 速度！
   - 一旦换成 FP64，矩阵体积翻倍至 ~64 MB 且 10 向量读写流量翻倍，**工作集彻底击穿 48 MB L2 Cache** 落回 672 GB/s 的 DRAM，多读写 5 个向量的带宽惩罚超过了省下的启动开销，导致反慢 13%！
3. **为什么融合内核（Kernel Fusion）能把 InstantMimic 的奖励计算提速 89.7×？**
   未融合的 PyTorch 写 20 步逐元素运算，每步都要把中间张量写回全局显存再读出来（20 次往返 DRAM + 20 次 CPU 启动延迟）；融合成 1 个 Warp Kernel 后，全部中间值留在寄存器里，只读写 1 次全局显存！

---

## 3. CPU 启动墙、主机同步停顿与 CUDA Graph

### 3.1 两大隐形杀手
当物理仿真步长极短（例如单次微核只需 $5\text{–}15\;\mu\text{s}$）时，即使带宽没满，CPU 端也会把 GPU 拖死：
1. **Kernel Launch Overhead（核发射延迟）**：CPU 每向 GPU 下发一个 Kernel，经过 Python → CUDA Driver → 命令队列，至少耗费 $3\text{–}10\;\mu\text{s}$。如果每步 PCG 发射 9 个极小内核、跑 600 步，光 CPU 发指令就要白白花掉几十毫秒！
2. **Implicit Host-Device Sync（隐式主机-设备同步）**：像 `cudaMemcpyDeviceToHost`（Stiff-GIPC 每步 PCG 回传 2 个标量）或 PyTorch 的 `if terminated.any().item():`（Isaac Lab 经典反模式），会强迫 CPU 停下来**死等 GPU 流水线彻底排空**，把异步并行退化成乒乓球式的串行等待！

### 3.2 CUDA Graph 原理与“零主机同步”设计铁律
**CUDA Graph** 允许在预热阶段将一整串（几十甚至几千个）Kernel 及其依赖关系“录制成一张静态执行图（Graph）”，后续每个时间步 CPU 只需调用**一次 `cudaGraphLaunch`**（仅耗时 ~$2\;\mu\text{s}$），GPU 硬件命令处理器自动连续执行整张图里的所有内核，零 CPU 介入！

**捕获 CUDA Graph 的三条铁律**：
1. 图内**禁止任何 `Device -> Host` 同步读取**（所有标量如 PCG 的 $\alpha, \beta$ 必须驻留在 GPU 显存中，用设备端指针传递）；
2. 图内**禁止动态内存分配（`malloc`/`free`）**（所有临时缓冲区须预先静态分配）；
3. 控制流不能依赖 CPU `if`（改用线程级掩码或设备端原子计数器，如 InstantMimic 的**无条件掩码重置**、Kamino 的 `wp.capture_while`、以及我们方向 A 的**固定块长零同步 CUDA Graph PCG**）。

---

## 4. 负载不均衡与尾波效应（Tail-Wave Starvation）

理解方向 C 原创的 **`WC-Newton`（LPT 持久工作窃取）** 只需要看懂一张 GPU 波次调度图：

```mermaid
flowchart LR
    subgraph Static["静态 1-CTA/World 派发（MuJoCo Warp 基线）"]
        W1["第 1-3 波: 48 个 SM 全部满载"] --> W2["第 4 波（尾波）: 45 个 SM 早已退出闲置!<br/>仅剩 3 个 SM 苦苦算着 20 步重接触世界!"]
    end
    subgraph LPT["Ours: O(W) 4桶 LPT + 持久工作窃取"]
        L1["第 1 波: 全部高 nefc 重接触世界最先发射并满载!"] --> L2["中后段: 轻世界自动动态填补所有 SM 空隙<br/>48 个 SM 几乎同时收尾!"]
    end
```

- **尾波饥饿（Tail-Wave Effect）**：假设 GPU 同时能容纳 576 个 CTA（12 CTA/SM × 48 SM），而共有 2048 个环境。静态派发会依次排出约 4 个波次。如果哪怕只有几个需要 20 步迭代的重接触世界落在了最后一波，其他 45 个 SM 跑完 3 步轻世界就彻底空转，干等那几个慢世界把总耗时拉长 30%–50%！
- **LPT（Longest Processing Time First）调度定理**：经典并行机调度理论（Graham 1969）证明，将耗时最长的任务排在最前面派发，并用动态工作队列（`atomicAdd(cursor, 1)`）让空闲处理器随时“窃取”短任务填缝，可使最大完工时间（Makespan）紧逼理论下界，且**完全不改变任何一个世界的数学计算，实现 100% 比特精确加速**！

---

## ✅ 本章自检清单
1. 请用 Roofline 模型计算为什么 135K DOF 的 10 向量流水线 PCG 在 FP32 下吃得进 48 MB L2 缓存，而在 FP64 下会击穿 L2？
2. 为什么每步 2 次仅传输 8 字节的 `cudaMemcpyDeviceToHost` 会让 Stiff-GIPC 的 PCG 慢一倍以上？
3. 为什么“无序工作窃取”在真实 Unitree G1 上只有 0.99×，而加上 $O(W)$ 4 桶 LPT 后立刻跳到 1.26×–1.41×？

> **下一篇（继续完善基础技能树）**：[1.5 三维刚体运动学：旋转矩阵 $SO(3)$、四元数、惯量张量与约束雅可比 $\mathbf{J}$ 手推实战](05-3d-rotations-rigid-body-and-jacobians.md)
> *(注：若已熟悉刚体运动学、稀疏矩阵、碰撞检测、浮点数与强化学习基础，也可直接跳至 [2.1 共轭梯度 PCG](../02-core-solvers/01-pcg-lanczos-and-deflation.md)。)*
