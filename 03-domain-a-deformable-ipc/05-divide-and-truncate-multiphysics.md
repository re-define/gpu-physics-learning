# 3.5 Divide and Truncate：面向多物理耦合的无穿透与无翻转截断框架

[目录](../README.md) · [3.4 无屏障无穿透弹性动力学](04-barrier-free-elastodynamics.md) · [3.6 DiffGIPC](06-diffgipc-differentiable-contact.md) · [1.7 碰撞检测与 CCD](../01-foundations/07-collision-detection-bvh-and-ccd.md)

当刚体、体积软体、薄壳布料、降维杆件（纱线）与外部动画对象在同一场景中发生密集接触时，保证整个运动过程严格无穿透且体单元不发生翻转是一项核心难题。基于连续碰撞检测（CCD）的全局线搜索容易因单处早碰而锁死全局步长，且不同物理模型往往需要专门设计的轨迹插值与求根器；而基于离散距离的球形逐顶点位移界虽然消除了逐轮 CCD，却会在近距离接触中对所有方向施加同等截断，诱发明显的人工阻尼与死锁。

本节以 Chen 等（2026）提出的 [Divide and Truncate（DAT，arXiv:2604.15513）](https://arxiv.org/abs/2604.15513)（[HTML 原文](https://arxiv.org/html/2604.15513v1) · [项目主页](https://ankachan.github.io/Projects/DAT/)）及其前作 [Offset Geometric Contact（OGC，SIGGRAPH 2025）](https://graphics.cs.utah.edu/research/projects/ogc/) 为主要依据，从空间互斥区域划分的统一视角出发，逐步推导各向同性截断、方向感知平面截断（Planar-DAT）、四面体无翻转条件与多物理耦合机制，并通过二维手算例题与并行结构分析说明其数学性质与适用边界。前置基础见 [1.3 时间积分与有限元](../01-foundations/03-computational-mechanics-basics.md)、[1.7 碰撞检测与 CCD](../01-foundations/07-collision-detection-bvh-and-ccd.md) 及 [3.1 增量势接触法与 StiffGIPC](01-ipc-and-stiff-gipc-explained.md)。

## 1. 问题背景：全局 CCD 线搜索、球形位移界与多物理耦合困境

在基于优化的隐式动力学仿真中，底层优化器通常在当前构型附近构造局部二次或梯度近似，无法自动感知远距碰撞或接触势能的奇异边界。为获得严格无穿透保障，既有方法主要沿着两条技术路线演进，但两者共同的短板在于都围绕“最坏情况运动”设防。

### 1.1 全局 CCD 线搜索的紧耦合与步长锁死

以 [IPC](https://ipc-sim.github.io/) 为代表的线搜索范式在每轮迭代沿搜索方向 $\Delta X$ 求解首次碰撞时间（TOI），并以单一全局标量 $\alpha \in [0, 1]$ 缩放全部自由度的更新量（详见 [3.1 第 1.2 节](01-ipc-and-stiff-gipc-explained.md)）。这一机制在多物理实时仿真中面临三重限制：

1. **全局步长锁死（TOI locking）**：场景中任意局部的一处早碰均会迫使 $\alpha$ 急剧缩小，即便其余绝大多数区域并无碰撞风险也只能停滞不前。
2. **高昂的逐轮同步成本**：CCD 需在每轮求解迭代中反复执行并做全网格最小归约，其单轮开销远高于局部迭代更新本身。
3. **多物理异构耦合困难**：薄壳与杆件（[C-IPC](https://ipc-sim.github.io/C-IPC/)）、旋转刚体（[Rigid-IPC](https://ipc-sim.github.io/rigid-ipc/)）和仿射体分别具有不同的几何厚度、应变约束与轨迹形式，耦合系统往往须定制专用 CCD 逻辑。尽管 Lan 等（2023）提出的 Local CCD 可仅对已有候选对做局部过滤以缓解锁死，但局部修正位移可能产生新的未检测碰撞对，因此不能脱离全局 CCD 单独保证严格无穿透。

### 1.2 球形逐顶点位移界（OGC / Isotropic-DAT）与阻尼死锁

另一条路线借鉴保守推进（Conservative Advancement）与信赖域思想（Wu 等，2020；[OGC](https://graphics.cs.utah.edu/research/projects/ogc/)，Chen 等，2025）：利用离散碰撞检测（DCD）计算每个图元到最近非邻接图元的距离 $d_{\min}$，限制每个顶点的位移模长不超过半间隙的一定比例（小于 $0.5\,d_{\min}$）。如此一来，即便相邻图元在最坏情况下迎面相向运动，也不会跨越中点而相交，从而避免逐轮全局 CCD 与跨网格同步。

然而，这种逐顶点球形界忽略了试探位移的方向信息，导致两类典型退化现象：

- **人工阻尼（Artificial Damping）**：当两个临近图元沿接触面切向高速滑移，甚至彼此背离分离时，其总位移模长仍被强制截断在 $0.5\,d_{\min}$ 以内。在拧紧布料回弹、堆叠织物滑移展开或层间波动传递等场景中，切向与分离运动被反复压短，表现出明显的数值黏滞效应。
- **稠密接触死锁（Deadlock）**：在多层紧密堆叠或交织纱线等高密度接触区域，$d_{\min}$ 极小，各向同性可行球向原点坍缩，系统在所有方向上的有效步长同时趋零，即便沿切向或逃逸方向存在充裕的自由空间也无法推进。

### 1.3 方向感知的核心洞察

在实际迭代仿真中，安全截断执行之前，求解器（或外部动画）已经给出了具体的试探位移 $\Delta X$。在接触排斥力作用下，大多数临近表面的顶点并非直冲障碍物，而是沿切向滑移或向远离表面的方向回弹。若利用已知的 $\Delta X$ 将互斥可行域从“有界球体”重构为“方向感知的分离半空间”，即可只约束朝向临近表面的法向逼近分量，同时保留切向与背离方向的自由运动。

## 2. 核心数学模型与逐步推导

下面以三角网格 $M = \{\mathcal{V}, \mathcal{E}, \mathcal{T}\}$ 为例展开推导（顶点、边、三角形统称为图元），该构造可直接推广至任意不相交凸图元对（如线段、凸多面体或刚体表面网格）。记当前无穿透构型为 $X \in \mathbb{R}^{3\times N}$，优化器给出的试探位移为 $\Delta X \in \mathbb{R}^{3\times N}$，对应线性轨迹为 $X(\tau) = X + \tau\Delta X$（$\tau \in [0, 1]$）。

### 2.1 互斥空间区域划分与顶点级等价性

Divide and Truncate（DAT）将无穿透约束分解为两个阶段：

1. **划分（Divide）**：为网格中的每个图元 $a \in M$ 分配一个空间区域 $\mathcal{S}_a \subset \mathbb{R}^3$，使初始图元完全位于自身区域内，且任意一对非邻接潜在碰撞图元 $(a, b)$ 满足互斥条件 $\mathcal{S}_a \cap \mathcal{S}_b = \varnothing$。对三角网格而言，无穿透只需分别对所有非邻接顶点-三角形对（VT）与非邻接边-边对（EE）成立。
2. **截断（Truncate）**：将试探位移 $\Delta X$ 修正为 $\Delta X_{\mathrm{trunc}}$，使每个图元在整个连续运动过程中均不离开其专属区域 $\mathcal{S}_a$。

由于直接跟踪整个面片在空间中的运动代价较高，DAT 依赖以下凸性等价定理将面片级约束精确归约为顶点级约束（论文 Theorem 3.1 与附录 A.1）。

**命题（顶点级等价性）**：设每个顶点、边与三角形的专属区域 $\mathcal{S}_v, \mathcal{S}_e, \mathcal{S}_t$ 均为凸集，且初始构型满足各图元已包含于自身区域内。当所有顶点沿直线段 $\mathbf{x}_v(\tau) = \mathbf{x}_v + \tau\Delta\mathbf{x}_v$（$\tau \in [0, 1]$）运动时，每个图元在整个运动过程中停留在其专属区域内，当且仅当每个顶点 $v \in \mathcal{V}$ 的终态位置同时满足自身及全部一环关联图元的区域约束：

```math
\begin{aligned}
\mathbf{x}_v + \Delta\mathbf{x}_v &\in \mathcal{S}_v,\\[2pt]
\mathbf{x}_v + \Delta\mathbf{x}_v &\in \mathcal{S}_t,\qquad \forall t \in \mathcal{T}_v,\\[2pt]
\mathbf{x}_v + \Delta\mathbf{x}_v &\in \mathcal{S}_e,\qquad \forall e \in \mathcal{E}_v,
\end{aligned}
```

其中 $\mathcal{T}_v$ 与 $\mathcal{E}_v$ 分别为顶点 $v$ 的一环关联三角形集合与关联边集合。

**证明思路**：

- **必要性**：每个顶点 $v$ 本身是其关联三角形 $t \in \mathcal{T}_v$ 与关联边 $e \in \mathcal{E}_v$ 上的点。若全部图元始终位于各自区域内，则终态 $\tau = 1$ 时顶点位置必然满足上述三组包含关系。
- **充分性**：任取某图元 $a$（三角形或边）及其上具有固定重心坐标 $w_k \ge 0$（$\sum_k w_k = 1$）的一点。在任意时刻 $\tau \in [0, 1]$，该点的位置可写为

```math
\mathbf{q}(\tau)
= \sum_k w_k\bigl(\mathbf{x}_{v_k} + \tau\Delta\mathbf{x}_{v_k}\bigr)
= (1 - \tau)\sum_k w_k \mathbf{x}_{v_k} + \tau\sum_k w_k\bigl(\mathbf{x}_{v_k} + \Delta\mathbf{x}_{v_k}\bigr).
```

因图元 $a$ 的所有顶点在 $\tau = 0$ 与 $\tau = 1$ 均位于凸集 $\mathcal{S}_a$ 内，先对顶点做凸组合可得起止两点均在 $\mathcal{S}_a$ 内，再对起止两点按 $(1-\tau, \tau)$ 做凸组合，立得 $\mathbf{q}(\tau) \in \mathcal{S}_a$ 对一切 $\tau \in [0, 1]$ 成立。又因非邻接图元的区域两两不相交，故整段连续轨迹严格无穿透。

### 2.2 各向同性划分（Isotropic-DAT）与 OGC 的统一归类

在 DAT 框架下，Wu 等（2020）与 [OGC](https://graphics.cs.utah.edu/research/projects/ogc/)（Chen 等，2025）采用的逐顶点位移界对应一种**各向同性划分（Isotropic-DAT）**。记 $d_{\min,v}$ 为顶点 $v$ 到最近非邻接三角形的距离，$d_{\min,t}$ 为三角形 $t$ 到最近非成员顶点的距离，$d_{\min,e}$ 为边 $e$ 到最近非邻接边的距离。取半径 $r_v \lt 0.5\,d_{\min,v}$、$r_t \lt 0.5\,d_{\min,t}$、$r_e \lt 0.5\,d_{\min,e}$，定义各向同性专属区域：

```math
\begin{aligned}
\mathcal{S}_v &= \{\mathbf{x} \in \mathbb{R}^3 \mid \Vert \mathbf{x} - \mathbf{x}_v \Vert_2 \lt r_v\},\\[2pt]
\mathcal{S}_t &= \{\mathbf{x} \in \mathbb{R}^3 \mid \operatorname{dist}(\mathbf{x}, t) \lt r_t\},\\[2pt]
\mathcal{S}_e &= \{\mathbf{x} \in \mathbb{R}^3 \mid \operatorname{dist}(\mathbf{x}, e) \lt r_e\}.
\end{aligned}
```

以任意非邻接顶点-三角形对 $(v, t)$ 为例，若存在公共点 $\mathbf{x} \in \mathcal{S}_v \cap \mathcal{S}_t$，则由三角不等式必有

$$
\operatorname{dist}(\mathbf{x}_v, t)
\le \Vert \mathbf{x}_v - \mathbf{x} \Vert_2 + \operatorname{dist}(\mathbf{x}, t)
\lt r_v + r_t
\lt \frac{d_{\min,v}}{2} + \frac{d_{\min,t}}{2}
\le \operatorname{dist}(\mathbf{x}_v, t),
$$

产生矛盾，因此 $\mathcal{S}_v \cap \mathcal{S}_t = \varnothing$（边-边对同理）。因为球与凸图元的欧氏偏移体均为凸集，结合顶点级等价性，逐顶点缩放标量 $t_v \in [0, 1]$ 只需满足

$$
\Vert t_v \Delta\mathbf{x}_v \Vert_2 \le \min\!\left(r_v,\ \min_{t \in \mathcal{T}_v} r_t,\ \min_{e \in \mathcal{E}_v} r_e\right).
$$

这一统一重写清晰暴露了各向同性划分的根源问题：全部专属区域的并集仅覆盖了紧贴图元表面的有限狭小体积，法向间隙 $d_{\min}$ 被无差别地施加到了切向与分离方向上。

### 2.3 方向感知平面划分（Planar-DAT）与切向自由滑移

Planar-DAT 将互斥区域从有界球体替换为**分离半空间的交集**。考察无相交的顶点-三角形对 $(v, t)$，记 $\mathbf{c}_{v,t} \in t$ 为三角形 $t$ 上距 $\mathbf{x}_v$ 最近的点，$d_{v,t} = \Vert \mathbf{x}_v - \mathbf{c}_{v,t} \Vert_2 \gt 0$，单位法向量

$$
\mathbf{n}_{v,t} = \frac{\mathbf{x}_v - \mathbf{c}_{v,t}}{\Vert \mathbf{x}_v - \mathbf{c}_{v,t} \Vert_2}
$$

由最近点 $\mathbf{c}_{v,t}$ 指向顶点 $\mathbf{x}_v$。因为三角形 $t$ 是闭凸集，由凸集投影的一阶最优性条件，对 $t$ 上任意一点 $\mathbf{y}$ 均有 $(\mathbf{y} - \mathbf{c}_{v,t}) \cdot (\mathbf{x}_v - \mathbf{c}_{v,t}) \le 0$，即 $(\mathbf{y} - \mathbf{c}_{v,t}) \cdot \mathbf{n}_{v,t} \le 0$。

取分配参数 $\lambda_{v,t} \in (0, 1)$，令分离平面经过线段 $\mathbf{c}_{v,t}\mathbf{x}_v$ 上的内分点

$$
\mathbf{p}_{v,t} = \mathbf{c}_{v,t} + \lambda_{v,t}(\mathbf{x}_v - \mathbf{c}_{v,t}),
$$

且以 $\mathbf{n}_{v,t}$ 为法向。此时 $t$ 侧留出的法向净空为 $d_t = \lambda_{v,t} d_{v,t}$，$v$ 侧留出的法向净空为 $d_v = (1 - \lambda_{v,t}) d_{v,t}$。容易验证：

```math
\begin{aligned}
(\mathbf{x}_v - \mathbf{p}_{v,t}) \cdot \mathbf{n}_{v,t} &= (1 - \lambda_{v,t}) d_{v,t} \gt 0,\\[2pt]
(\mathbf{y} - \mathbf{p}_{v,t}) \cdot \mathbf{n}_{v,t} &= (\mathbf{y} - \mathbf{c}_{v,t}) \cdot \mathbf{n}_{v,t} - \lambda_{v,t} d_{v,t} \le -\lambda_{v,t} d_{v,t} \lt 0,\qquad \forall \mathbf{y} \in t.
\end{aligned}
```

由此，成对专属开半空间与跨所有非邻接对求交得到的图元专属区域分别为：

```math
\begin{aligned}
\mathcal{S}_v^{v,t} &= \{\mathbf{x} \in \mathbb{R}^3 \mid (\mathbf{x} - \mathbf{p}_{v,t}) \cdot \mathbf{n}_{v,t} \gt 0\}, &
\mathcal{S}_t^{v,t} &= \{\mathbf{x} \in \mathbb{R}^3 \mid (\mathbf{x} - \mathbf{p}_{v,t}) \cdot \mathbf{n}_{v,t} \lt 0\},\\[2pt]
\mathcal{S}_v &= \bigcap_{t \in \mathcal{T}\setminus\mathcal{T}_v} \mathcal{S}_v^{v,t}, &
\mathcal{S}_t &= \bigcap_{v \in \mathcal{V}\setminus\mathcal{V}_t} \mathcal{S}_t^{v,t}.
\end{aligned}
```

（注：原论文预印本式 (7)–(8) 的不等号方向存在笔误，按式 (5)–(6) 的定义与上述投影不等式，$\mathcal{S}_v$ 应取正半空间交集、$\mathcal{S}_t$ 取负半空间交集。）对非邻接边-边对 $(e, e')$，记两者最近点对为 $\mathbf{c}_{e,e'} \in e$ 与 $\mathbf{c}_{e',e} \in e'$，同理以法向 $\mathbf{n}_{e,e'} = \operatorname{normalize}(\mathbf{c}_{e',e} - \mathbf{c}_{e,e'})$ 及分点 $\mathbf{p}_{e,e'} = \mathbf{c}_{e,e'} + \lambda_{e,e'}(\mathbf{c}_{e',e} - \mathbf{c}_{e,e'})$ 划分一对互斥开半空间。

下图对比了单个临近接触对下两种划分的几何空间利用率（虚线表示可行域边界）：

```text
  各向同性划分 (Isotropic-DAT)             方向感知平面划分 (Planar-DAT)

           . - - .                      无限延伸的切向与背离自由半空间 S_v
         /    v    \  --> 切向位移                    v  --------------> 切向滑移无截断
        |   (r<d/2) |     被球界截断                  | (法向净空 d_v)
         \         /                     ============ p =============== 分离平面 (n 向上)
   -------' - - - '-------                            | (法向净空 d_t)
         /  t (r<d/2) \                      a ------- c ------- b      三角形 t 位于 S_t
        '--------------'                        无限延伸的负半空间 S_t
```

对单个接触对，Planar-DAT 两个半空间的并集几乎覆盖整个 $\mathbb{R}^3$，仅相差一个零测度平面；任何沿分离方向或切向平行的运动都不会触碰平面边界。

#### 位移感知的自适应平面分配

若固定取 $\lambda_{v,t} = 0.5$，当一侧静止（如地面）而另一侧逼近时仍浪费一半间隙。Planar-DAT 依据已知试探位移，分别计算两侧朝向彼此的最大法向逼近量：

```math
\begin{aligned}
\delta_v &= \max(-\Delta\mathbf{x}_v \cdot \mathbf{n}_{v,t},\ 0),\\[2pt]
\delta_t &= \max(\Delta\mathbf{x}_a \cdot \mathbf{n}_{v,t},\ \Delta\mathbf{x}_b \cdot \mathbf{n}_{v,t},\ \Delta\mathbf{x}_c \cdot \mathbf{n}_{v,t},\ 0),
\end{aligned}
```

其中 $a, b, c$ 为三角形 $t$ 的三个顶点，再按法向逼近量之比确定平面位置：

```math
\lambda_{v,t} = \begin{cases}
0.5, & \delta_v = \delta_t = 0,\\[2pt]
\dfrac{\delta_t}{\delta_t + \delta_v}, & \delta_v + \delta_t \gt 0.
\end{cases}
```

这一自适应规则具有三个关键性质：

1. **双侧相向逼近（$\delta_v \gt 0,\ \delta_t \gt 0$）**：顶点侧获得净空 $d_v = \frac{\delta_v}{\delta_v + \delta_t} d_{v,t}$，三角形侧获得净空 $d_t = \frac{\delta_t}{\delta_v + \delta_t} d_{v,t}$。两侧沿法向到达分离平面的归一化时刻恰好相等，均为 $t_{\mathrm{hit}} = d_{v,t} / (\delta_v + \delta_t)$，从而在互斥约束下最大化两者的共同允许步长。
2. **单侧静止或远离（如 $\delta_t = 0,\ \delta_v \gt 0$）**：$\lambda_{v,t} = 0$，分离平面贴合于 $\mathbf{c}_{v,t}$。此时三角形侧全部顶点的位移均满足 $\Delta\mathbf{x}_u \cdot \mathbf{n}_{v,t} \le 0$，整个运动过程保持在闭半空间 $\{(\mathbf{x} - \mathbf{p}_{v,t})\cdot\mathbf{n}_{v,t} \le 0\}$ 内；而顶点 $v$ 获得完整间隙 $d_{v,t}$，并在下方松弛系数 $\gamma_r \in (0, 1)$ 作用下严格停留于开半空间 $\{(\mathbf{x} - \mathbf{p}_{v,t})\cdot\mathbf{n}_{v,t} \gt 0\}$ 内，两集合交集依然为空（$\delta_v = 0,\ \delta_t \gt 0$ 时完全对称）。
3. **纯切向滑移或彼此分离（$\delta_v = \delta_t = 0$）**：取中点平面 $\lambda_{v,t} = 0.5$，双方运动均不指向分离平面，故不施加任何截断。

#### 射线-平面截断比例

对任意顶点 $v$ 及其受约束的一张分离平面（记 $\tilde{\mathbf{n}}$ 为指向 $v$ 所在安全侧的单位法向，平面基准点为 $\mathbf{p}$，初始有符号安全距离 $s_0 = (\mathbf{x}_v - \mathbf{p})\cdot\tilde{\mathbf{n}} \ge 0$），沿试探射线 $\mathbf{x}_v + \tau\Delta\mathbf{x}_v$ 求解平面交点参数：

$$
t_i = -\frac{(\mathbf{x}_v - \mathbf{p}) \cdot \tilde{\mathbf{n}}}{\Delta\mathbf{x}_v \cdot \tilde{\mathbf{n}}}.
$$

引入松弛系数 $\gamma_r \in (0, 1)$ 以保留严格正裕量。当顶点平行于平面或远离平面（$\Delta\mathbf{x}_v \cdot \tilde{\mathbf{n}} \ge 0$，含 $t_i \lt 0$ 或无交点），或者即便逼近平面但整步仍保留足够安全裕量（$t_i \ge 1/\gamma_r$，即走完全步 $\tau = 1$ 后剩余距离仍不小于 $(1-\gamma_r)s_0$）时，均无需截断；否则按 $\gamma_r t_i$ 缩放：

```math
t_{v,i} = \begin{cases}
1, & \Delta\mathbf{x}_v \cdot \tilde{\mathbf{n}} \ge 0 \ \text{或}\ t_i \ge 1/\gamma_r,\\[2pt]
\gamma_r t_i, & 0 \le t_i \lt 1/\gamma_r.
\end{cases}
```

对顶点 $v$ 关联的全部接触平面取最小值 $t_v = \min_i t_{v,i}$，即得截断后位移 $\Delta\mathbf{x}_v^{\mathrm{trunc}} = t_v \Delta\mathbf{x}_v$。因为每对半空间的交集为凸多面体，只要每个顶点在所有约束平面上均停留在安全侧，由命题 2.1 可保证整个网格连续无穿透。

### 2.4 体单元无翻转条件（$\det F \gt 0$）的统一半空间表述

设三维四面体单元由四个顶点 $(v_0, v_1, v_2, v_3)$ 组成，参考构型与当前构型的边矩阵分别为

$$
D_m = [\bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0,\ \bar{\mathbf{x}}_2 - \bar{\mathbf{x}}_0,\ \bar{\mathbf{x}}_3 - \bar{\mathbf{x}}_0],\qquad
D_s = [\mathbf{x}_1 - \mathbf{x}_0,\ \mathbf{x}_2 - \mathbf{x}_0,\ \mathbf{x}_3 - \mathbf{x}_0],
$$

变形梯度为 $F = D_s D_m^{-1}$（参见 [1.3 第 2 节](../01-foundations/03-computational-mechanics-basics.md)）。当参考构型保持正定向（$\det D_m \gt 0$）时，体单元不发生翻转的条件等价于有向体积恒为正：

$$
\det F = \frac{\det D_s}{\det D_m} \gt 0 \iff 6 V_{\mathrm{signed}} = (\mathbf{x}_{v_k} - \mathbf{x}_a) \cdot \bigl((\mathbf{x}_b - \mathbf{x}_a) \times (\mathbf{x}_c - \mathbf{x}_a)\bigr) \gt 0,
$$

其中 $t_{-k} = (v_a, v_b, v_c)$ 为顶点 $v_k$ 的对面三角形（按右手定则排列，使对面单位法向 $\mathbf{n}_k$ 指向 $v_k$ 一侧）。几何上，四面体有向体积正比于顶点 $v_k$ 到对面三角形所在支撑平面的有向高度 $h_k = (\mathbf{x}_{v_k} - \mathbf{x}_a)\cdot\mathbf{n}_k$：

$$
V_{\mathrm{signed}} = \frac{1}{3} A_{t_{-k}}\, h_k.
$$

传统 IPC 对体单元翻转需额外求解关于步长 $\alpha$ 的三次行列式方程 $\det D_s(\alpha) = 0$ 并参与全局步长最小化。Planar-DAT（论文第 3.5 节）指出，四面体翻转本质上是顶点越过其对面所张成的平面，因而可直接将每个四面体的 4 组“顶点-对面”对 $(v_k, t_{-k})$ 视作与顶点-三角形接触同构的半空间排斥约束，复用完全相同的分离平面放置与射线截断流程，从而在单一代码路径内同时处理防穿透与防翻转。

需注意两项严格的几何与更新前提：

1. **逐色顺序更新（如 VBD 的 Gauss-Seidel 着色迭代）下的严格证明**：同一四面体的四个顶点在图着色中互不同色，故每次更新某一颜色时，四面体至多只有一个顶点 $v_k$ 发生位移，其对面三角形 $t_{-k}$ 保持静止（$\delta_{t_{-k}} = 0$，支撑平面法向 $\mathbf{n}_k$ 与面积 $A_{t_{-k}}$ 均不变）。此时自适应分离平面贴合对面支撑平面，对任意 $\tau \in [0, 1]$ 均有 $h_k(\tau) \ge (1 - \gamma_r) h_k(0) \gt 0$，从而严格保证 $\det F(\tau) \gt 0$。
2. **钝角四面体与同步多顶点更新的边界情形**：对于垂足落在对面三角形外部的钝角（或薄片状）四面体，防翻转所需的分离平面法向应取对面三角形的支撑平面法向 $\mathbf{n}_k$，而非有界三角形最近点连线方向；此外，若四个顶点在单轮内同时大幅度移动（如无着色的 Jacobi 或大步长全局更新），仅靠初始时刻固定的四张静态平面在极端大剪切-旋转下仍可能出现对面倾斜扫过顶点而致行列式变号，因此同步求解器需配合较小的每轮位移界（如查询半径退化界）或重检周期使用。

### 2.5 求解器无关与材料无关的多物理耦合

Planar-DAT 作为一个独立于底层物理求解器的后处理安全层，实现了两重解耦：

- **材料无关（Material-Agnostic）**：任何物体在截断阶段仅向接触对提供几何图元位置与试探位移，无需了解对方是刚体、四面体软体、薄壳布料还是 Cosserat 杆件，也无需装配跨材质耦合 Hessian。
- **求解器无关（Solver-Agnostic）**：无论是顶点块下降（VBD）、XPBD、投影动力学（PD）还是 Newton 型优化器，只要能在每轮迭代输出试探增量 $\Delta X$，均可将 DAT 作为后处理截断算子直接接入。

为完整覆盖异构多物理场景，论文进一步处理了两类非标准自由度，并与凸投影变体进行了对比：

#### 刚体旋转自由度与曲线轨迹

刚体顶点在旋转增量 $\Delta\boldsymbol{\theta}_b$ 与平移增量 $\Delta\mathbf{x}_b$ 下的运动不再是直线段，而是由 Rodrigues 旋转矩阵 $\mathcal{R}(\cdot)$ 定义的曲线轨迹（沿用 [Rigid-IPC](https://ipc-sim.github.io/rigid-ipc/) 的参数化）：

$$
\phi_i(t) = \mathcal{R}(\boldsymbol{\theta}_b + t\Delta\boldsymbol{\theta}_b)\hat{\mathbf{x}}_i + \mathbf{x}_b + t\Delta\mathbf{x}_b,\qquad t \in [0, 1].
$$

论文 Theorem 3.2 证明了**刚体面片穿面等价性**：若刚体上的三角形或边初始完全位于某分离平面的一侧半空间内，则其刚体运动轨迹与该平面相交，当且仅当至少有一个顶点穿越该平面。原因在于刚体变换保持面片上任意点关于顶点的重心坐标恒定，故任意点到平面的有符号距离始终等于各顶点有符号距离的同一凸组合。

基于该定理，论文 Algorithm 1 采用两阶段保守算法求单顶点对单平面的截断比 $t^\ast$：

1. **阶段一（离散采样与二分定位）**：在 $[0, 1]$ 上均匀采样 $K$ 个时刻（论文在 $\Delta t = 1/600\ \mathrm{s}$ 时取 $K = 8$ 并随步长缩放），计算有符号距离 $s(t_k) = \mathbf{n}^T(\phi_i(t_k) - \mathbf{p})$，寻找首次变号区间 $[t_{k-1}, t_k]$ 并在其中执行二分搜索得候选安全时刻 $t^\ast$。
2. **阶段二（区间算术弧段验证）**：因弯曲弧线可能在端点同号时于区间内部拱过平面，使用区间算术计算整段轨迹 $\phi_i([0, t^\ast])$ 的保守包围盒并检验其是否与平面相交；若相交，则在 $[0, t^\ast]$ 上继续二分直至包围盒完全位于安全侧，最后乘以松弛系数 $\gamma_r$。在较小时间步下轨迹近似直线，通常仅在末尾验证一次即可通过。

整个刚体取全部顶点与全部关联分离平面的最小截断比，统一缩放其刚体增量：

$$
t_b = \min_{v \in b}\min_{(\mathbf{n}, \mathbf{p}) \in \mathcal{P}_v} t^\ast_{v, \mathbf{n}, \mathbf{p}},\qquad
\Delta\boldsymbol{\theta}_b \leftarrow t_b\Delta\boldsymbol{\theta}_b,\qquad
\Delta\mathbf{x}_b \leftarrow t_b\Delta\mathbf{x}_b.
$$

#### 外部动画自由度（Animated DoFs）

运动学驱动的动画物体不直接一步跳转至目标帧，而是将其目标增量同样送入 DAT 管线，在多轮迭代中增量施加并接受相同的平面截断。这在力学行为上等效于以无穷大刚度将动画网格牵引至目标位姿：既能推开有限刚度的可变形体，又保证任意中间子步无穿透；若本步迭代耗尽时仍未走完全部动画增量，下一时间步则从当前安全构型继续向新目标逼近。

#### 截断与投影的权衡：Divide and Project（DAP）

由于所有半空间约束的交集构成凸多面体 $\mathcal{S}$，若用能量 Hessian $\mathbf{H}$ 定义范数度量，可将直接截断替换为能量最优的多面体投影（论文第 3.4 节与附录 B）：

$$
\Delta X_{\mathrm{DAP}} = \arg\min_{\Delta X' \in \mathcal{S}} \Vert \Delta X' - \Delta X \Vert_{\mathbf{H}}^2.
$$

该问题可由 Dykstra 对偶坐标上升算法逐半空间交替投影求解。但在数百万级接触下全局求解不可行；即便退化为逐顶点（以 VBD 局部 $3\times 3$ Hessian 块为度量）执行 Dykstra 投影，串行迭代仍带来约 $50\times$ 的额外耗时，因此论文将直接射线截断的 Planar-DAT 作为默认实用方案。

## 3. 极简手算例题：二维贴近平面滑移中的截断与人工阻尼

本节构造一个二维质点紧贴静止平面的滑移与斜撞算例，逐项手算各向同性球形截断（Isotropic-DAT）、平面半空间截断（Planar-DAT）与正交半空间投影（单平面 DAP）的有效步长与切向位移损失，以定量揭示人工阻尼与死锁的成因。

### 3.1 算例设定

考虑二维平面 $(x, y)$ 中一静止水平刚性表面位于 $y = 0$（表面上所有顶点位移为零，故 $\delta_t = 0$）。一质点 $v$ 初始位于 $\mathbf{x}_v = (0, d)$，其中初始法向间距 $d = 2\ \mathrm{mm}$，最近点 $\mathbf{c} = (0, 0)$，单位法向 $\mathbf{n} = (0, 1)$，安全松弛系数取 $\gamma_r = 0.9$。记试探位移为 $\Delta\mathbf{x} = (\Delta x_t, \Delta x_n)$，其中 $\Delta x_t$ 为沿 $x$ 轴的切向分量，$\Delta x_n$ 为沿 $y$ 轴的法向分量（$\Delta x_n \lt 0$ 表示向平面逼近）。

```text
  y
  ^
  |        . - - .   Isotropic-DAT 球界: 半径 r_iso = 0.9 mm (覆盖极小圆盘)
  |      /    v    \
  |  d=2 |   (0,2)  |===========> 试探位移 dx = (10, -1) mm (高切向滑移)
  |      \         /
  |        ' - - '
  +-------------------------------------------------> x
  0  Planar-DAT 自适应分离平面 (y = 0): 整片上半平面 y > 0 均可行
```

在各向同性截断（Isotropic-DAT）下，不依赖位移方向，质点允许的最大欧氏位移半径受限于半间隙（计入同等松弛系数 $\gamma_r$ 时 $r_{\mathrm{iso}} = \gamma_r \cdot \frac{d}{2} = 0.9\ \mathrm{mm}$；即便取无松弛的临界上限 $d/2 = 1.0\ \mathrm{mm}$，量级亦完全一致）。其截断比例由位移总模长决定：

$$
t_{\mathrm{iso}} = \min\!\left(1,\ \frac{r_{\mathrm{iso}}}{\sqrt{\Delta x_t^2 + \Delta x_n^2}}\right).
$$

在 Planar-DAT 下，因静止表面满足 $\delta_t = 0$：

- 若 $\Delta x_n \lt 0$，则 $\delta_v = -\Delta x_n \gt 0$，自适应分配参数 $\lambda = \frac{\delta_t}{\delta_t + \delta_v} = 0$，分离平面贴合 $y = 0$，质点获得完整法向净空 $d_v = d = 2\ \mathrm{mm}$；射线与平面交点时间为 $t_i = \frac{d_v}{-\Delta x_n}$，有效步长为 $t_{\mathrm{planar}} = 1$（当 $t_i \ge 1/\gamma_r = 10/9$）或 $t_{\mathrm{planar}} = \gamma_r t_i$（当 $t_i \lt 10/9$）。作为参照，若仅采用固定中点平面（$\lambda = 0.5$），则质点法向净空减半为 $d_v = 1\ \mathrm{mm}$。
- 若 $\Delta x_n \ge 0$，射线永不指向平面，直接取 $t_{\mathrm{planar}} = 1$。

### 3.2 三种典型运动状态的逐步手算

#### 情形 A：近切向轻微逼近， $\Delta\mathbf{x} = (10,\ -1)\ \mathrm{mm}$

1. **Isotropic-DAT（$r_{\mathrm{iso}} = 0.9\ \mathrm{mm}$）**：
   试探位移模长 $\Vert \Delta\mathbf{x} \Vert_2 = \sqrt{10^2 + (-1)^2} = \sqrt{101} \approx 10.050\ \mathrm{mm}$。有效步长为

   $$
   t_{\mathrm{iso}} = \frac{0.9}{\sqrt{101}} \approx 0.0896.
   $$

   截断后位移为 $(0.896,\ -0.090)\ \mathrm{mm}$。切向位移由 $10\ \mathrm{mm}$ 骤降至 $0.896\ \mathrm{mm}$，**切向位移损失率达 $91.0\%$**（即便按临界半径 $d/2 = 1.0\ \mathrm{mm}$ 计，$t_{\mathrm{iso}} \approx 0.0995$，切向损失仍高达 $90.0\%$）。
2. **Planar-DAT（自适应平面，$\lambda = 0,\ d_v = 2\ \mathrm{mm}$）**：
   交点时间 $t_i = 2 / 1 = 2$。因 $t_i = 2 \ge 1/\gamma_r \approx 1.111$，得有效步长 $t_{\mathrm{planar}} = 1$。截断后位移仍为 $(10,\ -1)\ \mathrm{mm}$，终态高度 $y' = 2 - 1 = 1\ \mathrm{mm} \gt 0$（严格无穿透），**切向位移损失为 $0\%$**。
   即便改用保守的固定中点平面（$\lambda = 0.5,\ d_v = 1\ \mathrm{mm}$），仍有 $t_i = 1/1 = 1 \lt 10/9$，得 $t_{\mathrm{planar,mid}} = 0.9 \times 1 = 0.9$，保留 $9.0\ \mathrm{mm}$ 切向位移（损失仅 $10.0\%$），仍为球形截断的 $10$ 倍。

#### 情形 B：纯切向滑移与零间隙极限， $\Delta\mathbf{x} = (10,\ 0)\ \mathrm{mm}$

1. **Isotropic-DAT**：$\Vert \Delta\mathbf{x} \Vert_2 = 10\ \mathrm{mm}$，$t_{\mathrm{iso}} = 0.9 / 10 = 0.09$，保留切向位移 $0.9\ \mathrm{mm}$（**损失 $91.0\%$**）。更重要的是，当密集接触使 $d \to 0^+$ 时，有效切向位移 $r_{\mathrm{iso}} = 0.45\,d \to 0$，质点沿切向完全**死锁**。
2. **Planar-DAT**：因 $\Delta\mathbf{x} \cdot \mathbf{n} = 0$，无论采用自适应平面还是中点平面，均有 $t_{\mathrm{planar}} = 1$，保留全部 $10\ \mathrm{mm}$ 切向位移（**损失 $0\%$**），且该性质与间距 $d \gt 0$ 的大小无关，从根本上消除了贴面滑移的人工阻尼与死锁。

#### 情形 C：大法向逼近斜撞， $\Delta\mathbf{x} = (10,\ -3)\ \mathrm{mm}$

此时质点沿法向的试探步幅超过间隙 $d = 2\ \mathrm{mm}$，必须触发法向截断：

1. **Isotropic-DAT**：$\Vert \Delta\mathbf{x} \Vert_2 = \sqrt{10^2 + (-3)^2} = \sqrt{109} \approx 10.440\ \mathrm{mm}$，$t_{\mathrm{iso}} = 0.9 / \sqrt{109} \approx 0.0862$，有效切向位移仅 $0.862\ \mathrm{mm}$（**损失 $91.4\%$**）。
2. **Planar-DAT（自适应射线截断）**：$t_i = 2 / 3 \lt 10/9$，有效步长

   $$
   t_{\mathrm{planar}} = \gamma_r t_i = 0.9 \times \frac{2}{3} = 0.6.
   $$

   截断后位移为 $(6.0,\ -1.8)\ \mathrm{mm}$，终态高度 $y' = 2 - 1.8 = 0.2\ \mathrm{mm} \gt 0$。可以看到，$t_{\mathrm{planar}} = 0.6$ 完全独立于切向分量 $\Delta x_t = 10\ \mathrm{mm}$，切向位移保留量达球形截断的近 $7$ 倍；但因射线截断沿原向量方向等比缩放，切向分量仍伴随法向截断损失了 $40.0\%$。
3. **单平面正交投影（DAP，$\mathbf{H} = I$，安全半空间 $y \ge (1-\gamma_r)d = 0.2\ \mathrm{mm}$）**：仅将法向分量从 $-3\ \mathrm{mm}$ 截断为 $-1.8\ \mathrm{mm}$，切向分量完全不受影响，得 $\Delta\mathbf{x}_{\mathrm{DAP}} = (10.0,\ -1.8)\ \mathrm{mm}$（**切向损失 $0\%$**）。

### 3.3 算例对照汇总

| 试探位移 $\Delta\mathbf{x}$ (mm) | 方法 | 有效步长 $t$ | 截断后位移 (mm) | 终态高度 $y'$ (mm) | 切向位移损失率 |
|---|---|---:|---|---:|---:|
| $(10,\ -1)$ 近切向逼近 | Isotropic-DAT ($r=0.9$) | $0.0896$ | $(0.896,\ -0.090)$ | $1.910$ | $91.0\%$ |
| $(10,\ -1)$ 近切向逼近 | Planar-DAT（中点 $\lambda=0.5$） | $0.9000$ | $(9.000,\ -0.900)$ | $1.100$ | $10.0\%$ |
| $(10,\ -1)$ 近切向逼近 | Planar-DAT（自适应 $\lambda=0$） | $1.0000$ | $(10.000,\ -1.000)$ | $1.000$ | $0.0\%$ |
| $(10,\ 0)$ 纯切向滑移 | Isotropic-DAT ($r=0.9$) | $0.0900$ | $(0.900,\ 0.000)$ | $2.000$ | $91.0\%$（$d\to 0$ 死锁） |
| $(10,\ 0)$ 纯切向滑移 | Planar-DAT（自适应 / 中点） | $1.0000$ | $(10.000,\ 0.000)$ | $2.000$ | $0.0\%$（无死锁） |
| $(10,\ -3)$ 大法向斜撞 | Isotropic-DAT ($r=0.9$) | $0.0862$ | $(0.862,\ -0.259)$ | $1.741$ | $91.4\%$ |
| $(10,\ -3)$ 大法向斜撞 | Planar-DAT（自适应射线） | $0.6000$ | $(6.000,\ -1.800)$ | $0.200$ | $40.0\%$ |
| $(10,\ -3)$ 大法向斜撞 | DAP（单平面欧氏投影） | 分量截断 | $(10.000,\ -1.800)$ | $0.200$ | $0.0\%$ |

该表清晰揭示了三层机理：Isotropic-DAT 将切向位移卷入分母 $\sqrt{\Delta x_t^2 + \Delta x_n^2}$，导致几乎全部切向运动被抹杀；Planar-DAT 将约束条件完全解耦为法向半空间判定，在纯切向与小法向逼近下彻底消除人工阻尼与死锁；而在大幅斜撞时，射线截断与完整投影（DAP）之间的切向差异，换取的是无需多面体迭代投影的极低计算成本。

## 4. GPU 并行结构、局部邻域查询与计算开销分析

将 Planar-DAT 落地至百万级图元的 GPU 实时仿真，需要解决全对复杂度、并发写归约与跨迭代碰撞检测复用三项工程问题（论文第 4 节与第 5.1 节）。

### 4.1 局部查询半径 $r_q$ 与远场退化界

直接遍历全部非邻接图元对需要 $O(N^2)$ 复杂度。实际实现利用 GPU BVH 仅查询距离小于查询半径 $r_q$ 的近邻顶点-三角形对 $\mathcal{F}_c$ 与边-边对 $\mathcal{E}_c$（当求解器包含排斥接触势能时，该候选集可直接复用；论文实验中一般取 $r_q = 1.5\,r_c$，接触半径 $r_c$ 依场景规模取 $0.2\ \mathrm{mm}$ 至 $5\ \mathrm{mm}$）。

对于距离超过 $r_q$ 而未进入候选集的远场图元，算法自动退化为半径为 $0.5\,\gamma_r r_q$ 的各向同性位移界：

$$
\text{若 }\Vert \Delta\mathbf{x}_v^{\mathrm{trunc}} \Vert_2 \gt 0.5\,\gamma_r r_q,\quad
\text{则 }\Delta\mathbf{x}_v^{\mathrm{trunc}} \leftarrow \frac{0.5\,\gamma_r r_q}{\Vert \Delta\mathbf{x}_v^{\mathrm{trunc}} \Vert_2}\Delta\mathbf{x}_v^{\mathrm{trunc}}.
$$

对于刚体旋转自由度，则同样用二分与区间算术确保每个顶点的曲线轨迹完全落在半径为 $0.5\,\gamma_r r_q$ 的球内。由于任意未检出图元对的初始距离均大于 $r_q$，该远场退化界保证了局部邻域查询下的全局严格无穿透性。

### 4.2 按接触对并行的无全局同步截断内核

在 GPU 上执行 Algorithm 2 时，如何将数千万条接触对的截断比归约到各顶点 $t_v$ 直接决定内核吞吐量。论文比较了三种并行映射策略：

| 并行策略 | 线程映射与归约方式 | 相对性能与瓶颈原因 |
|---|---|---|
| 逐顶点串行遍历 | 每顶点 1 线程，遍历其邻接面片及所有关联接触对 | 基准（最慢）；不同顶点的邻域接触数方差极大，导致严重的线程束分化与负载不均 |
| 逐顶点线程块归约 | 每顶点 1 个线程块，块内并行处理接触对并做共享内存最小归约 | 比逐顶点串行快约 $10\times$，但受限于线程块调度与低接触度顶点的槽位浪费 |
| **按接触对并行 + `atomic_min`** | **每接触对 $(f_1, f_2)$ 分配 1 线程，计算分离平面与 4 个顶点截断比后直接 `atomic_min` 写回 $t_v$** | **最优：比逐顶点串行快约 $20\times$，比线程块归约快约 $2\times$** |

按接触对并行之所以显著胜出，关键在于原子最小值的“快速早剪枝”效应：将全部 $t_v$ 初始化为 $1$ 后，最早执行的一批紧迫接触线程会迅速将 $t_v$ 压低，随后绝大多数线程在比较新值与当前全局值时不满足更小条件，直接跳过写回操作，大幅缓解全局内存写竞争。

紧随其后的逐顶点缩放与 $0.5\,\gamma_r r_q$ 球界截断完全独立，全过程**不存在类似全局 CCD 线搜索的跨全网格全局最小归约（`global min`）与多轮能量回溯同步**；仅对包含刚体的场景，需在刚体内部对所属顶点做一次局部归约 $t_b = \min_{v \in b} t_v$。

### 4.3 跨迭代位移累积、固定重检频率与 CUDA Graph 管线

若每轮求解迭代均重建 BVH 并重新执行碰撞检测，总耗时将完全被碰撞检测吞噬。论文 Algorithm 3 采用“基准构型冻结 + 累积位移截断”的双状态管线，使碰撞检测只需按固定间隔执行：

```text
  基准构型 X_in, 预测位置 Y
         |
         v
  初始猜测 dX  -->  BVH 邻域查询(X, r_q) 得 F_c, E_c  -->  dX = DAT(X, dX, F_c, E_c)
         |
         v
  +========================================================+
  |  对每轮求解迭代 i = 1 .. n_iter (VBD 中对应逐色更新):    |
  |                                                        |
  |  [若达到固定重检周期 (如每 5 轮)]:                       |
  |     X  <- X + dX          (提交累积位移到基准构型)       |
  |     dX <- 0               (清零累积位移)                 |
  |     重建 BVH 查询(X, r_q) 更新 F_c, E_c                  |
  |                                                        |
  |  增量累加:  dX <- dX + solverIteration(X, dX, Y, ...)   |
  |  安全截断:  dX <- DAT(X, dX, F_c, E_c, r_q)             |
  |             (关键: 始终以基准构型 X 而非 X+dX 为起点)    |
  +========================================================+
         |
         v
  步末提交: X <- X + dX,  速度更新: V <- (X - X_in) / dt
```

这一设计包含两个关键细节：

1. **基准构型一致性**：候选接触集 $\mathcal{F}_c, \mathcal{E}_c$ 是在基准构型 $X$ 下查询得到的，因此中间各轮迭代必须持续将求解器增量累加至 $\Delta X$，并以 $(X, \Delta X)$ 调用 `DAT`，确保每条轨迹线段 $X \to X + \Delta X$ 均受构型 $X$ 的互斥半空间与 $0.5\,\gamma_r r_q$ 远场球界保护，直至下一次重新执行碰撞检测时才提交 $X \leftarrow X + \Delta X$ 并清零 $\Delta X$。
2. **固定检测周期与单 CUDA Graph 捕获**：OGC 原作通过统计越界顶点数量动态触发重检，需要 CPU 读回计数并改变控制流；Planar-DAT 改为固定频率（如每 5 轮求解迭代执行一次碰撞检测），彻底消除主机–设备同步与数据回传，从而将完整时间步捕获为单一 CUDA Graph，显著压缩小网格场景的内核启动延迟（参见 [1.4 节](../01-foundations/04-gpu-architecture-and-roofline.md)）。

### 4.4 单步开销构成与端到端净收益

在布料拧转回弹测试（图 5，NVIDIA RTX PRO 6000 Blackwell GPU）中，Planar-DAT 结合 GPU-VBD 的单时间步耗时分布如下：

- **碰撞检测（BVH 更新与局部邻域查询）**：$63.5\%$；
- **弹性与接触力及局部 Hessian 累加**：$13.8\%$；
- **Planar 截断内核**：$12.8\%$；
- **其余操作**：$9.9\%$。

尽管 Planar-DAT 需逐接触对计算分离平面与自适应权重，使单轮迭代时间略高于 Isotropic-DAT（额外开销占总步时不足 $10\%$），但由于碰撞检测主导整体成本，且 Planar-DAT 消除了阻尼与锁死，允许使用更大的时间步长与更少的迭代/重检次数，因此在密集接触场景中端到端运行速度反而比 Isotropic-DAT 至少快 $2\times$。

## 5. 实验定位、方法对照、适用条件与局限性

### 5.1 核心基准与压力测试定位

论文在 NVIDIA RTX PRO 6000 Blackwell GPU 上基于 CUDA 实现的 VBD + OGC 接触势能管线开展了定量基准与多物理压力测试（所有数值均引自原文第 5.2–5.3 节与表 1–2）：

1. **900 万随机位移可控基准（原文表 2）**：在 10 个随机生成的不相交三角网格（各 3000 个三角形）上施加 100 组随机线性位移及“旋转 + 平移”刚体形变（幅值为网格尺寸的 $1\%$，查询半径 $r_q$ 为形变尺度的 $2$ 倍），统计逐顶点位移模长保留率的相对比值：
   - 相比 **Isotropic-DAT**：Planar-DAT 的均值保留率提升 **$2.22\times$**（纯线性）与 **$2.34\times$**（旋转+线性），中位数提升 $1.42\times / 1.65\times$，第 99 百分位达 **$14.1\times / 17.4\times$**，最大达 **$157.6\times / 178.2\times$**；最大增益集中在多方向紧密包围的高难接触区。
   - 相比 **全局 CCD 截断**：均值提升 **$265\times$**（纯线性）与 **$289\times$**（旋转+线性），最大达 **$460\times / 512\times$**。
2. **求解器收敛率与单轮代价对比（原文图 16）**：在拧转布料释放瞬间的 500 轮 VBD 迭代中（每 20 轮碰撞检测一次），Planar-DAT 的早期力残差下降显著快于 Isotropic-DAT，单位挂钟时间收敛最优；全局 CCD 单轮耗时约 $16\ \mathrm{ms}$（慢约 $16\times$），且因离散检测未捕捉到的早碰缺乏排斥力而触发 TOI 锁死，残差快速停滞于平台；逐顶点 DAP 的逐轮收敛曲线与 Planar-DAT 接近，但单轮耗时长约 **$50\times$**。
3. **典型大规模与多物理场景（原文表 1）**：
   - **200 层布料落圆柱**：400 万顶点、784 万三角形、持续超过 2000 万个同时接触对（$\Delta t = 1/600\ \mathrm{s}$，10 轮迭代），Planar-DAT 平均 **$12.6\ \mathrm{ms/步}$**（约 8 有效 FPS），时间步为 OGC 原文报告的 2 倍、每步迭代减半、场景规模扩大 4 倍；而 Isotropic-DAT 在该场景下因严重锁死无法完成。
   - **铅弹穿过螺旋膛线刚性枪管**：9.7K 顶点、46.6K 四面体（$\Delta t = 1.7\times 10^{-5}\ \mathrm{s}$，20 轮迭代，平均 $1.0\ \mathrm{ms/步}$），在极端摩擦高速滑移下加速至 $369\ \mathrm{m/s}$ 出膛并发生大变形以贴合膛线沟槽，全程无穿透。
   - **对旋齿轮碾压软体 Armadillo**：15K 顶点、60K 四面体（$\Delta t = 1/600\ \mathrm{s}$，平均 $1.1\ \mathrm{ms/步}$），动画刚体齿轮挤压下同步保持无穿透与体单元无翻转。
   - **异构多物理耦合与纱线缠绕**：软体、布料与刚体齿轮同场跌落（平均 $1.8\ \mathrm{ms/步}$）；130K 段 Cosserat 杆构成的两片针织纱布相互拧结后释放（$\Delta t = 1/2520\ \mathrm{s}$，Planar-DAT 平均 $0.45\ \mathrm{ms/步}$ 顺利滑移解开，而 Isotropic-DAT 发生显著死锁）。

### 5.2 与相关无穿透框架的系统对照

| 比较维度 | IPC（全局线搜索） | StiffGIPC（GPU IPC） | OGC（Isotropic-DAT） | Planar-DAT（本文） | DAP（多面体投影） |
|---|---|---|---|---|---|
| 核心无穿透机制 | 屏障势能 + 全局 CCD 线搜索 | 屏障势能 + GPU 全局 CCD + ABD/纤维拉伸 | 偏移几何接触 + 球形逐顶点位移界 | 方向感知分离半空间 + 逐顶点射线截断 | 分离半空间交集 + Hessian 度量迭代投影 |
| 体单元防翻转方式 | 逐四面体三次方程求步长 $\alpha_{\mathrm{vol}}$ 参与全局最小化 | 同 IPC，纳入全局可行步长上界 | 未统一纳入单一套截断框架 | 将四面体顶点-对面统一为半空间约束 | 同 Planar-DAT 半空间约束 |
| 位移方向感知与切向行为 | 沿统一搜索方向缩放；单点早碰锁死全网切向运动 | 同 IPC 线搜索结构 | 忽略位移方向；球界压缩切向与分离运动，易阻尼/死锁 | 利用 $\Delta X$ 自适应放置平面；纯切向与分离方向零截断 | 完全解耦法向与切向，斜撞时亦保持最优能量投影 |
| GPU 并行与全局同步 | 每轮迭代需全局 CCD 归约与线搜索回溯同步 | 依赖 CE-MAS 预条件器、PCG 全局点积与线搜索同步 | 全局部并行，无全局步长同步（原版动态重检需 CPU 计数） | 按接触对并行 + `atomic_min`，固定周期重检可单 CUDA Graph 执行 | 逐顶点 Dykstra 串行迭代，并行效率低（约慢 $50\times$） |
| 求解器与多物理耦合度 | 与 Newton/线搜索紧耦合，刚体/杆件需专用 CCD | 针对可变形体与仿射体联合装配统一求解器 | 与局部迭代求解器（如 VBD）契合，面向降维薄壳 | 求解器无关、材料无关；支持刚体曲轨、软体、薄壳、杆件与动画体 | 求解器无关，但依赖局部或全局 Hessian 度量 |
| 主要优势与短板 | 势能光滑且有能量下降保证；实时吞吐量低、易 TOI 锁死 | 高刚度布料与仿射体收敛强；仍受全局系统求解与 CCD 约束 | 单轮截断极轻；密集接触存在明显人工阻尼与死锁 | 兼顾高吞吐、低阻尼与多物理统一；截断本身不保能量/动量 | 单轮能量最贴合；计算开销过高，不适合实时仿真 |

### 5.3 适用条件与固有局限性

根据论文第 6 节的讨论与上述数学推导，Planar-DAT 并非在所有场景下无条件优于全局优化方法，其主要边界条件包括：

1. **查询半径 $r_q$ 引发的远场退化阻尼**：为避免 $O(N^2)$ 全对检测，所有超出查询半径 $r_q$ 的潜在接触均退化为半径 $0.5\,\gamma_r r_q$ 的各向同性截断。在极大时间步长、极高运动速度且 $r_q$ 设得过小时，远场球界会被频繁触发，重新引入人工阻尼。
2. **未充分收敛时的动量与能量非守恒**：DAT 仅从几何上保证轨迹可行性，截断操作本身既非辛积分也非保动量/保能量投影，且不执行类似 IPC 的 Armijo 能量单调下降检验。在实时应用中若迭代次数受预算限制而在残差尚未收敛时终止，截断引起的非保守速度修正可能影响高精度工程仿真的物理保真度。
3. **快速旋转刚体的曲线轨迹成本**：刚体顶点轨迹的非线性使 Algorithm 1 必须执行离散采样与区间算术包围盒二分验证，带来额外计算开销；在极高角速度下，采样点数 $K$ 需随时间步长与转速仔细标定。
4. **底层接触势能的继承局限**：论文实现采用 OGC 作为排斥接触模型，因此继承了 OGC 在非凸边界区域接触能量不连续的性质。DAT 作为后处理截断层本身并不改善底层接触势能的光滑性或法向连续性。
5. **射线截断在强烈斜撞中的残留缩放**：正如第 3 节情形 C 所示，当试探位移同时具有大法向穿透分量与大切向分量时，逐顶点射线缩放会以同一比例压缩切向分量；虽然其保留量远高于球形截断，但仍逊于完整的半空间正交投影（DAP）。

## 习题

1. 设某非邻接顶点-三角形对当前间距 $d = 3\ \mathrm{mm}$，单位法向 $\mathbf{n} = (0, 1)$。顶点试探位移为 $\Delta\mathbf{x}_v = (4, -2)\ \mathrm{mm}$，三角形三顶点沿法向最大朝向位移为 $\delta_t = 1\ \mathrm{mm}$，松弛系数 $\gamma_r = 0.9$。计算自适应划分参数 $\lambda_{v,t}$、双方分配的法向净空 $(d_v, d_t)$ 与有效截断步长 $(t_v, t_t)$；若改用固定中点划分（$\lambda_{v,t} = 0.5$），顶点端将多损失多少比例的有效位移？
2. 考虑一个正定向四面体，某时刻顶点 $v_0 = (0, 0, h)$（$h \gt 0$），其对面三角形 $t = (v_1, v_2, v_3)$ 位于平面 $z = 0$ 且在本色迭代中保持静止。设顶点 $v_0$ 的试探位移为 $\Delta\mathbf{x}_0 = (\Delta x, \Delta y, -\Delta z)$，其中 $\Delta z \gt 0$。在松弛系数 $\gamma_r \in (0, 1)$ 下，推导 Planar-DAT 给出的截断步长 $t_0$ 及步末有向体积与初始体积之比 $V' / V$，并说明为何整个线性运动过程严格满足 $\det F(\tau) \gt 0$。
3. 在第 4.3 节的跨迭代位移累积管线（Algorithm 3）中，设第 1 轮基于基准构型 $X$ 执行了半径为 $r_q$ 的碰撞检测并截断得到 $\Delta X^{(1)}$，第 2 轮不重新做碰撞检测，求解器又给出增量 $\delta X^{(2)}$。说明为何第 2 轮必须以 $(X,\ \Delta X^{(1)} + \delta X^{(2)})$ 而非 $(X + \Delta X^{(1)},\ \delta X^{(2)})$ 调用 Planar-DAT，并构造一个一维数值反例说明误用后者的穿透风险。

<details>
<summary>参考解答</summary>

1. 顶点朝向三角形的法向逼近量为 $\delta_v = \max(-(-2), 0) = 2\ \mathrm{mm}$，已知 $\delta_t = 1\ \mathrm{mm}$。按自适应公式得

   ```math
   \lambda_{v,t} = \frac{\delta_t}{\delta_t + \delta_v} = \frac{1}{1 + 2} = \frac{1}{3},
   \qquad d_t = \lambda_{v,t} d = 1\ \mathrm{mm},
   \qquad d_v = (1 - \lambda_{v,t}) d = 2\ \mathrm{mm}.
   ```

   两侧到达分离平面的交点时间均为 $t_{i,v} = 2 / 2 = 1$ 与 $t_{i,t} = 1 / 1 = 1$。因 $1 \lt 1/\gamma_r = 10/9$，两侧有效步长均为 $t_v = t_t = 0.9 \times 1 = 0.9$，步末剩余法向间隙为 $3 - 0.9\times 2 - 0.9\times 1 = 0.3\ \mathrm{mm} \gt 0$。若改用固定中点划分 $\lambda_{v,t} = 0.5$，则 $d_v = d_t = 1.5\ \mathrm{mm}$，顶点侧交点时间降至 $t_{i,v} = 1.5 / 2 = 0.75$，有效步长缩为 $t_{v,\mathrm{mid}} = 0.9 \times 0.75 = 0.675$；与自适应方案的 $0.9$ 相比，顶点端多损失了 $(0.9 - 0.675)/0.9 = 25\%$ 的有效位移（切向位移由 $3.6\ \mathrm{mm}$ 降至 $2.7\ \mathrm{mm}$）。

2. 对面三角形 $t$ 静止（$\delta_t = 0$），顶点 $v_0$ 朝对面法向 $\mathbf{n} = (0, 0, 1)$ 的逼近量为 $\delta_{v_0} = \Delta z \gt 0$，故自适应分离平面贴合 $z = 0$，顶点净空为 $h$。射线交点参数为 $t_i = h / \Delta z$。按第 2.3 节的射线截断公式：

   - 若 $h / \Delta z \ge 1/\gamma_r$（即 $\Delta z \le \gamma_r h$），则 $t_0 = 1$，步末高度 $h' = h - \Delta z \ge (1 - \gamma_r) h \gt 0$，$V' / V = 1 - \Delta z / h \ge 1 - \gamma_r \gt 0$；
   - 若 $h / \Delta z \lt 1/\gamma_r$（即 $\Delta z \gt \gamma_r h$），则 $t_0 = \gamma_r h / \Delta z$，步末高度 $h' = h - t_0 \Delta z = (1 - \gamma_r) h \gt 0$，$V' / V = 1 - \gamma_r \gt 0$。

   因为对面三角形静止，面积 $A_t$ 与法向 $\mathbf{n}$ 恒定，四面体沿线性轨迹的任意时刻 $\tau \in [0, 1]$ 均有 $h(\tau) = (1 - \tau) h + \tau h' \ge \min(h, h') \gt 0$，故 $\det F(\tau) = V(\tau) / V_{\mathrm{rest}} \propto h(\tau) \gt 0$ 在整段轨迹上严格成立。

3. 候选接触集 $\mathcal{F}_c, \mathcal{E}_c$ 仅保证覆盖初始构型 $X$ 下距离不超过 $r_q$ 的图元对；所有远场未检出图元仅受“相对构型 $X$ 的总位移模长不超过 $0.5\,\gamma_r r_q$”的球界保护。若第 2 轮改以 $X + \Delta X^{(1)}$ 为新起点截断 $\delta X^{(2)}$，则两轮各自的位移均可能达到 $0.5\,\gamma_r r_q$，累计总位移可达 $\gamma_r r_q$，从而越过与未检出远场障碍物之间的半间隙。
   一维反例：设查询半径 $r_q = 10$、$\gamma_r = 0.9$，两质点初始位于 $x_A = 0$、$x_B = 10.5$（间距 $10.5 \gt r_q$，未检出为接触对）。单轮允许远场位移界为 $0.5\,\gamma_r r_q = 4.5$。若两轮均令 $A$ 向右推进 $+4.5$、$B$ 向左推进 $-4.5$，且误以更新后的位置为起点施加球界截断，则两轮后 $x_A = 9.0$、$x_B = 1.5$，两者在未触发任何接触对检测的情况下直接互相穿透。若始终以基准构型 $X$ 对总累积位移 $\Delta X^{(1)} + \delta X^{(2)}$ 截断，则两轮后总位移仍受限于 $4.5$，$x_A \le 4.5 \lt 6.0 \le x_B$，严格无穿透。

</details>

[目录](../README.md) · [3.4 无屏障无穿透弹性动力学](04-barrier-free-elastodynamics.md) · [3.6 DiffGIPC](06-diffgipc-differentiable-contact.md) · [1.7 碰撞检测与 CCD](../01-foundations/07-collision-detection-bvh-and-ccd.md)
