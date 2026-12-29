# 4.3 ComFree-Sim：无互补解析接触模型与高密度接触的线性缩放

[目录](../README.md) · [4.1 Kamino](01-kamino-closed-loop-explained.md) · [4.2 双边凝聚与精修](02-innovation-sra-mp-ncp.md) · [4.4 CQDC-Warp](04-cqdc-warp-differentiable-contact.md)

[4.1 节](01-kamino-closed-loop-explained.md)与 [4.2 节](02-innovation-sra-mp-ncp.md)讨论了在约束空间联立求解双边关节与单边摩擦接触的路线。当场景转入多指灵巧手操作或密集堆叠物体时，单步活跃接触点数 $m$ 往往远高于刚体数目，接触解析成为整条仿真流水线的主导瓶颈。

[ComFree-Sim（Borse、Xie、Huang 与 Jin，arXiv:2603.12185，2026）](https://arxiv.org/abs/2603.12185)采用与互补迭代求解器截然不同的思路：基于 [Jin（RSS 2025）](https://arxiv.org/abs/2408.07855)提出的无互补（complementarity-free）多接触模型，在对偶摩擦锥内以阻抗式预测—修正直接给出接触冲量的闭式解析表达式，并将切向、扭转与滚动摩擦统一至六维接触模型。以下沿用 [2.3 节](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md)与 [4.1 节](01-kamino-closed-loop-explained.md)的力学记号，推导该模型的数学构造与物理差异，结合二维手算例题检验单点与双点误差，并分析其 GPU 并行复杂度、实测表现与适用边界。

## 1. 问题背景：高密度接触下 Delassus 组装与迭代求解器的超线性膨胀

刚体时间步进通常包含碰撞检测、接触解析与状态积分三个阶段。设系统广义速度维数为 $n_v$（最大坐标下 $N$ 个刚体对应 $n_v=6N$；关节约简坐标下 $n_v$ 为广义自由度数），当前步检测到 $m$ 个活跃接触点。每个三维接触点提供 1 条法向与 2 条切向约束行（若计入扭转与滚动摩擦，维度升至 5 或 6 维，令每点约束维数为 $d_c$，总接触行数为 $n_c=d_c m$）。

沿用 [2.3 节](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) 的离散冲量平衡关系，记时间步长为 $h\gt 0$（原论文记为 $dt$），步初速度为 $u^-$，步末速度为 $u^+$，广义质量矩阵为 $M\in\mathbb R^{n_v\times n_v}$，非接触广义力（含重力、驱动力矩及科氏与离心偏置项）汇总为 $f_{\mathrm{nc}}=\tau-c$。定义无接触自由预测速度（原论文称为光滑预测速度 $v_{\mathrm{smooth}}^+$）为

$$
u_f=u^-+hM^{-1}f_{\mathrm{nc}}.
$$

引入接触雅可比 $J\in\mathbb R^{n_c\times n_v}$ 与接触冲量 $\beta=h\lambda\in\mathbb R^{n_c}$，消去 $u^+$ 后，接触相对速度满足

$$
v=Ju^+=JM^{-1}J^T\beta+Ju_f=D\beta+v_f,
$$

其中 $D=JM^{-1}J^T\in\mathbb R^{n_c\times n_c}$ 为 Delassus 矩阵。在多指灵巧手抓取或密集散体堆叠中，同一被操作物体或掌心表面可能同时承受数十至数百个接触点，此时经典互补与优化求解路径的开销随 $m$ 超线性增长，主要来源有三方面。

1. **显式 Delassus 组装与稠密分解的二次至三次膨胀**：若将共享刚体上所有接触耦合显式组装为 $D$，即使 $J$ 每行仅涉及至多两个刚体，同一物体的 $m_b$ 个接触点两两相连，仍会在 $D$ 中形成维度为 $(d_c m_b)\times(d_c m_b)$ 的稠密子块。存储成本为 $O(m_b^2)$，Cholesky 分解成本为 $O(m_b^3)$，后续每轮前代与回代为 $O(m_b^2)$。
2. **迭代法收敛步数随接触密度与条件数上升**：采用无矩阵迭代（如投影 Gauss–Seidel、近端 ADMM 配合共轭残差法，或 MuJoCo 的原始空间 Newton/CG）虽可避开 $O(m^3)$ 分解，但当多点共享同一物体或形成接触链时，Delassus 矩阵秩亏且谱条件数恶化（参见 [4.1 节第 4 部分](01-kamino-closed-loop-explained.md)）。达到固定残差容差所需的迭代轮数 $K(m)$ 往往随 $m$ 增长，使总成本变为 $O(K(m)\cdot m)$ 的超线性关系；同时每轮迭代包含跨接触点或跨自由度的全局归约与同步。
3. **GPU 多环境并行中的同步与尾延迟**：在 GPU 上并行仿真数千个环境或为在线采样模型预测控制（MPPI）展开数百条轨迹时，迭代法内部存在串行轮次依赖与分支发散，整批吞吐量受限于接触最密集、收敛最慢的线程块。

ComFree-Sim 的核心取舍在于：放弃在单步内迭代求解耦合互补方程，转而对逆 Delassus 算子作对角阻抗近似，在对偶锥面片上以一次显式闭式运算直接求得满足原始库仑摩擦锥的冲量，从而把接触解析的每步计算与访存压缩至随 $m$ 线性增长的固定内核序列。

## 2. 核心数学模型与逐步推导

以下结合 [ComFree-Sim 第 III 节](https://arxiv.org/html/2603.12185v3)与理论前作 [Jin（RSS 2025）第 III–IV 节](https://arxiv.org/abs/2408.07855)，逐步推导无互补六维接触模型的构造过程，并辨析其近似环节引入的物理偏差。为与本讲义前文记号保持一致，下文以 $u$ 表示系统广义速度（对应原论文的 $v$），以 $h$ 表示步长（对应原论文的 $dt$），以 $\lambda$ 表示步内平均接触广义力（其冲量为 $\beta=h\lambda$）。

### 2.1 广义六维摩擦锥及其对偶锥多面体化

考虑单对潜在接触物体在当前构型 $q$ 下的法向有符号间隙 $\phi$（$\phi\gt 0$ 表示分离，$\phi\lt 0$ 表示压入）。在局部接触坐标系下，将广义接触力/力矩（wrench）分解为法向反力 $\lambda^n\in\mathbb R$、切向滑移摩擦力 $\lambda^{\mathrm t}\in\mathbb R^2$、绕接触法线的扭转摩擦力矩 $m^{\mathrm{tor}}\in\mathbb R$ 以及切平面内的滚动摩擦力矩 $m^{\mathrm{rol}}\in\mathbb R^2$，共六维。原始摩擦锥约束写为

```math
\lambda^n\ge 0,\qquad
\Vert\lambda^{\mathrm t}\Vert_2\le\mu^{\mathrm t}\lambda^n,\qquad
|m^{\mathrm{tor}}|\le\mu^{\mathrm{tor}}\lambda^n,\qquad
\Vert m^{\mathrm{rol}}\Vert_2\le\mu^{\mathrm{rol}}\lambda^n.
```

量纲检验表明，切向摩擦系数 $\mu^{\mathrm t}$ 无量纲；由于 $m^{\mathrm{tor}},m^{\mathrm{rol}}$ 具有力乘以长度的量纲（$\mathrm{N\cdot m}$），而 $\lambda^n$ 为力（$\mathrm N$），因此 $\mu^{\mathrm{tor}}$ 与 $\mu^{\mathrm{rol}}$ 具有**长度量纲**（$\mathrm m$），物理上对应等效接触斑块半径。

设两接触体在接触点处的相对线速度与相对角速度为 $(v_c,\omega_c)=Ju$，按相同方向分解为法向速度 $v_c^n=J_n u\in\mathbb R$、切向滑移速度 $v_c^{\mathrm t}=J_{\mathrm t} u\in\mathbb R^2$、法向扭转角速度 $\omega_c^{\mathrm{tor}}=J_{\mathrm{tor}} u\in\mathbb R$ 与切平面滚动角速度 $\omega_c^{\mathrm{rol}}=J_{\mathrm{rol}} u\in\mathbb R^2$。仿照 Anitescu 锥互补模型（将非关联库仑摩擦松弛为对偶锥约束，详见 [2.3 节第 2.1 部分](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md)），速度空间内对应的三个二次对偶锥不等式为

```math
\begin{aligned}
\mu^{\mathrm t}\Vert J_{\mathrm t}u\Vert_2 &\le J_n u+\phi/h,\\[2pt]
\mu^{\mathrm{tor}}|J_{\mathrm{tor}}u| &\le J_n u+\phi/h,\\[2pt]
\mu^{\mathrm{rol}}\Vert J_{\mathrm{rol}}u\Vert_2 &\le J_n u+\phi/h.
\end{aligned}
```

检验右侧与左侧量纲：$\mu^{\mathrm{tor}}|J_{\mathrm{tor}}u|$ 的单位为 $\mathrm m\cdot \mathrm{rad/s}=\mathrm{m/s}$，与 $J_n u$ 及 $\phi/h$ 一致。统一记摩擦通道索引 $\mathrm s\in\{\mathrm t,\mathrm{tor},\mathrm{rol}\}$。为便于解耦计算，对每个通道在对应子空间内选取一组中心对称的 $n_{\mathrm s}$ 个单位方向向量 $\{d_{\mathrm s}^{(j)}\}_{j=1}^{n_{\mathrm s}}$（例如扭转一维取 $n_{\mathrm{tor}}=2$，即 $\pm 1$；切向与滚动二维通常取正四边形或正多边形对称单位向量，如 $n_{\mathrm t}=4$ 对应 $(\pm 1,0)^T,(0,\pm 1)^T$），并定义方向雅可比行 $J_{\mathrm s}^{(j)}=(d_{\mathrm s}^{(j)})^T J_{\mathrm s}$。由此得到线性化的多面体对偶锥约束：

```math
\tilde J_{\mathrm s} u+\frac{\tilde\phi_{\mathrm s}}{h}\ge 0,\qquad
\tilde J_{\mathrm s}=
\begin{bmatrix}
J_n-\mu^{\mathrm s} J_{\mathrm s}^{(1)}\\
\vdots\\
J_n-\mu^{\mathrm s} J_{\mathrm s}^{(n_{\mathrm s})}
\end{bmatrix},\qquad
\tilde\phi_{\mathrm s}=\phi\mathbf 1_{n_{\mathrm s}}.
```

上述不等式逐分量成立，第 $j$ 行对应通道 $\mathrm s$ 对偶多面体锥的第 $j$ 个面片。

### 2.2 从优化接触对偶问题到无互补闭式修正

先将所有活跃接触点与所有通道的多面体约束堆叠为 $\tilde J u+\tilde\phi/h\ge 0$。在动力学步进中，Anitescu 多面体锥互补（QP）模型求解极小化动能偏差的凸二次规划：

$$
\min_{u^+}\ \frac12 (u^+-u_f)^T M(u^+-u_f)\qquad
\text{s.t.}\quad h\tilde J u^++\tilde\phi\ge 0.
$$

引入对应各多面体面片的非负拉格朗日乘子（面片冲量）$\beta=h\lambda\ge 0$，由 KKT 平稳性条件可得

$$
u^+=u_f+M^{-1}\tilde J^T\beta.
$$

将其代入拉格朗日函数并消去 $u^+$，得到关于 $\beta$ 的对偶二次规划（参见 [Jin（RSS 2025）式 (10)–(13)](https://arxiv.org/abs/2408.07855)）。若进一步加入对角正则矩阵 $R\succ 0$（与 MuJoCo 保证对偶问题严格凸的处理一致），对偶最优性条件为标准线性互补问题：

$$
0\le\beta\ \perp\ \big(\tilde J M^{-1}\tilde J^T+R\big)\beta+\big(\tilde J u_f+\tilde\phi/h\big)\ge 0.
$$

该式左侧矩阵 $\tilde D_R=\tilde J M^{-1}\tilde J^T+R$ 通常包含大量非零非对角项，使所有面片与所有接触点的乘子相互耦合。ComFree-Sim 消除互补求解器的关键代数替换是：用一个**正定对角阻抗矩阵**近似上述耦合矩阵的逆，即

$$
K(q)h^2+D(q)h\approx\big(\tilde J M^{-1}\tilde J^T\big)^{-1},
$$

其中 $K(q)\succ 0$ 与 $D(q)\succ 0$ 均为对角矩阵，分别在对偶锥空间内起弹簧刚度与速度阻尼的作用。

当系数矩阵退化为正定对角阵时，线性互补条件逐行解耦。记第 $r$ 个面片的自由预测对偶锥违约（位移尺度）为 $\delta_r=h(\tilde J u_f)_r+\tilde\phi_r$，若仅含刚度项 $K$（无阻尼），则对角互补问题 $0\le\lambda_r\perp K_r^{-1}\lambda_r+\delta_r/h\ge 0$（等价于冲量形式 $0\le\beta_r\perp (K_r h^2)^{-1}\beta_r+\delta_r/h\ge 0$）具有唯一闭式解 $\lambda_r=(-K_r \delta_r)_+$，其中 $(x)_+=\max(x,0)$。进一步在动力学场景中叠加与预测对偶锥速度 $(\tilde J u_f)_r$ 成正比的阻尼项 $D(q)$ 以增强耗散与稳定性，即得到 [ComFree-Sim 式 (8)–(9)](https://arxiv.org/html/2603.12185v3) 的核心预测—修正公式：

```math
\begin{aligned}
\lambda_{\mathrm s}
&=\Big(-K(q)\big(h\tilde J_{\mathrm s} u_f+\tilde\phi_{\mathrm s}\big)
       -D(q)\big(\tilde J_{\mathrm s} u_f\big)\Big)_+,\\[4pt]
u^+
&=u_f+hM^{-1}\sum_{\mathrm s\in\{\mathrm t,\mathrm{tor},\mathrm{rol}\}}\tilde J_{\mathrm s}^T\lambda_{\mathrm s}.
\end{aligned}
```

式中的正负号具有直接物理含义：当自由预测步末落入对偶锥外部（即 $h\tilde J_{\mathrm s} u_f+\tilde\phi_{\mathrm s}\lt 0$，表示发生法向压入或相对切向/扭转/滚动速度超出当前间隙与法向速度所允许的对偶锥范围）时，括号内取正值，激活非零接触广义力 $\lambda_{\mathrm s}\gt 0$，并通过 $\tilde J_{\mathrm s}^T$ 将其映射为阻止穿透与抵抗相对滑移/旋转的广义冲量。

### 2.3 对偶锥阻抗启发式参数化与 MuJoCo 兼容映射

显式计算并求逆 $\tilde J M^{-1}\tilde J^T$ 本身仍具有较高代价。为此，[ComFree-Sim 第 III-B 节（式 (11)–(13)）](https://arxiv.org/html/2603.12185v3) 构造了一套按接触对局部求值的对角阻抗启发式，将全局调参收敛至两个用户标量 $(k_{\mathrm{user}},d_{\mathrm{user}})$：

```math
K(q)=\frac{k_{\mathrm{user}}}{h}M(\phi),\qquad
D(q)=\frac{d_{\mathrm{user}}}{h}M(\phi),
```

其中对相互作用的刚体对 $(i,j)$，标量乘以单位阵的对角质量尺度 $M(\phi)$ 定义为

$$
M(\phi)=\frac{r(|\phi|)}{1-r(|\phi|)}\cdot
\frac{I}{\operatorname{tr}(J_i M^{-1} J_i^T)+\operatorname{tr}(J_j M^{-1} J_j^T)}.
$$

分母中的迹 $\operatorname{tr}(J_i M^{-1} J_i^T)+\operatorname{tr}(J_j M^{-1} J_j^T)$ 仅需两个接触刚体各自的局部惯量与接触雅可比即可在 $O(1)$ 时间内求出，用作接触对逆有效质量尺度的低成本估计；系数 $r(|\phi|)\in(0,1)$ 复用 [MuJoCo 柔顺接触阻抗曲线](https://mujoco.readthedocs.io/en/stable/computation/index.html) 的形式：

```math
r(|\phi|)=r_{\min}+(r_{\max}-r_{\min})\gamma(x),\qquad x=\frac{|\phi|}{w},
```

```math
\gamma(x)=
\begin{cases}
m\left(\dfrac{x}{m}\right)^p,& x\lt m,\\[6pt]
1-(1-m)\left(\dfrac{1-x}{1-m}\right)^p,& x\ge m,
\end{cases}
```

当 $x\ge 1$ 时截断为 $\gamma=1$。默认超参数取 $(r_{\min},r_{\max},w,m,p)=(0.9,0.95,0.001,0.5,2.0)$，使间隙趋近或超过宽度 $w$ 时 $r/(1-r)$ 从 9 平滑过渡至 19，在接口层面与 MuJoCo 保持兼容。

将上述参数化代回冲量 $\beta_{\mathrm s}=h\lambda_{\mathrm s}$，可得单面片冲量的无量纲尺度结构：

$$
\beta_{\mathrm s}=\Big(-\big(k_{\mathrm{user}} h+d_{\mathrm{user}}\big)M(\phi)\tilde J_{\mathrm s} u_f
-k_{\mathrm{user}} M(\phi)\tilde\phi_{\mathrm s}\Big)_+.
$$

由该式可见，速度项的有效冲量增益为 $(k_{\mathrm{user}} h+d_{\mathrm{user}})M(\phi)$，间隙修正项为 $k_{\mathrm{user}} M(\phi)\phi$。当步长取 $h=0.002\ \mathrm s$、$k_{\mathrm{user}}\in[0.1,0.5]$ 时，$k_{\mathrm{user}} h$ 处于 $10^{-4}\text{–}10^{-3}$ 量级，这正是原文实验中将 $d_{\mathrm{user}}$ 设定在 $10^{-3}$ 量级（如 $0.001\text{–}0.005$）以使阻尼项与刚度速度项量级匹配的原因。此外，$(K,D)$ 也可由数据驱动方法辨识。

### 2.4 跨面片可分离性与原始库仑锥满足的证明

由于 $K(q)$ 与 $D(q)$ 为对角阵且仅依赖当前接触对 $(i,j)$ 的局部几何与惯量，ComFree-Sim 的闭式冲量不仅在**不同接触对之间完全解耦**，而且在单个接触点内部也**跨摩擦通道与跨多面体面片完全可分离**。

更重要的是，尽管上述公式并未显式施加原始摩擦锥投影，其合成的物理接触冲量**按构造自动满足所有六维原始库仑摩擦锥约束**。记各面片非负冲量为 $\beta_{\mathrm s}^{(j)}=h\lambda_{\mathrm s}^{(j)}\ge 0$，将速度更新式中的接触总广义冲量按 $J_n$ 与各通道 $J_{\mathrm s}$ 展开：

```math
\sum_{\mathrm s\in\{\mathrm t,\mathrm{tor},\mathrm{rol}\}}\tilde J_{\mathrm s}^T\beta_{\mathrm s}
=J_n^T\underbrace{\left(\sum_{\mathrm s}\sum_{j=1}^{n_{\mathrm s}}\beta_{\mathrm s}^{(j)}\right)}_{p_n}
+\sum_{\mathrm s\in\{\mathrm t,\mathrm{tor},\mathrm{rol}\}} J_{\mathrm s}^T
\underbrace{\left(-\mu^{\mathrm s}\sum_{j=1}^{n_{\mathrm s}}\beta_{\mathrm s}^{(j)}d_{\mathrm s}^{(j)}\right)}_{p_{\mathrm s}}.
```

由于 $\beta_{\mathrm s}^{(j)}\ge 0$ 且方向向量满足单位长度 $\Vert d_{\mathrm s}^{(j)}\Vert_2=1$，对任一通道 $\mathrm s\in\{\mathrm t,\mathrm{tor},\mathrm{rol}\}$ 应用三角不等式与非负求和单调性，立得

```math
\Vert p_{\mathrm s}\Vert_2
=\mu^{\mathrm s}\left\Vert\sum_{j=1}^{n_{\mathrm s}}\beta_{\mathrm s}^{(j)}d_{\mathrm s}^{(j)}\right\Vert_2
\le\mu^{\mathrm s}\sum_{j=1}^{n_{\mathrm s}}\beta_{\mathrm s}^{(j)}
\le\mu^{\mathrm s}\sum_{\mathrm s'}\sum_{j=1}^{n_{\mathrm s'}}\beta_{\mathrm s'}^{(j)}
=\mu^{\mathrm s}p_n,
```

且 $p_n\ge 0$。这证明切向、扭转与滚动三个原始摩擦锥约束同时成立。不同于将法向弹簧力与切向库仑截断分开处理的经典罚函数法，ComFree-Sim 通过面片正部函数 $(\cdot)_+$ 的不同激活模式统一区分三种接触状态：

| 接触状态 | 对偶多面体面片激活模式 | 合成冲量与摩擦锥位置 |
|---|---|---|
| 分离（separation） | 所有面片均未违约，$\beta_{\mathrm s}^{(j)}=0$ | $p_n=0,\ p_{\mathrm s}=0$，位于锥顶 |
| 滑移（sliding） | 仅顺滑移速度一侧的部分面片激活（如 2D 下单面片激活） | 相对方向抵消消失，合成冲量落于或贴近摩擦锥边界（$\Vert p_{\mathrm s}\Vert_2=\mu^{\mathrm s} p_n$） |
| 粘附（sticking） | 对称两侧面片同时激活（$\beta_{\mathrm s}^{(j)}\gt 0$） | 法向分量相加，切向相反方向部分抵消，合成冲量严格位于摩擦锥内部（$\Vert p_{\mathrm s}\Vert_2\lt\mu^{\mathrm s} p_n$） |

需要指出一个细微的建模效应：当三类通道 $\mathrm s\in\{\mathrm t,\mathrm{tor},\mathrm{rol}\}$ 按上式直接求和时，每个通道的激活面片均向法向冲量 $p_n$ 贡献正向分量 $\sum_j\beta_{\mathrm s}^{(j)}$。若在调参时启用额外的扭转或滚动通道，总等效法向刚度会随之增加，工程实现中需与 $(k_{\mathrm{user}},d_{\mathrm{user}})$ 的标定协同考量。

### 2.5 与精确耦合 Delassus 互补解的物理差异

虽然无互补闭式公式自动保证原始摩擦锥可行性，但它并非精确刚性接触 NCP 或精确耦合多面体 CCP 的等价重写，二者存在四个本质的物理与数学差异。

1. **单点内部面片交叉项的缺失**：即使只有一个接触点，面片 Delassus 矩阵 $\tilde D=\tilde J M^{-1}\tilde J^T$ 的非对角元依然非零。以二维平面接触两面片 $\tilde J=[J_n-\mu J_t;\ J_n+\mu J_t]$ 为例，对质量为 $m$ 的平移刚体有

```math
\tilde D=\frac{1}{m}
\begin{bmatrix}
1+\mu^2 & 1-\mu^2\\[2pt]
1-\mu^2 & 1+\mu^2
\end{bmatrix},\qquad
\tilde D^{-1}=\frac{m}{4\mu^2}
\begin{bmatrix}
1+\mu^2 & -(1-\mu^2)\\[2pt]
-(1-\mu^2) & 1+\mu^2
\end{bmatrix}.
```

$\tilde D^{-1}$ 对应两个正交特征模式：和向量 $(1,1)^T$（控制法向响应）的特征值为 $m/2$，差向量 $(1,-1)^T$（控制切向制动）的特征值为 $m/(2\mu^2)$。当 $\mu\ne 1$ 时，任何标量对角阵 $\gamma I_2$ 都无法同时匹配这两个特征值。若按法向不穿透标定 $\gamma=m/2$，单步切向速度仅衰减因子 $(1-\mu^2)$，无法一步完全制动，需要若干小步逐步趋于粘附。

2. **跨接触点 Delassus 非对角耦合 $D_{ij}$ 的缺失**：若两个接触点 $i,j$ 作用于同一刚体或经由关节链相连，真实耦合块 $D_{ij}=\tilde J_i M^{-1}\tilde J_j^T\ne 0$。解耦计算使每个接触点均依据自由预测速度 $u_f$ 独立输出完整冲量，未计及同伴接触点已经改变该刚体速度的事实。当多个接触点同向施力（如平面多点触地）时，累加后的总冲量容易过冲；若为防止过冲而调小全局增益，单点接触又会显得过软。

3. **对偶锥松弛与 Anitescu 抬升效应的折中**：精确非关联刚性接触（带 [De Saxcé 修正](../02-core-solvers/03-contact-ncp-coulomb-and-admm.md) 的 NCP）在滑移时保持 $v_n^+=0$；精确多面体 CCP 虽无 De Saxcé 修正，却会在高速滑移时产生非物理法向抬升 $v_n^+=\mu\Vert v_t^+\Vert_2\gt 0$。ComFree-Sim 放松了步末必须严格落入对偶锥的硬约束：当阻抗增益偏柔时，可削弱 CCP 的虚假抬升，代价是允许有限的法向压入与残余速度，且压入深度不会像 [Kamino](01-kamino-closed-loop-explained.md) 中的近端移位那样随迭代收敛而消失（类似 [6.3 节](../06-research-reports/03-one-contact-three-models.md) 所示的柔顺接触本构差异）。

4. **显式一步更新的稳定性步长界**：因为接触力完全基于步初自由速度 $u_f$ 与步初间隙 $\phi$ 显式求得，无隐式步末速度反馈，当刚度 $k_{\mathrm{user}}$ 过高、接触重数过大或步长 $h$ 过大时，会出现单步速度反号过冲乃至数值发散。

## 3. 极简手算例题：单点摩擦撞击与双点耦合误差

以下构造两个可在纸笔上精确验算的二维刚体接触小例子，所有数值均为精确有限小数，用以量化比较“精确刚性互补（De Saxcé NCP）”“精确多面体对偶锥互补（Anitescu CCP）”与“ComFree-Sim 对偶锥阻抗解析闭式解”的差异，并分离双接触点解耦引入的耦合误差。

### 3.1 单接触点二维带摩擦斜向撞击（粘附态与滑移态）

设质量 $m=1\ \mathrm{kg}$ 的二维刚体（仅考虑平动自由度 $u=(v_x,v_y)^T$，质量矩阵 $M=I_2$）在 $y=0$ 水平面上已闭合接触（$\phi=0$），步长 $h=0.01\ \mathrm s$，库仑摩擦系数 $\mu=0.5$，恢复系数为零。取法向与切向雅可比 $J_n=[0,1]$、$J_t=[1,0]$，二维对称方向集 $d^{(1)}=+1,d^{(2)}=-1$，则多面体对偶锥雅可比与面片 Delassus 矩阵为

```math
\tilde J=
\begin{bmatrix}
-0.5 & 1\\
 0.5 & 1
\end{bmatrix},\qquad
\tilde D=\tilde J M^{-1}\tilde J^T=
\begin{bmatrix}
1.25 & 0.75\\
0.75 & 1.25
\end{bmatrix},\qquad
\tilde D^{-1}=
\begin{bmatrix}
 1.25 & -0.75\\
-0.75 &  1.25
\end{bmatrix}.
```

对于 ComFree-Sim，当 $\phi=0$ 时，面片冲量简化为 $\beta=(-\gamma \tilde J u_f)_+$，其中标量有效冲量增益 $\gamma=Kh^2+Dh=(k_{\mathrm{user}}h+d_{\mathrm{user}})M(0)$。记两面片预测违约 $s=\tilde J u_f=(v_{f,y}-\mu v_{f,x},\ v_{f,y}+\mu v_{f,x})^T$，合成法向与切向冲量为

$$
p_n=\beta_1+\beta_2,\qquad p_t=-\mu(\beta_1-\beta_2),\qquad
u^+=u_f+\frac{1}{m}\begin{bmatrix}p_t\\ p_n\end{bmatrix}.
$$

为作直接对照，取两组增益：其一 $\gamma=0.5\ \mathrm{kg}$（恰使纯竖直撞击 $v_{f,x}=0$ 时 $p_n=2\gamma(-v_{f,y})=-mv_{f,y}$，即单步精确止住法向穿透；在静止地面且 $J=[J_n;J_t]=I_2$ 下，对应 $M(0)$ 的对角元素 $\frac{0.9}{1-0.9}\cdot\frac{1}{\operatorname{tr}(J M^{-1}J^T)}=4.5\ \mathrm{kg}$ 且 $k_{\mathrm{user}}h+d_{\mathrm{user}}=1/9$）；其二偏柔增益 $\gamma=0.2\ \mathrm{kg}$。考察两种初始自由预测速度：

- **情形 A（小切向速度，进入粘附区）**：$u_f=(0.4,-1.0)^T\ \mathrm{m/s}$。
  - 精确刚性 NCP：法向止穿要求 $p_n=1.0\ \mathrm{N\cdot s}$，静摩擦上限 $\mu p_n=0.5\ \mathrm{N\cdot s}\ge|m v_{f,x}|=0.4$，故完全粘附，$p_t=-0.4\ \mathrm{N\cdot s}$，$u^+=(0,0)^T$。
  - 精确多面体 CCP：$s=\tilde J u_f=(-1.2,-0.8)^T\lt 0$，双面片均违约。解 $\tilde D\beta=-s$ 得 $\beta=\tilde D^{-1}(1.2,0.8)^T=(0.9,0.1)^T\ge 0$，合成 $p_n=1.0,\ p_t=-0.4$，$u^+=(0,0)^T$，在粘附态与精确刚性 NCP 完全一致。
  - ComFree-Sim（$\gamma=0.5$）：$\beta=(-0.5s)_+=(0.6,0.4)^T$，合成 $p_n=1.0\ \mathrm{N\cdot s}$，$p_t=-0.5(0.6-0.4)=-0.1\ \mathrm{N\cdot s}$（满足 $|p_t|=0.1\lt 0.5=\mu p_n$），步末速度 $u^+=(0.3,0)^T\ \mathrm{m/s}$。可见法向精确止穿，但因忽略了 $\tilde D^{-1}$ 中的负交叉项 $-0.75$，切向速度仍残留 $0.3=(1-\mu^2)v_{f,x}$，未在单步内完全粘附。
  - ComFree-Sim（$\gamma=0.2$）：$\beta=(0.24,0.16)^T$，合成 $p_n=0.4,\ p_t=-0.04$，$u^+=(0.36,-0.6)^T$，步末出现有限向下速度，将在后续子步由弹簧压入项 $-K\phi$ 逐步抵消。

- **情形 B（大切向速度，进入滑移区）**：$u_f=(3.0,-1.0)^T\ \mathrm{m/s}$。
  - 精确刚性 NCP：$p_n=1.0\ \mathrm{N\cdot s}$，由于 $m v_{f,x}=3.0\gt\mu p_n=0.5$，进入滑移，$p_t=-0.5\ \mathrm{N\cdot s}$，$u^+=(2.5,0)^T\ \mathrm{m/s}$。
  - 精确多面体 CCP：$s=\tilde J u_f=(-2.5,+0.5)^T$，仅第一面片激活。由 $\tilde D_{11}\beta_1=2.5$ 得 $\beta=(2.0,0)^T$，合成 $p_n=2.0,\ p_t=-1.0$，$u^+=(2.0,+1.0)^T\ \mathrm{m/s}$。步末满足 $v_y^+=\mu v_x^+=+1.0\ \mathrm{m/s}$，表现出显著的 Anitescu 法向虚假抬升。
  - ComFree-Sim（$\gamma=0.5$）：仅第一面片激活，$\beta=(1.25,0)^T$，合成 $p_n=1.25,\ p_t=-0.625$（精确位于摩擦锥边界 $|p_t|/p_n=0.5$），$u^+=(2.375,+0.25)^T\ \mathrm{m/s}$。相较精确 CCP，虚假法向抬升由 $+1.0$ 降至 $+0.25$，但法向冲量仍较精确刚性解高出 $25\%$。
  - ComFree-Sim（$\gamma=0.2$）：$\beta=(0.5,0)^T$，合成 $p_n=0.5,\ p_t=-0.25$，$u^+=(2.75,-0.5)^T\ \mathrm{m/s}$，消除了虚假向上抬升，代之以柔顺压入速度。

| 情形与自由预测 $u_f$ | 模型 | 法向冲量 $p_n$（$\mathrm{N\cdot s}$） | 切向冲量 $p_t$（$\mathrm{N\cdot s}$） | 步末速度 $u^+$（$\mathrm{m/s}$） | 关键误差特征 |
|---|---|---:|---:|---|---|
| 情形 A：$(0.4,-1.0)$ | 精确刚性 NCP | $1.000$ | $-0.400$ | $(0.000,\ 0.000)$ | 精确止穿且一步粘附 |
| 情形 A：$(0.4,-1.0)$ | 精确多面体 CCP | $1.000$ | $-0.400$ | $(0.000,\ 0.000)$ | 粘附态与刚性 NCP 重合 |
| 情形 A：$(0.4,-1.0)$ | ComFree（$\gamma=0.5$） | $1.000$ | $-0.100$ | $(0.300,\ 0.000)$ | 法向止穿，丢弃面片耦合致切向残留滑移 |
| 情形 A：$(0.4,-1.0)$ | ComFree（$\gamma=0.2$） | $0.400$ | $-0.040$ | $(0.360,-0.600)$ | 柔顺欠止，需多子步衰减 |
| 情形 B：$(3.0,-1.0)$ | 精确刚性 NCP | $1.000$ | $-0.500$ | $(2.500,\ 0.000)$ | 精确滑移，无虚假法向抬升 |
| 情形 B：$(3.0,-1.0)$ | 精确多面体 CCP | $2.000$ | $-1.000$ | $(2.000,+1.000)$ | 存在强法向抬升 $v_y^+=\mu v_x^+$ |
| 情形 B：$(3.0,-1.0)$ | ComFree（$\gamma=0.5$） | $1.250$ | $-0.625$ | $(2.375,+0.250)$ | 抬升减弱，法向冲量偏高 $25\%$ |
| 情形 B：$(3.0,-1.0)$ | ComFree（$\gamma=0.2$） | $0.500$ | $-0.250$ | $(2.750,-0.500)$ | 无虚假抬升，存在残余压入速度 |

### 3.2 同一刚体双接触点同时作用时的解耦耦合误差

为孤立检验“按接触对解耦”带来的多点耦合误差，现将上述二维刚体扩展为含质心平动与绕质心转动的平面刚块，广义速度 $u=(v_x,v_y,\omega)^T$，质量 $m=1\ \mathrm{kg}$，转动惯量 $I_z=1\ \mathrm{kg\cdot m^2}$，即 $M=\operatorname{diag}(1,1,1)$。刚块底面与水平面同时存在两个对称接触点 $C_1=(-0.5,0)$ 与 $C_2=(+0.5,0)$（相对质心坐标），初始间隙 $\phi_1=\phi_2=0$，水平初速为零（故切向相对速度为零，两面片对称激活仅贡献净法向冲量 $p_{n,k}$）。

两点的法向雅可比分别为 $J_{n,1}=[0,1,-0.5]$ 与 $J_{n,2}=[0,1,+0.5]$，对应的 $2\times 2$ 法向 Delassus 矩阵为

```math
D_{nn}=J_n M^{-1}J_n^T=
\begin{bmatrix}
\dfrac{1}{m}+\dfrac{a^2}{I_z} & \dfrac{1}{m}-\dfrac{a^2}{I_z}\\[6pt]
\dfrac{1}{m}-\dfrac{a^2}{I_z} & \dfrac{1}{m}+\dfrac{a^2}{I_z}
\end{bmatrix}
=
\begin{bmatrix}
1.25 & 0.75\\[2pt]
0.75 & 1.25
\end{bmatrix},
```

其中 $a=0.5\ \mathrm m$。注意对单个接触点 $k$，其单点等效法向质量为 $m_{\mathrm{eff},1}=1/(D_{nn})_{11}=0.8\ \mathrm{kg}$。若按单点竖直撞击精确止穿标定 ComFree-Sim 的单点两面片增益，使 $2\gamma=m_{\mathrm{eff},1}=0.8\ \mathrm{kg}$（即 $\gamma=0.4\ \mathrm{kg}$），则每点独立输出的法向冲量为 $p_{n,k}=0.8\max(-v_{f,n,k},0)$。现检验两组落体速度：

1. **水平对称平落**：$u_f=(0,-1.0,0)^T$，两接触点预测法向速度均为 $v_{f,n,1}=v_{f,n,2}=-1.0\ \mathrm{m/s}$。
   - **精确耦合解**：求解 $D_{nn}p_n=(1.0,1.0)^T$，因平动耦合使分母变为 $1.25+0.75=2.0$，得 $p_{n,1}=p_{n,2}=0.50\ \mathrm{N\cdot s}$，总冲量 $1.00\ \mathrm{N\cdot s}$，步末速度 $u^+=(0,0,0)^T$，刚块精确静止于地面。
   - **解耦解析闭式解**：$C_1$ 与 $C_2$ 互不知晓对方存在，各自按单点等效质量输出 $p_{n,1}=p_{n,2}=0.80\ \mathrm{N\cdot s}$，总冲量高达 $1.60\ \mathrm{N\cdot s}$（过估 $60\%$），回代刚体动力学得 $u^+=(0,+0.60,0)^T$。原本完全非弹性的平落产生了 $+0.60\ \mathrm{m/s}$ 的虚假向上弹跳。

2. **微倾偏心落地**：$u_f=(0,-1.0,0.4)^T$，两接触点预测法向速度为 $v_{f,n,1}=-1.0-0.5\times 0.4=-1.2\ \mathrm{m/s}$，$v_{f,n,2}=-1.0+0.5\times 0.4=-0.8\ \mathrm{m/s}$。
   - **精确耦合解**：解 $D_{nn}p_n=(1.2,0.8)^T$ 得 $p_{n,1}=0.90\ \mathrm{N\cdot s},\ p_{n,2}=0.10\ \mathrm{N\cdot s}$（冲量高度集中于先着地侧，提供 $-0.40\ \mathrm{N\cdot m\cdot s}$ 的反向角冲量），步末速度 $u^+=(0,0,0)^T$，两接触点相对法向速度均为零。
   - **解耦解析闭式解**：各点独立输出 $p_{n,1}=0.8\times 1.2=0.96\ \mathrm{N\cdot s}$，$p_{n,2}=0.8\times 0.8=0.64\ \mathrm{N\cdot s}$。合冲量 $1.60\ \mathrm{N\cdot s}$ 过估平动响应，而净力矩冲量仅 $0.5(0.64-0.96)=-0.16\ \mathrm{N\cdot m\cdot s}$（仅为精确值 $-0.40$ 的 $40\%$），最终 $u^+=(0,+0.60,+0.24)^T$，两接触点步末速度分别为 $+0.48\ \mathrm{m/s}$ 与 $+0.72\ \mathrm{m/s}$，同时引入平动弹跳与未消除的角速度。

上述例题揭示了按接触对解耦的内在权衡：由于忽略正非对角项 $(D_{nn})_{12}=1/m-a^2/I_z\gt 0$，当刚体底面聚集 $N_c$ 个间距很小的并发接触点时，单点标定的解耦冲量之和会按 $N_c$ 倍放大。为了抑制过冲，必须调小全局阻抗 $(k_{\mathrm{user}},d_{\mathrm{user}})$ 或采用更小步长 $h$；但全局降刚度又会削弱单点接触的硬度，并在多层堆叠结构的长时域仿真中逐步积累位置与姿态漂移。

## 4. GPU 并行架构、复杂度与访存带宽分析

由于接触解析完全消除了迭代循环与全局矩阵分解，[ComFree-Sim 第 III-C 节（算法 1）](https://arxiv.org/html/2603.12185v3) 在 [NVIDIA Warp](https://github.com/nvidia/warp) 上将单个物理步的接触求解映射为四个顺序发射、无分支回退的 GPU 内核（跨 $W$ 个并行世界时，最外层再叠加世界维度并行）：

```text
步初状态 (q, u^-, tau, c, M^-1) + 碰撞检测输出 C = {(i, j, phi_k, J_k, mu_k)}
  │
  ▼  [Kernel I] 自由速度预测（并行粒度：自由度 / 刚体，共 n_v 线程）
     u_f = u^- + h * M^-1 * (tau - c)
  │
  ▼  [Kernel II] 逐接触对、逐对偶锥面片闭式求值（并行粒度：m * F 线程，完全独立）
     对每个 (k in C, s in {t, tor, rol}, j = 1..n_s)：
       构造 J_tilde = J_n - mu_s * J_{s,j}；计算 s_val = J_tilde * u_f
       由 phi_k 与局部迹求 M(phi_k) 及对角 (K, D)
       闭式求得 lambda = (-K*(h*s_val + phi_k) - D*s_val)_+
  │
  ▼  [Kernel III] 广义冲量归并（并行粒度：m * F 线程 -> 写回相连刚体/关节自由度）
     p += (J_tilde)^T * lambda     [共享刚体存在写冲突，需原子累加或分段归约]
  │
  ▼  [Kernel IV] 步末速度修正（并行粒度：自由度 / 刚体，共 n_v 线程）
     u^+ = u_f + h * M^-1 * p
```

记单个世界内活跃接触数为 $m=|\mathcal C|$，每个接触点包含的总对偶锥面片数为 $F=n_{\mathrm t}+n_{\mathrm{tor}}+n_{\mathrm{rol}}$（典型配置如切向 4 面、扭转 2 面、滚动 4 面，共 $F=10$，均属常数级），每个接触雅可比行仅作用于至多两个刚体（最大坐标下至多 12 个非零标量；关节树约简坐标下受运动学链深度 $d_{\mathrm{chain}}$ 约束）。对照 [1.4 节 Roofline 模型](../01-foundations/04-gpu-architecture-and-roofline.md)与 [1.6 节并行归约原语](../01-foundations/06-sparse-matrices-and-gpu-data-structures.md)，可以逐项剖析其计算量、显存带宽与线性缩放机制。

### 4.1 计算复杂度与显存带宽的线性缩放

下表以最大坐标（每刚体 6 自由度，$n_v=6N$，单行 $J_k$ 至多 12 个非零元）为基准，给出单步接触解析的复杂度对比（设迭代互补法需要 $K_{\mathrm{iter}}$ 轮迭代，每点 3D 约束行数为 $3m$）：

| 计算路线 | 预处理与矩阵存储 | 单步总浮点运算量（FLOPs） | 单步全局显存读写量（Bytes） | 随接触数 $m$ 的缩放 |
|---|---|---|---|---|
| 显式 Delassus + 稠密 Cholesky（单世界内） | 组装 $D$：$O(m^2)$ 存储 | $O(m^3 + K_{\mathrm{iter}} m^2)$ | $O(m^2 + K_{\mathrm{iter}} m^2)$ | 超线性（$O(m^2)\text{–}O(m^3)$） |
| 无矩阵迭代 NCP/PADMM 或 Newton-CG | 存稀疏 $J$ 与刚体逆质量：$O(N+m)$ | $O\big(K_{\mathrm{iter}}(m)\cdot(N+m)\big)$ | $O\big(K_{\mathrm{iter}}(m)\cdot(N+m)\big)$ | 依赖迭代轮数 $K_{\mathrm{iter}}(m)$，稠密接触下超线性 |
| ComFree-Sim（单步闭式 4 内核） | 无需组装 $D$；仅存 $J$ 与面片标量：$O(N+mF)$ | $O(N+mF)$ | $O(N+mF)$ | 严格线性 $O(m)$（固定 $F$） |

从 Roofline 视角观察，ComFree-Sim 的四个内核具有如下访存特征：

1. **算术强度低、由显存带宽主导**：在 Kernel II 中，每个面片线程读取一对刚体的 12 个自由速度分量、局部接触几何与摩擦参数，执行约数十次浮点乘加与一次 `max(·,0)` 截断，即产出单个标量 $\lambda_{k,\mathrm s}^{(j)}$。若将 Kernel II 与 Kernel III 融合（即面片线程算完 $\lambda_{k,\mathrm s}^{(j)}$ 后直接乘以 $(\tilde J_{k,\mathrm s}^{(j)})^T$ 累加，不必将中间数组 $\lambda$ 落盘至全局显存），可省去 $O(mF)$ 标量的一次全局显存写回与重读。即便不融合，每步仅线性流式扫描接触数组一次，全局显存读写总量约为 $O(N+mF)$，无迭代求解器中每轮反复重载 $J$ 与速度向量的带宽放大。
2. **零跨步控制流同步**：四个内核之间仅需固定的内核栅栏（或单个 CUDA Graph 捕获序列），不含按收敛残差判定的动态循环与全世界归约点积。多世界批量仿真时，所有 $W$ 个世界按固定内核发射顺序推进，消除了“最慢世界拖累整批”的尾部同步延迟。

### 4.2 共享刚体归并的局部瓶颈

线性工作量 $O(mF)$ 并不意味着在所有几何分布下都能获得理想的线性加速。在 Kernel III 的广义冲量归并阶段，多个接触点及同一接触点的 $F$ 个面片可能同时向同一个刚体的 6 维冲量槽（或同一关节链的广义力向量）写入贡献：

- **同一接触点内部面片先行归并**：同一接触点 $k$ 的 $F$ 个面片作用于完全相同的刚体对 $(i,j)$。若先在寄存器或线程块共享内存内将 $F$ 个面片合成为 6 维局部接触冲量 $(p_n,p_{\mathrm t},p_{\mathrm{tor}},p_{\mathrm{rol}})$，再乘以 $J_k^T$ 向刚体写回，可将全局原子写次数降低 $F$ 倍。
- **高接触度刚体的原子写竞争**：当数百个接触点集中于同一大型物体或静态地面与单块刚体之间时，朴素 `atomicAdd` 会在同一缓存行上产生串行化竞争，且因浮点加法不满足结合律（参见 [1.8 节](../01-foundations/08-floating-point-and-numerical-stability.md)）导致不同运行次序下的末位舍入差异。对于接触度极高的刚体，可采用按刚体编号排序的分段归约（segmented reduction）替代全局原子加，以维持写带宽与确定性。

## 5. 实验定位、求解路线对照与适用边界

### 5.1 基准测试与下游控制实验要点

[ComFree-Sim（arXiv:2603.12185v3）第 IV–VI 节](https://arxiv.org/html/2603.12185v3)在 AMD 32 核 CPU 与 NVIDIA RTX 4090 GPU 上，以 [MuJoCo Warp（MJWarp）](https://mujoco.readthedocs.io/en/stable/mjwarp/) 及 Newton 框架下的 Kamino、XPBD、Featherstone 后端为基线，从物理精度、数值稳定性、吞吐量缩放及硬件闭环控制四方面进行了评估：

1. **压入深度（第 IV-A 节，图 3）**：在 $5\times 5\times 5$ 堆叠凸体阵列（含立方体、圆柱、椭球、胶囊与球体，平均尺寸约 $5\ \mathrm{cm}$）自由跌落测试中（$h=0.002\ \mathrm s$，统计 1000 步均值与标准差），MJWarp 压入深度为 $1.7\pm 4.9\ \mathrm{mm}$。ComFree-Sim 在 $(k_{\mathrm{user}},d_{\mathrm{user}})=(0.1,0.001)$ 时为 $3.9\pm 6.9\ \mathrm{mm}$；随刚度与阻尼增大，$(0.3,0.001)$ 时降至 $1.6\pm 3.3\ \mathrm{mm}$，$(0.3,0.005)$ 时为 $1.4\pm 2.5\ \mathrm{mm}$，$(0.5,0.005)$ 时进一步降至 $0.9\pm 1.5\ \mathrm{mm}$，与 MJWarp 处于同量级。
2. **六维摩擦验证与跌落滑移稳定性（第 IV-B、IV-C 节，图 4–6）**：球体绕法向自转的角速度衰减与圆柱体在平面自由滚动的线速度衰减均随对应摩擦系数 $\mu^{\mathrm{tor}},\mu^{\mathrm{rol}}$ 单调变化。在立方体跌落—滑移—静止测试（初速度 $(2.0,0,0)\ \mathrm{m/s}$，初角速度 $(0.1,0.1,0.1)\ \mathrm{rad/s}$）中，固定 $(k_{\mathrm{user}},d_{\mathrm{user}})=(0.1,0.001)$ 时步长增至 $h=0.02\ \mathrm s$ 仍稳定，增至 $h=0.03\ \mathrm s$ 出现发散；在 $h=0.01\ \mathrm s$ 跨引擎对照中，其撞击后弹跳较 Kamino 与 MJWarp 明显，但比同测试条件下的 XPBD 与 Featherstone 更稳定收敛至静止。论文指出，鉴于单步成本极低，采用多个较小无求解器子步通常优于单一大步内执行多轮迭代。
3. **高密度接触吞吐量缩放（第 IV-D 节，图 1、图 7–8）**：单环境 2 至 10 个人形机器人基准测试中，随人数与潜在接触数增加，ComFree-Sim 的步频衰减明显缓于对照后端；在 256 至 4096 并行环境的 Allegro 灵巧手动态抓取测试中，高密度接触下的总吞吐量达到 MJWarp 的约 2 至 3 倍，并高于所测 Newton 框架下的 Kamino、XPBD 与 Featherstone 后端。
4. **实物手内操作 MPC 与动作重定向（第 V–VI 节，表 I–II）**：
   - 在实物 LEAP Hand 四指手内重定向任务（Cube、Duck、SpamTin、Cylinder 各 2 组姿态，共 8 项任务、每项 20 次试验）中，采用 MPPI（$N=256$ 条采样轨迹、预测时域 $H=48$、步长 $h=0.004\ \mathrm s$、$(k_{\mathrm{user}},d_{\mathrm{user}})=(0.1,0.002)$）。ComFree-Sim 将单步 MPPI 耗时从 MJWarp 的 $34.0\text{–}68.8\ \mathrm{ms}$ 降至 $13.9\text{–}28.2\ \mathrm{ms}$（平均加速约 $2.4\times$，中位数约 $2.2\times$），实现 $35\text{–}72\ \mathrm{Hz}$ 实物闭环控制，8 项任务平均成功率较 MJWarp 提高约 27 个百分点。
   - 在基于 SPIDER 的 Unitree G1 动力学感知动作重定向中，以 ComFree-Sim 替代 MJWarp 执行 MPPI 优化并在 MuJoCo-CPU 中回放检验 sim-to-sim 差距。Cartwheels、Martial Arts、Dance 与 Getup 四项动作的 MPPI 耗时均缩短且追踪误差接近 MJWarp；但在持续推动箱体的 `PushBox` 任务中，ComFree-Sim 的物体位置误差（$0.169\pm 0.082$ 对 $0.098\pm 0.010$）、姿态误差（$0.260\pm 0.146$ 对 $0.161\pm 0.018$）及单轮 MPPI 耗时（$1.171\pm 1.189\ \mathrm s$ 对 $0.719\pm 0.708\ \mathrm s$）均劣于 MJWarp，体现出持续多接触耦合场景中与目标动力学引擎之间的建模差异。

### 5.2 与 Kamino（NCP/PADMM）及 MuJoCo Warp 的多维度对照

| 比较维度 | ComFree-Sim（[arXiv:2603.12185](https://arxiv.org/abs/2603.12185)） | Kamino（[arXiv:2603.16536v2](https://arxiv.org/html/2603.16536v2)） | MuJoCo Warp / MJWarp（[官方文档](https://mujoco.readthedocs.io/en/stable/mjwarp/)） |
|---|---|---|---|
| 广义坐标与拓扑支持 | 面向 MuJoCo 兼容关节树接口，无内置全局闭环等式求解器 | 最大坐标，显式统一求解闭环双边关节、限位与摩擦接触 | 广义（约简）关节坐标为主，等式约束以柔顺罚项并入优化 |
| 接触律与摩擦模型 | 对偶多面体锥内阻抗预测—修正；统一 6D 切向/扭转/滚动摩擦，自动满足原始锥 | 非关联库仑锥互补（含 De Saxcé 修正）的硬/近刚性接触 NCP | 加速度级柔顺凸优化（椭圆锥或金字塔锥），支持滚动与扭转摩擦 |
| 跨接触耦合处理 | 对角阻抗启发式，单步内按接触对与面片完全解耦 | 通过全局 Delassus 算子（显式 Cholesky 或无矩阵 CR）完整传递耦合 | 通过原始空间 Hessian $M+J_{\mathcal A}^T D_{\mathcal A} J_{\mathcal A}$ 耦合所有活跃约束 |
| 单步复杂度与接触数 $m$ 缩放 | 显式 4 内核，固定 $O(n_v+mF)$，随 $m$ 近线性缩放 | 显式分解 $O(m^3)$ 或无矩阵迭代 $O(K(m)\cdot m)$，高密度下超线性 | Newton/CG 迭代，组装与步数随活跃接触增长，高密度下吞吐下降 |
| 压入、滑移与静平衡精度 | 存在调参相关的柔顺压入与单步耦合残差；长时域静堆叠易漂移 | 收敛时严格满足硬非穿透与互补条件，闭环与刚性堆叠精度高 | 存在由 `solimp`/`solref` 决定的稳态柔顺压入，但多点耦合静平衡稳定 |
| GPU 并行瓶颈 | Kernel III 共享刚体原子累加竞争与步长稳定性上限 | 异构多世界最慢收敛尾延迟、稠密分解显存或内迭代归约同步 | 小规模矩阵分解/线搜索分支发散及迭代轮次差异 |
| 典型适用场景 | 高频采样 MPC（如 MPPI）、大规模高密度接触灵巧操作前向展开 | 含闭环连杆的足式/工业机构、对接触互补与刚性堆叠精度要求高 | 通用机器人强化学习批量仿真、兼顾多点耦合精度与稳定性的基准训练 |

### 5.3 适用条件与局限性

综合数学结构与实测结果，ComFree-Sim 的适用边界可以归纳为以下四点。

1. **刚性叠放与长时域静平衡漂移**：[ComFree-Sim 第 VII 节（图 11）](https://arxiv.org/html/2603.12185v3)明确报告了四层 Jenga 积木堆叠的失效现象——结构在初始阶段保持平衡，但随着时间推进，由于对角启发式 $(K,D)$ 未在单步内传播并发接触间的力耦合，微小冲量分配误差持续累积，导致积木缓慢漂移并最终倒塌。因此该引擎不适合要求长时域静力平衡的高层刚体堆叠或精密装配公差验证。
2. **闭环机构与强耦合双边约束**：单步显式对偶锥修正不包含双边等式约束的全局投影。面对 [4.1 节](01-kamino-closed-loop-explained.md) 所讨论的闭环连杆机构或高刚度质量比悬殊系统，若仅靠解耦局部阻抗替代全局线性求解，将难以维持闭合几何精度。
3. **显式时间步长上限与参数权衡**：如第 3.2 节例题与第 IV-C 节实验所示，增大 $k_{\mathrm{user}}$ 可减小稳态压入，却会放大撞击反弹与多点过冲风险；时间步长增至 $h=0.03\ \mathrm s$ 时可触发显式失稳。应用时需维持较小步长（如 $0.002\text{–}0.004\ \mathrm s$），在“单步更便宜但步数更多”与“步长更大但每步迭代求解”之间权衡总算力。
4. **持续接触交互中的 sim-to-sim 偏差**：在高频反馈闭环（如 $35\text{–}72\ \mathrm{Hz}$ 实物 MPPI）中，较短的重规划周期能及时纠偏单步接触近似误差，使仿真加速直接转化为更高任务成功率；而在对长时域接触力传递高度敏感的开环预测或持续推箱任务（如 `PushBox`）中，解耦近似带来的轨迹偏差可能抵消单步加速收益。原文指出，在步内引入少量迭代式 ComFree 耦合传递或学习速度残差修正，是缓解上述局限的潜在方向。

## 6. 习题

1. 设三维单接触点的切向平面采用正四边形对称单位方向集 $d_{\mathrm t}^{(1)}=(1,0)^T$、$d_{\mathrm t}^{(2)}=(-1,0)^T$、$d_{\mathrm t}^{(3)}=(0,1)^T$、$d_{\mathrm t}^{(4)}=(0,-1)^T$（$n_{\mathrm t}=4$），切向摩擦系数 $\mu^{\mathrm t}=0.5$。若四面片求得的非负冲量依次为 $\beta_{\mathrm t}=(1.0,0.2,0.8,0.2)^T\ \mathrm{N\cdot s}$（暂不计扭转与滚动通道）：
   (a) 计算合成的法向冲量 $p_n$ 与切向冲量 $p_{\mathrm t}$，检验其是否满足原始库仑锥 $\Vert p_{\mathrm t}\Vert_2\le\mu^{\mathrm t} p_n$；
   (b) 说明当四个面片中仅有一个非零时，合成冲量在库仑锥中的几何位置；
   (c) 检验扭转摩擦不等式 $|m^{\mathrm{tor}}|\le\mu^{\mathrm{tor}}\lambda^n$ 与对偶锥不等式 $\mu^{\mathrm{tor}}|\omega_c^{\mathrm{tor}}|\le v_c^n+\phi/h$ 的量纲一致性，给出 $\mu^{\mathrm{tor}}$ 的物理单位。

2. 设质量为 $m\gt 0$ 的刚体仅作竖直平动，底部同时有 $N_c\ge 1$ 个重合（或间距可忽略）的法向接触点落于水平面上（$\phi=0$，忽略摩擦）。步初自由预测速度为 $v_f=-v_0\lt 0$。每个接触点采用相同的独立标量有效冲量增益 $\alpha\gt 0$，即单点法向冲量 $p_{n,k}=\alpha\max(-v_f,0)$。
   (a) 写出精确耦合刚性接触下各点平均冲量与步末速度 $v^+$；
   (b) 写出按接触对解耦闭式更新所得的步末速度 $v^+$，并求出保证单步不发生虚假向上弹跳（$v^+\le 0$）以及保证速度幅值不发散（$|v^+|\le |v_f|$）的 $\alpha$ 上界；
   (c) 结合所得上界，解释高接触密度与大时间步长为何会诱发显式解耦模型失稳。

3. 考虑单个仿真世界含 $N=30$ 个动态刚体（$n_v=180$）与 $m=200$ 个活跃接触点，每点采用 $n_{\mathrm t}=4$、$n_{\mathrm{tor}}=2$、$n_{\mathrm{rol}}=4$（共 $F=10$ 个面片）。
   (a) 比较显式组装并分解 $3m\times 3m$ 稠密三维 Delassus 矩阵与 ComFree-Sim 单步面片闭式求值在存储与浮点运算量级上的差异；
   (b) 若全部 $200$ 个接触点都发生在同一固定地面与单个刚体之间，指出 ComFree-Sim 四个核心内核中哪一个容易成为并行瓶颈，并给出一种工程缓解方法。

<details>
<summary>参考解答</summary>

1. (a) 法向冲量 $p_n=1.0+0.2+0.8+0.2=2.2\ \mathrm{N\cdot s}$；切向冲量 $p_{\mathrm t}=-0.5\big[(1.0-0.2,\,0.8-0.2)^T\big]=(-0.4,-0.3)^T\ \mathrm{N\cdot s}$。其二范数 $\Vert p_{\mathrm t}\Vert_2=\sqrt{(-0.4)^2+(-0.3)^2}=0.5\ \mathrm{N\cdot s}\le\mu^{\mathrm t} p_n=0.5\times 2.2=1.1\ \mathrm{N\cdot s}$，严格位于原始库仑锥内部。
   (b) 若仅第 $j$ 个面片非零（$\beta_{\mathrm t}^{(j)}\gt 0$），则 $p_n=\beta_{\mathrm t}^{(j)}$，$p_{\mathrm t}=-\mu^{\mathrm t}\beta_{\mathrm t}^{(j)}d_{\mathrm t}^{(j)}$，满足 $\Vert p_{\mathrm t}\Vert_2=\mu^{\mathrm t} p_n$，合成冲量精确落在原始库仑锥的侧边界上。
   (c) 扭转力矩 $m^{\mathrm{tor}}$ 单位为 $\mathrm{N\cdot m}$，法向力 $\lambda^n$ 单位为 $\mathrm N$，故 $\mu^{\mathrm{tor}}$ 单位为 $\mathrm m$（长度量纲）。代入对偶锥左侧，$\mu^{\mathrm{tor}}|\omega_c^{\mathrm{tor}}|$ 单位为 $\mathrm m\cdot\mathrm{rad/s}=\mathrm{m/s}$，与右侧 $v_c^n$ 及 $\phi/h$（$\mathrm{m/s}$）完全一致。

2. (a) 精确耦合刚性接触要求 $v^+=0$，总法向冲量为 $m v_0$，各接触点平均分担冲量 $m v_0/N_c$。
   (b) 解耦更新下，每个接触点独立输出冲量 $\alpha v_0$，合冲量为 $N_c\alpha v_0$，故步末速度为 $v^+=-v_0+(N_c\alpha v_0)/m=(N_c\alpha/m-1)v_0$。不发生虚假向上弹跳（$v^+\le 0$）要求 $\alpha\le m/N_c$；速度幅值不发散（$|v^+|\le v_0$，即 $v^+\le v_0$）要求 $\alpha\le 2m/N_c$。
   (c) 稳定性上界反比于同一刚体上的并发接触点数 $N_c$。在 ComFree-Sim 参数化中，$\alpha\propto(k_{\mathrm{user}}h+d_{\mathrm{user}})M(\phi)$ 随步长 $h$ 增大而增长。若 $N_c$ 升高或 $h$ 过大以致 $N_c\alpha\gt 2m$，单步速度将反向放大并迅速发散；缩小步长 $h$ 可降低单步有效冲量增益并缩短几何线性化误差区间，从而恢复稳定。

3. (a) 稠密三维 Delassus 矩阵维数为 $3m=600$，按完整方阵存储需 $600^2=360\,000$ 个浮点数（仅存下三角亦需 $180\,300$ 个浮点数），单次 Cholesky 分解约需 $600^3/3\approx 7.2\times 10^7$ 次浮点运算，且后续每轮迭代前代回代仍需约 $7.2\times 10^5$ 次运算。ComFree-Sim 共有 $mF=2000$ 个面片，单步无需形成 $D$，每个面片与相连刚体做常数级点积与标量截断，单步总计算量处于 $10^4\text{–}10^5$ 次浮点运算量级，存储量仅与 $N+mF$ 成正比。
   (b) Kernel III（广义冲量归并）会成为瓶颈，因为 $200\times 10=2000$ 个面片线程将同时向同一个刚体的 6 个冲量分量执行原子累加，造成严重的全局内存写竞争与串行化。缓解方法包括：先在寄存器或共享内存内将同一接触点的 $F$ 个面片合成为 6 维冲量再写回（减少 $F$ 倍原子访问），并进一步对同一刚体的接触点采用分段归约或树形块内归约替代直接全局原子加。

</details>

[4.2 双边凝聚与精修](02-innovation-sra-mp-ncp.md) · [4.4 CQDC-Warp](04-cqdc-warp-differentiable-contact.md) · [6.5 并行仿真方法比较](../06-research-reports/05-parallel-methods-survey.md) · [总目录](../README.md)
