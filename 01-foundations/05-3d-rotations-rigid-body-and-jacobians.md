# 1.5 三维刚体运动学：旋转矩阵 $SO(3)$、四元数、惯量张量与约束雅可比 $\mathbf{J}$ 手推实战

> **阅读目标**：在 [1.3 节](03-computational-mechanics-basics.md) 中我们直接写出了刚体位姿 $\mathbf{q}_i = (\mathbf{r}_i, \mathfrak{q}_i) \in \mathbb{R}^3 \times S^3$、空间速度 $\mathbf{u}_i = (\mathbf{v}_i, \boldsymbol{\omega}_i)$、世界系惯量张量 $\mathbf{R}_i \mathbf{I}_i^b \mathbf{R}_i^\top$，以及整个方向 B 与方向 C 处处离不开的**约束雅可比矩阵 $\mathbf{J}$**。本篇面向零基础读者，把三维刚体“怎么转、转得有多费劲、关节与接触约束怎么变成矩阵 $\mathbf{J}$”一步步从初等几何与牛顿定律亲手推导出来！

---

## 1. 为什么三维旋转比平移难得多？（一个小手势建立直觉）

拿一本平放在桌面的书（封面朝上、书脊朝左）：
- **操作顺序 A**：先绕左右轴（$x$ 轴）向前翻 $90^\circ$，再绕竖直轴（$z$ 轴）逆时针转 $90^\circ$；
- **操作顺序 B**：先绕竖直轴（$z$ 轴）逆时针转 $90^\circ$，再绕左右轴（$x$ 轴）向前翻 $90^\circ$。

你会惊奇地发现：**最后书的朝向完全不同！**
- 平移是可交换的（先往东走 1 米再往北走 1 米 = 先往北再往东），属于平直的向量空间 $\mathbb{R}^3$；
- **三维旋转不可交换**（$\mathbf{R}_1 \mathbf{R}_2 \ne \mathbf{R}_2 \mathbf{R}_1$），所有三维旋转构成一个弯曲的集合——**三维特殊正交群 $SO(3)$**！

### 1.1 旋转矩阵 $\mathbf{R} \in SO(3)$ 的定义与性质
设刚体上固连一个局部坐标系（Body Frame），其三个单位基向量在世界坐标系中分别表示为 $\mathbf{e}_x, \mathbf{e}_y, \mathbf{e}_z \in \mathbb{R}^3$。把它们并排拼成一个 $3\times 3$ 矩阵：

$$\mathbf{R} = \begin{bmatrix} \mathbf{e}_x & \mathbf{e}_y & \mathbf{e}_z \end{bmatrix} \in \mathbb{R}^{3\times 3}$$

刚体上任意一点在局部坐标系里的固定坐标为 $\mathbf{p}^b$，它在世界坐标系中的位置就是：

$$\mathbf{p}^w = \mathbf{r} + \mathbf{R}\mathbf{p}^b$$

其中 $\mathbf{r} \in \mathbb{R}^3$ 是质心的世界坐标。因为刚体不变形（长度和夹角不变、且不能变成镜像），$\mathbf{R}$ 必须严格满足两条性质：
1. **正交性**：$\mathbf{R}^\top \mathbf{R} = \mathbf{R}\mathbf{R}^\top = \mathbf{I}_3$（因此求逆极其便宜：$\mathbf{R}^{-1} = \mathbf{R}^\top$！）；
2. **右手系保定向**：$\det(\mathbf{R}) = +1$（排除行列式为 $-1$ 的镜面反射）。

满足这两条的 $3\times 3$ 矩阵全体就记为 $SO(3)$。

### 1.2 角速度 $\boldsymbol{\omega}$ 与反对称矩阵 $[\boldsymbol{\omega}]_\times$ 的严格推导
刚体旋转时，矩阵 $\mathbf{R}(t)$ 随时间变化。如何描述它的“旋转速度”？
对恒等式 $\mathbf{R}(t)\mathbf{R}(t)^\top = \mathbf{I}_3$ 两边关于时间 $t$ 求导：

$$\dot{\mathbf{R}}\mathbf{R}^\top + \mathbf{R}\dot{\mathbf{R}}^\top = \mathbf{0} \implies \dot{\mathbf{R}}\mathbf{R}^\top = -\big(\dot{\mathbf{R}}\mathbf{R}^\top\big)^\top$$

这说明 $3\times 3$ 矩阵 $\boldsymbol{\Omega} := \dot{\mathbf{R}}\mathbf{R}^\top$ 必然是**反对称矩阵（Skew-Symmetric Matrix）**！任何 $3\times 3$ 反对称矩阵主对角线全为 0，只有 **3 个独立数字** $(\omega_x, \omega_y, \omega_z)$：

$$[\boldsymbol{\omega}]_\times := \begin{bmatrix} 0 & -\omega_z & \omega_y \\ \omega_z & 0 & -\omega_x \\ -\omega_y & \omega_x & 0 \end{bmatrix}$$

**神奇的叉积等价性**：随便拿一个向量 $\mathbf{a} = [a_x, a_y, a_z]^\top$ 乘上去验证：

$$[\boldsymbol{\omega}]_\times \mathbf{a} = \begin{bmatrix} \omega_y a_z - \omega_z a_y \\ \omega_z a_x - \omega_x a_z \\ \omega_x a_y - \omega_y a_x \end{bmatrix} = \boldsymbol{\omega} \times \mathbf{a}$$

于是我们把 $\dot{\mathbf{R}}\mathbf{R}^\top = [\boldsymbol{\omega}]_\times$ 两边右乘 $\mathbf{R}$，立刻得到**刚体旋转运动学核心方程**：

$$\dot{\mathbf{R}} = [\boldsymbol{\omega}]_\times \mathbf{R}$$

将其代入刚体上任意点 $\mathbf{p}^w(t) = \mathbf{r}(t) + \mathbf{R}(t)\mathbf{p}^b$ 并求时间导数（$\mathbf{p}^b$ 是常量，$\dot{\mathbf{p}}^b = \mathbf{0}$）：

$$\dot{\mathbf{p}}^w = \dot{\mathbf{r}} + \dot{\mathbf{R}}\mathbf{p}^b = \mathbf{v} + [\boldsymbol{\omega}]_\times (\mathbf{R}\mathbf{p}^b) = \mathbf{v} + \boldsymbol{\omega} \times \mathbf{r}_p$$

其中 $\mathbf{r}_p := \mathbf{R}\mathbf{p}^b = \mathbf{p}^w - \mathbf{r}$ 是从质心指向该点的世界系力臂向量！
**记住这一行黄金公式**：$\mathbf{v}_p = \mathbf{v} + \boldsymbol{\omega} \times \mathbf{r}_p$——全书所有关节和接触雅可比 $\mathbf{J}$ 全是从这一个公式长出来的！

---

## 2. 为什么物理引擎不用欧拉角，而用单位四元数（Quaternion）？

### 2.1 欧拉角（Roll-Pitch-Yaw）的致命伤：万向节死锁（Gimbal Lock）
用 3 个角度 $(\phi, \theta, \psi)$ 依次绕 $z, y, x$ 轴旋转似乎最省空间，但写出从欧拉角导数 $(\dot{\phi}, \dot{\theta}, \dot{\psi})$ 到角速度 $\boldsymbol{\omega}$ 的转换矩阵时，其行列式为 $\cos\theta$。一旦俯仰角 $\theta = \pm 90^\circ$（例如机器人后空翻竖直倒立瞬间！）：
- $\cos(\pm 90^\circ) = 0$，转换矩阵奇异不可逆，Roll 轴与 Yaw 轴完全重合，**系统凭空丢失一个自由度（Gimbal Lock）**！
- 在数值仿真里，当 $\theta$ 接近 $90^\circ$ 时，欧拉角导数会除以 $\cos\theta \approx 0$ 直接**数值爆炸**！

### 2.2 单位四元数 $\mathfrak{q} \in S^3$：无奇异、仅 4 个数、极易归一化
如果直接存 $3\times 3$ 旋转矩阵需要 9 个数，且数值积分几步后 $\mathbf{R}^\top\mathbf{R}$ 会偏离 $\mathbf{I}_3$（修复它需要昂贵的 SVD 或 Gram-Schmidt）。
**单位四元数（Unit Quaternion）** 只用 **4 个实数**，完美兼顾简洁与无奇异：

$$\mathfrak{q} = (w,\; \mathbf{q}_v) = (w,\; x,\; y,\; z) \in \mathbb{R}^4, \qquad \|\mathfrak{q}\|_2 = \sqrt{w^2 + x^2 + y^2 + z^2} = 1$$

**几何直觉（轴-角表示）**：绕单位旋转轴 $\hat{\mathbf{n}} \in \mathbb{R}^3$ 右手旋转角度 $\theta$，对应的单位四元数就是：

$$\mathfrak{q} = \left(\cos\frac{\theta}{2},\;\; \hat{\mathbf{n}}\sin\frac{\theta}{2}\right)$$

> **手算小例子**：绕 $z$ 轴 $\hat{\mathbf{n}} = (0,0,1)$ 旋转 $\theta = 90^\circ$：
> $\frac{\theta}{2} = 45^\circ \implies \mathfrak{q} = \left(\frac{\sqrt{2}}{2},\; 0,\; 0,\; \frac{\sqrt{2}}{2}\right)$。检查模长：$\left(\frac{\sqrt{2}}{2}\right)^2 + \left(\frac{\sqrt{2}}{2}\right)^2 = 1$！

#### 四元数乘法与旋转向量
定义四元数乘法（Hamilton 乘积，用虚部点积和叉积一目了然）：

$$(w_1, \mathbf{v}_1) \otimes (w_2, \mathbf{v}_2) = \big(w_1 w_2 - \mathbf{v}_1^\top \mathbf{v}_2,\;\; w_1 \mathbf{v}_2 + w_2 \mathbf{v}_1 + \mathbf{v}_1 \times \mathbf{v}_2\big)$$

- 单位四元数的逆恰好是其共轭：$\mathfrak{q}^{-1} = \mathfrak{q}^* = (w, -\mathbf{q}_v)$；
- 用四元数旋转一个 3D 向量 $\mathbf{p}$：$(0, \mathbf{p}') = \mathfrak{q} \otimes (0, \mathbf{p}) \otimes \mathfrak{q}^*$；
- **四元数时间积分方程**（Kamino 与 MuJoCo 每步更新刚体朝向的核心公式！）：
  $$\dot{\mathfrak{q}} = \frac{1}{2} (0, \boldsymbol{\omega}^w) \otimes \mathfrak{q} \qquad (\text{世界系角速度 } \boldsymbol{\omega}^w)$$
  在离散时间步 $h$ 上，做一阶指数更新并除以模长归一化即可**严格保持在单位球面 $S^3$ 上**（比矩阵正交化便宜 10 倍！）：
  $$\mathfrak{q}^{n+1} = \frac{\mathfrak{q}^n + \frac{h}{2}(0, \boldsymbol{\omega}^{n+1})\otimes \mathfrak{q}^n}{\left\|\mathfrak{q}^n + \frac{h}{2}(0, \boldsymbol{\omega}^{n+1})\otimes \mathfrak{q}^n\right\|_2}$$

*(注：Kamino 与 MuJoCo 使用精确指数映射 $\mathfrak{q}^{n+1} = \exp\big(\frac{h}{2}\boldsymbol{\omega}\big) \otimes \mathfrak{q}^n = \left(\cos\frac{h\|\boldsymbol{\omega}\|}{2},\; \frac{\boldsymbol{\omega}}{\|\boldsymbol{\omega}\|}\sin\frac{h\|\boldsymbol{\omega}\|}{2}\right) \otimes \mathfrak{q}^n$，即使大角速度也精确无漂移！)*

---

## 3. 转动惯量张量 $\mathbf{I}$ 与牛顿-欧拉方程推导

### 3.1 为什么 3D 物体的“转动惯量”不是一个数，而是 $3\times 3$ 矩阵？
旋转一根细长手机：绕着它的细长轴搓着转非常轻松（惯量小），但让它像风车一样端对端翻跟头就很费劲（惯量大）！不同转轴难度不同，因此转动惯量必须是一个 **$3\times 3$ 对称正定矩阵（惯量张量 Inertia Tensor）**。

**从质点系动能亲手推导惯量张量**：
把刚体看成由许多微元质点 $m_k$ 组成，它们相对质心的向量为 $\mathbf{r}_k$。纯旋转时第 $k$ 个质点速度为 $\mathbf{v}_k = \boldsymbol{\omega} \times \mathbf{r}_k = -[\mathbf{r}_k]_\times \boldsymbol{\omega}$。求全部质点的旋转动能总和：

$$T_{\text{rot}} = \frac{1}{2}\sum_k m_k \|\boldsymbol{\omega} \times \mathbf{r}_k\|_2^2 = \frac{1}{2}\sum_k m_k \big(-[\mathbf{r}_k]_\times \boldsymbol{\omega}\big)^\top \big(-[\mathbf{r}_k]_\times \boldsymbol{\omega}\big) = \frac{1}{2}\boldsymbol{\omega}^\top \underbrace{\left(\sum_k m_k [\mathbf{r}_k]_\times^\top [\mathbf{r}_k]_\times\right)}_{\text{惯量张量 } \mathbf{I}} \boldsymbol{\omega}$$

利用反对称矩阵恒等式 $[\mathbf{r}]_\times^\top = -[\mathbf{r}]_\times$ 及 $[\mathbf{r}]_\times^\top [\mathbf{r}]_\times = \|\mathbf{r}\|_2^2 \mathbf{I}_3 - \mathbf{r}\mathbf{r}^\top$，立刻得到惯量张量的显式定义：

$$\mathbf{I} = \sum_k m_k \left(\|\mathbf{r}_k\|_2^2 \mathbf{I}_3 - \mathbf{r}_k \mathbf{r}_k^\top\right) = \sum_k m_k \begin{bmatrix} y_k^2+z_k^2 & -x_k y_k & -x_k z_k \\ -x_k y_k & x_k^2+z_k^2 & -y_k z_k \\ -x_k z_k & -y_k z_k & x_k^2+y_k^2 \end{bmatrix}$$

### 3.2 为什么世界系惯量张量等于 $\mathbf{I}^w = \mathbf{R}\mathbf{I}^b\mathbf{R}^\top$？
在刚体自身的局部坐标系里，质点位置 $\mathbf{r}_k^b$ 永远不变，所以局部惯量张量 $\mathbf{I}^b$ 是**常量矩阵**（只需初始化算一次）。当刚体旋转到姿态 $\mathbf{R}$ 时，世界系力臂变为 $\mathbf{r}_k^w = \mathbf{R}\mathbf{r}_k^b$，代入上式（注意 $\|\mathbf{R}\mathbf{r}_k^b\|_2 = \|\mathbf{r}_k^b\|_2$ 且 $\mathbf{I}_3 = \mathbf{R}\mathbf{R}^\top$）：

$$\mathbf{I}^w = \sum_k m_k \Big(\|\mathbf{r}_k^b\|_2^2 \mathbf{R}\mathbf{R}^\top - (\mathbf{R}\mathbf{r}_k^b)(\mathbf{R}\mathbf{r}_k^b)^\top\Big) = \mathbf{R} \left(\sum_k m_k \big(\|\mathbf{r}_k^b\|_2^2 \mathbf{I}_3 - \mathbf{r}_k^b(\mathbf{r}_k^b)^\top\big)\right) \mathbf{R}^\top = \mathbf{R}\mathbf{I}^b\mathbf{R}^\top$$

**这就是 [1.3 节](03-computational-mechanics-basics.md) 最大坐标质量矩阵 $\mathbf{M}_i = \operatorname{blockdiag}(m_i\mathbf{I}_3,\; \mathbf{R}_i\mathbf{I}_i^b\mathbf{R}_i^\top)$ 的精确由来！** 而且求逆极其简单：$(\mathbf{I}^w)^{-1} = \mathbf{R}(\mathbf{I}^b)^{-1}\mathbf{R}^\top$（因为 $\mathbf{R}^{-1} = \mathbf{R}^\top$）。

### 3.3 完整 6D 牛顿-欧拉方程
角动量定义为 $\mathbf{L} = \mathbf{I}^w \boldsymbol{\omega}$。对时间求导（注意 $\frac{d}{dt}\mathbf{I}^w = \dot{\mathbf{R}}\mathbf{I}^b\mathbf{R}^\top + \mathbf{R}\mathbf{I}^b\dot{\mathbf{R}}^\top = [\boldsymbol{\omega}]_\times \mathbf{I}^w - \mathbf{I}^w [\boldsymbol{\omega}]_\times$，而 $[\boldsymbol{\omega}]_\times \boldsymbol{\omega} = \mathbf{0}$）：

$$\boldsymbol{\tau} = \frac{d}{dt}(\mathbf{I}^w \boldsymbol{\omega}) = \mathbf{I}^w \dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times (\mathbf{I}^w \boldsymbol{\omega})$$

把平动与转动拼成紧凑的 **6D 空间动力学方程**（即 Kamino 中每个刚体的方程）：

$$\underbrace{\begin{bmatrix} m\mathbf{I}_3 & \mathbf{0} \\ \mathbf{0} & \mathbf{I}^w \end{bmatrix}}_{\mathbf{M}_i \in \mathbb{R}^{6\times 6}} \underbrace{\begin{bmatrix} \dot{\mathbf{v}}_i \\ \dot{\boldsymbol{\omega}}_i \end{bmatrix}}_{\dot{\mathbf{u}}_i} + \begin{bmatrix} \mathbf{0} \\ \boldsymbol{\omega}_i \times (\mathbf{I}^w \boldsymbol{\omega}_i) \end{bmatrix} = \begin{bmatrix} \mathbf{f}_i \\ \boldsymbol{\tau}_i \end{bmatrix}$$

*(其中 $\boldsymbol{\omega} \times (\mathbf{I}^w \boldsymbol{\omega})$ 就是神奇的**陀螺力矩**——它正是太空中网球拍拍柄翻转时产生贾尼别科夫效应/网球拍定理的根源！)*

---

## 4. 约束雅可比矩阵 $\mathbf{J}$ 手推实战（彻底告别“$\mathbf{J}$ 从哪来”的困惑！）

几乎所有刚体论文（Kamino、MuJoCo、Box2D、PhysX）一上来就写：
$$\mathbf{J}\mathbf{u} = \mathbf{0}, \qquad \mathbf{M}\dot{\mathbf{u}} = \mathbf{f}_{\text{ext}} + \mathbf{J}^\top \boldsymbol{\lambda}$$
初学者最大的困惑往往是：**矩阵 $\mathbf{J}$ 里的每一个数字到底怎么填出来的？为什么约束反力一定长成 $\mathbf{J}^\top \boldsymbol{\lambda}$？**

### 4.1 通用推导三步法 + 虚功原理（为什么反力必为 $\mathbf{J}^\top \boldsymbol{\lambda}$？）
1. **写位置约束方程** $c(\mathbf{q}) = 0$（标量）或 $\mathbf{c}(\mathbf{q}) = \mathbf{0}$（$k$ 维向量）；
2. **对时间 $t$ 求导**，把导数整理成关于广义速度 $\mathbf{u}$ 的线性形式：
   $$\dot{\mathbf{c}}(\mathbf{q}, \mathbf{u}) = \mathbf{J}(\mathbf{q})\,\mathbf{u}$$
   速度 $\mathbf{u}$ 前面乘着的那个矩阵，**就是约束雅可比 $\mathbf{J}$！**
3. **虚功原理（Principle of Virtual Work）**：理想约束力 $\mathbf{f}_c$（如光滑铰链、无摩擦法向支反力）沿着任意**允许的虚速度** $\delta \mathbf{u}$（即满足 $\mathbf{J}\delta \mathbf{u} = \mathbf{0}$ 的方向）做功必须严格为 0：
   $$\mathbf{f}_c^\top \delta \mathbf{u} = 0, \qquad \forall \delta \mathbf{u} \in \ker(\mathbf{J})$$
   在线性代数中，与矩阵 $\mathbf{J}$ 的零空间 $\ker(\mathbf{J})$ 正交的全部向量恰好就是 $\mathbf{J}$ 的**行空间**（即 $\mathbf{J}^\top$ 的列空间）！因此必然存在乘子向量 $\boldsymbol{\lambda}$ 使得：
   $$\mathbf{f}_c = \mathbf{J}^\top \boldsymbol{\lambda}$$
   **直觉验证**：如果推力大小是 $\lambda$，乘上 $\mathbf{J}^\top$ 就自动把它按杠杆力臂分解到了各个刚体的力和力矩上！

---

### 4.2 实战 1：三维球窝关节（Ball-Socket Joint，双边等式约束，3 行）
想象刚体 $A$ 的锚点 $\mathbf{p}_A^b$ 和刚体 $B$ 的锚点 $\mathbf{p}_B^b$ 必须永远铰接在一起。

- **第 1 步（位置约束，3 维向量）**：
  $$\mathbf{c}_{\text{ball}} = (\mathbf{r}_A + \mathbf{R}_A \mathbf{p}_A^b) - (\mathbf{r}_B + \mathbf{R}_B \mathbf{p}_B^b) = \mathbf{0}$$
- **第 2 步（对时间求导）**：令世界系力臂 $\mathbf{r}_A' = \mathbf{R}_A \mathbf{p}_A^b$、$\mathbf{r}_B' = \mathbf{R}_B \mathbf{p}_B^b$，套用第 1.2 节黄金公式 $\dot{\mathbf{p}}^w = \mathbf{v} + \boldsymbol{\omega}\times \mathbf{r}' = \mathbf{v} - [\mathbf{r}']_\times \boldsymbol{\omega}$（注意叉积反交换 $\boldsymbol{\omega}\times\mathbf{r}' = -\mathbf{r}'\times\boldsymbol{\omega} = -[\mathbf{r}']_\times\boldsymbol{\omega}$！）：
  $$\dot{\mathbf{c}}_{\text{ball}} = \mathbf{v}_A - [\mathbf{r}_A']_\times \boldsymbol{\omega}_A - \mathbf{v}_B + [\mathbf{r}_B']_\times \boldsymbol{\omega}_B = \mathbf{0}$$
- **第 3 步（直接读出 $3\times 12$ 雅可比矩阵 $\mathbf{J}_{\text{ball}}$！）**：
  $$\mathbf{J}_{\text{ball}} = \begin{bmatrix} \mathbf{I}_3 & -[\mathbf{r}_A']_\times & -\mathbf{I}_3 & [\mathbf{r}_B']_\times \end{bmatrix} \begin{bmatrix} \mathbf{v}_A \\ \boldsymbol{\omega}_A \\ \mathbf{v}_B \\ \boldsymbol{\omega}_B \end{bmatrix}$$

**验算 $\mathbf{J}_{\text{ball}}^\top \boldsymbol{\lambda}$ 的物理意义！**（回忆反对称矩阵转置变号：$(-[\mathbf{r}_A']_\times)^\top = +[\mathbf{r}_A']_\times$）：

$$\mathbf{J}_{\text{ball}}^\top \boldsymbol{\lambda} = \begin{bmatrix} \boldsymbol{\lambda} \\ \mathbf{r}_A' \times \boldsymbol{\lambda} \\ -\boldsymbol{\lambda} \\ -\mathbf{r}_B' \times \boldsymbol{\lambda} \end{bmatrix}$$

**惊艳！** 自动推出来的结果精准符合牛顿第三定律与力矩公式：
- 刚体 $A$ 受到力 $+\boldsymbol{\lambda}$ 和力矩 $\mathbf{r}_A' \times \boldsymbol{\lambda}$；
- 刚体 $B$ 受到等大反向力 $-\boldsymbol{\lambda}$ 和力矩 $\mathbf{r}_B' \times (-\boldsymbol{\lambda})$！

---

### 4.3 实战 2：三维刚体-地面接触（3D Contact Point，法向+双切向，3 行）
设刚体 $A$ 上的角点 $\mathbf{p}$ 撞在水平地面（法向 $\mathbf{n} = [0,0,1]^\top$，切向 $\mathbf{t}_1 = [1,0,0]^\top, \mathbf{t}_2 = [0,1,0]^\top$），该接触点相对刚体质心的世界系力臂为 $\mathbf{r}_p = \mathbf{p} - \mathbf{r}_A$。

- **法向间隙**：$g_n = \mathbf{n}^\top (\mathbf{r}_A + \mathbf{R}_A \mathbf{p}^b - \mathbf{p}_{\text{floor}}) \ge 0$；
- **法向速度**：
  $$v_n = \dot{g}_n = \mathbf{n}^\top (\mathbf{v}_A + \boldsymbol{\omega}_A \times \mathbf{r}_p) = \mathbf{n}^\top \mathbf{v}_A + \underbrace{\mathbf{n}^\top (\boldsymbol{\omega}_A \times \mathbf{r}_p)}_{=\, (\mathbf{r}_p \times \mathbf{n})^\top \boldsymbol{\omega}_A \text{（混合积轮换！）}}$$
- 同理写出两个切向速度 $v_{t1}, v_{t2}$，立刻得到整个 $3\times 6$ 接触雅可比矩阵 $\mathbf{J}_c$：

$$\mathbf{J}_c = \begin{bmatrix} \mathbf{t}_1^\top & (\mathbf{r}_p \times \mathbf{t}_1)^\top \\ \mathbf{t}_2^\top & (\mathbf{r}_p \times \mathbf{t}_2)^\top \\ \mathbf{n}^\top & (\mathbf{r}_p \times \mathbf{n})^\top \end{bmatrix} \in \mathbb{R}^{3\times 6}$$

#### 🧮 手算数值小例子：算出一个真实的 $1\times 1$ 法向 Delassus 元素 $D_{nn} = \mathbf{J}_n \mathbf{M}^{-1} \mathbf{J}_n^\top$！
假设一个质量 $m = 2\text{ kg}$、各向同性惯量 $\mathbf{I} = 1\cdot\mathbf{I}_3\text{ kg}\cdot\text{m}^2$ 的正方体，其右下角（相对质心力臂 $\mathbf{r}_p = [1, 0, -1]^\top\text{ m}$）撞在水平地面（$\mathbf{n} = [0, 0, 1]^\top$）上：
1. 算力臂叉积：$\mathbf{r}_p \times \mathbf{n} = [1, 0, -1]^\top \times [0, 0, 1]^\top = [0, -1, 0]^\top$；
2. 写出法向雅可比行向量：$\mathbf{J}_n = [0, 0, 1,\; 0, -1, 0]$；
3. 逆质量矩阵：$\mathbf{M}^{-1} = \operatorname{diag}(0.5, 0.5, 0.5,\; 1, 1, 1)$；
4. 算出法向 Delassus 标量：
   $$D_{nn} = \mathbf{J}_n \mathbf{M}^{-1} \mathbf{J}_n^\top = \underbrace{\frac{1}{m}}_{0.5\text{（质心向上加速）}} + \underbrace{(\mathbf{r}_p \times \mathbf{n})^\top \mathbf{I}^{-1} (\mathbf{r}_p \times \mathbf{n})}_{(-1)^2 \cdot 1 = 1.0\text{（角点被顶起旋转！）}} = \mathbf{1.5}\text{ kg}^{-1}$$

**物理洞察瞬间贯通！**
如果地面对角点施加 $1\text{ N}\cdot\text{s}$ 向上冲量，角点向上的速度变化是 $1.5\text{ m/s}$——其中 $0.5\text{ m/s}$ 来自整个盒子向上飞，$1.0\text{ m/s}$ 来自盒子绕质心偏心翻转！这就是为什么有效质量 $m_{\text{eff}} = 1/D_{nn} = \frac{2}{3}\text{ kg}$ **比盒子的真实质量 $2\text{ kg}$ 小得多**！

---

## ✅ 本章自检清单
1. 为什么用欧拉角做机器人后空翻仿真会在 $\theta = 90^\circ$ 附近数值崩溃，而单位四元数不会？
2. 试不用正文，从质点旋转动能 $T = \frac{1}{2}\sum m_k \|\boldsymbol{\omega}\times\mathbf{r}_k\|^2$ 口述世界系惯量张量 $\mathbf{I}^w = \mathbf{R}\mathbf{I}^b\mathbf{R}^\top$ 的推导逻辑。
3. 在上面的手算例子中，如果撞击点正好在盒子正下方（$\mathbf{r}_p = [0, 0, -1]^\top$），请心算此时 $\mathbf{r}_p \times \mathbf{n}$ 和 $D_{nn}$ 等于多少？为什么？

> **下一篇**：[1.6 稀疏矩阵数据结构（CSR/BSR）、RCM 重排与 GPU 并行原语](06-sparse-matrices-and-gpu-data-structures.md)
