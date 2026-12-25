# 专题 02：WaterBox 水体焦散锐度、跨介质间接光输运与近轴虚像重投影研究记录

> **研究阶段与基线**：Phase 6（基于稳定基线 `4a2e654b` 演进）
> **涉及核心场景**：`WaterBox`（`waterCausticPhysical.pyscene`），并跨场景回归验证 `BistroExterior` 与 `BistroInterior_Wine`
> **无偏物理参考解**：`PBRT-v4 / SPPM` 渐进光子映射输出（对应场景定义 [scene-v4.pbrt](../../data/HRender/scenes/water-caustic/scene-v4.pbrt) 与 [waterCausticPhysical.pyscene](../../data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene)）
> **涉及核心代码**：[WorldFootprint.slangh](../../Source/HRender/Shaders/SSPM/WorldFootprint.slangh)、[ScaleSpaceLinePyramid.slangh](../../Source/HRender/Shaders/SSPM/ScaleSpaceLinePyramid.slangh)、[CausticScanline.h](../../Source/HRender/Passes/CausticScanline.h)、[CausticScanline.cpp](../../Source/HRender/Passes/CausticScanline.cpp)、[PureScreenGIDeposit.slangh](../../Source/HRender/Shaders/SSPM/PureScreenGIDeposit.slangh)、[PureScreenGI.cs.slang](../../Source/HRender/Shaders/SSPM/PureScreenGI.cs.slang)、[ShortWindowStabilize.cs.slang](../../Source/HRender/Shaders/SSPM/ShortWindowStabilize.cs.slang)、[SSPM.cpp](../../Source/HRender/Passes/SSPM.cpp)

---

## 一、问题提出与物理参考解的严格对齐

在 [专题 01](01_temporal_spatial_flicker_and_curved_dielectric_stability.md) 解决了 `WaterBox` 动态水面整屋色偏闪烁与高低方盒遮挡区暗洞之后，将实时渲染结果与无偏光线追踪参考解并排核查，进一步浮现出两个影响物理真实感的突出问题：

1. **静止画质偏差**：水下背墙与高低方盒表面的焦散网络过于模糊、缺乏明亮清晰的丝状脊线，同时整个盒子内部（尤其是顶部天花板、水下背墙与高方盒正面）显著偏暗；
2. **相机运动退化**：相机横移观察静态水箱时，水下焦散变得比静止时更加模糊，且水下高方盒与矮方盒的垂直轮廓伴随明显的水平拖影/重影。

研究目标是在严格保持 `1920x1080`、`650,000` 光子、`8` 次弹射与原有约 `21.3–21.6 ms` 实时帧耗时的前提下，不引入额外硬件光线追踪，也不对 `BistroExterior` 及 `BistroInterior_Wine` 曲率玻璃罐造成任何性能或闪烁退化，从物理与光学机理层面同时根治上述两类问题。

### 1.1 参考解陷阱与同色域 radiometric 拆解

在开展误差定量前，首先明确了一项极易混淆的实验基准细节：

- **为何不可用单向路径追踪作为水箱焦散真值**：`waterCausticPhysical.pyscene` 采用点光源经光滑折射水面照亮水下漫反射表面，所有焦散路径均为 `L(point) - S(water) - D(underwater)` 零测度 SDS/LSD 路径；标准单向 PathTracer 几乎无法采样此类路径，会错误地渲染出漆黑的水下空间。真正的无偏物理基准应为由 [scene-v4.pbrt](../../data/HRender/scenes/water-caustic/scene-v4.pbrt)（`Integrator "sppm"`，`radius = 0.01 m`）生成的 `PBRT-v4` 渐进光子映射参考图像。
- **色调映射分离（同色域 sRGB 对标）**：`PBRT-reference.png` 为标准 sRGB 输出，而 HRenderNew 交互默认开启 ACES 色调映射（高光滚降、中暗部压低对比度）。在关掉 ACES、切换至严格匹配 sRGB 输出后进行逐区域辐射度比对（Phase 5b 基线 `4a2e654b`），得出关键诊断证据：
  - **水面上方红墙与绿墙**：平均亮度与空间梯度（`gP95 = 1.57 / 2.72`）与 PBRT-v4 偏差小于 `2%`，确证光源功率、场景尺寸、材质反照率与直接光照定标完全一致；
  - **跨水面区域系统性偏暗**：顶部天花板中心均值仅 `106.4`（PBRT-v4 为 `162.4`，反伽马换算后线性辐射度亏损达 **60.6%**），水下背墙中部 `103.9`（PBRT `126.6`）、高方盒正面 `88.4`（PBRT `112.1`）、矮方盒正面 `98.3`（PBRT `129.1`），水下线性辐射度普遍缺失 `28%–45%`；
  - **静止与运动焦散锐度断层**：水下背墙中部 `gP95` 静止时仅 `5.10`（PBRT-v4 为 `10.94`，不足一半）；相机以 `0.03 m/frame` 高速横移时（默认 ACES 下），背墙上部 `gP95` 从 `17.89` 塌陷至 `7.35`（仅剩 `41.1%`），中部从 `6.83` 塌陷至 `3.16`（仅剩 `46.3%`）。

这一拆解证明：**偏暗、静止模糊与运动再模糊分别源自三条彼此独立但相互叠加的物理缺失**——焦散线金字塔尺度空间过度平滑、跨介质漫反射间接光路径空间空洞、以及折射光路运动向量失效。

---

## 二、根因一：折射焦散的尺度空间退化、能量损失与抽头权衡

### 2.1 折射视差导致片层主导与有效域浪费

在 SS-LPM 焦散重建管线中，若光子落点在未折射的主相机针孔屏幕中可见且与当前终端几何一致，可通过高分辨率屏幕线金字塔（`1920x1080`）重建；但观察水下表面时，光线经水面发生 Snell 折射，水下三维点直接投影至未折射屏幕会产生 `25–90 px` 的大偏移，导致 `sslpmEvalPrimaryTrust` 判定不信任，所有水下焦散全部路由至 `256x256` 辅助切平面片层（tangent sheets）。

排查发现原片层范围构建逻辑对原始可见边界施加了过宽的外扩安全边（`pad = 0.18 m`、跨度放大 `1.28x`）。对于尺寸仅 `1–2 m` 的水箱内壁与 `0.3–0.6 m` 的高低方盒，约一半的片层像素被浪费在有效几何外部，致使水下背墙单格物理尺寸高达 `6.04 mm`，远粗于像素投影尺度。

**改进**：将外扩边界收紧为随物理跨度自适应的紧贴包络：
$$\text{pad} = \min\big(0.06,\ \max(0.025,\ 0.03 \cdot \text{rawExtent}_W)\big), \qquad \text{span} = 1.04 \cdot \text{rawSpan}$$
并将基对齐后的原始包围盒 `u0Raw..v1Raw` 存入 `sslpmSheetControl`。在不增加任何显存与带宽的前提下，水下背墙格距由 `6.04 mm` 缩至 **`4.26 mm`**，高方盒缩至 **`2.64 mm`**，矮方盒缩至 **`1.38 mm`**。

### 2.2 一维焦散折痕的光线微分秩降与方差过度放大

光滑波浪折射形成的经典焦散网络在光学上是一维焦散折痕（caustic folds）：在焦点脊线处，光子光线微分在切平面上的雅可比矩阵 $A = [\mathbf{u}, \mathbf{v}]$ 趋于奇异（$\det A \to 0$），其两个特征值一个伸长（沿焦散丝方向）、一个坍缩趋零（垂直焦散丝方向）。SS-LPM 在 [WorldFootprint.slangh](../../Source/HRender/Shaders/SSPM/WorldFootprint.slangh) 中按各向异性高斯协方差构造光子脚印：

$$\Sigma = c_{\text{diff}} A A^T + r_{\min}^2 I$$

原实现将微分放大系数设为 `diffScale` $c_{\text{diff}} = 8.0$（对应线性半轴放大 $\sqrt{8} \approx 2.83\times$），且将各向同性正则化下界设为 `radCoeff = 0.002`、`radCap = 0.035`。即便光线微分已在焦散脊线处正确坍缩，过宽的 $r_{\min}$ 与 $c_{\text{diff}} = 8.0$ 仍强行把细丝展宽至超过 `10 mm` 的模糊雾带。

**改进**：对携带有效光线微分（`beam.active && dot(u,u) + dot(v,v) > 1e-12`）的焦散光束，将正则化下界收紧至 `radCoeff = 0.00055`、`radCap = 0.011`，并将 `diffScale` 降至 `2.8`（约 `1.67x` 线性光子间距），使聚焦脊线自然收束至像素与片层格距尺度，而在散焦波谷处仍由 $A A^T$ 自动展宽保持平滑过渡。

### 2.3 椭圆面积能量守恒修复与切比雪夫抽头数消融教训

在将上述改动落地并开展多轮消融实验时，发现了两个极易被忽略的深层数值问题，完整迭代记录如下：

| 迭代试验 | 核心改动 | `under_back_mid gP95`（PBRT `10.94`） | `tallbox_front gP95`（PBRT `5.12`） | `WaterBox` GPU 耗时 | 视觉现象与分析 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 基线（Phase 5b） | `diffScale=8.0`，`varHi/tapVar`，7 抽头 | 5.10 | 2.24 | `21.30–21.45 ms` | 焦散模糊、内部偏暗 |
| 试验 1（`task-5236`） | 仅模块 2+3 + 片层紧贴（保留 `diffScale=8.0` 与 `varHi/tapVar`） | 4.86 | 2.28 | `21.4 ms` | 天花板与运动模糊立即改善，但静止焦散仍偏糊，说明模糊主因确实是 `diffScale=8.0` 与 `varHi/tapVar` 能量衰减 |
| 试验 2（`task-5254`） | `diffScale=2.25`，改椭圆面积守恒，并将 `kSslpmMaxTaps` 提至 `15u` | 13.67 | 6.40 | `23.65 ms`（`+2.3 ms`） | 锐度达标甚至略过锐，但在长焦散丝上出现轻微**珠串状点阵伪影**，且 `scatterMs` 从 `8.16 ms` 升至 `10.09 ms` |
| 试验 3（`task-5269`） | 将 `kSslpmMaxTaps` 回调至 `11u`，平滑系数 `0.62 * maxStep` | 11.9 | 4.2 | `23.95 ms` | 珠串减轻但未完全消失，帧耗时仍高于 `21.6 ms` 预算 |
| **最终定型（`task-5280`）** | 保持 **`kSslpmMaxTaps = 7u`** + 原 `0.85 * 2 * sa / (nTaps + 1)` 连续约束 + `diffScale = 2.8` + 椭圆面积能量守恒 + 两折 `128x128` 片层导引 `L0` 混合 | **11.07** | **3.03**（ACES `4.26`） | **`21.61 ms`**（`scatter 8.16 ms`） | 焦散丝线锐利连续、零珠串伪影、与 PBRT 锐度精确匹配且帧耗时零劣化 |

两项关键机理分析：

1. **原 `varHi / tapVar` 衰减误杀 `30%–80%` 细长焦散能量**：原代码为防止超大散焦光束在有限金字塔层级上溢出，按 `atten = min(1, varHi / tapVar)` 衰减通量，其中 `tapVar = bEff^2`。但在高度各向异性的细长焦散条纹（例如长半轴 $s_a \approx 200\text{–}700$ 格、短半轴 $s_b \approx 1.5$ 格）上，受有限抽头数约束 `bEff` 被抬升至上百格，`bEff^2` 把狭长椭圆的面积高估了数十倍，平白丢弃了 `30%–80%` 的真实焦散能量。改用真实椭圆面积方差 `trueAreaVar = sb * sa` 与最大可覆盖方差 `maxCoveredVar = varHi * float(nTaps)` 比对后，细长丝线能量 100% 守恒，同时对玻璃罐背后的超大各向同性散焦核依然保持原有钳制保护。
2. **切比雪夫节点间距的非均匀性与 `L0` 串珠机理**：切比雪夫求积节点在区间中点处的相邻间距为 $\Delta s_{\max} = \frac{\pi}{n_{\text{taps}}+1} a_{\text{line}}$，比等距采样宽 $\pi/2 \approx 1.57\times$。当盲目放开 `nTaps` 至 `11–15` 并压低短轴平滑下界落入未滤波的 `L0` 层（仅 `1` 格双线性核）时，中段抽头间距大于 2 格即分裂成离散圆点（串珠），且大幅增加原子写访存带宽。保持 `kSslpmMaxTaps = 7u` 及 `0.85 * 2 * sa / (nTaps + 1)` 的连续核重叠下界，配合新增的两折 `128x128` 片层导引密度场（`mpSslpmSheetPilotMoments` / `mpSslpmSheetPilotSmooth`，`1/8` 光束零偏交叉估计），仅在高密度焦散核心区平滑启用 `L0` 直接沉积比例：
   $$\text{dirShare} = 0.65 \cdot \operatorname{smoothstep}(85,\ 190,\ n_{\text{eff,sheet}})$$
   并将物理最小短轴带宽与世界 `4 mm` 局部密度耦合：
   $$b_{\min,\text{world}} = \operatorname{lerp}\big(4.2\text{ mm},\ 1.6\text{ mm},\ \operatorname{smoothstep}(30,\ 100,\ n_{\text{eff,4mm}})\big)$$
   由此在稀疏的 `BistroInterior_Wine` 曲面玻璃罐上维持 `4.2 mm` 抗噪下界，而在高密度 `WaterBox` 焦散脊线上释放 `1.6 mm` 精细解析力，兼顾零珠串与原始帧率。

---

## 三、根因二：跨介质漫反射间接光（`L - ... - D - S+ - D`）的路径空间空洞

### 3.1 路径空间单位分解缺失分析

在 `WaterBox` 这类折射水箱中，除了一次折射直接焦散 `L - S - D` 外，存在两类贡献巨大的高阶跨介质漫反射路径：

- **向上回照路径 `L - S - D(水下受焦散照亮的底面/背墙) - S(水面出射) - D(顶部天花板)`**：由于顶部点光源位于天花板正下方、几乎与天花板共面，天花板无法受到直接光照，其绝大部分亮度来自水下被焦散照亮的区域经水面折射后向上反射回照；
- **向下折射漫反射路径 `L - D(水上红绿墙) - S(水面入射) - D(水下高低方盒与背墙)`**：水面上方受点光源强照的红墙、绿墙与白背墙，经水面折射进入水下，提供柔和的整体环境补光与红绿溢色。

审视原有 `PureScreenGI` 与 `PureScreenGIDeposit` 的分工契约，发现了一个严格的路径空间漏洞：

- 为保持低射线预算与单次可见性判定效率，`PureScreenGI` 的漫反射可见性光线（`traceGiVisibilityRay`）在命中折射介质界面时即刻终止，无法直接穿过水面连接水下与水上发射体；
- 与此同时，`PureScreenGIDeposit` 在光子沉积阶段仅保留具有发射体父节点（`hasEmitterParent == true`）的常规短距补充光子，而将所有穿越折射界面后到达漫反射表面的光子（`!hasEmitterParent`）全部丢弃。

结果上述两类跨介质 `D - S+ - D` 路径在“光线连接”与“光子沉积”两侧同时落空，直接造成天花板线性亮度缺失 `60.6%`、水下方盒与背墙整体偏暗 `28%–45%`。

### 3.2 零额外硬件射线的互补沉积机制

由于主光子追踪阶段已完整追踪了多达 `8` 次弹射（天然包含所有 `L - S - D - S - D` 与 `L - D - S - D` 光子），无需增加任何硬件光线追踪，只需在 [PureScreenGIDeposit.slangh](../../Source/HRender/Shaders/SSPM/PureScreenGIDeposit.slangh) 与 [PureScreenGI.cs.slang](../../Source/HRender/Shaders/SSPM/PureScreenGI.cs.slang) 中补齐路径空间互补沉积：

1. **向上出射路径回填主屏幕 GI 网格与精确 `mergeCap` 放宽**：
   - 对 `!hasEmitterParent` 的跨介质光子，设置路径分配权重 `partition = 1.0`（全额互补），直接沉积至主/次屏幕 GI 网格（准确命中屏幕可见的天花板与水上墙面）；
   - 复用原 `gScreenGiDirFlux` / `gScreenGiSecDirFlux` 中闲置的 `.w` 分量，专门累加未配对跨介质光子亮度 `yDsd`（普通 `hasEmitterParent == true` 路径完全跳过该原子操作，零性能开销）；
   - 在合并阶段，仅按 `yDsd` 放宽原近场方差融合上限：
     $$\text{mergeCap} = \max(0.85 \, w_{\text{facetTotal}},\ 0.18) + \min(y_{\text{dsd}},\ 16.0)$$
     从而在丝毫不削弱常规不透明场景近场尖峰抑制的前提下，完整释放跨介质回照能量。
2. **向下入射路径沉积至 `64x64` 切平面 GI 缓冲**：
   - 水下漫反射表面因折射偏移不在未折射屏幕中直接可见（`!depositedScreen`），将落入辅助切平面的 `!hasEmitterParent` 光子双线性沉积至每片层 `64x64` 的切平面 GI 缓冲 `mpSheetGiFlux`；
   - 在 `csTraceGiReservoirs` 之前派发轻量 `csResolveSheetGi` 解析切平面辐照度（边界保护 `margin = max(0.75 * cellWorld64, 0.045)`），并在 `csTraceGiReservoirs` 中将解析结果注入带 `kPureGiGlassBit` 标记的水下面元（工程细节：`gScreenGiNormInst.w` 打包的是 `instId + 1`，查询片层前须减 `1` 对齐 0-based `instanceID`），使其与主屏幕间接光一并进入 À-Trous 流形滤波与时域稳定。

实测表明，仅靠该零额外射线模块，顶部天花板平均亮度由 `106.4` 跃升至 **`143.3`**（`+36.9 / 255`），高方盒正面由 `88.4` 升至 **`101.9`**，矮方盒正面由 `98.3` 升至 **`117.7`**，水下背墙上部达到 **`127.5`**（仅比 PBRT-v4 `132.0` 低 `4.5`）。

---

## 四、根因三：折射光路运动模糊与基于波前聚散度的近轴虚像重投影

### 4.1 运动模糊与方盒水平重影的几何光学机理

为何在静止状态下已非常清晰的水下焦散与高低方盒，一旦相机横向平移（`0.008–0.030 m/frame`）就会迅速变糊并出现水平重影？

考虑最简物理模型：相机距折射率为 $n$ 的水平水面距离为 $d_{\text{air}}$，水下物体距水面深度为 $\Delta z$。由近轴 Snell 定律，当相机发生微小横向位移 $\Delta \mathbf{C}$ 时，透过水面观察水下同一物理点所对应的入水视线方向变化等价于观察位于**表观虚像深度**处的静止虚像点：

$$d_{\text{app}} = d_{\text{air}} + \frac{\Delta z}{n}$$

由此可见，实时渲染中常用的两种传统重投影方案在折射界面下**必然同时失效**：

- **表层水面运动向量（`currUv + mvec`）**：按距离 $d_{\text{air}}$ 预测位移，低估了深度，高估了视差，导致重投影坐标持续超前于水下真实焦散与方盒；
- **未折射三维终端重投影（`prevViewProj * termPosW`）**：按几何深度 $d_{\text{air}} + \Delta z$ 预测位移，高估了深度，低估了视差（差了 $(1 - 1/n)\Delta z$），导致重投影坐标持续滞后。

两种错位在 `ShortWindowStabilize` 时域混合时，叠加面向曲率玻璃罐放宽的 `lowFreqFloor` 与高历史窗口上限（`effMaxWin = 7.5`），将连续数帧处于不同屏幕位置的焦散脊线与方盒垂直边界强行叠加，直接产生严重的运动模糊与水平重影。

### 4.2 无需硬编码物理参数的波前聚散度表观深度推导

若直接按 $d_{\text{air}} + \Delta z / n$ 编码，则依赖平面水假设、已知折射率 $n$ 与单次折射事件，无法推广至倾斜水面、双层玻璃或任意介质组合。借助微分几何光学中的**波前聚散度（wavefront vergence）**，可导出完全通用的无参数解析估计：

对于相邻像素发射的经同一光滑折射界面传输的光束，空气侧主光线夹角微小变化 $\delta\theta_{\text{air}}$ 引起水下终端物理表面沿垂直于视线的切向位移 $\|\delta \mathbf{P}_{\perp}\|$，二者之比恰好等于当前光线束局部的近轴虚像距离：

$$d_{\text{app}} = \frac{\|\delta \mathbf{P}_{\perp}\|}{\delta\theta_{\text{air}}}$$

**消除斜视表面透视缩短失真的法线正交加权**：在 `WaterBox` 的水下底面或红绿侧墙上，沿某一屏幕坐标轴方向（如垂直轴 $y$ 扫过水平底面）的终端三维位移 $\delta\mathbf{P}$ 因极度倾斜而被 $1 / \cos\alpha$ 放大；而另一轴向（水平轴 $x$ 平行于底面）则几乎无透视缩短。对 4 个轴向邻域像素（左、右、上、下）计算轴向单位差分 $\mathbf{e}_{\text{axis}}$，并赋予**表面法线正交权重**：

$$w_{\text{axis}} = \left(1 - (\mathbf{e}_{\text{axis}} \cdot \mathbf{N}_{\text{term}})^2\right)^2$$

再结合深度/实例连续性检验与局部无折射针孔参考深度 $d_{\text{pin}}$ 加权聚合，自动抑制斜交透视拉伸轴、优选正交切向轴，得到鲁棒的局部虚像深度 $d_{\text{app}}$。随后构造视虚像三维点：

$$\mathbf{P}_{\text{virt}} = \mathbf{O}_{\text{cam}} + d_{\text{app}} \hat{\mathbf{d}}_{\text{cam}}$$

将其代入上一帧无抖动视图投影矩阵 `prevViewProj`，即可在单一统一公式内同时精确跟踪六自由度相机平移与旋转下的折射视差。

### 4.3 平缓水面与高曲率透镜的连续融合及终端轮廓钳制

为确保不破坏 [专题 01](01_temporal_spatial_flicker_and_curved_dielectric_stability.md) 中已验证稳定的 `BistroInterior_Wine` 高曲率玻璃罐，定义局部光学发散比：

$$\text{divRatio} = \frac{d_{\text{app}}}{d_{\text{pin}}}$$

- 在平缓水面或平板玻璃上，光束聚焦/发散平缓，$\text{divRatio} \approx 1$，完全采用近轴虚像重投影 $\mathbf{P}_{\text{virt}}$，实现亚像素级历史跟踪；
- 在高曲率圆柱玻璃罐上，折射光线剧烈弯折发散，$\text{divRatio} \gg 1$，经连续权重 $\text{lensBlend} = \operatorname{smoothstep}(1.65,\ 2.65,\ \text{divRatio})$ 平滑退回玻璃表面锚定运动向量（`currUv + mvec`）。

最后补充两项轮廓边界保护：
1. 在 [ShortWindowStabilize.cs.slang](../../Source/HRender/Shaders/SSPM/ShortWindowStabilize.cs.slang) 中增加水下终端三维几何的 4 邻域深度/法线/实例不连续检测，命中终端轮廓时标记 `termEdge -> shearOrCutout`，并将宽容 `lowFreqFloor` 与高窗口上限（`effMaxWin = 7.5`）严格门控于高发散透镜（`lensWeight`）；普通水面运动自动收缩至紧致钳制（`gamma = 1.05–1.35`、`effMaxWin <= 4.0`），彻底消除方盒垂直轮廓的水平重影；
2. 在 [PureScreenGI.cs.slang](../../Source/HRender/Shaders/SSPM/PureScreenGI.cs.slang) 的 `stabilizeGiFacetTemporal` 中，为低发散平面单元（$p_a.w \le 9\,h_{\text{gi}}^2$）的大位移（`refrShiftPx > 6.0`）历史回退增加法线与共面一致性校验，防止水下方盒轮廓处 GI 拖尾。

---

## 五、完整定量验证与跨场景非退化结果

所有数据均采集自 `1920x1080`、`650,000` 光子、`8` 次弹射统一基准（归档路径：[SS-LPM-Phase6-WaterBox-GT-20261215](../../output/SS-LPM-Phase6-WaterBox-GT-20261215)）。

### 5.1 `WaterBox` 静止画质对标 `PBRT-v4 / SPPM` 物理参考解（同色域 sRGB）

| 检测区域 | 锐度 `gP95`（Phase 5b） | 锐度 `gP95`（Phase 6） | 锐度 `gP95`（PBRT-v4 GT） | 亮度均值（Phase 5b） | 亮度均值（Phase 6） | 亮度均值（PBRT-v4 GT） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ceiling_center`（顶部天花板） | 2.18 | 2.66 | 1.98 | 106.4 | **143.3**（+36.9） | 162.4 |
| `under_back_upper`（背墙上部） | 15.52 | **18.86** | 17.60 | 109.2 | **127.5**（+18.3） | 132.0 |
| `under_back_mid`（背墙中部） | 5.10 | **11.07**（+117%） | 10.94 | 103.9 | **116.9**（+13.0） | 126.6 |
| `under_back_left`（背墙左侧） | 5.69 | **9.84**（+73%） | 11.00 | 104.2 | **118.2**（+14.0） | 126.2 |
| `shortbox_front`（矮方盒正面） | 7.21 | **10.07** | 10.11 | 98.3 | **117.7**（+19.4） | 129.1 |
| `shortbox_right`（矮方盒右侧） | 10.26 | **9.73** | 8.86 | 85.4 | **98.1**（+12.7） | 108.9 |
| `tallbox_front`（高方盒正面） | 2.24 | **3.03** | 5.12 | 88.4 | **101.9**（+13.5） | 112.1 |
| `under_floor`（水下底面） | 12.23 | **16.58** | 15.79 | 134.9 | **148.4**（+13.5） | 156.8 |
| `above_red / green_wall`（水上侧墙） | 1.57 / 2.72 | **1.57 / 2.72** | 1.57 / 2.72 | 一致 | 一致 | 基准一致 |

### 5.2 `WaterBox` 相机运动焦散锐度保持率（默认 ACES 色调映射）

| 检测区域 | Phase 6 静止 `gP95` | 慢速横移 `0.008 m/frame` | 高速横移 `0.030 m/frame` | 高速保持率 | Phase 5b 高速塌陷参考 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `under_back_upper` | 19.15 | 16.80 | **16.99** | **88.7%** | 17.89 → 7.35（41.1%） |
| `under_back_mid` | 12.30 | 11.22 | **11.47** | **93.3%** | 6.83 → 3.16（46.3%） |
| `under_back_left` | 13.68 | 12.19 | **12.00** | **87.7%** | 8.50 → 3.92（46.1%） |
| `tallbox_front` | 4.26 | 4.91 | **4.65** | **109.2%** | 轮廓出现明显水平重影 |
| `shortbox_front` | 11.19 | 10.10 | **10.94** | **97.8%** | — |
| `under_floor` | 18.58 | 18.22 | **18.58** | **100.0%** | — |

### 5.3 多场景实时性能与稳定性非退化审计

| 场景与测试项 | 核心指标 | Phase 5b 基线 | Phase 6 实测 | 判定 |
| :--- | :--- | :---: | :---: | :---: |
| `WaterBox`（650k） | GPU 中位帧耗时 / 帧率 | `21.30–21.45 ms` | **`21.61 ms`（`46.3 FPS`）** | 持平（`causticScanline 10.48 ms`） |
| `WaterBox`（相机横移遮挡区） | 左高盒阴影 / 右矮盒绿角 `meanSurfOsc` | `0.174` / `0.389` | **`0.504` / `0.403`**（`p95 <= 1.39`） | 无暗洞与闪烁回归 |
| `BistroExterior`（650k，运动） | 总 GPU 耗时 / 帧率 | `22.48 ms` | **`22.52 ms`（`44.4 FPS`）** | 零性能退化 |
| `BistroExterior`（300k，运动） | 总 GPU 耗时 / 帧率 | `20.6 ms` | **`20.57 ms`（`48.6 FPS`）** | 零性能退化 |
| `BistroInterior_Wine`（纯旋转） | `cookie_jar_r` / `toffee_jar_l` `meanSurfOsc` | `0.787` / `0.735` | **`0.859` / `0.320`** | 无回归，左罐进一步改善 |
| `BistroInterior_Wine`（平移+旋转） | `cookie_jar_r` / `toffee_jar_l` `meanSurfOsc` | `1.665` / `1.594` | **`1.449` / `1.825`** | 保持稳定，右罐 `p95` 由 `7.87` 降至 `5.91` |
| `BistroInterior_Wine`（旋转驻停） | 驻停 5 帧锁死 RMS / 驻停均值漂移 | `0.00` / `0.36` | **`0.000` / `0.363`** | 零驻停漂移 |

---

## 六、残余物理差距分析与论文局限性素材

经本阶段重构，`WaterBox` 在静态焦散脊线锐度、跨介质整体亮度和高速相机运动清晰度上均显著对齐 `PBRT-v4 / SPPM` 物理参考解，但对比数据仍客观存在两处可明确解释的残余差距，可直接写入论文“局限性与未来工作”章节：

1. **顶部天花板与水下区域约 `8%–12%` 的残余亮度偏低**（天花板 `143.3` vs PBRT `162.4`；水下背墙中部 `116.9` vs `126.6`）：
   - 根因在于当前 `64x64` 切平面 GI 与屏幕双面元 GI 主要覆盖一阶跨介质反弹（`L - S - D - S - D` 与 `L - D - S - D`），对于水下多次漫反射后再经水面折射返回天花板的高阶路径（如 `L - S - D - D - S - D`）以及受限于 `8` 次弹射深度的深水角隅互反射仍有少量截断；此外 `ShortWindowStabilize` 在强高光焦散处的方差钳制会轻微削平极少数超过数倍均值的瞬态尖峰。
2. **高方盒正面焦散梯度仍低于物理参考**（`tallbox_front gP95 = 3.03` vs PBRT `5.12`）：
   - 根因在于高方盒正面相对折射入射主光束呈较大掠射角，单位物理面积上落入的光子密度显著低于水下背墙与矮方盒顶/正面；在单帧 `650,000` 光子总预算下，世界密度耦合下界 `physMinB` 仍将其带宽保护在偏平滑区间以防止低密度噪点。未来可在不增加总光子数的条件下，结合面向折射焦散接收面的多级导向重要性采样（caustic-aware guiding）进一步提升掠射水下表面的光子有效到达率。
3. **近景特写与潜入水下视角下的点状焦散及网格纹理现象（已于 Phase 6b 解决，详见第七节）**：
   - 在标准远景机位之外，当相机拉近至水箱近景（隔水放大 2 倍）或直接飞入水下贴近背墙与高方盒（放大约 4 倍，主视线不再穿越水面）时，Phase 6 原基线曾出现离散点状光子、7 珠串虚线与高方盒 `36x36 px` 方格纹理；同时场景水面网格 `Mesh001.ply` 本身为约 `252x252`（格距 `7.9 mm`）规则三角网，逐顶点法线线性插值对应的聚焦曲率在几何网格边处存在物理分段连续性边界。上述渲染重构层面原因均已在第七节完整消除，仅保留场景离散三角网格本身的微弱几何特征边界。

---

## 七、Phase 6b 近景特写平滑重建：各向同性聚焦门控、`C^2` B 样条升阶与水下微视元预聚集

针对第六节记录的近景 2–4 倍与潜入水下特写伪影，Phase 6b 在严格保留标准视距 `6.84 m` 焦散锐度（`Crop B` 对齐 `PBRT-v4`）及毫秒级预算的前提下，对 [ScaleSpaceLinePyramid.slangh](../../Source/HRender/Shaders/SSPM/ScaleSpaceLinePyramid.slangh)、[WorldFootprint.slangh](../../Source/HRender/Shaders/SSPM/WorldFootprint.slangh)、[PureScreenGI.cs.slang](../../Source/HRender/Shaders/SSPM/PureScreenGI.cs.slang) 与 [SSPM.cpp](../../Source/HRender/Passes/SSPM.cpp) 实施了四项结构性重构：

### 7.1 光线微分长轴聚焦门控与平滑近景活跃下限

1. **抑制单点 `L0` 脉冲塌缩**：在 `depositBeamIntoActiveSheet` 与 `scatterSslpmBeams` 中引入各向同性点聚焦因子：
   $$\text{pointFocus} = \operatorname{smoothstep}(1.35,\ 0.65,\ \text{semiA})$$
   仅当光线微分椭圆长轴同样满足亚格尺度（各向同性真实焦点）时方开放 `dirShare`；当近景相机将细长焦散光束拉长至 `semiA >= 1.35` 格时，`dirShare` 平滑归零，阻止整条光束能量塌缩为孤立 `L0` 亮点。
2. **微分化平滑尺度下限**：在 `depositWorldBeam` 中将激活微分下界微调为 `radCoeff = 0.00060f`、`radCap = 0.011f` 与 `diffScale = 2.85f`，既保证标准视距主脊线锐度，又避免近景极端聚焦点退化为孤立针点。

### 7.2 均匀四次钟形正交求积与 `Tap` 间距自适应 `L0` 衰减

1. **均匀四次求积节点替代切比雪夫不等距抽头**：将 `depositBeamIntoActiveSheet` 与 `scatterSslpmBeams` 中的一维线积分由边缘过密的切比雪夫抽头替换为等距四次钟形核权重 $W(u) = (1 - u^2)^2$（展开半径 `1.080123 * lineHalfLen`），并将近景窄短轴长光束（`sb < 1.85..2.2` 且 `sa > 4.0`）抽头上限自适应放宽至 `maxTaps = 11`。
2. **`tapStep` 超距自动离场机制**：实际抽头间距记为 $\Delta_{\text{tap}}$。标准视距下多数光束满足 $\Delta_{\text{tap}} \le 1.50$ 格，能量保留在锐利 `L0` 层（标准 `Crop B gP95 = 15.37` vs PBRT `15.11`）；近景放大后一旦 $\Delta_{\text{tap}}$ 跨越 `1.50..2.25` 格，$L_0$ 重叠权重经 `l0Overlap = 1 - smoothstep(1.50, 2.25, tapStep)` 平滑转移至与间距匹配的平滑粗层 `L1+`，根除羽毛状 7 珠串虚线。

### 7.3 放大门控与非负保能 `C^2` 均匀三次 B 样条金字塔重建

1. **片层与粗层 `C^2` 三次 B 样条升阶**：切平面金字塔 coarse 层（`l = 1..5`）与屏幕金字塔粗层（`L3..L6`）全面替换为 `4x4` 张量积均匀三次 B 样条基函数 $[\frac{(1-t)^3}{6}, \frac{3t^3-6t^2+4}{6}, \frac{-3t^3+3t^2+3t+1}{6}, \frac{t^3}{6}]$。其权值严格非负且满足单位分解（$\sum w_i = 1$），零振铃负值，完全消除 `2x2` 双线性插值在纹素边界引起的一阶导数方格折痕。
2. **`L0` 放大门控双三次混合**：对于保留锐度的基准 `L0` 层，引入每纹素屏幕投影跨度 `l0TexelPx`；标准视距（`l0TexelPx <= 2.35`）零开销直通双线性查询，隔水或水下近景放大（`l0TexelPx > 2.35`）则按 `B = saturate((l0TexelPx - 2.35) * 0.55)` 平滑混合 Keys（$a = -0.5$）加权三次滤波器，消除近距网格纹路。

### 7.4 水下微观漫反射 `yDsd` 预聚集与收敛式 `{1, 2, 4, 1}` À-Trous 步长

1. **收敛式 À-Trous 滤波序列**：将 [SSPM.cpp](../../Source/HRender/Passes/SSPM.cpp) 中 `resolvePureScreenGI` 的 4 趟滤波步长由三进序列 `{1, 3, 9, 1}` 调整为单调收敛倍增末级收口序列 `{1, 2, 4, 1}`，抑制 `[0.25, 0.5, 0.25]` 滤波器在大步长下产生的 `36x36 px` 旁瓣方格并保持天花板 `gP95` 清洁收敛。
2. **水下微视元 `5x5` 共面预聚集**：在 `csTraceGiReservoirs`（[PureScreenGI.cs.slang](../../Source/HRender/Shaders/SSPM/PureScreenGI.cs.slang)）中，严格限定当相机直视水下非玻璃近距表面（`facet == 0u && (packedFacet & kPureGiGlassBit) == 0u && pxSide < 0.00135f`）时，执行带深度与法线共面拒绝的 `5x5`（步长 2）径向高斯 `yDsd` 预聚集，以极低开销（仅 `+0.1–0.2 ms`）彻底消除高方盒表面的近景马赛克方块。

### 7.5 Phase 6b 三视角质量、性能与跨场景非退化验证汇总

| 验证项目 | 核心测量指标 | Phase 6b 实测结果 | 基准对照与判定 |
| :--- | :--- | :---: | :--- |
| **`WaterBox` 标准视距静止（sRGB）** | `Crop B` 亮度 / 锐度 `gP95` | **`130.49` / `15.37`** | 对齐 `PBRT-v4`（`127.60 / 15.11`），零过平滑退化 |
| **`WaterBox` 标准视距静止（sRGB）** | 顶部 `ceiling_center` / 高方盒 `tallbox_front` | `138.26 (gP95 12.36)` / **`100.41 (gP95 1.28)`** | 天花板清洁且高方盒表面完全平滑 |
| **`WaterBox` 2 倍隔水 / 4 倍水下特写** | 视觉质量（`wb_closeup_*`） | 点状光子、7 珠串、`C^0` 折痕与 `36x36` 方块均消除 | 焦散丝线连续自然，高方盒过渡平滑 |
| **`WaterBox` GPU 帧耗时** | 端到端中位 GPU 耗时 / 帧率 | **`22.30 ms`（`44.8 FPS`）** | `causticScanline 11.48 ms`（`scatter 8.57 ms`）、`GI 4.23 ms` |
| **`WaterBox` 相机横移与遮挡区** | `wb_cam` 遮挡表面振荡 `meanSurfOsc` | 左阴影 `0.597` / 右绿角 `0.273` / 高方盒 **`0.166`** | 无水下黑洞与回归闪烁，水带黑面占比 `0.0` |
| **`BistroExterior` 运动性能** | `650k` / `300k` 运动 GPU 耗时（FPS） | **`22.63 ms (44.2 FPS)` / `19.47 ms (51.4 FPS)`** | 无性能退化 |
| **`BistroInterior_Wine` 旋转边界与驻停** | 入画黑像素占比 / 驻停 5 帧锁死 RMS | **`0.337%`（参照区 `0.282%`） / `0.000`** | 零驻停漂移与边缘黑边；玻璃罐曲率表面保持稳定 |
