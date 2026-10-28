# SSPM 表面感知自适应版本：实现与验证边界

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

更新日期：2026-10-23。项目：`D:\Thesis\HRenderNew`，Falcor 9.0。

本轮实现一个独立的 `sspm-adaptive` 渲染模式：先修复发射与沉积中的确定问题，再以接收表面面积和光子计数构建空间自适应核，直接合成最终图像。它不创建或执行 NRD 降噪图。旧 `sspm` 模式及其着色器保留，用于同场景对照。

本文说明源码契约、使用方法与已知限制，不填写尚未实测的帧率、图像误差或加速比例。实际 GPU 验证结果应以本轮验收报告和对应 JSON、原始纹理为准。

## 1. 如何切换与对照

运行前在 `D:\Thesis\HRenderNew` 中执行下列命令。需要已经构建 Release 配置。

```powershell
# 新算法：原生随机采样、表面自适应重建、不执行 NRD。
pwsh -NoProfile -File .\tools\run-hrender.ps1 --renderer sspm-adaptive --width 1322 --height 1362 --photon-count 3000000 --seed 1792674515

# 旧算法：保留此前迁移后的 SSPM 与 NRD 显示链。
pwsh -NoProfile -File .\tools\run-hrender.ps1 --renderer sspm --sampling-mode 1 --width 1322 --height 1362 --photon-count 3000000 --seed 1792674515

# 旧算法关闭 NRD，用来观察原始空间重建输出。
pwsh -NoProfile -File .\tools\run-hrender.ps1 --renderer sspm --sampling-mode 1 --no-nrd --width 1322 --height 1362 --photon-count 3000000 --seed 1792674515
```

窗口左上角的 `Renderer` 下拉框可切换 `SSPM legacy / comparison` 与 `SSPM adaptive / no NRD`。新模式固定使用原生采样模式 0；从新模式切回旧 SSPM 时，恢复旧的重要性采样模式 1。新模式没有 NRD 开关，因为其最终显示链不依赖 NRD。

比较时固定场景、相机、分辨率、光子数量、光源、种子和显示映射。新旧算法同时改变了采样、功率归一、接收判定及重建，整张图像的差异不能全部归因于自适应核。额外运行旧 SSPM 的 `--sampling-mode 0`，可帮助拆分随机采样策略带来的差异。

## 2. 类与资源边界

新链为：

```text
VBufferPM（新模式分支）
    ├─ 原生相机路径：终点、T、rho、累计 emission、终点表面 ID/朝向
    └─ 直线接收表面 atlas：位置、可见像素面积、表面 ID/朝向
AdaptiveSSPM
    ├─ Generate：发射、传播、向 atlas 沉积入射功率
    ├─ Resolve：CAS 字节缓冲转 RGB 功率 + 真实光子数
    ├─ SurfaceEstimate：CAU/global 分别选择核半径并估计 E
    └─ Compose：几何校验后的终点查询与最终合成
finalOutput → 应用显示
```

实现文件：

- [AdaptiveSSPM.h](../../Source/HRender/Passes/AdaptiveSSPM.h)、[AdaptiveSSPM.cpp](../../Source/HRender/Passes/AdaptiveSSPM.cpp)：新 Pass 的配额、生命周期、参数、计时与资源绑定。
- [Generate.rt.slang](../../Source/HRender/Shaders/SSPMAdaptive/Generate.rt.slang)：入射功率传播与沉积。
- [Resolve.cs.slang](../../Source/HRender/Shaders/SSPMAdaptive/Resolve.cs.slang)：功率和计数输出。
- [SurfaceEstimate.cs.slang](../../Source/HRender/Shaders/SSPMAdaptive/SurfaceEstimate.cs.slang)：表面感知自适应核。
- [Compose.cs.slang](../../Source/HRender/Shaders/SSPMAdaptive/Compose.cs.slang)：终点查询与合成。
- [VBufferPM.rt.slang](../../Source/HRender/Shaders/VBufferPM/VBufferPM.rt.slang)：相机路径及接收表面 atlas。

`SSPM.h/.cpp` 与 `Shaders/SSPM/` 继续承担旧版对照。新算法没有改写旧版的发射功率、7×7 求和或 NRD 输入契约。

已按 `build/sspm-optimization/baseline/manifest.json` 只读复算 SHA256：37 个冻结文件副本均与清单一致；当前工作区中 SSPM、RTPM、PhotonAccelerationStructure、DenoiseAndShade 的 8 个 `.h/.cpp` 文件，加上 SSPM/RTPM 的 8 个着色器、`PrepareNRD.cs.slang` 和 `FinalShading.cs.slang`，合计 18 个相关文件与优化前冻结副本逐字节相同。新增能力在独立新 Pass、共享 VBuffer 的显式模式分支、应用与调度集成中实现。这里的原版对照指本轮优化前的 Falcor 9 迁移版本。

| 新资源 | 格式与含义 |
| --- | --- |
| `sspmReceiverPosition` | RGBA32F：世界位置；w 表示 atlas 接收面有效 |
| `sspmReceiverNormalArea` | RGBA32F：朝向观察侧的几何法线；w 为像素覆盖的世界表面面积 |
| `sspmReceiverSurface` | RG32Uint：全局 geometry instance index、material ID |
| `sspmTerminalNormal` | RGBA32F：相机路径终点的定向几何法线；w 表示有效 |
| `sspmTerminalSurface` | RG32Uint：终点的同一套表面 ID |
| `sspmCausticFlux` | RGBA32F：RGB 为焦散入射功率；alpha 为实际沉积光子数 |
| `sspmGlobalFlux` | RGBA32F：RGB 为全局入射功率；alpha 为实际沉积光子数 |
| `sspmIrradiance` | RGBA32F：RGB 为重建辐照度 E；alpha 为两类核半径的较大值 |

CAU/global 各有一份 16 字节/像素的底层累积缓冲：三个 float-CAS 功率分量和一个 uint 原子计数。alpha 不再存固定的 49 或滤波权重。纹理 alpha 转为 float，极端单像素计数超过 float 精确整数范围时会有计数精度限制。

## 3. 修复的确定问题

### 3.1 发射功率与真实配额归一

CPU 按活跃点光源/聚光灯和自发光三角形的功率分配发射配额。每个活跃源先获得至少一个光子，剩余预算采用最大余数法分配。一般情况下，实际配额之和等于请求预算；预算小于活跃源数时，实际配额提高至源数，并通过 `allocatedPhotons` 明确记录。

光子功率只除以其所属光源的真实配额 `N_s`，不除以填充后的二维 dispatch 大小。

对于各向同性点光源：

```text
Phi_photon = I / (N_s * p_direction) = 4*pi*I / N_s
```

聚光灯在整个 opening cone 内均匀采样方向，使用正确方向 PDF，再乘 Falcor 的角度 `smoothstep` 衰减。自发光三角形在面积上均匀采样、在正面半球做余弦采样，功率为 `Le * pi * area / N_s`。当前聚光灯的 CPU 配额权重沿用 `PointLight::getPower()` 的球面功率估计，方向采样仍有正确 PDF；这影响采样效率，不改变单个源的功率归一公式。

### 3.2 先沉积到达的功率，再决定后续传播

在存在漫反射分量的接收面处，先记录到达该点的 `Phi_in`，之后才采样后续 BSDF、更新路径功率并执行轮盘赌。后续 BSDF 采样失败、光路到达最大长度或吸收终止，不会撤销已经到达接收面的照明。

相机路径和光子路径均使用原生随机 lobe 选择。光子路径不再使用旧的固定分支选择值。对 StandardMaterial 的非漫反射透射，移除 Falcor 原生 radiance 权重中的 `eta²`，转换为光子功率所需的 importance 约定。

### 3.3 不再引入经验功率倍数或额外接收余弦

沉积保存入射功率，不乘旧的 `100`，不再次乘 `abs(dot(wi, N))`。光子落点在接收表面的密度已经包含几何投影的影响，重建时用世界表面面积归一：

```text
E = sum(Phi_in) / accepted_surface_area
```

新模式因此不再继承旧的全局半径、`0.05` 或二次反照率乘法等经验合成常数。新旧亮度不相同本身不能证明任一版本更正确，需由解析场景和高预算参考确认。

### 3.4 相机吞吐与发光只计入一次

新模式的 `gEmissive` 保存整条相机路径上累计的 `sum(T_i * Le_i)`，包括终点发光。终点不命中 atlas 或没有有效终点时，也保留已累计的发光。

```text
L_pixel = sum(T_i * Le_i) + T_terminal * rho_terminal/pi * E_terminal
```

这里的 `rho` 仅在终点合成时乘一次。发光项已带对应的路径吞吐，不再乘终点的 `T`。

### 3.5 表面正反侧隔离与缓存失效

沉积、atlas 和终点均使用朝向各自入射/观察侧的几何法线。两侧法线相反，不能仅因实例、材质、位置和原始面法线相同，就把背面入射功率混入正面照明。

几何、材质、场景节点、相机与分辨率变化需要让 atlas 和光子功率/核结果同时失效。仅光源变化需要重生成光子和核；静止场景允许复用结果。Falcor 的 `CameraPropertiesChanged` 还会聚合 History/Jitter 等状态，不能简单把该聚合标记视为每次都要重算；真实光学变化由资源管理器独立处理。

## 4. 接收表面 atlas 与几何门限

atlas 沿相机直线射线，跳过没有漫反射接收分量的表面，记录首个可用接收面；它与折射/镜面相机路径的实际终点分开保存。

像素面积通过中心接收面的平面与四条像素角点射线求交计算。四个角点还需实际追踪验证：都命中相同实例和材质，法线接近且与中心共面，才接受该像素面积。部分覆盖像素和不满足局部平面条件的像素无有效 atlas 面积。

光子投影到 atlas 后需要同表面 ID、同接收侧和局部平面距离检查。终点合成在四个双线性 tap 上先执行同一类几何检查，然后重新归一有效 tap 权重。它不会先对不相干表面做双线性插值。

v5 对直接命中的漫反射终点采用原像素坐标查询：当 `gPathInfo.x == 1` 时，终点已处于该 pinhole 像素，无需重新投影再恢复像素中心。折射或镜面链后的终点仍按世界位置投影，并在四个候选 tap 上执行几何检查。

有效 tap 的总权重必须大于 `max(1e-4, 16*FLT_EPSILON*max(width,height))` 才执行重新归一，否则照明查询返回零。这里 `FLT_EPSILON=1.1920928955078125e-7`；例如 1322×1362 时门限约为 0.002598。固定 `1e-4` 曾不足以覆盖高分辨率投影的数值误差，因此门限加入分辨率缩放。投影落在像素中心或无效 atlas 边界时，FMA 与分步浮点计算可能相差几个 ulp；如果只剩数值误差形成的极小有效 tap，直接除以其极小权重会把一个边界残片放大成完整照明贡献。该规则避免放大边界残片，不修改发光项，也不把几何失配视为有效照明。

切向距离没有使用 `sqrt(pixelArea)` 的固定倍数作门限：斜视时像素足迹可能非常狭长，面积的平方根并不能代表足迹长边，这类额外门限会误删合法样本。

## 5. CAU/global 分离的自适应核

若到达接收面前只有非漫反射采样事件，且至少经过一次这种事件，计入 CAU；其余接收事件计入 global。这里的分类依赖实际采样 lobe，包含有光泽反射路径，并非只识别理想 delta 焦散。

对 atlas 中心 `p`，从半径 0 到 `maxRadius` 逐环遍历方形像素邻域。邻居 `q` 的接受条件为：

```text
valid(q) && sameInstanceMaterial(p,q)
dot(Np,Nq) >= normalThreshold
abs(dot(Np, Xq-Xp)) <= max(1e-6, planeTolerance*sqrt(area_p))
```

只对有效且通过门限的像素累积功率、光子计数和表面面积。CAU/global 各自选择不小于 `minRadius`、首次达到目标光子计数的半径；达到最大半径仍不足时使用已有支持域：

```text
r_c = first r with r >= minRadius and count_c(r) >= targetPhotons
r_g = first r with r >= minRadius and count_g(r) >= targetPhotons
未达到目标的分支使用 maxRadius

E_c = sum(Phi_c within accepted support at r_c) / sum(area at r_c)
E_g = sum(Phi_g within accepted support at r_g) / sum(area at r_g)
E   = E_c + E_g
```

这是按光子数调整支持域的空间密度估计，当前使用硬边方形支持域。它没有把两类功率先相加后强迫共用一个半径；高密度焦散可选较小半径，稀疏 global 可继续扩大。它也不保证每个像素都达到目标数。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `photonCount` / `--photon-count` | 3,000,000 | 发射预算；实际配额另行报告 |
| `maxBounces` | 10 | 光子路径的最大表面交互数 |
| `minRadius` / `--kernel-min-radius` | 1 | 最小屏幕核半径，允许设为 0 |
| `maxRadius` / `--kernel-max-radius` | 7 | 最大屏幕核半径，硬上限为 7 |
| `targetPhotons` / `--kernel-target-photons` | 24 | CAU/global 各分支的目标计数 |
| `normalThreshold` / `--kernel-normal-threshold` | 0.9 | 定向几何法线余弦门限 |
| `planeTolerance` / `--kernel-plane-tolerance` | 0.25 | 相对中心 `sqrt(pixelArea)` 的平面距离系数 |
| `regenerateEveryFrame` / `--regenerate-every-frame` | false | 每帧生成新光子批次并重建核 |

增大目标数/半径可降低空间噪声，但会模糊照明细节，且提高重建成本。放宽法线或平面门限可能跨接不该共享照明的面片。默认参数是可审查的起点，画质最佳值需要按场景测量。

## 6. 静态缓存、FPS 与性能测试

静止场景且未要求逐帧重生成时，缓存 atlas、光子功率和重建辐照度。后续仍执行相机路径与最终合成；缓存不等于整帧无渲染工作，也不是把历史图像做时域平均。

UI 增加 `FPS: ... | Frame: ... ms`，取自 Falcor 的平均帧时长。该值反映交互帧循环，包含 CPU、呈现/垂直同步和窗口等影响，不能直接当作某个 GPU Pass 的耗时。

`--profile-gpu` 开启用于验收的同步 GPU 时间戳记录：各 Pass 完成后统一提交并等待，报告每帧分 Pass 和总管线 GPU 毫秒。默认交互模式不为这项统计强制逐帧同步。AdaptiveSSPM 自己的 `lastExecutedStageGpuMs` 只表示各阶段最近一次执行的计时；当核已缓存时，该字段不是当前帧重新执行核的耗时。

v5 将全局诊断计数器的同索引事件按 wave 聚合：先检查 `WaveActiveAllEqual(index)`，再在当前活跃 lanes 中计数，由首个活跃 lane 原子增加该数量；索引不一致时回退为逐 lane 加一。CAU/global 的事件索引用显式分支区分。聚合只涉及整数统计，不对光子 RGB 功率、每 bin 光子计数或随机数流进行归约。v4/v5 的定向原始数据比较已显示整数统计和 bin 计数一致，E 的最大差异约为正常 CAS 浮点顺序差异量级；这些是正确性证据，不能替代提速实测。

最初采样受后台游戏 GPU 负载影响，失效数据和 原始原因（历史归档：`gpu-benchmark-invalid-background-load.json`，未随源码分发） 保留。用户退出游戏后，已完成同一 v5 EXE 的串行复测，并以反序、延长预热的独立运行处理首轮漂移。受控计时检查通过；新版静态缓存开销较低，但原分辨率/3M 移动时管线中位 13.06 ms，旧版加 NRD 为 9.31 ms，主要成本在光子追踪和沉积。该结果不证明真实交互 FPS 或等画质提速。样本、剩余时钟漂移、低屏幕覆盖及计时范围见 [验收记录](SSPM-Adaptive-Acceptance.md) 和 gpu-benchmark-validity.json（历史归档：`gpu-benchmark-validity.json`，未随源码分发）。

示例：

```powershell
pwsh -NoProfile -File .\tools\run-hrender.ps1 --renderer sspm-adaptive --headless --frames 64 --width 960 --height 540 --photon-count 200000 --seed 1337 --profile-gpu --benchmark-warmup 8 --report D:\Thesis\HRenderNew\build\adaptive-static-profile.json
```

`--benchmark-warmup` 记录分析应排除的预热帧数；保留原始逐帧数据，分析时实际剔除这些帧。应分别测量以下情况，并保留 P50/P95 等分位数：

1. 静态缓存：预热后基本不重生成，适合静止场景交互成本。
2. 静态逐帧重生成：加 `--regenerate-every-frame`，包括持续发射、CAS、核重建。
3. 相机连续运动：加 `--camera-step-x 0.001`，观察 atlas、生成与核同时更新的成本。

旧 SSPM 的对应测试必须使用相同光子预算、分辨率和更新方式。不得用新版本缓存帧对比旧版本的重生成帧，或把同步 GPU benchmark 的 FPS 当成正常交互 FPS。首次着色器编译、场景载入和第一次建图应单独列出。

## 7. 必须保留的验证边界

- **Lambert 终点近似。** 最终用 `rho/pi` 乘重建 E，尚未保存方向分布并计算完整 Disney/Frostbite/任意材质 BSDF。镜面相机链后的可见漫反射照明是目标，不能宣称任意 BRDF 的物理一致解。
- **单层屏幕 atlas。** 终点落在屏外、被其他漫反射接收面挡住、atlas 面积无效或几何匹配失败时，空间照明查询返回零，保留累计发光。尚无世界空间缓存或屏外回退。
- **保守面积与边缘覆盖。** 四角一致性检查主动排除部分覆盖、细小几何及不满足局部平面要求的像素；可能出现边缘缺失或窄物体照明不足。曲面和高曲率网格需专门验收。
- **暂无时域重建。** 静态缓存只复用同一份估计；它不增加有效独立样本数。运动、移动光源、动态焦散或逐帧随机批次仍可能出现噪声、闪烁，不能宣称已达到 NRD 的时域稳定性。
- **Jitter 尚未支持。** 当前 atlas、相机射线和终点查询按无 jitter 的投影关系设计；受控 benchmark 必须保持 no-jitter。开启相机 jitter 后的投影一致性和缓存失效尚未验收，不能把这种配置的结果当成已支持行为。
- **空间核有偏差。** 有限半径、硬边支持域、按样本计数选择半径以及可见性门限都会引入近似，不能仅凭正确的功率单位宣称整个估计无偏。
- **材质与光源范围。** 发射覆盖点光源/聚光灯和单面自发光三角形；没有新增环境光、方向光或解析面积光发射。StandardMaterial 的镜面透射 `eta²` 已处理；其他材质的透射约定、复杂介质、体积散射以及完整的 shading-normal adjoint 修正尚未扩展。
- **尺度和精度。** 当前光源起点偏移和射线最远距离仍有固定世界尺度参数；极小/极大场景需重新评估。CAS 浮点加法的并行顺序也会引入正常的末位差异。
- **吞吐上限需实测。** 取消 NRD 不保证重生成帧更快。光子追踪和热点 CAS，以及最坏 15×15 邻域重建可能成为瓶颈；静态缓存收益与动态更新成本必须分开报告。

画质验收除新旧截图外，应包含解析点光源 Lambert 接收面、预算/分辨率变化、背照薄墙、相邻材质/法线边界、发光相机链以及运动场景。解析或高预算参考用于判断误差，旧版仅作为历史外观对照。
