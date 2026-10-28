# SSPM 实时屏幕空间光子映射审查与优化方案

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

2026-10-22。目标是保留实时屏幕空间光子映射的结构，在有限光子预算下提高焦散细节、边界质量和动态稳定性，并形成不依赖 NRD 的正式显示管线。

建议主线是：**先让预算、能量和合成行为可控，再将固定 7×7 求和改为表面感知的照明估计，最后在接收表面的屏幕缓存中实现自己的时间累积与空间重建。** 当前 SSPM 已能生成有效焦散，CAS 原子累加和越界保护也值得保留；继续增大光子数或调 NRD 参数，无法解决跨表面混合、固定核的尺度依赖和缺少独立时间样本的问题。

这里的“不依赖 NRD”指最终画面由 SSPM 自身完成照明重建。仍可采用自定义时空滤波；完全不做重建、同时追求很低预算和低噪声，是更困难的目标。本轮只审查、推导和整理方案，未修改渲染实现。

## 优先实施的改进

| 顺序 | 改进 | 对实时画质的作用 | 验证重点 |
| --- | --- | --- | --- |
| 1 | 修正解析灯按 padded dispatch 归一化，沉积与后续 BSDF 采样解耦 | 降低预算时亮度稳定，减少不必要的光子丢失 | 发射功率随预算保持一致，当前命中不依赖下一跳是否采样成功 |
| 2 | 统一实际 finalOutput 的 throughput、emission 和估计量参数 | 玻璃衰减、材质和显示分支含义正确 | 有色透射、可见发光、诊断输出与正式输出一致 |
| 3 | 建立专用 receiver atlas，采用几何约束和面积归一的自适应核 | 减少漏光、保留高频焦散，降低分辨率与视角造成的亮度变化 | 薄墙、折角、分辨率和相机距离扫描 |
| 4 | caustic/global 分开存储和重建，使用有统计意义的独立光子批次 | 焦散少模糊，低频间接照明更稳定 | 同 GPU 时间下的细节、噪声与动态滞后 |
| 5 | 在 receiver atlas 中实现时间累积、亮度矩和小规模 à-trous 滤波 | 形成可控的 NRD 独立路径，避免材质纹理被当作噪声滤掉 | 时间历史有效性、动态水面、遮挡显露、材质边界 |
| 6 | 按 GPU 计时结果优化计数、CAS、核读取和重复工作 | 将省出的时间用于有效光子和更好的重建 | 移动帧与静止帧分别测 P50/P95，不把启动时间当帧耗时 |

最值得研究的组合是 **接收表面照明缓存、面积归一的各向异性屏幕核、caustic/global 分开的时间策略**。它仍以屏幕存储和查询为核心，不要求先改成离线世界空间 photon mapper。

## 当前版本和实际计算链

审查对象为 D:\Thesis\HRenderNew 的当前未提交实现，基础 Falcor 9.0 commit 为 759aad033ff610fb0d82c74f7e0a508d0096d5f2。当前 Release 程序 SHA256 为 d29095e46445ee5728774bd3b596be99e1c06035161fc76feb0e1cab6b098000。源码文件、行数和 SHA256 记录于同目录 sspm-review-evidence.json（历史归档：`sspm-review-evidence.json`，未随源码分发），不能仅凭基础 commit 复原这些新增文件。

```mermaid
flowchart LR
    A[光源分配与方向采样] --> B[TraceRay 传播光子]
    B --> C[投影与 NDC 深度匹配]
    C --> D[RGB CAS 累加屏幕通量]
    D --> E[ResolveFlux]
    E --> F[固定 7乘7 求和]
    F --> G[终止点重投影和双线性采样]
    G --> H[NRD 或半精度 bypass]
    H --> I[反照率乘通量乘固定权重]
    G --> J[gPhotonImage 诊断合成]
    J --> K[可选 bilateral 诊断纹理]
```

主调用链为 SSPM.cpp:281（历史归档：`SSPM.cpp:281`，未随源码分发） 的 execute，依次进入 generatePhotons、splatPhotons、postProcess，再由 DenoiseAndShade.cpp:45（历史归档：`DenoiseAndShade.cpp:45`，未随源码分发） 执行降噪或 bypass 和最终合成。SSPM 不依赖 Photon AS。

记光子到达当前顶点之前的权重为 Φ，直接投影到 receiver 屏幕像素 u，保存概率 q 对 global 为 0.3、caustic 为 1。当前近似可写成：

~~~text
F[u] = Σ accepted photons (100 × Φ × abs(dot(incomingDirection, faceNormal)) / q)
S[u] = validPrimaryTerminal[u] × Σ 7×7 neighbors F[v]
G[p] = bilinear(S, project(eyePathTerminal[p]))
L[p] = valid[p] × filteredAlbedo[p] × filteredFlux[p] × 0.05/(π² × 0.08²)
~~~

accepted 还隐含后续 BSDF 采样有效、所选 lobe 被视为 diffuse、类别开关、屏内和深度接受等条件。Φ 在发射和传播时已经包含采样权重；以上不是统一物理单位下的标准辐照度公式。

关闭 NRD 仍会将 albedo/flux 拷贝到 RGBA16Float filtered 纹理，再执行相同最终公式。gPhotonImage 则使用 globalRadius=0.09，并乘 gThp、加 gEmissive；它与正式 finalOutput 不是同一合成结果，不能互换作为算法基线。

## 源码发现及其画质影响

### 低预算会改变解析灯的能量

SSPM.cpp:177（历史归档：`SSPM.cpp:177`，未随源码分发） 按真实配额给每个解析灯分配光子，187 行设置 allocated×灯数/analyticCount；Generate.rt.slang:203（历史归档：`Generate.rt.slang:203`，未随源码分发） 又除以完整 dispatch 数。padding 线程不发射，因此单灯总权重额外乘 allocated/dispatched。

单点灯、无 emissive，直接按当前分配公式计算：

| 有效发射光子 | dispatch 线程 | 解析灯总能量系数 |
| ---: | ---: | ---: |
| 16,384 | 32,768 | 0.500000 |
| 65,536 | 81,920 | 0.800000 |
| 200,000 | 212,992 | 0.939002 |
| 3,000,000 | 3,014,656 | 0.995138 |

这些是源码代数结果，不是新增 GPU 测量。它尤其影响实时优化：把 3M 降到 65k，并非仅增加噪声，还引入约 20% 的发射能量衰减。emissive 使用逐三角形真实计数归一化，没有同一个 padding 分母，混合光源比例也会被影响。

建议按每灯真实发射数 n 和方向 PDF 计算 Φ=I/(n×pω)。采用随机选灯时，则把选灯 PDF 一并纳入权重。先验证发射总功率，再比较画面，避免把亮度变化误当作核或降噪的效果。

解析灯预算归一化与跨表面核的示意（历史归档：`sspm-review-findings.png`，未随源码分发）

左图是上述代数计算；右图是一维合成例子，展示 7×7 核的一条切片如何跨越两个表面。它不是水箱 GPU 漏光测量，也不表示改进后的实际画质。

### 当前到达光子与下一跳采样耦合

Generate.rt.slang:103（历史归档：`Generate.rt.slang:103`，未随源码分发） 先采样当前顶点的下一跳，失败时终止；114 行根据下一跳选中的 lobe 判断 diffuse。rayGen 在 214 行保存入射 Φ，TraceRay 后若 terminated 就直接退出，之后才考虑沉积。

结果是：一个已经到达有效接收面的光子，可能因为未来方向采样失败而不贡献当前入射通量；混合材质的当前沉积也取决于随机选中的后续分支。建议将 payload 拆为 hitValid、receiverProperties 和 continuationValid：**先按接收面定义处理当前入射通量，再决定是否继续路径**。不要用反复重采直到成功的方式修补，这会引入新的条件分布。

默认 LegacySampling.slang:18（历史归档：`LegacySampling.slang:18`，未随源码分发） 将 dielectric selector 固定为 0.1、混合 lobe selector 固定为 0.2，选中的分量仍按随机分支概率除权重。这是明确的有偏旧研究策略，会遗漏分支，并在参数越过阈值时突变。建议保留 mode 1 为兼容对照；实时质量路线使用随机分支和匹配 PDF，mode 0 可作为起点，但仅切 mode 0 不能修复整个 SSPM 估计量。

global 保存概率 0.3 已有除 q 补偿，RR 也有存活概率补偿，这两项不应列为漏权重错误。global thinning 发生在 TraceRay 之后，减少的是沉积工作，不会直接省掉 70% 光线追踪成本。

### 正式合成遗漏已有的路径数据

VBuffer 在 VBufferPM.rt.slang:70（历史归档：`VBufferPM.rt.slang:70`，未随源码分发） 写出相机路径 throughput，在 71 行写终止面 emission。但正式 FinalShading.cs.slang:19（历史归档：`FinalShading.cs.slang:19`，未随源码分发） 只乘 albedo、flux 和固定系数，没有读取这两项。它们仅出现在 PostProcess.cs.slang:29（历史归档：`PostProcess.cs.slang:29`，未随源码分发） 的诊断输出中。

建议让正式合成和诊断共享同一函数及参数，明确：

~~~text
Lcamera = accumulatedCameraPathEmission
        + Tcamera × (terminalEmission + terminalReflectedLighting)
terminalReflectedLighting = terminalAlbedo / π × estimatedIrradiance   // Lambert 接收面
~~~

路径 emission 若已预乘 T，不能再重复乘；没有终止接收面时也不能把沿途 emission 随 terminal mask 一起清零。粗糙高光/金属需要另外定义接收 BSDF，不能始终用 diffuse albedo 代表全部材质响应。

现有水箱捕获中，122,350 个有效终止面的 gThp RGB 全部等于 1，因而这个测试会掩盖 throughput 缺项；不能用它解释先前约 0.7% 的旧新能量差，也不能由该场景正常推出有色玻璃正确。

### 固定核缺少表面和面积约束

Splat.cs.slang:13（历史归档：`Splat.cs.slang:13`，未随源码分发） 对 49 个像素直接求和，没有邻居法线、位置、surface ID 或面积约束；PostProcess.cs.slang:23（历史归档：`PostProcess.cs.slang:23`，未随源码分发） 再做无几何约束的双线性采样，可能再次跨边界混合。

它会在薄墙、折角、前后层相邻投影时传播通量。单纯将 box 换成 Gaussian，或把核变大，只会改变这种污染的范围。应先建立几何一致性判据，再研究核形状。

固定 7 像素核的世界面积会随分辨率、相机距离和表面朝向改变，而最终权重仍固定为 0.08 半径。平滑均匀平面、相同 FOV 和预算下，每边分辨率翻倍，每像素对应面积约变为四分之一，固定核采到的期望通量也会相应变化；复杂图像不能据此断言处处严格变为四分之一。除以 49 只能把和变成屏幕平均，不能补齐世界面积。

globalRadius=0.09 仅进入诊断合成，causticRadius=0.01 没参与 SSPM 实际核；caustic/global 混在同一 RGB 缓存里，共用 7×7。建议将它们拆开，以不同带宽和时间历史重建，核参数也应真正控制其支持域。

额外的 abs(dot(incoming,faceN)) 也需随单位一起重审。若 Φ 表示 photon power，单位面积命中密度已包含接收余弦，再乘一次会产生额外角度衰减。应在统一面积估计量后用斜面实验判定，而不是删除余弦后用新常数调亮度。标准 photon density estimate 与渐进统计可参见 [PBRT 的 SPPM 推导](https://pbr-book.org/3ed-2018/Light_Transport_III_Bidirectional_Methods/Stochastic_Progressive_Photon_Mapping)。

### 两种屏幕坐标域需要分清

VBufferPM.rt.slang:207（历史归档：`VBufferPM.rt.slang:207`，未随源码分发） 的主路径可经镜面/折射才到达终止面；215 行另追一条直线相机射线，得到首个粗糙 receiver 的 gDiffuseDepth。光子投影落在后者的坐标域，Splat 却用主路径 gPosW 是否有效作 mask。

某个 atlas 像素有合法直线 receiver，不代表同坐标的折射主路径也有合法终止面，反之亦然。建议专门建立 receiver atlas，存其有效标记、位置、法线、线性深度、稳定 surface ID；在该域沉积和滤波，再用主路径终止点查询。

当前深度条件仅是 Generate.rt.slang:238（历史归档：`Generate.rt.slang:238`，未随源码分发） 的 NDC z 差不超过 1e-4。普通透视投影下，世界深度容差近似随 z² 增长；near=0.1 时，z=1、10、100 对应的厚度量级约为 0.001、0.1、10。应改为线性深度或切平面距离，并结合像素 footprint、法线和 surface ID。

surface ID 建议至少分实例和材质，另用 normal/plane distance 限制同一复杂网格上的不连续面。严格只允许同一个 triangle 会阻断跨三角形的光滑表面，不能机械套用。

屏外或被其他粗糙面遮住、但经镜面/折射可见的 receiver，仍可能完全不在单层 atlas 中。这是屏幕空间覆盖限制，滤波不能恢复缺失信息。可按需要选择小幅 overscan、多层 receiver 或有限 fallback；不应把所有黑色缺失区域都当噪声平均掉。

### 当前 NRD 输入并不匹配信号的真实含义

diffuse 输入实际为 albedo+viewZ；specular 输入为 photon flux，alpha 是邻域 alpha 之和，内区常为 49。NRD 3.1 本地接口（历史归档：`NRD.hlsli:17`，未随源码分发） 对 radiance、primary viewZ 和路径 hit distance 有明确约定，49 不是有效 hit distance。RELAX 还会用它控制预滤波半径和虚拟重投影，不能把它当无害占位值。

将 albedo 当照明分别降噪后再相乘，也可能损失材质纹理和边界。NRD 独立路线应将确定性 albedo 留到照明重建后逐像素重调制。自定义滤波需要的是照明、计数、方差和置信度，不必伪造 diffuse/specular hit-distance 通道。

当前静止帧默认只生成一批光子，见 SSPM.cpp:294（历史归档：`SSPM.cpp:294`，未随源码分发）。32 帧 NRD 是反复处理同一批误差，不是 32×3M 光子的渐进积分。regenerateEveryFrame 也只会清空后替换，并没有 PPM/SPPM 的累计统计和半径更新规则。

既有 P5 试验中，相机移动后的暖/冷历史 receiver nRMSE 从 12.62% 降到 2.29%，说明历史行为受到验证，不能推出物理收敛或完全无残影。terminal-point motion 在折射路径下仍不是精确 appearance motion。

### Bilateral 还不是正式降噪分支

SSPM.cpp:268（历史归档：`SSPM.cpp:268`，未随源码分发） 的 bilateral 只写 gFilteredImage；正式 DenoiseAndShade 不读取它。因此切换该 checkbox 不会改变默认 finalOutput，需选择诊断纹理才看得到。

即使接入当前 bilateral，它也只用颜色差和像素距离，没有法线、深度、身份约束，也缺少时间统计。它可用作轻量空间基线，但不能仅靠接线就视作 NRD 的等价替代。

## 不依赖 NRD 的推荐管线

### 在接收表面的照明域重建

推荐先在 receiver atlas 中重建不含材质颜色的 irradiance，再查询并乘相机路径 T 和终止面 albedo。这样材质纹理不进入随机照明滤波，时间对应也尽量落在真实接收几何上。

```mermaid
flowchart TD
    A[直线 receiver 几何 atlas] --> C[屏幕沉积与表面验证]
    B[正确归一的光子与独立采样批次] --> C
    C --> D[分开的 caustic 与 global 通量和统计]
    D --> E[面积归一的几何感知自适应核]
    E --> F[接收表面重投影和历史拒绝]
    F --> G[时间累积与亮度矩]
    G --> H[少量方差引导 à trous 迭代]
    H --> I[终止面查询及边界感知插值]
    I --> J[原始 albedo 与 T 和 emission 合成]
    J --> K[显示映射]
```

这是新设计建议，并非现代码已经实现。其基本时空重建思路可借鉴 [SVGF 原论文](https://research.nvidia.com/labs/rtr/publication/schied2017spatiotemporal/)；**在 receiver atlas 中组织该流程，以及下面的 caustic/global 策略，是针对本项目的设计**，不代表原论文已验证了 SSPM 场景。

### 需要的真实资源

| 资源 | 含义 | 用途 |
| --- | --- | --- |
| receiver position、normal、linear Z、surface ID、valid | 直线接收表面的几何 | 沉积验证、核约束、重投影、边界插值 |
| causticFlux、globalFlux | 已按发射 PDF/配额补偿的入射 photon power | 独立的尺度、时间策略和预算 |
| photonCount、sumWeightSquared、coverage | 真实贡献计数、权重离散程度和数据覆盖 | 置信度及核带宽，不再用 alpha=49 代替统计 |
| irradiance、historyIrradiance | 已完成面积估计的照明 | 时间累积和最终查询 |
| luminanceMoments、historyLength、confidence | 时间变化与历史有效性 | 自适应空间滤波和动态响应 |
| eye throughput、albedo、path emission | 相机路径与材质 | 在最终合成时使用，不与 irradiance 混为同一信号 |

有几何但暂时没有光子、确实没有照明、屏外未覆盖，是不同状态。coverage 和 valid 应分开；不能将“黑色”统一解释为可用旧历史填充的噪声。

### 空间核按几何和面积工作

第一版不必立即实现复杂 EWA。可以先使用受 normal、plane distance 和 surface ID 约束的 3×3/5×5 核，明确同一世界 footprint，再逐步升级为各向异性投影椭圆。

这里的新 F 必须先成为正确归一的 photon power bin：包含选灯、位置/方向 PDF、真实发射配额和保存概率补偿，并重新推导或移除当前研究尺度与额外接收余弦。不能直接把仍乘 100×abs(cos)、使用旧固定分支权重的 gPhotonRadiance 除以面积，就称为 irradiance。

若 F[v] 是第 v 个有效 receiver bin 的上述 photon power，A[v] 是与沉积接受的 receiver 覆盖一致的曲面面积，k(u,v) 是屏幕核权重，一个局部常照明近似下可测试的估计量是：

~~~text
Ehat[u] = sum(valid same-surface v, k(u,v) × F[v])
        / sum(valid same-surface v, k(u,v) × A[v])
~~~

这只是所建议的屏幕估计形式，需验证其离散化和适用条件。分母应包含核内所有有效接收面积，包括没有光子的 bin；只除有光子 bin 数会把低密度区域估亮。

面积可由接收面局部切平面与像素射线 footprint 计算，也可用局部 solid angle 近似 dA≈distance²×dω/abs(n·view)。轮廓、断边、小三角形处必须估计或裁剪 partial coverage，不能把像素中心切平面的完整 footprint 都当成实际受光表面，否则分母偏大会使边界变暗。面积无法可靠估计时应标记低置信度，不宣称完成正确面积归一；掠射时也不能无界放大 footprint。核在断边处截断时应使用相同支持域的面积，而非随意把剩余样本放大到原 49 个权重。

自适应带宽由有效光子数和统计误差控制：高密度处用小核保焦散，低密度处扩大到受限支持域；caustic 和 global 独立选择尺度。先采用有限候选半径并量化细节损失，避免低采样区无限扩散。光子导数或 ray differentials 可进一步预测各向异性 footprint，属于后续研究，不能简单等同于换 Gaussian。

### 时间累积需要新样本与可靠历史

在低预算动态模式中，定期或逐帧引入独立光子批次，并把 sampleEpoch 与 history reset 分开管理；相机刷新导致历史失效，不应无意反复使用完全相同的第一批随机序列。

几何重投影接受应检查 surface ID、前帧位置/线性深度、法线、屏内范围和有效性。通过后可对已经按当批预算归一的 irradiance 做有界 EMA，并维护亮度一阶/二阶矩；不能把变化预算下的 raw flux 不加处理地相加，再只除帧数。核、PDF、面积或场景改变时，历史也必须重置或按明确定义转换。

“同一个 receiver”不等于“照明未改变”。动态水面、移动玻璃、灯光会让接收面几何不动而焦散移动。建议 caustic 使用较短、有响应性的历史，global 使用较长历史；记录照明变化的 reactive mask，必要时按折射物/光源变更使相关焦散历史失效。亮度差、方差和路径 epoch 可共同提供置信度，不能仅靠几何 motion。

将滤波放到 receiver atlas，可减少对折射图像精确 appearance motion 的依赖；主路径仍需用当前终止点查询新照明。它没有自动解决屏外覆盖、动态受光或历史遮挡，需要上述拒绝策略。

### 小规模自定义空间重建

时间累积后，先试少量 5×5 à-trous 迭代，步长 1、2、4 作为扫描起点。权重结合几何一致性和以亮度方差归一的差异；历史短、置信度低的像素适当加强空间重建，已稳定的高频焦散少滤。

不要把此处的初值当作已验证参数。亮度突变既可能是噪声，也可能是真实焦散，不能仅凭颜色差决定保留或抹除。使用独立样本统计、分开的 caustic/global 和真实场景变化信息，比盲目增加迭代更重要。

原始 albedo 在照明重建之后重调制；主路径 T 和 emission 也在明确的最终位置合成。这样可检查“照明滤掉多少”“材质保留多少”“路径衰减是否正确”，而不再依赖含糊的 RadianceHitDist 通道名称。

## 其他可选方向的取舍

| 方向 | 收益 | 成本或限制 | 建议 |
| --- | --- | --- | --- |
| 只做 geometry-aware spatial filter，不用历史 | 无时间拖影，代码最少 | 同预算下可能仍噪或较模糊 | 第一条 NRD 独立可运行基线 |
| receiver atlas 时间重建 | 低预算时更稳定，材质和照明分离 | 动态焦散、disocclusion 仍需可靠拒绝 | 推荐主线 |
| caustic/global 独立核与历史 | 高频焦散保真，低频 GI 可更强平滑 | 多缓存和多个统计通道 | 尽早与新资源契约一起实现 |
| 功率与可见性引导发射 | 同样光子数有更多有效贡献 | 必须记录实际 proposal PDF 并保留探索支持 | 单位与估计量稳定后开展 |
| 半分辨率照明 atlas，加几何感知上采样 | 减少存储和重建开销 | 窄焦散、细小遮挡可能直接丢失 | 与全分辨率同世界 footprint 比较后决定 |
| 缓存 world-space photon hits，再按当前相机投影 | 相机移动时不必全部重追路径，仍用屏幕 gather | 增加记录内存、容量管理及场景失效策略 | 相机移动生成开销占主导时再做 |
| photon differentials 或 footprint splatting | 跟踪聚焦形态，可能改善焦散重建 | 折射链传播和滤波偏差更复杂 | 作为后续研究项 |

world hit 缓存不是要求用 kd-tree/AS 查询替代 SSPM：可以仅保存位置、通量、法线/方向和类别，再投影到当前 receiver atlas。以约 230 万条 hit、每条 32–48 bytes 估算，仅记录约需 74–110 MB，尚不含额外索引和历史；这是设计估算，记录数也取决于采集规则。几何/灯光变化要刷新相应记录，容量溢出必须显式处理。

引导发射不能只追上帧亮的区域。可采用有完整支持的基础分布与引导分布混合，按实际混合 PDF 赋权；保留一部分探索样本以发现新显露区域。初期先做功率加权分灯和分层/低差异采样，通常比直接引入复杂重采样系统更容易定位收益。

## 实时性能应如何优化

先分别给 Generate、Resolve、Splat、Post、时间重建、空间重建和现 NRD 加 GPU timestamp。相机移动和静止复用帧分开报告 P50/P95；shader 编译、readback、PNG 导出不计入稳态 GPU 帧时间。如果以 60 FPS 为目标，总预算是 16.7 ms，但当前证据没有给出 SSPM 已达到该帧率的结论。

现有 3M 水箱捕获可推导出的工作量是：

- screenDeposits=2,145,044，至少 6,435,132 次成功的逐通道 CAS，重试次数未知。
- 8 个全局诊断计数器合计触发约 9,900,715 次 atomic add。计数本身应可禁用或 wave 聚合，以免 profiling 被诊断成本主导。
- 1,800,564 个像素中仅 122,350 个终止面有效，约 6.8%。49 个 float4 邻域读取对应约 95.9 MB/帧逻辑数据；全屏有效才约为 1.41 GB/帧。纹理缓存会改变真实 DRAM 流量，这些数字不能证明 gather 已是实际瓶颈。

建议按以下顺序验证：

1. **降低诊断扰动。** 对比 counters 开/关的 Generate 时间，再记录 CAS retry 分布。只有热点明显时，才试 wave 内同像素合并或 tile/bin reduction。
2. **减少不必要的重算。** 静止且所有相关输入一致时复用 Splat/Post；若引入每帧独立样本，则仅缓存不随采样变化的几何/权重，不能继续冻结照明。当前相机移动触发全量 TraceRay，可用前述 hit 缓存分离发射和投影。
3. **优化邻域读取。** 原 box 核可用 shared-memory tile，或两次 7-tap 将 49tap 改为 14tap；中间水平 pass 不能提前应用主输出 mask。几何感知核通常不再严格可分离，更适合带 halo 的共享内存 tile。低有效覆盖时还应先筛 active tiles。
4. **再调采样预算。** 扫描每帧 64k、128k、256k、512k、1M 等预算，对比相同 GPU ms 的误差与动态响应。先修 padding 归一，否则这组实验会混入亮度变化。
5. **谨慎使用低精度。** 不依赖 NRD 的 reference 路径先保留 float32 以审计估计量，再根据 HDR 范围和误差决定是否使用 FP16、打包法线或压缩历史。不能默认 D3D12 原生 float atomic 在目标硬件/编译路径均可用。

## 分阶段实施与验收

| 阶段 | 具体交付 | 完成条件 |
| --- | --- | --- |
| A 稳定估计和测量 | 分段 GPU 计时、真实计数归一、沉积与 continuation 解耦、正式合成统一；保留旧兼容模式 | 预算不再改变目标亮度，确定性 throughput/emission 测试通过，具有逐阶段 raw 输出 |
| B 首条 NRD 独立空间路径 | receiver atlas、几何约束、面积估计、边界感知查询；先做轻量空间核 | NRD pass 不创建/执行，正式 finalOutput 使用新照明；薄墙/分辨率测试通过 |
| C 低预算时间重建 | caustic/global 分离、独立批次、置信度、亮度矩、有限历史、小规模 à-trous | 静止噪声随新样本降低，动态水面和相机移动的拖影在预定门限内 |
| D 性能与研究扩展 | 根据 profiling 选择 tile/reduction、引导预算、hit 缓存或投影 footprint | 相同画质下更快，或相同 GPU 时间下更好；报告静止和移动两种开销 |

建议先完成 A 和 B，形成不调用 NRD 的可靠画面，再加入 C。不要先把旧 SVGFPass 整体搬过来：先定义真实的照明、几何、统计和历史契约，再借鉴适用的滤波步骤。若还要求发布包不含 NRD SDK，再单独将插件构建与加载做成可选依赖。

### 建议预先冻结的实验

下列门限是新实验的建议起点，尚未验证达成；应在读改进结果之前固定，并结合 seed 方差制定统计判据。

| 实验 | 要解决的问题 | 指标与初始门限建议 |
| --- | --- | --- |
| 无场景散射的单点灯发射统计，预算跨 padding 台阶 | 发射归一化 | 总 photon power 相对目标误差≤1e-4；这里不混入随机命中差异 |
| 灰色均匀 Lambert 平面，256²/512²/1024²，同 FOV/同世界核 | 面积和分辨率一致性 | 同世界 ROI 的平均线性亮度偏差候选≤2%，并给多 seed 置信区间 |
| 固定相机、入射角 0°/30°/60° | 是否重复接收余弦 | 按真实表面积比较解析照度规律，而不是要求三个角度一样亮 |
| 人工通量注入，相邻不同 surface ID 的平面 | 核跨面泄漏 | 无物理传播的另一面贡献应为零，仅允许明确的浮点误差 |
| 常量照明加棋盘格 albedo | 材质是否被误滤 | 重建前后边界位置和 albedo 不变，检查乘回原始材质后的图像 |
| 可见 emissive 面、有色透射和有色镜面 | 实际 finalOutput 缺项 | 无随机干扰的合成测试先用≤1e-4；对散射场景另给统计误差 |
| 混合 BSDF 和 Fresnel 阈值扫描 | 固定 selector 偏差 | 分支频率匹配目标概率，按二项分布区间检查加权均值 |
| 静止 16–64 独立 seed/批次 | 原始方差与重建偏差 | 不只比较一次截图；报告 raw 与重建后的 ROI 均值、误差、方差 |
| 相机平移、镜头切换、移动玻璃、动态水面、遮挡显露 | 历史有效性与照明运动 | 统计历史接受率、重影衰减帧数、变化区域 nRMSE；先区分输入变化和历史错误 |
| 屏外但经镜面/折射可见的 receiver | 单层屏幕覆盖上限 | 统计 coverage miss；RTPM 可作覆盖对照，不能直接作为数值真值 |
| GPU 时间匹配的预算与滤波扫描 | 实时质量收益 | 固定曝光与取景，报告 P50/P95 GPU ms、边缘/焦散 ROI 误差及时间稳定性 |

参考图应由能覆盖所比较光路的积分器产生，并与测试使用相同单位、光源和材质。点光源经理想折射产生的焦散，普通 path tracer 可能很难有效采样；需要解析场景或经过验证的高质量 photon/双向参考。现 RTPM 与旧 SSPM 都不能因“看起来更平滑”就被当作真值。

## 后续检查项

| 项目 | 当前判断 | 处理建议 |
| --- | --- | --- |
| light/camera 折射传输约定 | 共用 sampler，没有显式区分 radiance/importance transport；eta 权重需单界面实验 | 空气→水、反向和闭合双界面分别测，避免因双界面因子互消而漏检；见 [PBRT Dielectric BSDF](https://pbr-book.org/4ed/Reflection_Models/Dielectric_BSDF) |
| spotlight | 当前随机内缩锥与 Falcor smoothstep 半影语义不同，且部分大角度 spot 退为球面 | 用方向 PDF 和 I(ω)/pω 明确定义，与光源角向积分比较 |
| 射线尺度 | 初始偏移和 TMin 固定 0.01，TMax=1000 | 采用稳健几何 offset；测试薄层和整体场景缩放 |
| 灯光预算 | analytic/mesh 配额按源数量，非总功率；emissive ceil 可能令真实 allocated 超过请求 | 功率加权配额或随机选灯，保留真实 n/PDF 和容量统计 |
| 材质与灯光范围 | 主接收器按 diffuse albedo 处理，Directional/environment 等未进入当前发射 | 明确专用焦散范围，通用渲染能力按需求扩展 |
| 光子路径分类 | LS⁺D 状态机基本合理，但 diffuse 判据依赖采样 lobe，rough transmission 仍被视作 specular | 分离接收能力与后续路径，按目标光路和 footprint 定义分类 |

## 证据和阅读入口

本次新增的是源码审查、现有捕获的只读统计和代数/合成核示意，没有新增 GPU 性能基准，也没有实施上述改进。应用 Source/HRender 文件的 SHA256 在审查前后核验保持一致。

- 同目录 源码与统计快照（历史归档：`sspm-review-evidence.json`，未随源码分发）：有效终止面、throughput、计数器/CAS 工作量推导及源码哈希。
- 现有原分辨率捕获：D:\Thesis\HRenderNew\build\migration-tests\interactive-bounded。此水箱 T=1，不能覆盖所有材质问题。
- 现有时间实验：[P5 时序验证](../migration/P5-temporal-validation.md)。它验证历史行为，不证明照明真值或完全无残影。
- 迁移行为记录：[P4 SSPM](../migration/P4-SSPM.md)。CPU 复算同一 7×7 公式和旧新版 raw 接近，证明实现受到检查，不证明物理估计量正确。
- [SVGF 原论文页面](https://research.nvidia.com/labs/rtr/publication/schied2017spatiotemporal/)：时间累积、方差引导的层级空间重建思路。
- [PBRT SPPM](https://pbr-book.org/3ed-2018/Light_Transport_III_Bidirectional_Methods/Stochastic_Progressive_Photon_Mapping)：photon density 和渐进统计的理论/实现参考；不要求生产方案改成离线 SPPM。

首个可评估版本应交付“亮度稳定的低预算 SSPM＋接收表面约束＋可开关的自定义空间重建”，随后以独立光子批次和可靠历史做时间重建。这样能把画质收益归因到具体算法环节，也能逐步判断是否还需要 NRD 作为可选对照。
