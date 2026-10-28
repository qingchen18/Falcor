# P4：桌面 SSPM 移植

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

实现位于 `Source/HRender/Passes/SSPM.*` 和 `Source/HRender/Shaders/SSPM/`。它是独立的应用 Pass，使用 P3 的终止表面和直线相机射线深度，不依赖旧 `RTPhotonMapping` 大类、Photon AS、D3D12 私有接口或 VR。

## 执行顺序与输入输出

1. CPU 按旧设计在 analytic lights 和 emissive meshes 之间分配光子预算，emissive triangles 内部按 flux 分配。用 16×16 block 填充光源索引纹理，常规预算的 dispatch 高度保持 512；超大预算自动增加高度，避免超过 16384 的二维纹理宽度限制。零代表 padding；负值是 GPU active analytic light ID + 1；正值是 emissive triangle ID + 1。
2. `Generate.rt.slang` 从光源发射光子，逐次 TraceRay，保持最大 10 次散射、roughness cutoff 0.5、global 保存概率 0.3、LS+D caustic 分类、Russian roulette、投影深度容差 0.0001、乘 100 的旧屏幕通量尺度。随机种子显式可设置。
3. 使用 `gDiffuseDepth` 中原相机直线射线首个粗糙漫反射表面的投影深度进行可见性筛选；该射线会忽略光滑表面，不经过折射路径。将光子通量乘入射方向与几何法线夹角的绝对值，累加到屏幕缓存。
4. `ResolveFlux.cs.slang` 把 CAS 缓存转换成 `gPhotonRadiance`。alpha 保持旧清除值 1。
5. `Splat.cs.slang` 对每个有效 `gPosW` 像素求 7×7 屏幕邻域之和，输出 `gPhotonRadianceFinal`。旧 active shader 的世界空间距离测试已经被注释，因此这里不擅自启用 photonRadius 筛选。
6. `PostProcess.cs.slang` 将终止表面世界位置重新投影，双线性采样 splat flux，写入 `gSpecularRadianceHitDist`。这个步骤原来是没有任何 TraceRay 的 raygen，改成 compute，不改变 raw flux 公式。

`gSpecularRadianceHitDist` 的 RGB 是旧 raw photon flux，alpha 是邻域 alpha 的和：窗口内部常为 49，边缘/无有效几何会有所不同。**它不是物理辐射值和 hit distance。** P5 需明确维持这个兼容契约，不应自动把 alpha 当作深度。

旧 `gPhotonImage` 的实际写入代码全部被注释。移植版把它定义为 P4 无降噪诊断输出：`flux * albedo / pi * [1/(pi*globalRadius²)] * .05 * throughput + emission`。这个额外输出不改变 NRD 的 raw flux 输入，也不宣称是旧帧的最终合成。P5 的最终权重由其自身的兼容实现保持。

可选 bilateral filter 默认关闭。其 11×11 高斯与颜色差权重保留，但输入使用已明确定义的 `gPhotonImage`，分辨率来自实际窗口，边界 clamp；旧代码从未写入该输入且硬编码分辨率的行为不保留。

## 明确的正确性修正

- **并发丢光：** 旧 `gPhotonRadiance[pixel] += flux` 不是原子操作，多线程写同一像素会丢失更新。新版用逐通道 uint compare-exchange 实现 float 累加，然后 resolve；没有固定点量化。它保留预期的通量和，不能保留旧竞争条件造成的随机丢光。GPU 调度仍可能改变浮点求和顺序，少量 ulp 波动是可能的。
- **种子越界：** 旧随机种子纹理使用屏幕宽度，而生成 shader 用数百万光子的 dispatch 坐标读取。新版直接根据完整光子线程坐标、seed 和采样帧生成哈希，避免越界。旧按时间生成的 CPU seed 不可从截图恢复；新版固定 seed 供重复统计比较。
- **投影越界：** 在转换为 uint、采样深度和写 UAV 之前检查有限值、w>0、UV 在屏幕内以及投影深度范围。
- **光源索引：** analytic ID 使用 Falcor 9 `getActiveAnalyticLights()` 的 GPU 打包顺序；不把过滤后的列表序号错当 GPU ID。只为旧 shader 支持的有效 point/spot lights 分配光子。emissive ID 明确使用真实 triangle ID，与其 per-triangle PDF 表相同。
- **零光源与空类别：** 没有可用光源时清空 RGB 缓存并跳过 TraceRay，不除以零、不读取空发射列表。
- **无效材质采样：** 拒绝无效或非有限采样，不执行旧的 forced-valid 未定义行为。这与共享 legacy sampler 的例外策略一致。

因此，验收先检查运行、数据和分类，再做多次运行的图像统计比较，不要求复现旧竞争条件下的逐像素结果。

## 生命周期和接口

`SSPM::Settings` 可设置 photonCount、maxBounces、randomSeed、samplingMode、rejectionProbability、roughnessCutoff、depthTolerance、emissiveScale、global/caustic 开关等。默认保留 3,000,000 个光子的预算。samplingMode 与 P3 共用：0 为 Falcor 9 native importance、1 为局部 legacy importance、2 为 straight-through reference 诊断。新 shader 通过共享 `sampleHRenderMaterial()` 调用材质，不修改 Falcor core。

`setScene()` 重建场景程序和光源分配；`resize()` 重建屏幕 CAS 缓存；相机、材质、几何和光源变化触发重新生成；静止场景重用已生成的屏幕通量，每帧重新执行 gather 和投影后处理。`generatedFrames` 是 Pass 生命周期内累计生成次数，场景切换不清零；`frameSinceReset` 是当前静止状态的帧计数。

`getStats()` 提供 CPU 状态，`readbackStats(context)` 显式同步 8 个 GPU 计数后更新 GPU 统计。正常逐帧流程不读回 GPU 计数。应满足：

- launched = allocated = analyticPhotons + emissivePhotons；padding 不发射。
- eligible = causticHits + globalHits。
- screenDeposits + invalidProjection + depthRejected <= eligible；关闭某个类别时其 eligible hit 可以不进入屏幕筛选。
- 零光源时 allocated、launched、screenDeposits 都为 0。

## 可执行验证

基础 GPU 测试由应用命令执行，建议先采用 131072 光子的小预算迭代，再用旧预算回归：

```powershell
HRenderNew.exe --headless --renderer sspm --no-nrd --sampling-mode 1 --photon-count 131072 --seed 1337 --frames 8 --scene data/HRender/MaterialProbe.pyscene --report build/migration-validation/sspm.json --capture-dir build/migration-validation/sspm
python scripts/validate_sspm.py build/migration-validation/sspm.json --captures build/migration-validation/sspm --expect-lit --output build/migration-validation/sspm-audit.json
```

`validate_sspm.py` 验证 CPU/GPU 计数一致、完整 raw 纹理有限性、通量非负、原 alpha 契约，并对全部边界和固定内部样本独立计算 7×7 邻域结果。它只依赖 Python 标准库，不读取 PNG 像素判断通量。

完整验收矩阵包括：analytic-only、emissive-only、零光源、caustic-only/global-only、native/legacy sampling、静止重复运行、resize/相机移动/切换场景，以及新旧相同场景和相机下的多次统计。`--expect-lifecycle` 同时要求应用完成生命周期步骤和累计至少三次光子重生成。

实际构建、运行和回归结果以迁移验证报告为准；本文件不把内部契约通过等同于旧/新最终图像一致。

## 首轮原分辨率证据

`build/migration-tests/Release/sspm-full-off/result.json` 记录了 1322×1362、3,000,000 光子、seed 1792674515、32 帧、关闭 NRD 的实际运行。GPU launched=3,000,000；eligible=2,297,764；screenDeposits=2,145,044；depthRejected=152,720；invalidProjection=0，分类和投影计数闭合。该轮静止 32 帧累计生成 2 次、最后 frameSinceReset=31，是修复相机历史标记误触发之前的证据：Falcor 的聚合 `CameraPropertiesChanged` 也包含上一帧变更的 History 标记，不能直接作为重新发射条件。后续版本排除该聚合标记，由实际移动/切换和 ResourceManager 中真实相机光学变更触发；静态两帧验证要求只生成一次。

比较工具 `tests/hrender/compare_legacy.py` 先独立读取三个旧版本 frame32 原始数据、校验哈希并冻结观察范围，然后读取新版数据。冻结结果在 `build/migration-tests/baseline-comparison/frozen-observed.json`，不是置信区间或调优阈值。

- 新版 raw photon RGB 均值为 `[0.002798404, 0.002515517, 0.002262995]`，均位于三个旧运行的观察区间；旧共同终止表面 ROI 的通量能量比为 `[0.999534, 0.999504, 1.000265]`。未发现系统性通量倍数偏差。
- 旧终止表面有 122498 像素，新版有 122350 像素，148 个旧有效像素在新版被拒绝。共同 122350 像素上，漫反射 albedo RGB 与三个旧运行逐值一致，RMSE/MAE 均为零；不能将被拒绝路径的覆盖变化归因为材质颜色偏移。
- raw photon 像素 RMSE 仍大于旧三次运行的最大两两误差；新旧随机流、并发累加和无效采样策略存在已记录差异，未宣称逐像素一致。
- 该次运行 `finalOutput` 为全零，属于独立保留的最终合成失败证据。它不用于判断 P4 raw photon 算法是否失败，也不算最终质量通过；后续报告应引用修复后的新运行，保留此失败目录。

## 最终边界验证

`tests/hrender/run_sspm_edges.py` 在冻结的 Release 程序和 shader 上逐项运行，保留命令、标准输出、退出码、程序和各 HRender shader 的 SHA256。最终汇总为 `build/migration-tests/Release/p4-edge-accepted-summary.json`，四项均退出 0，程序 SHA256 为 `448b686d3bd0d778c5aade4d4a6cae4f5cb5fd32fa1d0faa4c0f80049276c84d`。

| 场景 | 实际结果 |
| --- | --- |
| water，65536 光子，8 帧，resize/相机移动/重载/NRD 开关 | generatedFrames=6，NRD graph 重建=4，末次 frameSinceReset=3 |
| NoLights，2 帧 | 只生成 1 次；allocated/launched/deposits=0；raw/specular/final RGB 全零 |
| clear-only，4 帧 | 生成次数和 GPU 发射计数全零；raw/specular/final RGB 全零 |
| water，2 帧，bilateral，显示 gFilteredImage | 只生成 1 次；显示 PNG 非黑，辅助分支正常结束 |

所有捕获的线性纹理均无 NaN/Inf，最终合成公式独立校验通过；有生成流程的测试同时通过 `validate_sspm.py` 的计数和 7×7 累积校验。生命周期序列在初帧、resize、相机移动、场景重载和 NRD 两次切换时生成；关闭 NRD 的帧走 bypass，实际重建 NRD graph 的事件为初帧、resize、场景重载和重新开启，共 4 次。bilateral 验证仅说明辅助分支执行及显示非空，未捕获其完整 raw 输出，不宣称滤波质量一致。这些功能性结果与旧/新最终 NRD 图像质量比较分别记录。

## 最终原分辨率诊断

`build/migration-tests/Release/sspm-full-on-accepted/result.json` 是恢复旧 NRD 五项参数、修正静态运动向量并修复历史误触发后的最终 1322×1362 / 3M / 32 帧结果。光子只生成 1 次，frameSinceReset=32，NRD graph 重建 1 次。`baseline-comparison/sspm-full-on-accepted-vs-old.json` 记录实际 NRD 参数，比较前冻结的旧三次观察范围保持不变。

- raw photon 的 RGB 均值仍全部位于旧三次观察范围，共同旧终止表面 ROI 能量比为 `[0.999534, 0.999504, 1.000265]`。共同 122350 个终止表面的 albedo RGB 逐值一致。
- 最终 RGB 全帧均值为 `[0.048445988, 0.038944854, 0.026234150]`，旧终止表面 ROI 能量比为 `[0.992981, 0.992179, 0.992700]`，约低 0.70% / 0.78% / 0.73%，均超出旧三个样本的均值观察范围。与旧 run1 的 named coverage intersection RMSE 为 0.031457，旧三次最大两两 RMSE 为 0.003145。功能验收通过不代表最终图像等价。
- `sspm-full-on-accepted-guides-vs-old.json` 独立比较降噪引导数据：新静态运动向量幅值中位数约 1.08e-9、最大 6.25e-8；normal oct.xy 的 RMSE 约 9.63e-9 / 6.05e-9，roughness 和 reserved 完全一致；viewZ 均值由旧错误距离的 3.22773 变为真实相机深度 7.33016。

最终残余差异同时涉及随机流/CAS 累加、148 个路径覆盖像素和 depth/motion 契约修正，不能只归因于 NRD 版本或五项参数。比较不转置旧最终输出，不调整曝光，不从新版结果重新制定阈值；对应 PNG 面板使用固定 Reinhard + sRGB，仅作诊断。

## P6 最终合成分支复核

后续 P6 审查修复了 RTPM 消费端重复乘接收表面 albedo 和 SSPM 归一化权重的问题。旧 RTPM 的 collect 已计算 `BSDF.eval * flux / (pi * radius²)`，post 再乘 `gThp`；旧 RTPM 管线没有 SSPM 的 `ShadingPass`。新版明确区分 `composition.mode`：SSPM 为 `albedo-flux`，保持本文全部原公式；RTPM 为 `radiance`，NRD 开启时直接输出 `filteredSpecularRadianceHitDist`，关闭时直接输出保留旧帧平均的 RGBA32Float `gPhotonImage`，仅应用共同的有效表面和深度遮罩。

早期错误套用 SSPM 公式产生的 RTPM 暗图只保留为已修复的诊断证据，不属于最终交付结果，也不改变本文 SSPM 原分辨率比较的解释。上文 SHA256 为 P6 消费端修复前的历史构建；修复后的 Release 程序 SHA256 为 `d94546e21cc2b045b1168ba1130c2189b6f411a2c0c864e5219cee89b2081250`。`build/migration-tests/Release/sspm-composition-final/result.json` 对新构建复查 SSPM：NRD 开启、65536 光子、2 帧，仍为 `albedo-flux / filteredSpecularRadianceHitDist`，只生成一次，最终公式最大绝对误差 4.55e-6。先前完整 SSPM 数据继续作为已有验证证据；此处没有把新构建的短例描述为重新运行全部原分辨率测试。

只读检查确认分支只复用既有资源，渲染模式切换会重建 pass 并清空输出，NRD 开关继续经过 refresh/history 流程；`analyze_capture.py` 按实际 composition 检查最终 RGB，RTPM 专用验证另外要求 radiance mode 及匹配的 on/off source，拒绝把修复前暗图作为最终通过结果。
