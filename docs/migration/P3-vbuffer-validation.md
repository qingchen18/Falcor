# P3 VBufferPM 实施与验收

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

## 实现入口

`Source/HRender/Passes/VBufferPM.{h,cpp}` 实现应用私有的 `hrender::RenderPass`；`Source/HRender/Shaders/VBufferPM/VBufferPM.rt.slang` 实现 DXR。构造器接受显式 `ref<Device>`。场景切换丢弃并重建 Program/SBT/Vars，resize 由 ResourceManager 重新分配跟随窗口的纹理。

`setSamplingMode()`：0=Falcor 9 原生重要性采样；1=HRender 旧重要性策略（默认）；2=旧 reference 直穿诊断。路径上限默认 10，与旧 VBufferPM 相同。相机改为 9.0 的全幅桌面 `computeRayPinhole(...,false)`，没有 VR、头显矩阵、左右眼循环或像素宽度减半。

旧研究场景回归必须另固定 P0 捕获相机。water-caustic 的旧应用覆盖了导入器焦距，最终 focalLength=18mm，不能只加载同一 PBRT 就声称相机一致。

## 两条射线的含义

ray type 0 在相机方向启动，沿镜面/折射路径继续，直到 `roughness>0.5`，记录该终止表面和到达它前的 throughput。ray type 1 沿最初相机直线方向忽略光滑表面，记录第一个粗糙表面的 NDC 深度，供屏幕光子 depth test。二者使用独立 miss shader，后一条 miss 不会擦掉前一条记录。

## 输出数据

| 资源 | 格式 | 含义 |
| --- | --- | --- |
| gVBuffer | RGBA32Uint | Falcor 9 `HitInfo.pack()` 的终止 triangle hit |
| gPosW | RGBA32Float | 终止位置 xyz、有效掩码 w |
| gViewWorld | RGBA32Float | 终止表面的入射视线 `-ray.direction` |
| gThp | RGBA32Float | 到达终止表面之前的 throughput |
| gEmissive | RGBA32Float | 终止材质 emission，不重复乘随机出射采样权重 |
| gNormalWRoughnessMaterialID | RGBA32Float | 材质 guideNormal 的 oct 编码 xy、roughness z、0 w |
| gDiffuseRadianceHitDist | RGBA32Float | **反照率** rgb、camera viewZ w；不是 radiance |
| gLinDepth | R32Float | camera view-space 的正前向深度 |
| gMVec | RG32Float | 终止 triangle 的 prevUv-currentUv 位移，首帧/history reset 时为 0；移动光学路径仍是 terminal-point 近似 |
| SVGF_NormalW | RGBA32Float | 材质 normal map 后的 guideNormal |
| SVGF_NormalFwidth | RG32Float | 保持 0，后续 derivative/filter pass 负责 |
| gDiffuseDepth | RGBA32Float | 未折射直线的第一粗糙表面 xyz、NDC depth w；miss w=1 |
| gPathInfo | RGBA32Float | 新增诊断：segment 数、几何路径长度、透射次数、终止 materialID |

`gLinDepth` 修正了旧代码的 `distance(ObjectRayDirection(),sd.posW)`：旧式把一个方向和位置求距离，既不是线性深度也不是路径长。新实现把真实 segment 距离单独记录在 gPathInfo.y。该数值修正必须在新旧中间结果比较中明确区分。

## 私有旧采样策略

共享 `sampleHRenderMaterial(ms,sd,nativeMi,sg,result,mode,hints=0)` 在 `LegacySampling.slang` 中实现。mode 1 从材质的公共 BasicMaterialData 获取参数，局部完成纹理和 normal map 求值；不直接 import StandardMaterial 类型，以免和场景的显式 shader module 产生同名 conformance 冲突。

mode 1 保留两处固定 selector：组合 lobe 0.2、dielectric reflection/transmission 0.1，并消耗旧位置对应的随机维度。进一步保留 5.2 的 Heitz 投影盘 GGX VNDF 映射；9.0 换成球冠映射，若仅复用 9.0 sampler，同样随机输入的方向会不同。旧 delta transmission 没有 eta² 权重而 rough transmission 有，mode 1 保留这种差异；mode 0 使用 9.0 语义。

UniformSampleGenerator 仍使用 SplitMix64→xoshiro128**，相机 ray 使用固定 `pixel,0` 种子，并保留旧相机步骤消耗的 jitter2D+lens2D。非 Standard 材质在 mode 1 使用原生 fallback。

有意修复两处旧强制有效行为：无效 BSDF sample 终止并计数，不传播无定义的 direction/weight；终止粗糙接收表面不依赖一个不会继续传播的出射 sample。除此之外，mode 1 仍不能作为整套旧引擎逐位等价的声明；几何/导入器/浮点、shading-frame/材质与旧非法样本处理均可能产生差异。

## 验证入口

`data/HRender/VBufferPMTest.pyscene` 是无外部资产的 glass+mirror+rough floor/back wall 场景，可以证明透射后终止表面存在，避免只观察玻璃背景 miss。

应用报告 `vbuffer` 有每帧 reset 的 8 项 GPU 原子计数：terminalHits、misses、transmissionEvents、reflectionEvents、rejectedSamples、maxDepth（达到上限的路径数）、depthHits、nonfinite。

```powershell
python tests/hrender/validate_vbuffer.py <result.json> --capture-dir <raw-capture-dir> --receiver-test
```

验收独立核对计数、path termination 总数与像素数、raw 纹理 finite、实际 position mask 与 terminalHit counter 一致、NRD oct-normal/roughness、viewZ 一致、正 throughput，以及玻璃穿透后多 segment receiver。camera 运动、resize、场景切换仍由应用 lifecycle 验证。具体构建/运行结果以主迁移报告及保存的 JSON/EXR/raw 为准，不以这份实施说明当作运行成功证据。

## 已执行的 GPU 验证

Release 原生 HRenderNew 应用在 RTX 4070 Laptop / D3D12 上运行 `VBufferPMTest.pyscene`，320×200、2 帧、samplingMode=1。保存证据位于 `build/migration-tests/Release/p3-vbuffer`。`validate_vbuffer.py --receiver-test` 已对真实 raw 数据通过，结果：

| 指标 | 实测 |
| --- | --- |
| terminalHits / 实际 gPosW mask | 52,479 / 52,479 |
| misses | 11,521 |
| transmissionEvents / reflectionEvents | 2,106 / 1,304 |
| 透射后到达 receiver | 1,015 像素 |
| 多 segment receiver | 1,763 像素 |
| rejectedSamples / maxDepth / nonfinite | 0 / 0 / 0 |
| 未折射直线 receiver depth hits | 53,020 |

随后对同场景、尺寸和帧数执行 samplingMode=0（证据 `Release/p3-vbuffer-native`），严格 raw validator 也通过：52,434 terminal、11,565 miss、2,275 transmission、1,301 reflection、1 条达到 10 段上限、0 rejected/nonfinite；透射 receiver=1,067、多段 receiver=1,718。达到上限的路径已明确终止计数，没有读取未定义数据。

两种策略的比较存于 native 目录 `native-vs-legacy.json`：共有 hit 52,431 像素，hit mask 不同 51 像素，未折射 depth hit 都是 53,020；共同 hit 的位置 XYZ RMSE≈0.0942、throughput RMSE≈0.000959。该比较描述真实策略差异，不把 native 与 legacy 相同作为验收要求。

这些数字验证了实际折射/反射路径和数据契约；不能替代旧算法图像等价、NRD 时间行为或性能验收。其它场景及后续完整管线的结果由主迁移报告追加。

## 与旧 NRD guide 的实测语义差异

独立 raw 比较保存于 `build/migration-tests/baseline-comparison/nrd-guide-contracts-vs-old.json`。旧 static-on 基线与新完整 SSPM 在 122,350 个共同 terminal 像素上：

- oct normal 的 xy RMSE 约 1e-8，roughness=1、reserved w=0 一致。
- 旧 gLinDepth 平均约 3.2277、范围 1.5513–12.3169；新真实 viewZ 平均约 7.3302、范围 5.8399–7.8388。二者 RMSE≈4.296，属于上述深度定义修复，不能当作同语义数值误差。
- 旧 gMVec 的向量模中位约 0.570、p99≈12.07、max≈3566.98；新分别约 0.00635、0.17495、0.2571。旧代码对 prevViewProj 矩阵使用 `mul(float4(position,1),matrix)`，迁移统一为 9.0 的 `mul(matrix,float4(position,1))`；这是矩阵约定修复。
- 旧 NRD 的 worldSpaceMotion=true 与其二维 screen motion 不匹配，新适配器使用 false。

进一步的 static 检查发现，即使把旧矩阵乘法改正确，如果仍用“previous terminal 投影减原始 primary pixel”，折射/镜面 terminal 不在原 pinhole ray 上，静止画面仍有固定偏移。最终实现采用两次 `calcMotionVector(primaryCenter, previousH)` 与 `calcMotionVector(primaryCenter, currentH)` 相减，等价 `previousUv-currentUv`，保留统一的 Y 轴约定；clip.w≤1e-6 或投影非 finite 时保持 0。静态相同投影严格相消，opaque 路径与原 primary-pixel 定义近似相同。它仍不是精确折射/镜面 appearance motion；精确解需要 previous optical path 重放或虚拟位置。该修复不改采样器维度、终止 hit、normal、depth、throughput 或光子数据。

最终真实 GPU 检查见 `Release/p5-temporal-accepted/warm-move/static-motion-check.json`：water 场景 A32 的静止 motion 绝对最大值 5.960464477539063e-8（浮点舍入量级），而不是先前约 0.257 的静态光学偏移。P5 的所有静止 snapshots 均另校验向量自身绝对值，避免仅比较两个同样有偏置的输入。

因此即使恢复了旧 NRD 的全部活跃参数，也不能要求 denoiser 的逐像素结果与旧版本相同。验收应明确记录这些 guide contract 修复，再分别检查新版本的原始输入正确性、滤波运行、运动/重置行为和收敛曲线，不通过调整阈值掩盖差异。
