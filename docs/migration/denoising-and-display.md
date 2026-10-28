# P5：NRD 与最终显示

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

实现位于 `Source/HRender/Passes/DenoiseAndShade.*`。主渲染仍是应用自己的串行 pass 调度；仅 NRD 通过 Falcor 9 的公开 RenderGraph 接口调用已安装的 `NRD` 插件。没有改写整条渲染架构。

## 数据与公式

- `gDiffuseRadianceHitDist.rgb` 实际是终止表面的反照率，alpha 是终止表面的 camera view Z。
- `gSpecularRadianceHitDist.rgb` 在 SSPM 中是光子 flux，在 RTPM 中是已含材质响应的 radiance。SSPM 的 alpha 沿用旧版 7×7 累加语义，内区可为 49，并非物理 hit distance。
- `gNormalWRoughnessMaterialID` 使用 oct-unorm 法线、roughness.z、关闭 material ID 的 w。
- `gLinDepth` 是正的 view-space Z，`gMVec` 是屏幕空间运动向量。因此明确设置 `worldSpaceMotion=false`，而不是把二维 motion 当成 world-space displacement。

以上是研究代码的兼容输入，不能当成对标准 NRD radiance/hit-distance 契约的物理正确性证明。两端 NRD 都为 3.1，使用 ReLAX diffuse/specular。输入先复制到私有纹理，避免官方 PackRadiance 对输入的原地写入污染应用保留的原始数据。

适配层单独把 miss 的私有 NRD depth 设置到 denoising range 以外，最终合成清除无效表面像素，避免将旧零深度当作近处几何导致背景漏光。RM 的原始零深度保留。这属于明确的边界修正，不属于旧研究采样公式本身。

明确恢复旧自定义 NRD 参数，而不使用不同的 Falcor 9 默认值：`specularPrepassBlurRadius=50`、`disocclusionFixMaxRadius=2`、`atrousIterationNum=3`、`depthThreshold=0.01`、`disocclusionThreshold=0.01`。这些值直接来自冻结的旧 NRDPass.cpp/header；其余 ReLAX 构造器覆盖值在两边相同。早期使用官方默认值的实验只作为诊断证据，不能混入最终兼容验收。

SSPM 最终公式严格保留旧 `ShadingPass`：

`finalOutput.rgb = (1/pi) * filteredAlbedo.rgb * filteredFlux.rgb * (1/(pi*0.08^2)) * 0.05`

不通过曝光或权重调整掩盖迁移差异。关闭 NRD 时按原 bypass 行为拷贝到 RGBA16Float filtered 通道，然后使用同一合成公式。

RTPM 的 collector 已计算 `BSDF.eval * photonFlux / (pi * radius^2)`，postprocess 再乘 `gThp`，因此它输出的是已含材质响应的 radiance，不能再套 SSPM 的 albedo/半径合成。RTPM 开 NRD 时 `finalOutput.rgb` 直接取 `filteredSpecularRadianceHitDist.rgb`；关 NRD 时直接取旧 frames 0..8 平均后冻结的 `gPhotonImage.rgb`，保留 float32。旧备用 RTPM pipeline 没有 `ShadingPass` 或名为 `finalOutput` 的资源，但实际 `PipelineOutput` 非黑；旧 frame32 的 NRD on/off 两次捕获中，`PipelineOutput.rgb` 都与对应 `filteredSpecularRadianceHitDist.rgb` 逐值一致。旧 CopyPass 排在 NRD 前，存在上一帧显示风险；新版在合成后显式选择当前有效输出。早期对 RTPM 错用 SSPM 合成的截图只保留为失败诊断，不能作为最终 RTPM 交付图。JSON `composition` 记录真实模式和输入。

## 生命周期与显示

首帧、resize、切场景及 NRD 开关会重建 NRD 的历史资源。正常相机运动使用真实前帧矩阵和 motion 重投影。显示资源由 `--display` 或界面明确选择，默认 `finalOutput`；不再依赖资源创建顺序，也不再在最终合成前执行旧 CopyPass 而产生上一帧显示。

`--capture-dir` 会保存各阶段 EXR，以及权威的紧凑原始 `.bin` 数据。JSON `captures` 中记录格式、尺寸和字节数；EXR 导出可能使用半精度，因此数值审计优先使用原始字节。

运行通过状态与观察到的图像差异以最终迁移验收报告为准，本文描述接口和实现契约。
