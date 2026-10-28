# P2：桌面资源与帧状态契约

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

这里实现的是 Falcor 9.0 的基础资源层和应用 Pass 接口。它没有执行旧 VBufferPM、SSPM、NRD、RTPM 或 SVGF 算法；这些属于后续 P3–P7。基础资源的注册、分配和读回验证即使通过，也不代表对应算法已经恢复。

## 所有权和设备边界

- `hrender::ResourceManager` 与 `hrender::RenderPass` 是应用的 CPU 对象，使用 `std::shared_ptr`。
- `Device`、`Texture`、`Buffer`、`Fbo`、`Scene` 是 Falcor 引用计数对象，使用 `Falcor::ref<T>`。资源创建必须通过构造时传入的 Device，没有 `gpFramework`、全局设备或旧 `SharedPtr`。
- `manageTextureResource()` 和 `setScene()` 拒绝来自其他 Device 的对象。资源索引零是有效索引，替换索引零不会重复注册。
- 同名请求必须具有相同格式、尺寸策略和足够的绑定标志。冲突返回 `-1`，旧对象保持有效；基础契约注册遇到冲突直接报错。

## 旧主线共享纹理

以下纹理均为单层、单样本、一个 mip，默认跟随桌面窗口大小。除最后一项历史缓存之外，绑定为 SRV + UAV + RTV。默认清零；`gDiffuseDepth` 清为 `(0,0,0,1)`。

| 通道 | Falcor 9 格式 | 旧生产者 / 用途 |
|---|---|---|
| `PipelineOutput` | RGBA32Float | CopyPass 的显示选择目标 |
| `gDiffuseDepth` | RGBA32Float | DXRTest 申请、VBufferPM 写入原相机直线射线首个粗糙漫反射表面的世界坐标 xyz 和投影深度 w；旧 anyHit2 忽略光滑表面 |
| `gVBuffer` | RGBA32Uint | VBufferPM 的终止表面 HitInfo；旧 `HitInfo::kDefaultFormat` 是 RGBA32Uint |
| `gViewWorld` | RGBA32Float | 终止表面的观察方向 xyz 和有效标记 w |
| `gThp` | RGBA32Float | 到达终止表面的路径 throughput xyz 和标记 w |
| `gEmissive` | RGBA32Float | 路径发光输出 |
| `gPosW` | RGBA32Float | 终止表面世界坐标 xyz 和有效标记 w |
| `gNormalWRoughnessMaterialID` | RGBA32Float | 八面体法线 xy、粗糙度 z、保留的材质标识 w；旧 shader 实际将 w 固定为 0，不是原始世界法线 float3 |
| `gDiffuseRadianceHitDist` | RGBA32Float | **旧实际内容为 diffuseReflectionAlbedo xyz + linZ w**；不能按名称直接解释为漫反射辐射 |
| `gLinDepth` | R32Float | 终止表面的线性深度 |
| `gMVec` | RG32Float | 屏幕空间 motion vector；P3 需核对 jitter 与新相机历史 |
| `SVGF_NormalW` | RGBA32Float | SVGF 世界空间法线输入 |
| `SVGF_NormalFwidth` | RG32Float | 旧代码主要使用 y 通道保存 normal fwidth |
| `gRayMask` | R8Uint | 光子映射屏幕 ray mask |
| `gRadiance2x` / `gRadiance4x` / `gRadiance8x` | RGBA32Float | 旧多层光子辐射缓存；**旧 ResourceManager 的申请实际仍为全分辨率**，P2 保留此契约，不从名字推断尺寸 |
| `gSpecularRadianceHitDist` | RGBA32Float | SSPM 后处理写入的光子通量；P5 接入 NRD 前必须检查实际通道单位 |
| `gPhotonImage` | RGBA32Float | 光子显示/调试输出；仅保留分配契约，不把未写入内容视作有效图像 |
| `gPhotonRadiance` | RGBA32Float | SSPM 屏幕空间光子辐射缓存 |
| `gPhotonRadianceFinal` | RGBA32Float | SSPM splatting 后缓存 |
| `gFilteredImage` | RGBA32Float | 可选 bilateral filter 输出 |
| `finalOutput` | RGBA32Float | ShadingPass 最终合成目标 |
| `filteredDiffuseRadianceHitDist` | RGBA16Float | NRD 漫反射滤波输出；旧主线实际承担 albedo 滤波角色 |
| `filteredSpecularRadianceHitDist` | RGBA16Float | NRD 镜面/光子滤波输出 |
| `reflectionMvec` / `deltaMvec` | RG16Float | NRD 可选 motion vector 输出 |
| `SVGF_filteredImage` | RGBA32Float | 备用 SVGF 分支输出 |
| `SVGF_Previous Linear Z and Packed Normal` | RGBA32Float | SVGF 历史；绑定仅 SRV + RTV |

`EnvironmentMap` 使用 `updateEnvironmentMap()` 按需创建。空路径保持旧默认天空色 `(0.5,0.5,0.8,1)`；`Black` 创建黑色纹理；文件路径按线性纹理加载，不生成 mip。加载失败保留已有纹理。外部导入纹理保持其实际尺寸，不随窗口缩放。

旧源码依据：`HRender/DxrTutorSharedUtils/ResourceManager.*`、`DXRTest.cpp`、`RenderPasses/VBufferPM/VBufferPM.*`、`RenderPasses/SSPM/SSPM.cpp`、`RenderPasses/NRDPass/NRDPass.cpp`、`RenderPasses/SVGF/SVGFPass.cpp`、`RenderPasses/ShadingPass/ShadingPass.cpp`。此处所有旧路径均相对于只读的 `D:\Thesis\HRender`。

## 清除、缩放和读回

- `initializeResources()` 延迟分配全部已声明通道；初始化后新请求立即分配。
- 任一尺寸为负值表示窗口尺寸；固定尺寸必须大于零。`resize()` 只重建动态尺寸纹理，固定纹理保持不变。
- 最小化至零尺寸时暂停分配；恢复到非零尺寸后重建动态纹理。应用在零尺寸期间必须跳过 dispatch。
- 重建后，旧 `ref<Texture>` 即使仍存活，也已经不是当前通道。应用收到资源 dirty 标志后应重建 FBO 与绑定，并通知 Pass 的 `resize()` / `refresh()`。
- `createManagedFbo()` 检查附件存在、格式、绑定标志和共同尺寸，不静默跳过错误附件。空字符串可在颜色附件列表中保留空槽。
- Falcor 9 的 `RenderContext::clearTexture()` 不支持整数格式，因此 `gVBuffer` 和 `gRayMask` 的零清除必须使用 `clearUAV(uint4(0))`。非零整数清除要求调用者显式使用带类型的 UAV API，避免 float 数值误转换。
- `createBuffer()` / `createStructuredBuffer()` 显式接受 `ResourceBindFlags` 和 `MemoryType`。`readBuffer()` 检查范围，`readTexture()` 检查 subresource；读回 API 会完成必要的 GPU 同步，仅供验证/诊断，不应放进常规逐帧热路径。

## 单目相机帧状态

`beginFrame(camera, frameIndex, resetHistory)` 保存 `inverseProjection`、`inverseView`、`viewProjection`、`previousViewProjection`、`frameIndex`、`historyValid`。矩阵来自 Falcor 9 相机，不包含眼别、头显或 OpenVR 类型。矩阵数学遵循 Falcor 9 的 `float4x4` 约定；后续 shader 迁移必须单独核对 `mul()` 的方向，不能照抄旧 `rmcv::mat4` 二进制布局。

第一帧、切换场景、resize、显式刷新或不连续的 frameIndex 会让当前帧 `historyValid=false`，并令 previous = current，避免读取无效历史。相机正常移动保持有效历史，由后续 motion vector / temporal Pass 处理。应用应在相机与场景更新完成后、Pass 执行前调用一次。

## Pass 生命周期

轻量 `hrender::RenderPass` 提供 `initialize(context, resources)`、`execute(context)`、`resize(w,h)`、`setScene(scene)`、`refresh()`。它没有继承 Falcor RenderGraph 的 Pass，也没有眼别循环或提交头显的回调。首轮使用应用的显式 Pass 顺序，后续算法逐个挂回时再核对输入输出与历史状态。

实际构建、资源读回、场景、窗口与图像验证结果由项目的迁移验证报告记录；本文件描述契约，不提前声称算法一致性。
