# 旧目标到新目标的迁移映射

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

旧 `HRender.vcxproj` 实际编译 15 个 cpp；本表按它的编译项逐个对齐。

| 旧编译项 | 新实现或处理 |
|---|---|
| Start.cpp | App/HRenderApp.cpp 的入口、Options 和桌面 SampleApp；去除 VR |
| DXRTest.cpp | App 的单相机生命周期；原直线深度语义合入 VBufferPM 第二 ray type |
| FullscreenLaunch.cpp | 用 Falcor 9 ComputePass/明确 blit 替代旧 helper |
| RenderingPipeline.cpp | Pipeline/RenderingPipeline.cpp，保留应用串行调度 |
| RenderPass.cpp | Pipeline/RenderPass.cpp，CPU shared_ptr 与 GPU ref 分工 |
| ResourceManager.cpp | Pipeline/ResourceManager.cpp，显式 Device 与资源契约 |
| SceneLoaderWrapper.cpp | Scene::create + 新 AssetResolver + 独立迁移资产 |
| GBufferPass.cpp | P7；不作为当前 VBufferPM 的替代品 |
| NRDPass.cpp | Passes/DenoiseAndShade.cpp，通过公开接口调用官方 NRD 3.1 |
| RTPhotonMapping.cpp | Passes/RTPM.cpp + PhotonAccelerationStructure.cpp + Shaders/RTPM |
| ShadingPass.cpp | FinalShading.cs.slang，SSPM 保留旧公式；RTPM 已含 BSDF 的 radiance 直接显示，不重复乘 albedo |
| SSPM.cpp | Passes/SSPM.cpp + Shaders/SSPM，去除不需要的 RTPM 继承 |
| SVGFPass.cpp | P7，不纳入当前 P0–P6 完成声明 |
| CopyPass.cpp | App 显式显示资源选择，在合成后 blit，修正旧显示时序 |
| VBufferPM.cpp | Passes/VBufferPM.cpp + Shaders/VBufferPM，保留透射/反射到 rough 终止面 |

路径均相对于旧 `HRender/` 或新 `Source/HRender/`。运行证据与尚未覆盖的限制以验收报告为准。
