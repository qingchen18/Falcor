# RTPM 最终显示的源契约与验收更正

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

旧工程固定HEAD为 `a4722b0c50a8f1187008c866cbd7a6bcdb443cfb`，本地Start.cpp当前启用SSPM。P0对旧RTPM的测试仅在隔离副本启用原本注释的备用链：`DXRTest → VBufferPM → RTPhotonMapping → CopyPass → NRDPass`，没有ShadingPass。以下结论来自旧源码和实际捕获，不用SSPM画面代替旧RTPM。

## 已包含BSDF的radiance

1. `HRender/RenderPasses/RTPhotonMapping/PhotonMappingCollect2x2.rt.slang::anyHit` 在接收面恢复ShadingData，执行 `bsdf.eval(sd, -photon.dir.xyz, sg) * photon.flux.xyz`。
2. `Falcor/Source/Falcor/Rendering/Materials/StandardMaterial.slang::setupBSDF` 把baseColor置入diffuse；`StandardBSDF.slang::eval` 转交FalcorBSDF。`BxDF.slang` 中 `FalcorBSDF` 把该diffuse置入diffuseReflection.albedo；其Disney diffuse eval含 `evalWeight * (1/pi) * cos`，evalWeight含albedo。因此收集结果已经包含接收面的颜色和BRDF。
3. Collect2x2的rayGen再按类别乘 `1/(pi*radius²)` 写gRadianceMap。旧host实际绑定gRadiance2x，passIndex0，sampleScale2。
4. `PhotonPostProcess.rt.slang::rayGen` 最近邻读半分辨率radiance，乘gThp，写当前gSpecularRadianceHitDist。frames0..8累计平均后冻结到gPhotonImage。这是可直接显示的辐射，不是等待再次乘albedo的SSPM屏幕光子flux。

## 真实消费者

- `CopyPass.cpp::execute` 仅blit被GUI选中的输入buffer，不做乘法。`pipelineUpdated` 的注释明确将预期输入描述为gPhotonImage，但实际选择按资源索引，不能仅凭注释认定当前窗口选中哪一通道。
- `NRDPass.cpp` 直接把gSpecularRadianceHitDist作为specular radiance输入，输出filteredSpecularRadianceHitDist。ReLAX pack保持RGB值，只做强度clamp/sanitize；不移除接收面BSDF。
- 旧备用RTPM pipeline没有ShadingPass。`ShadingPass.cpp` 与 `finalShading.3d.slang` 中的 `albedo*flux*.05/(pi²*.08²)` 只在当前SSPM链被执行；不能搬到RTPM链上。
- P0旧RTPM资源表没有名为finalOutput的通道，但frame32的PipelineOutput实际非黑：off RGB总和76,329.03517、on75,932.08856。此前把frame1初始化指标当成frame32而判断“全零”是诊断误读，已更正。离线比较既直接比较真实PipelineOutput与新finalOutput，也单列gPhotonImage（off）/filteredSpecularRadianceHitDist（on）的radiance参考，不伪造同名旧finalOutput。
- CopyPass排在NRD前，因此复制filtered通道时会有上一帧时序；诊断同时记录PipelineOutput与每个候选buffer的逐值相等性/误差，不把通道注释当成实际选中证明。
- frame32实际读回表明：旧on/off两次的PipelineOutput RGB均与各自filteredSpecularRadianceHitDist逐位相等，maxAbsoluteError0；这一观察已写入`p6-legacy-rtpm-comparison.json`，无需猜测GUI索引。

## 修正后的新版契约

| 渲染器 | 最终RGB来源 | 额外albedo/SSPM权重 |
| --- | --- | --- |
| SSPM | filteredDiffuse × filteredSpecular × .05/(pi²*.08²) | 保留旧SSPM公式 |
| RTPM、NRDoff | gPhotonImage | 不再乘；保留旧平均/冻结 |
| RTPM、NRDon | filteredSpecularRadianceHitDist | 不再乘；NRD处理当前radiance |

新版report的 `composition.mode` 必须为radiance，`fluxSource` 必须与上表一致。`validate_rtpm.py` 强制该契约，analyze_capture按实际source检查RGB与有效深度/接收面mask。旧通用公式即使逐像素计算相符，也只证明代码与错误期望内部一致，不能证明RTPM迁移正确。

此前暗图保留为诊断：`p6-rtpm-full-off/`、`p6-rtpm-full-on-accepted/`、`p6-edge-final-*/`、`Debug/p6-rtpm-accepted/` 使用了重复albedo/SSPM权重；其对应两个旧聚合JSON的display验收已明确置为失败。最终panel不得使用这些暗图。AS probe、边界计数和raw gather证明独立于最终consumer，仍可复用。

新的small on/off严格RGBmask检查已通过，误差均0；默认3M32帧、Debug targeted及旧RTPM差异定量报告在新的radiance证据中分别记录。不是逐像素等价声明。
