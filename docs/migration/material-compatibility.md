# P2 材质、场景与兼容策略

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

固定版本：旧 HRender `a4722b0` 工作树（包括原未提交修改）；新引擎 Falcor 9.0 `759aad033ff610fb0d82c74f7e0a508d0096d5f2`。

本阶段提供桌面场景、真实 `IMaterialInstance` GPU 验证和隔离的旧采样诊断。这里的材质预览不是已经迁移的 SSPM/VBufferPM，也不代表新旧焦散算法图像等价。

## 1. 场景与资产

`data/HRender/scene-manifest.json` 列出全部入口。旧 `HRender/Data` 的 51 个本机文件已复制到 `data/HRender/scenes`；保留 water-caustic 的 LICENSE、pink_room 来源说明、Mug 源文件和原 README。非 `.pyscene` 资产与旧目录逐一验证 SHA-256 相同。新项目运行不需要访问旧项目目录。

| 场景 | 入口（相对于 data/HRender） | P2 变化 |
| --- | --- | --- |
| 最小材质探针 | `MaterialProbe.pyscene` | 新建，程序几何；漫反射、玻璃、法线贴图三种明确命名材质 |
| caustic-glass | `scenes/caustic-glass/caustic_glass.pyscene` | `Material` 明确改为 `StandardMaterial`；保持原几何、IoR=1.25、透射和光源数字 |
| water-caustic | `scenes/water-caustic/waterCaustic.pyscene` | 保持原 PBRT v4 资源及脚本；9.0 PBRTImporter 默认 `usePBRTMaterials=false`，仍映射 StandardMaterial |
| pink-room | `scenes/pink_room/pink_room.pyscene` | Mug 材质明确改为 `StandardMaterial`；保持房间、Mug 相对路径和动画关键帧 |
| Mug | `scenes/Mug/Mug.pyscene` | 新增独立桌面 wrapper，复用原 OBJ 与纹理；相机、光源为新验收场景参数，不能当作旧实验基线 |

旧 `.fscene`、`.blend`、`.dae`、`.stl` 是来源保存，不作为本阶段默认运行入口。51 个本机原始资产约 55 MB，没有上传到网络。复制文件不表示取得再分发许可，后续对外发布仍需按各资产原许可处理。

## 2. 9.0 API 与数据语义

| 旧用法 | 9.0 用法/规则 |
| --- | --- |
| Shader 直接 `StandardBSDF(sd, data)` 或 `getBSDF()` | `gScene.materials.prepareShadingData(v, materialID, V)` → `getMaterialInstance(sd, lod)` → `IMaterialInstance` |
| `sd.N`/旧 shading frame 字段 | `sd.frame` 是几何/插值框架；材质 normal map 后代表法线取 `mi.getProperties(sd).guideNormal`，不可用 `sd.frame.N` 代替 |
| `BSDFSample.lobe` | `BSDFSample.lobeType`；高 16 位可含 BSDF index，不得把整个打包字段当 lobe |
| 把 `eval()` 当纯 BRDF 后再乘一次 cos | `mi.eval(sd, wo, sg)` 已包含出射方向余弦，返回 `f * abs(dot(n,wo))` 的有效半球值；不可再次乘 cos |
| 按 PDF 再除一次权重 | `BSDFSample.weight` 已包含采样补偿；纯单 lobe 的非 delta 可验证 `weight*samplePdf ≈ eval`，混合材质应验证被选 component 的条件估计器，见下文 |
| 用 `evalPdf` 验证所有 sample 的概率 | delta 事件的 `evalPdf=0`，本次玻璃 delta sample 的 `pdf` 也为 0；需按 lobeType 与 weight 单独处理，不能做连续密度除法 |
| 对 `sample=false` 的输出继续传播 | `false` 时结果不具有公共有效性契约；将样本清零并结束该路径，不能沿用旧强制 valid |

CPU 侧必须给 ProgramDesc 添加场景 Shader modules、Type conformances 与 scene defines，再用 `scene->bindShaderData(var["gScene"])` 绑定场景。9.0 的 `Scene` 没有旧 `getParameterBlock()` 接口。资源/材质创建由应用持有的 `ref<Device>` 驱动；场景脚本的 StandardMaterial 构造器通过 PythonImporter 作用域内的活动 SceneBuilder 设备创建对象，这与全局默认设备不是同一概念。

9.0 的 `StandardBSDF::sample()` 在 diffuse/specular 混合材质中，返回被选 component 的 `weight=f_component*cos/(p_component*pdf_component)`，同时把输出 `pdf` 加上其它 component 的概率密度（`StandardBSDF.slang:291–300`）。因此 `weight*mi.evalPdf` 不等于所有 lobes 之和 `mi.eval`；不能将纯单 lobe 恒等式推广到混合材质。GPU 初测揭示了这一差异，validator 改为分别验证 sample/eval 的 mixture PDF 一致、选中 component 的条件估计器，以及独立 Frostbite+GGX 全量 eval；保留原阈值和原始 GPU 数据。

灯光参数首轮保持原数字。5.2 和 9.0 的 `PointLight::getPower()` 均使用 `luminance(intensity)*4*pi`，shader LightData 的 intensity 字段也保持同一布局；本阶段不做流明/坎德拉/曝光补偿。旧脚本 `openingAngle` 和 `penumbraAngle` 数字也保留，包括 pink_room 的原 `180.0`，由新引擎原 API 验证/限幅。材质与导入器、色彩空间及算法变更仍可能影响最终画面，不以参数数字相同推断新旧光照等价。

## 3. 旧引擎定制的隔离

实际旧代码中有四个影响采样的修改：

1. `Falcor/Source/Falcor/Rendering/Materials/BxDF.slang:433`：dielectric reflection/transmission lobe 的随机量固定为 `0.1f`。
2. 同文件 `:792`：组合 BSDF 的选择量固定为 `0.2f`。
3. 同文件 `:882`：`return true` 覆盖下面的 `return valid`。
4. `StandardBSDF.slang:155`：reference transmissive 方向设为 `-wiLocal`；删除原 0.5 混合 PDF 修正。

P2 冻结时，`Source/HRender/Shaders/LegacySampling.slang` 保留两个语义明确的固定 selector helper，并实现 `sampleLegacyReference()` 直穿诊断；没有修改 `Source/Falcor` 下的任何全局 BSDF。固定 selector 不能简单换成“前两维随机数为 0.1/0.2”的 sample generator，因为 5.2 和 9.0 的调用顺序、lobe 划分和权重已改变。

`compatibilityMode=0`：使用 9.0 原生重要性采样。`compatibilityMode=1`：用 HRender helper 进行 cosine reference 采样，透射材质直穿、保留最初 cosine PDF；这是有偏的兼容诊断。mode 1 的 metadata policyFlags=3，明确表示“旧 reference 诊断 + 未完成旧固定 selector/forced-valid 的完整复现”。

P2 探针的 compatibilityMode 1 **不是**旧 BSDF 的完整兼容模式。P3 实施时另增加共享 `sampleHRenderMaterial` 的 samplingMode 1，已接入两个固定 selector、旧 VNDF 映射和旧 delta transmission 权重；它与 P2 探针的 compatibilityMode 是不同参数，详情见 [P3 实施说明](P3-vbuffer-validation.md)。旧强制 valid 不直接启用，以免传播未定义样本。研究算法必须保留 native/legacy 双策略结果及原基线，不以本阶段材质探针代替算法回归。

## 4. 可执行 GPU 探针契约

Shader：`Source/HRender/Shaders/MaterialProbe.cs.slang`，entry `main`，thread group `(8,1,1)`。

`PerFrameCB` 是 32 字节：`uint4 materialIDs`（依次 ProbeDiffuse、ProbeGlass、ProbeNormalMapped、保留），接 `uint materialCount`、`uint sampleIndex`、`uint compatibilityMode`、`uint reserved`。

绑定 `RWStructuredBuffer<ProbeResult> gResults`，每材质输出两行，dispatch 的逻辑线程数量 `materialCount*2`。每行六个连续 float4，stride=96 字节：

| 偏移 | 字段 | 内容 |
| --- | --- | --- |
| 0 | guideNormalRoughness | normal map 后的 guideNormal.xyz、roughness |
| 16 | sampleDirectionPdf | sample.wo.xyz、sample.pdf |
| 32 | sampleWeightValid | sample.weight.xyz、sample 有效标记 |
| 48 | evalSamplePdf | sample 方向上的 `mi.eval` RGB、原生重要性 `mi.evalPdf` |
| 64 | evalDirectionCos | 指定测试方向的 `mi.eval` RGB、方向与 guideNormal 的 dot |
| 80 | materialInfo | materialID、sample.lobeType、isTransmissive、policyFlags |

第 0/1 行是漫反射、第 2/3 行是玻璃、第 4/5 行是法线贴图；偶数行测试 `wo=(0,0,1)`，奇数行测试 `wo=(0.8,0,0.6)`。视线为 normalize(0.2,0.1,1)。normal map 是本地生成的 2×2 RGB 线性贴图，RGB=(204,128,230)，并以 `useSrgb=False` 加载，便于发现贴图绑定/色彩空间错误。

漫反射测试不是简单套用 Lambert：9.0 默认 `DiffuseBrdfFrostbite`；探针设置 diffuse IoR=1 来消除 specular lobe。独立 CPU 参考明确计算 Frostbite diffuse 和一次 outgoing cosine，可检测 double-cosine 与旧纯 BRDF 假设。

## 5. 验证与后续边界

静态验证：

```powershell
python tests/hrender/verify_scene_assets.py --original D:/Thesis/HRender/HRender/Data
```

GPU readback 后验证（支持 HRenderApp 的完整 JSON 报告，或 schema JSON，或原始 576 字节 binary）：

```powershell
python tests/hrender/validate_material_probe.py build/migration-tests/report.json --mode 0
python tests/hrender/validate_material_probe.py build/migration-tests/report.json --mode 1
```

验收包括有限值、单位 guideNormal、有效 sample 方向、non-delta sample/eval PDF、纯 diffuse weight 契约、mixed 选中 component 估计器及完整 Frostbite+GGX eval、Frostbite 数值及 cosine、玻璃透射标志、normal map 法线变化、reference 透射直穿。完整应用/构建及逐场景运行由根迁移报告记录。

可选 `scene_import_smoke.py` 依赖部署正确的 Falcor Python 宿主。直接使用参考引擎的外部 Python 曾遇 USDImporter DLL 搜索路径问题；补充 PATH 后插件加载成功，但 Python 宿主 D3D12 device 创建失败，因此不能把那次尝试记为场景导入通过。最终应采用具有 Agility SDK 导出的原生 HRenderNew 应用逐场景验收。

P2 不包含 VBufferPM 终止表面记录、SSPM 光子发射/屏幕投影、RTPM Photon AS、NRD 历史稳定性，或旧基线像素/性能等价。这些仍属于后续阶段。
