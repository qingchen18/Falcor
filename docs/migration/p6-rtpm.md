# P6：RTPM 功能通过，旧新画面差异待验收

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

最终依据是 `p6-radiance-validation.json`。RTPM 的公开光子 AS、两类收集、容量与空集合安全、实际 NRD 执行及正确的 radiance 最终显示均通过实机检查。与旧 RTPM 的原始辐射仍相差约 22%，尚未完整定量归因，因此不声明图像等价或效果验收完成。

旧工程和参考 `D:\Project\Falcor` 保持只读。旧当前源码在隔离目录重建后生成的 32 帧证据见 `baseline/validation.json`，不把历史 exe 当成当前源码的产物。P0 最终完整 hash 与 dirty diff 核验见 `baseline/preservation-check.json`。

## 算法与修正

实现位于 `Source/HRender/Passes/RTPM.{h,cpp}`、`PhotonAccelerationStructure.{h,cpp}` 和 `Shaders/RTPM/`。

- 保留旧 mode1 重要性采样、10 次反弹、LS+D 分类、全局 0.3 接受概率及补偿、roughness0.5 分类、luminance roulette、焦散/全局半径 0.01/0.09。
- 固定 slot0 焦散 mask1、slot1 全局 mask2；AABB24B；flux/direction 为 RGBA32Float，slot 映射 `(index/512,index%512)`。BLAS 单 geometry，primitiveIndex 即光子索引，TLAS 空类保留 inactive 实例位置。
- 使用 Falcor9 公开 AS 构建 API、同步和屏障。先计数再检查写入范围；默认容量不足则同帧同 seed 扩容并重发，显式溢出清空输出且不建 AS。消除旧一过尾写入、随机 seed 纹理越界和固定 2160×1080 覆盖。
- analytic 使用 active compact index，emissive 使用真实 triangle index；按每个源实际光子数与方向 PDF 归一化。保留旧光源预算策略，同时消除 dispatch padding 税。
- 2×2 收集累计 `BSDF.eval*flux/(pi*radius²)`，全分辨率最近邻读取并乘 gThp。gSpec 写当前 radiance，gPhotonImage 对 frame0..8 平均后冻结。相机/场景/配置变化重置；旧 Scene CameraPropertiesChanged 包含历史变化，改为只消费实际移动、切换或 ResourceManager 的光学 history 无效标志。

RTPM 的收集结果已经包含接收面 albedo 与 BRDF。最终 NRDoff 直接显示 gPhotonImage；NRDon 直接显示 filteredSpecularRadianceHitDist。详细旧调用链及实际 PipelineOutput 消费证据在 `p6-display-contract.md`。

## 最终实机运行

RTX4070Laptop、D3D12、seed1337、mode1。以下 Release exe SHA256 为 `d94546e21cc2b045b1168ba1130c2189b6f411a2c0c864e5219cee89b2081250`；Debug 为 `f64d7f706b795af1847c21124b1039275e22afaf88e83f07f9f52ed139a800ba`。后续仅修 UI 的构建另记来源，不替换这些已运行证据的 SHA。

| 案例 | GPU 计数与 history | 实际结果 |
| --- | --- | --- |
| Release small on/off，65,536 光子，320×200，12 帧 | counts[34354,15861]，generation/AS 各1，零 dropped；on reset1 | raw RGB和2063.580095；off final2063.580274，on final1972.291443 |
| Release full off，3M 光子，1322×1362，32 帧 | counts[1579860,715687]，capacity[1738240,1500160]，generation/AS 各1，零 dropped | raw93326.038490，final93326.046364 |
| Release full on，同配置 | 同计数；NRD reset1 | raw93326.038490，final92252.629158 |
| Debug on，65,536 光子，320×200，12 帧 | counts[34354,15861]，generation/AS 各1，NRD reset1 | raw2063.580095，final1972.291443 |

上述 5 次独立进程全部 exit0，raw/final 有限非黑，`composition.mode=radiance` 且通道正确，逐像素有效面/深度 mask 后直接 RGB 最大误差均为 0。默认 on/off 的 raw float32 数组完全相同。NRD 属性实际读回确认旧 5 项覆盖：specularPrepassBlurRadius50、disocclusionFixMaxRadius2、atrousIterationNum3、depthThreshold0.01、disocclusionThreshold0.01，screen-space motion 与 ReLAX DiffuseSpecular 已启用。filtered 与 float16 bypass 最大差1.36035，证明实际执行过滤。

正确预览在 `build/migration-tests/Release/p6-radiance-full-{on,off}/finalOutput-linear-reinhard-srgb.png`，已实际查看。原像素顺序，线性 RGB 先非负截断，再 Reinhard 与 sRGB；不改变曝光、取景或尺寸。命令、退出码、exe/源文件/raw SHA 在最终 JSON 中保留。

## 独立机械与分支证明

这些证明的旧 exe SHA 各自保留，不混充最终显示验收：

- Release `p6-as-probe` 和 Debug `p6-as-probe-accepted`：双类、单焦散、单全局保留 slot1、全空、扩容、同存储重建，共6组54条查询射线，mask/primitive/instance 与拒绝 overflow 后旧 AS 保留均通过。
- Release `p6-edge-final-*`：65k 三 mask raw 分解 both2063.580095=caustic735.456201+global1328.123894，最大误差1.1921e-7。100k 发射/容量512 的 count[52848,23381]、dropped[52336,22869]，ASbuild0，raw/输出清零。无灯分支 count0、无过期辐射。
- `PhotonEmissiveOnly.pyscene` 为无 analytic light 的纯 StandardMaterial 本地夹具。SSPM 真实 emissive65,536、globalHits11,578、screenDeposits6,617；RTPM count[0,11412]、AS/generation各1、raw RGB和5700.4982，证明发光三角形分支及单 global slot1 实际执行。该轮 RTPM 的旧 final consumer 不作最终显示接受。

此前 `p6-validation.json`、`p6-filtered-validation.json` 已明确置 display 验收失败：它们曾错误接受 SSPM 的 `albedo*flux*.05/(pi²*.08²)` 用于 RTPM，重复乘颜色与权重，导致暗图。相关目录和报告保留诊断，不能出现在最终验收面板；其 raw/AS/容量检查可独立使用。修正后的来源必须是 `p6-radiance-*`。

## 与旧 RTPM 的真实比较

定量数据在 `p6-legacy-rtpm-comparison.json`，只比较 P0 的 `rtpm-static-on/off/frame-32` 与新版 full on/off，不使用 SSPM 代替 RTPM。旧 PipelineOutput 实际非黑，并与旧 filteredSpec RGB 逐位相等；此前误读 frame1 初始化值为 frame32 全黑的断言已撤销。旧实际预览为 `build/migration-baseline/runs/rtpm-static-on/frame-32/PipelineOutput-linear-reinhard-srgb.png`。

两版 scene script 字节 SHA 相同；相机18mm、位置与灯源参数相同。原坐标共同有效接收面122350像素，ROI `[486,504,836,854)`；新版接收面没有落在旧1080行覆盖之外，所以本视角差异不能归咎硬编码覆盖。

| 共同有效接收面比较 | 旧 RGB和 | 新 RGB和 | 新/旧 | MAE |
| --- | --- | --- | --- | --- |
| NRDoff 原始 gSpec | 76273.535104 | 93326.038490 | 1.223570 | 0.049674 |
| NRDoff 实际 PipelineOutput/final | 76246.037079 | 93326.046364 | 1.224012 | 0.049726 |
| NRDon 实际 PipelineOutput/final | 75853.977856 | 92252.629158 | 1.216187 | 0.047725 |

逐层排除：共同面的 gThp 和 diffuse albedo 各367050个RGB分量完全相等；normal/oct+roughness 最大差5.96e-8，position 的逐轴 MAE 约2.5e-7至5e-7。偏差已存在 raw gather，因此不是最终合成或 NRD 导致。平均前后相对差约8e-8，也不能解释22%。

旧焦散默认容量750080，Generate 使用 `min(index,MAX)` 将超限写到一过尾，静态只在 frame0 生成/建 AS 且不扩容。新版实际焦散1579860，扩容到1738240，能合法保存更多焦散。这是有源码支持的方向性机制，但旧 counter/AABB/Flux/Dir 没有捕获，不能据此定量宣称解释了22%。旧源码单灯分配3000001、padding3006464，相对新版实际3M 的归一化差约0.2154%，单独不足解释差异；旧运行时光源 buffer 未捕获。

旧 gLinDepth 是 `distance(ObjectRayDirection(),sd.posW)` 的累加值，新版为标准 camera viewZ；共同面均值分别3.227732和7.330158。该值只进入 gather alpha，不解释 raw RGB 偏差，但 NRD 深度语义不同会影响 filtered 比较。此外旧 on/off seed 不同，新 RNG、Falcor BSDF 的合法性分支及 NRD 引导契约也有变化，未做匹配随机序列校准。两侧 NRD SDK 均为 3.1，不能归因于 NRD SDK 升级。

独立源码复核未发现默认 FrostbiteDiffuse 的统一能量、π 或 cosine 因子变化：旧新都有1/1.51能量项，GGX correlated/specular公式也一致；9新增几何侧有效性检查。本轮没有同输入双版本 GPU eval 校准，所以不能据源码相似就认定 BSDF 数值相同。

当前结论是功能与安全验证通过，最终消费者正确；旧新备用 RTPM 仍有未完整归因的效果差异，需要继续效果验收。未转置、调参、拟合曝光或用背景稀释后的 MAE 宣称等价。
