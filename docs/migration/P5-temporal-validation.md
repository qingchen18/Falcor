# P5 NRD 时间行为量化

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

最终 A64/B32/C32 已在恢复旧参数、修复静态 motion 和 camera History 分类后完成。输入可比、有限性、非空图像、NRD reset 和静态 motion 硬门全部通过；移动后的暖/冷历史差异随时间减小。本文同时保留早期失败证据和验收边界。

## 固定参数与协议

场景：本机独立复制的 water-caustic；320×320、200,000 photons、seed=1337、samplingMode=1、focalLength=18mm、暂停场景时间。A/B 开启 NRD，C 关闭。镜头位移是 position 和 target 一起沿 x 平移 0.02。

- A：原相机预热 32 帧，frame 33 移动后静止，抓 frame 32/33/34/36/40/48/64。
- B：从相机 x-offset=0.02 冷启动，抓 frame 1/2/4/8/16/32。
- C：与 B 相同但关闭 NRD，同样抓 1/2/4/8/16/32。

`tests/hrender/quantify_nrd_temporal.py` 将 A(32+N) 对齐 B(N)，先比较 camera、预算、seed、采样模式、receiver mask、gPosW、depth、normal、albedo、throughput 和 raw flux。首个移动帧的 A motion vector 与冷启动 B 首帧不同属预期；其余静止帧才校验 mvec 一致。不能把输入不同造成的图像差异归因于残影。

输入容差预先固定：几何/材质 max absolute 1e-4；raw flux normalized RMSE≤1e-4 且 peak-relative差≤1e-3（允许 float atomic 累加顺序误差）；静止 motion vector max差≤2e-5。所有数据必须 finite，原始 albedo×flux 有正能量时 final RGB 不得全零。

额外硬门：A32 和每个 A/B snapshot 的 `nrdHistoryResets` 必须恒为 1；普通 camera translation 应保留历史供 NRD 重投影，不能通过隐式 reset 消除残影。每张静止 A/B/C snapshot 自身的 motion vector 绝对最大值必须≤2e-5，只有实际移动的 A33 例外。仅检查 A/B 向量彼此相等会漏过共同的静态偏置。

在可比输入上分别统计：A↔B 同 N、A↔B32、B N↔B32 的自身冷启动收敛、B↔C 不降噪输出。指标包括线性 RGB MAE、RMSE、reference-RMS 归一误差、P95 和 peak absolute，分整个有效 receiver、几何边缘代理区域，以及 A32 到移动后的同屏像素变化区域。后者是区域代理，不是严格折射 disocclusion ground truth。

## 必须恢复的旧 NRD 参数

逐项核查了活跃 RELAX_DIFFUSE_SPECULAR 的全部 32 个有效设置（SDK 默认加 constructor override），与 Falcor 9 官方默认仅有四项不同，加上一项 common threshold：

| 参数 | 旧研究值 | Falcor 9 默认 |
| --- | --- | --- |
| specularPrepassBlurRadius | 50 | 16 |
| disocclusionFixMaxRadius | 2 | 32 |
| atrousIterationNum | 3 | 6 |
| depthThreshold | 0.01 | 0.02 |
| disocclusionThreshold（属性百分比） | 0.01 | 2 |

属性百分比仍由官方适配器乘 0.01；旧 threshold 的 SDK 实际值为 0.0001。其余 28 个 RELAX 设置一致。完整冻结值见 nrd-effective-settings.json（历史归档：`nrd-effective-settings.json`，未随源码分发）。两侧 NRDSettings.h 和 NRDDescs.h 的 SHA-256 分别完全相同，证明未覆盖的 SDK 默认没有版本漂移。

旧 mWorldSpaceMotion=true 与旧 shader 写出的 screen float2 不匹配，新 adapter 的 false 是明确的语义修复。还修复了 miss/相机后方 terminal depth：给 NRD 的私有 depth 把无效值置于 denoisingRange 外，raw 资源保持可检查；最终合成也按正 viewZ/有效 mask 过滤。两种变化必须与旧行为差异一起报告。

在最终时间试验前，还修复了静态折射 terminal 的 motion 偏置：previous terminal 投影不能直接减 primary pixel；最终采用 previousUv-currentUv，静止时必须接近/等于 0。该值在移动镜面/折射路径上仍是 terminal-point 近似，不声称精确的光学 appearance motion。

## 保留的失败与前置证据

`build/migration-tests/Release/p5-temporal`：第一次 A64、B32 虽退出成功，finalOutput RGB 全零，但 filtered diffuse/specular 均有正数据，alpha=1。CPU 按同 mask 和公式重算 A64 的期望 RGB max≈45.7998，证明不是无光照或曝光。根应用确认旧 object 与新 Shader 绑定不一致，强制重编 DenoiseAndShade 后短 case 修复。该目录保留，不能用于时间质量结论。

`build/migration-tests/Release/p5-temporal-final`：修复 object 后 A64/B32 已完成，A CPU 最终公式校验 max error≈3.10836e-6，证明合成恢复。但随后核对发现仍用了 Falcor 9 默认的上述五个不同 NRD 参数，故它是参数恢复前证据，不是最终迁移验收。C 在发现差异后没有启动。

最终 A/B/C 必须在明确恢复旧五项参数后使用新的证据目录重新执行。上述冻结参数来自旧源码，恢复它们不是按新图像结果调参。

`build/migration-tests/Release/p5-temporal-legacy-settings`：五项设置和 static-motion 修复后 A64/B32 已完成。A32 的 motion 绝对最大值 5.960464477539063e-8，证明静态折射偏置消除。但 A32/A33 的 NRD reset 计数为 2，A64 为 3，暴露 camera `History` 标志被误当作真正参数改变。Falcor 9 的 `Camera::beginFrame()` 在运动后一帧报告 `History`，`Scene::updateCamera()` 又把它归入 `CameraPropertiesChanged`。应用把该聚合标志作为 reset 条件，导致额外切断历史。故这一轮只作为诊断证据，C 未启动，不能用其图像证明正确的时间重投影。

修复应按 camera 的实际 `Frustum|Aperture|Exposure|FocalDistance` 分类，而不按含 `History/Jitter` 的聚合 scene 标志失效历史；`CameraSwitched` 仍需失效。最终试验另存 `p5-temporal-accepted`，必须先通过上述硬门，再解释时间误差曲线。

## 最终执行结果

`build/migration-tests/Release/p5-temporal-accepted/temporal-quantification.json` 是最终量化结果，`passed=true`、`inputsComparable=true`、`temporalContractsPassed=true`。A32 静态 motion 绝对最大值为 5.960464477539063e-8；所有 A/B snapshots 的 `nrdHistoryResets=1`，包含移动后的帧。每个静止 snapshot 的 motion 均通过绝对值硬门，raw geometry/material 和 raw photon flux 通过原先冻结的输入容差，没有为本轮结果调宽阈值。

下面是暖历史 A(32+N) 与冷历史 B(N) 在同一个已移动镜头下的线性 RGB normalized RMSE（百分比）：

| 移动后帧 N | 有效 receiver | 几何边缘代理区 | 同屏变化代理区 |
| --- | --- | --- | --- |
| 1 | 12.62% | 12.24% | 12.20% |
| 2 | 10.71% | 10.54% | 9.95% |
| 4 | 5.52% | 4.72% | 5.89% |
| 8 | 4.38% | 3.63% | 4.60% |
| 16 | 3.40% | 2.62% | 3.35% |
| 32 | 2.29% | 1.99% | 2.75% |

曲线图保存在同目录 `temporal-convergence.png`。三组最终结果的 final RGB 都有 6,718 个非零 receiver 像素，所有捕获 raw 数据有限；独立 CPU 合成公式的最大绝对误差 A/B/C 分别为 3.38e-6、3.57e-6、2.90e-6。各组 `numeric-audit.json` 和 `finalOutput-linear-reinhard-srgb.png` 保存数值及同一 Reinhard+sRGB 映射的预览。

B32 与 C32 的 receiver normalized RMSE 为 21.70%，这只衡量降噪改变了多少结果；C 是原始光子估计而非物理真值，不能把二者相差直接解释为降噪质量提高或降低。A64 与 B32 仍有 2.29% 差异，说明保留的历史没有在 32 个移动后帧内完全相同，不应声称完全无残影。本实验验证的是这一静态 water 场景、0.02 镜头平移和固定预算下的可比输入、正确历史保留与时间收敛趋势；不替代任意动态折射场景的精确 appearance motion、主观质量或全分辨率性能验收。
