# SSPM 表面感知版本：预先冻结的验收方法

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

本轮先完成确定问题修复及不调用 NRD 的空间重建。新路径使用 `--renderer sspm-adaptive`，原 `--renderer sspm` 保留为对照。时间累积、引导发射、屏外 receiver 覆盖和完整通用 BSDF 渲染不作为本轮已完成能力。

## 原版本保护

优化开始前，按 `docs/review/sspm-review-evidence.json` 的既有列表冻结 35 个 `Source/HRender` 文件，逐个 SHA256 与审查快照一致。另保全 README、启动脚本、Release/Debug EXE、未提交修改和源码 ZIP。没有提交、重置或清理工作区。

证据在 `build/sspm-optimization/baseline/manifest.json`。`baseline/runtime/Release` 为独立旧运行目录，包含 4,463 个文件、约 511 MB 的 DLL、插件、Python、数据与部署 shader，其哈希见 `runtime-manifest.json`。运行旧版必须令 `FALCOR_DEVMODE=0`，否则 Falcor 会优先读取已优化的 Source shader，旧 EXE 就不再构成旧算法对照。

## 验证层次与判定

1. **实现一致性**：独立 Python 从 `.bin` 读取原始 HDR 数据与 RG32Uint surface ID，枚举完整方形支持域复算核；并以捕获的行矩阵复算几何检查后的四 tap 查询、`Le_accum + T × rho × E / pi`。这证明实现遵守约定，本身不证明物理正确。
2. **独立物理参照**：纯 Lambert 平面、已知各向同性点灯、无其他光源，使用解析出射亮度检查单位和平均能量。逐 bin 功率/光子数比对已知的 `4 pi I/N`，避免把随机命中率和发射归一问题混在一起。
3. **几何和生命周期边界**：相邻相同法线、相同深度、不同 surface ID 的人工功率分布必须零跨面泄漏；同 ID 折面另测法线/平面约束。无灯、可见发光体、非单位相机 throughput、resize/reload 都需要实际 GPU 输出。
4. **保留原版**：隔离旧运行目录与新运行目录使用同一场景、seed、分辨率、光子数和帧数。几何/材质通道要求逐值相同；raw photon 和最终输出允许浮点原子求和顺序造成的微小误差，线性相对 RMSE 上限 `1e-5`。
5. **画质和速度**：固定取景与显示变换，比较旧版 NRD 开/关和新版本。报告可见覆盖、焦散细节、噪声、世界 ROI 平均亮度、GPU P50/P95，而不是只给单帧 FPS 或一张平滑截图。
6. **固定半径消融**：同预算、seed、材质与单位下，分别设置 `minRadius=maxRadius=3` 和 `=7`，与自适应 1..7 比较。只有这样才能把改进归因到自适应，而不是把新发射估计或单纯扩大核的收益算给自适应。
7. **薄片正反面和掠射接收**：法线使用与当前入射方向一致的 oriented geometric normal，避免同一 surface ID 的不透明薄片正反面互相沉积。接收面几何检查保留投影、ID、法线和平面约束，不用 `distance²/area` 的各向同性阈值否决掠射长条像素中的合法命中。

在看到新 GPU 结果之前冻结以下门限。失败保留原证据并说明原因，不调整曝光、阈值或 ROI 来掩盖问题。

| 检查 | 门限或报告要求 |
| --- | --- |
| 真实预算和 padding | launched=allocated；零 padding 不得发射；纯点灯每 bin 的功率/光子数相对理论误差≤1e-4 |
| CPU 核与 GPU 核 | 选取有效、边缘和随机 receiver；逐值误差≤3e-5+1e-4×参考绝对值 |
| 最终合成 | 所有像素对独立四 tap 查询及 T/rho/Le 公式误差≤3e-5+2e-4×参考绝对值 |
| 人工隔墙功率 | 另一 surface 的贡献为零；仅允许明确的浮点运算误差 |
| 零光子 bin | 有效接收面积仍进入分母，不能只除有光子的 bin 面积 |
| 可见发光体 | 无额外照明时，线性 RGB=(2,1,.5)，绝对误差≤1e-5 |
| 无灯/resize/reload | 黑场、计数闭合、资源尺寸正确；NRD resets 始终为零 |
| 解析平面高预算 | 同世界 ROI 的多 seed 平均亮度相对解析值目标≤2%，同时报告 seed 离散程度；达不到则不宣称能量校准完成 |
| 预算/分辨率扫描 | 报告 16,384/16,385/65,536/65,537/200k/3M 各三 seed；256/512/1024 同 FOV/同世界 ROI。核像素上限相同意味着世界支持域不同，须单列其偏差，不能直接当作严格分辨率不变性证明 |
| 性能 | 640²、200k、96 帧，前16帧不进入统计；缓存、每帧独立再生成、持续平移三种情况分开报告；禁止其他 GPU 工作负载并行 |

## 解析 fixture 的约束

`AdaptiveLambertPlane.pyscene` 使用 IOR=1、roughness=1、metallic=0，地面 y=0，反照率 `(0.6,0.4,0.2)`；点灯位于 `(0,2,0)`，强度 `(16,12,8)`。世界 ROI 为 `|x|<0.5, |z|<0.5`。无环境、无发光材质、无玻璃、无额外几何，排除额外光路：

`L_o(x,z) = rho × I × 2 / [pi × (x²+z²+4)^(3/2)]`。

每个发射 photon 的总功率为 `Phi=4 pi I/N`。对于此场景，接收面只命中一次且没有额外 BSDF 功率乘法，捕获的 global bin RGB 应等于 `Phi × binCount`。这既能发现 padding 亮度错误，也能发现沉积时额外乘接收余弦。空间核的局部平滑偏差和点过程采样方差仍由解析亮度比较衡量。

解析 ROI 从捕获的相机矩阵逆投影、与已知 y=0 平面求交后定义，与 `gPosW` 或 atlas/query 是否成功无关。主指标统计整个 ROI，遗漏覆盖按真实黑色计入；成功 query 子集的均值仅作为定位诊断，同时记录 terminal missing、atlas invalid、query missing 数量，不能以成功子集替换主指标。

自适应核在第一次观察到 count 达到 target 时停止，带宽与随机 count 相关，有限样本下可能产生停止选择偏差。逐类抽样复算 radius、count、supportArea，并区分 minimum 固定半径、target 决定的中间半径、达到 maximum 仍不足 target 等情况。`sspmIrradiance.a=max(rc,rg)` 不能当作 global 或 caustic 的单独半径；尤其空 caustic 类会令 alpha 始终等于 maxRadius。不能套用连续 k-nearest 估计的简单修正因子来宣称离散方形核无偏，应看固定半径消融和解析参照。

预算与分辨率结果按核配置分别聚合，重复 seed 不计为独立样本。三 seed 报告均值、标准差、最大/最小相对误差及2自由度 Student-t 区间（系数4.30265），该区间只描述所选 seed 的变化，不覆盖估计偏差。3M 高预算的2%目标要求至少3个独立 seed且整个 ROI 完整覆盖，否则明确标记未满足或证据不足。

v4 首轮解析结果中，256²/512²的三seed均值在2%内，1024²的均值约高4.73%～4.77%，原2%目标未通过；所有解析ROI覆盖完整。追加 `resolution-fixed2-1024-s1337`、`-s2112`、`-s2917` 三例，以同3M/1024²、同seed、同场景，仅 `minRadius=maxRadius=2` 定位带宽选择与单位问题。追加试验使用独立prefix，保留原自适应失败证据，不作为替换或降低原门限；本轮不引入未经验证的常数修正或cross-fit结构改动。

追加 fixed2 的三seed均值解析误差为 `[-0.1673%,-0.2079%,-0.2079%]`，完整ROI覆盖100%，通过原2%目标。与自适应1024的正偏对照，证据支持有限target-count带宽选择是该偏差的主要来源，不能归咎于发射padding或通过调曝光解决。原自适应1024失败点在能量图中保留，固定半径控制用独立菱形点表示；数据见 `build/sspm-optimization/fixed2-summary-v4.json`。

`AdaptiveSplitSurface` 测实例和材质边界，`AdaptiveVisibleEmitter` 测直接发光合成，`AdaptiveTintedGlass` 保证路径 throughput 非单位。TintedGlass 首先验证捕获数据的完整合成，不把未经单界面验证的 dielectric 传输约定当作已证明的物理正确性。

`AdaptiveThinSheetBacklight` 使用同一实例、同一材质的一张不透明薄片，摄像机在 +Y 面，唯一光源在 -Y 面；两面的位置和 ID 完全相同。要求实际发射和 diffuse 命中非零、几何拒绝非零，但 front atlas 的沉积计数和最终 RGB 严格为零，排除正反面串光。

## 工具

`tests/hrender/validate_sspm_adaptive.py self-test` 只运行 CPU oracle；它对常量场、边界、零光子面积、surface/normal/plane 隔离做确定测试。GPU 证明必须另有真实捕获，不能将 CPU 自测通过写成 GPU 验收完成。

`tests/hrender/run_sspm_adaptive_acceptance.py` 默认仅写计划，不启动 GPU。示例：

```powershell
$env:PYTHONIOENCODING='utf-8'
python tests/hrender/run_sspm_adaptive_acceptance.py --suite functional --suite legacy --prefix adaptive-v1 --execute
python tests/hrender/run_sspm_adaptive_acceptance.py --suite budget --prefix adaptive-budget-v1 --execute
python tests/hrender/run_sspm_adaptive_acceptance.py --suite performance --prefix adaptive-performance-v1 --execute
```

可用 `--case` 精确选择案例，`--configuration Debug` 做定向 Debug 检查。每个案例保留命令、EXE 和 fixture 哈希、进程退出码、日志、raw 捕获、验证结果。已存在的结果目录不会覆盖；重试必须使用新 prefix。

GPU 时间来自 timestamp；同步 profiling 模式每帧有一次 CPU/GPU 同步，其 CPU FPS 不能代表正常 UI 交互 FPS。启动/JIT 编译、捕获、PNG/EXR 写盘不作为稳态 GPU 速度证据。静止缓存很快也不意味着动态再生成同样快。

另设原验收分辨率的动态负载：`full-performance-moving-sspm-nrd0`、`full-performance-moving-sspm-nrd1`、`full-performance-moving-adaptive-nrd0`，1322×1362、3M、48帧、warmup8、每帧相机平移0.002。可用 `--case` 另prefix单独执行。结果同时记录实际场景、focalLength、最后一帧terminal/atlas填充率；640²低覆盖场景的数据不能推广为任意复杂度下的实时速度。pipeline GPU时间不包含pass范围外的scene update、UI和present，不等同于完整交互帧时间。

2026-10-22 的性能样本与后台游戏 GPU 负载时间重叠，仅保留为探索数据；原始计时和失效原因不删除。用户于 10-23 退出游戏后，以新 prefix 重测；完整结果见 [验收记录](SSPM-Adaptive-Acceptance.md) 和 计时有效性证据（历史归档：`gpu-benchmark-validity.json`，未随源码分发）。

首次空闲环境复测仍发现短预热后的 GPU 时钟变化，因此另设延长复测，保留首轮而不混合统计：缓存三例反序运行 4096 帧、剔除前 1024 帧，动态九例反序运行 512 帧、剔除前 256 帧。动态包含每帧重生成和移动；移动步长仍为 0.002，轨迹比原 96/48 帧实验更长，各实现使用相同延长轨迹。默认案例和数值容差保持不变；仅通过 `--performance-frames`、`--performance-warmup`、`--reverse-order` 覆盖本次计时计划，并保存实际命令。

`analyze_sspm_performance.py` 只读 JSON：核对完整帧序列、预热和有效样本数、正且有限的时间、总时间与 pass 之和、光子/核执行次数、EXE SHA；另报告前后半程和四分位中位数。该工具通过只证明记录一致，不自动证明后台空闲、同画质提速或真实交互 FPS。未锁定 GPU 时钟，剩余漂移与场景覆盖率必须随主 P50/P95 一并报告，不能挑最后一段替换主统计。

画质展示保留完整六格图，额外提供六格细节图。细节 crop 取全部六幅图的 terminal、非零照明和可用 atlas 支持的共同 union bbox，向外保留8像素，所有输入使用同一 crop 并在图上标坐标。内部黑洞全部保留，近邻放大用于观察原像素；曝光始终1，使用统一 Reinhard+sRGB，不修改相机或场景。

## 不应混淆的结论

原 SSPM 含研究缩放和旧接收余弦，新算法重新定义 incident power/area 的量纲。两者亮度不同不能单凭接近旧图断定新算法正确或错误。旧图用于保留行为和用户视觉对照，解析场景用于校准单位；高预算新 SSPM 仅作为相同模型下的噪声/重建参照，不自动成为复杂焦散的真实图像。

有限单层 receiver atlas 会丢失屏外、被不透明表面遮挡但经折射可见的接收面。几何 gate 可以减少漏光，但不能创造缺失的照明覆盖。验收必须报告 query miss，不允许把黑洞裁掉后声称整体误差下降。

四 tap 查询在几何拒绝后只剩极小有效权重时，直接归一会把投影浮点误差造成的邻居贡献放大成完整亮度。v4 使用 `totalWeight>1e-4`，但原分辨率移动相机捕获仍出现不同浮点算子选择相邻 tap 的失败；旧失败数据继续保留。

v5 在 report 的 `composition` 明确标记 `queryStabilityVersion=2`、`primaryPixelQuery=true`、`minimumQueryWeight`。投影和4tap几何检查保留；只有 `gPathInfo.x==1` 的直接primary终点使用原像素的精确整数 texel，折射/镜面终点仍按世界位置投影。有效权重须大于 `max(1e-4,16×float32epsilon×max(width,height))` 才归一，否则本次 irradiance 为零：640²约为0.001220703125，1322×1362约为0.002597808838。它是本轮分辨率范围的数值稳定预算，并非所有高条件数场景的通用误差界。

CPU oracle 按 report 版本选择合同；没有版本字段的v4捕获继续使用旧门限和原投影，不套用v5规则。投影保留float32以匹配离散tap选择，功率/面积和颜色参考仍使用float64累加；RGB误差容差完全不放宽。CPU自测覆盖primary坐标稳定、折射投影保留、分辨率门限及旧版本兼容，但v5必须另有真实GPU关键案例，不能用v4通过项冒充v5运行通过。v5另记录计数器wave归约策略；其正确性以发射/沉积计数和raw功率闭合证明，功率和核数学未因此改变。
