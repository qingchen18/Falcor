# HRenderNew：P0–P6 迁移验收

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

2026-10-22。项目已在 **`D:\Thesis\HRenderNew`** 独立实现 P0–P6，并完成 Release/Debug 构建及定向 GPU 验证，可以开始桌面效果验收。旧 `D:\Thesis\HRender`、原有 `Start.cpp` 修改和 `D:\Project\Falcor` 参考工程均保留。VR 不迁移。

本次“完成”指迁移实现、构建和下述功能检查完成；**新旧图像尚未达到等价验收**。SSPM 最终能量有约 −0.7% 至 −0.8% 的差异；RTPM 约 +22%，具体比较边界见下文。没有为了靠近旧截图修改曝光或拟合权重。

## 直接启动

PowerShell 7：

```powershell
Set-Location D:\Thesis\HRenderNew
.\tools\run-hrender.ps1
```

默认启动 SSPM 水面焦散。使用 `Renderer` 切到 RTPM，`NRD` 开关比较降噪前后，`Display` 查看中间资源，`Sampling` 保留 `HRender legacy importance` 用于旧实验对照。`Load scene` 加载迁移后的场景；默认桌面相机接收键鼠输入。首次 shader 编译需等待。

固定参数启动两条验收管线：

```powershell
.\tools\run-hrender.ps1 --renderer sspm --width 1322 --height 1362 --seed 1792674515
.\tools\run-hrender.ps1 --renderer rtpm --width 1322 --height 1362 --seed 1337
```

两者默认预算均为 3,000,000 photons，采样模式 1，水箱镜头 18mm，默认开启 NRD。启动脚本无参数时选择 SSPM；直接执行 exe 无参数时是材质诊断预览，需要显式 `--renderer sspm` 或 `rtpm`。

可执行文件：`D:\Thesis\HRenderNew\build\windows-vs2022\bin\Release\HRenderNew.exe`。源码入口和运行说明见 `README-HRenderNew.md`。本轮已启动 Release SSPM 桌面窗口，并检查窗口响应及新项目 Falcor/NRD 模块路径；全部交互控件仍需本次人工验收。

## 完成内容与证据

| 阶段 | 已实现并验证的内容 | 证据，相对新项目根目录 |
| --- | --- | --- |
| P0 | 冻结旧源码/修改/资产；隔离重建 5.2；8 组、256 帧、558 份捕获 | `docs/migration/baseline/validation.json` |
| P1 | Falcor 9 桌面 SampleApp、独立 CMake、单相机、去除应用 VR 依赖；Release/Debug | `Source/HRender/CMakeLists.txt`、`build/windows-vs2022/build-hrender-ui-final-{release,debug}.log` |
| P2 | 显式 Device、CPU/GPU 所有权、29 个旧资源契约、材质/资源 GPU 探针、5 个场景导入 | `docs/migration/resource-contracts.md`、`material-compatibility.md`、`data/HRender/scene-manifest.json` |
| P3 | VBufferPM 镜面/折射传播到终止表面、独立直线深度、guide/throughput 输出和两种 importance 模式 | `docs/migration/P3-vbuffer-validation.md` |
| P4 | 独立 SSPM：生成→投影→7×7 累积→重映射→合成；原子累加、边界和生命周期处理 | `docs/migration/P4-SSPM.md`、`build/migration-tests/Release/p4-edge-accepted-summary.json` |
| P5 | NRD 3.1 适配、恢复旧五项设置、明确显示、原始输入保留、真实历史重投影实验 | `docs/migration/P5-temporal-validation.md`、`nrd-effective-settings.json` |
| P6 | 公共 Photon AS、双类 BLAS/TLAS、mask/index、空集/扩容/溢出、完整 RTPM 与正确 radiance 显示 | `docs/migration/p6-radiance-validation.json`、`p6-display-contract.md` |

原项目 8,988 个 tracked 文件、51 个资产、156 个历史运行文件及工作区 patch 的复核全部通过，未发现写入变化。51 个资产独立复制；非场景脚本内容按哈希保持，4 个旧 `.pyscene` 已迁移到 Falcor 9 API，新增材质探针组成 5 个 manifest 场景。没有 reset/clean 旧工程，没有提交或推送新工程。

固定基础为 Falcor 9.0 `759aad033ff610fb0d82c74f7e0a508d0096d5f2`；VS2022/MSVC 19.44、Windows SDK 19041、仓库固定 Packman 依赖、Slang 2025.13.2、Python 3.10.11。实际 GPU：RTX 4070 Laptop 8GB、D3D12。系统 Python/NumPy 只用于 raw 数值审计，应用扩展使用固定 Python。CUDA 被工具链检测到，本轮未作 CUDA 或 Vulkan 运行验收。

## 效果对比

旧新 SSPM、RTPM 同一区域对比（历史归档：`HRenderNew-效果对比.png`，未随源码分发）

图中均为原 1322×1362、3M 光子、第 32 帧；截取预先冻结的水箱 ROI：`x=486,y=504,w=350,h=350`。所有图使用相同 `max(RGB,0) → Reinhard → sRGB`，没有曝光调整、转置或按新版重新选区。上排是旧/新 SSPM+NRD，中排是新版 SSPM/RTPM 关闭 NRD，下排是旧/新 RTPM+NRD。完整 HDR 和 `.bin` 在 `build/migration-tests` 与 `build/migration-baseline/runs`，PNG 只用于观察。

### SSPM：位置和能量接近，最终图像尚不等价

在读新版数据之前，先冻结旧版三次静止运行的观察范围。该范围是三个样本的实际范围，不能当作置信区间。

- 新版 raw photon RGB 均值均在旧三次观察范围内；共同终止面 ROI 的 RGB 能量比约 `[0.999534, 0.999504, 1.000265]`。
- 新旧共同 122,350 个终止表面像素，albedo RGB 逐值一致。旧版另有 148 个被新版拒绝的无效采样像素。
- NRD 后最终 ROI 的 RGB 比为 `[0.992981, 0.992179, 0.992700]`，约低 **0.70% / 0.78% / 0.73%**，超出旧三次观察范围。共同输出覆盖内的 RMSE 为 0.031457，旧三次最大两两 RMSE 为 0.003145。
- 同一静止场景 32 帧只生成一次光子图，NRD 历史只初始化一次；7×7 gather 和最终公式均通过独立 CPU 校验。生命周期中的 resize、移动、重载、NRD 切换、零光源、clear-only、bilateral 分支均有 GPU 检查。

新版修正了并发丢光、越界种子、无效采样、view Z 和运动向量语义。旧深度均值 3.22773 改为真实 view Z 7.33016；新版静止 motion 最大约 6.25e-8。最终差异同时涉及这些修正与随机流，尚未逐项定量归因，不能只归结为 NRD SDK。原 SSPM 7×7 屏幕核和归一化常量仍保留，所以变更分辨率会改变屏幕核的世界范围。

证据：`build/migration-tests/baseline-comparison/sspm-full-on-accepted-vs-old.json` 和 `sspm-full-on-accepted-guides-vs-old.json`。

### NRD：历史保留与收敛已验证，仍有残余差异

两边 NRD 都是 3.1，恢复旧研究设置：specularPrepassBlurRadius=50、disocclusionFixMaxRadius=2、atrousIterationNum=3、depthThreshold=0.01、disocclusionThreshold=0.01。另将二维 screen motion 明确设置为 `worldSpaceMotion=false`。静止折射路径的 motion 偏置和 Camera History 误触发 reset 已修复。

NRD 镜头移动后时序量化（历史归档：`HRenderNew-NRD时序.png`，未随源码分发）

320×320 / 200k 的固定实验：A 预热 32 帧，第 33 帧镜头平移 0.02；B 从相同新镜头冷启动；C 是同镜头关闭 NRD。A/B 的 raw 几何、材质、光子 flux 通过原先冻结的可比输入门限，NRD reset 全程恒为 1，未通过重置历史掩盖差异。

移动后第 1/2/4/8/16/32 帧，暖/冷历史 receiver normalized RMSE 为 **12.62% / 10.71% / 5.52% / 4.38% / 3.40% / 2.29%**。几何边缘代理区最终 1.99%，同屏变化代理区最终 2.75%。该结果验证历史保留和收敛趋势，**不证明完全无残影**；运动折射/镜面仍使用 terminal-point motion 近似，没有精确 appearance-motion 真值。

### RTPM：完整备用管线可运行，能量差异更明显

最终 Release 的 NRD on/off 均以 3M、1322×1362、32 帧运行：焦散/全局光子数 `[1579860,715687]`，容量 `[1738240,1500160]`，dropped `[0,0]`，光子生成和 AS 构建各一次；NRD on 历史初始化一次。54 条人工射线验证 AABB/24-byte stride、mask 1/2、InstanceIndex 0/1、空类别稳定 slot、扩容和查询同步。512 容量溢出测试在建 AS 前拒绝并清零，不显示截断旧结果；两类辐射可分解校验通过。Debug 也完成最终 radiance 合同运行。

Collector 已包含 `BSDF.eval * photonFlux/(pi*r²)`，post 再乘 throughput。因此最终 RTPM **直接显示 radiance**：NRD on 取 `filteredSpecularRadianceHitDist`，off 取 float32 `gPhotonImage` 的旧帧平均结果。先前重复套用 SSPM albedo/归一化的暗图已标记为失败诊断，不能混作最终交付图。

旧版没有名为 `finalOutput` 的 RTPM 资源，但实际 `PipelineOutput` 非黑；旧 on/off 第 32 帧与对应 filteredSpecular RGB 均逐值一致，本报告使用其真实输出比较。共同 122,350 个 receiver 内，新版 raw/off radiance 比旧版约高 **22.4%**，NRD on 的实际显示约高 **21.6%**。两次旧 on/off 使用不同的时间种子，故不能借它们推断相同输入下 NRD 的独立贡献。

已确认一个有方向性的来源差异：旧默认焦散容量约 750,080，生成 shader 将超限索引夹到容量值本身，存在一过尾写入，首次 AS 又按容量构建；新版实际约 158 万焦散命中，扩容后全部有效存储。全局数约 71.6 万，未触及原 150 万容量。旧捕获未保存 photon counter/完整 flux buffer，无法定量分离这一修正与随机流、BSDF/导入差异，**不声称已解释全部 22%**。此视角所有共同 receiver 都位于旧硬编码 dispatch 的覆盖内，不能把本次亮度差归咎于屏幕覆盖缺失。

证据：`docs/migration/p6-legacy-rtpm-comparison.json`、`p6-display-contract.md`、`build/migration-tests/Release/p6-radiance-full-{on,off}`。SSPM/RTPM 均通过 emissive-only 光子分支检查。

## 构建和可复现检查

```powershell
Set-Location D:\Thesis\HRenderNew
.\tools\build-hrender.ps1 -Configuration Release
.\tools\build-hrender.ps1 -Configuration Debug
$env:PYTHONIOENCODING='utf-8'
python tests/hrender/run_smoke.py --configuration Release
python tests/hrender/run_smoke.py --configuration Debug
python tests/hrender/verify_scene_assets.py --original D:/Thesis/HRender/HRender/Data
```

生成一份独立验收捕获，避免覆盖已归档证据：

```powershell
.\tools\run-hrender.ps1 --headless --renderer sspm --frames 32 --width 1322 --height 1362 --seed 1792674515 --report D:/Thesis/HRenderNew/build/acceptance/sspm/result.json --capture-dir D:/Thesis/HRenderNew/build/acceptance/sspm
python tests/hrender/analyze_capture.py build/acceptance/sspm/result.json --preview
python scripts/validate_sspm.py build/acceptance/sspm/result.json --captures build/acceptance/sspm --expect-lit --output build/acceptance/sspm/sspm-audit.json
```

将 renderer 改为 `rtpm`、seed 改为 1337、输出目录改为 `build/acceptance/rtpm` 即可抓取备用管线；`--no-nrd` 关闭降噪。各 capture 包含权威 float `.bin`、格式/尺寸 JSON、EXR 和诊断 PNG。JSON `composition` 明确记录 `albedo-flux` 或 `radiance` 及实际来源。

完整 radiance 合同验证版本的 Release SHA256：`d94546e21cc2b045b1168ba1130c2189b6f411a2c0c864e5219cee89b2081250`，Debug：`f64d7f706b795af1847c21124b1039275e22afaf88e83f07f9f52ed139a800ba`。consumer 修复之后，RTPM 全分辨率 on/off 和 Debug 已重跑；SSPM 还在有窗口模式以原分辨率 3M/32 帧完整重跑，进程退出 0，生成/NRD reset 各 1，独立 gather 和最终公式通过（最大公式误差 6.98e-7）。其诊断 PNG 与原 `sspm-full-on-accepted` PNG 的 SHA256 完全相同。证据为 `build/migration-tests/interactive-bounded/provenance.json` 及 `baseline-comparison/sspm-native-final-vs-old.json`。

最后只修正了界面与报告：删去 SSPM 中重复的局部采样控件，统一从应用 `Sampling` 选择；报告快照实际采样模式、光子预算、类别和 NRD 状态。传输、收集、guide 和 shader 均未改动。当前交付 Release SHA256 为 `d29095e46445ee5728774bd3b596be99e1c06035161fc76feb0e1cab6b098000`，Debug 为 `030ebe20adf2208dcd8db836024edcf275dc989936b789e402f86c6a6f285949`，两者构建均成功。当前 Release 另跑 SSPM native/global-only/NRD-off 和 RTPM legacy/both/NRD-on 各 2 帧，实际设置字段、有限性、最终合成和相应 gather/runtime 检查通过。完整记录见 `docs/migration/final-build-validation.json`；本轮没有把短例冒充所有原分辨率或时序用例重跑。

## 本次人工验收关注点

1. 水箱焦散位置、红绿墙、方块遮挡与折射终止面是否符合预期；先比较上排旧/新 SSPM，再看下排旧/新 RTPM。
2. NRD 开关的模糊/噪声变化是否可接受，镜头移动后边缘/水面是否有明显拖影；静止后观察能否收敛。
3. SSPM 约 −0.7% 至 −0.8%、RTPM 约 +22% 的已测差异是否接受作为正确性修复后的迁移结果；若要求研究数值复现，需要继续隔离容量、采样和 BSDF 差异。
4. 切 renderer、切中间资源、调整窗口、加载其他迁移场景和桌面相机控制是否正常。

本轮不包含 VR、P7 的完整 GBuffer/SVGF 备用流程、全引擎测试、任意动态场景质量保证或 FPS/显存性能认证。5 个 manifest 场景导入/预览已测试，完整光子/时序质量以水箱和专用 fixture 为主。功能检查通过不能替代此次主观效果与研究数值验收。
