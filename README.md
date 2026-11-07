# SSPM / HRenderNew

基于 **Falcor 9.0** 的桌面屏幕空间光子映射研究工程，由 Falcor 5.2 论文实现迁移而来。
当前游戏路线保留论文的屏幕沉积与局部查询，研究单帧采样、BSDF 相机路径和接收面质量。
主要验收分辨率为 **1920×1080**，不实现 VR。

**当前是研究候选，尚未通过整体游戏画质与 60 FPS 验收。** 游戏模式不运行 NRD、图像降噪、历史光照或静态累积；旧版可选 NRD 及其他重建实验保留供对照。

## 构建与启动

需要 Windows、支持 DXR 的 GPU、Visual Studio 2022 C++ 工具及 Windows SDK。
完整依赖要求见 [Falcor 上游说明](README-Falcor.md)。依赖使用仓库固定的 Packman/CMake 配置。

```powershell
git clone --recursive https://github.com/qingchen18/SSPM.git
cd SSPM
.\tools\build-hrender.ps1
.\启动HRender-最新版.bat
```

默认构建位置为 `build/windows-vs2022/bin/Release/HRenderNew.exe`。
双击根目录 **`启动HRender-最新版.bat`** 默认运行 **J512 表面光通量场**。保持 1920×1080、每帧 260 万条光路、最多 24 段。J 将支持的焦散光子转换为少量矩形差分更新，再做前缀积分和表面查询，减少逐光子覆盖像素的重复工作。近景细线仍有变软的代价；按当前交互速度优先的选择设为默认，尚未通过完整画质和实时帧率验收。G 保留作高开销对照。
阶段 D 的光子引导每帧依据场景和灯光重建，同一种子下的发射分布在相机运动时保持一致。间接 Global 的粗层积分采用射线验证的真实表面面积，降低屏幕分块和遮挡切换造成的跳变。近景残余彩色斑块、局部亮点及折射后的接收表示仍需改进，验收数据分别记录单帧误差与运动波动。
在同一镜头下展开 `Version comparisons`，可切换 `J512 / current default`、`J1024 / finer field comparison` 和 `G / full-capacity comparison`。G 的独立入口为[15-G-足量焦散对照.bat](历史启动入口/15-G-足量焦散对照.bat)；其他旧版见[历史启动入口](历史启动入口/README.md)。
主面板保留当前版本、FPS、Global/Caustic与光子预算；版本对照、诊断、场景和相机设置默认折叠。早期V3表面支持实验不再作为普通菜单选项。
启动脚本也可从项目外目录调用；依赖和场景路径按项目位置解析。

```powershell
.\tools\run-sspm-game.ps1 -Camera ThesisControl
.\tools\run-sspm-game.ps1 -Camera WeightedTransmission
.\tools\run-sspm-game.ps1 -Camera DeterministicThesis
```

| 模式 | 用途 | NRD / 历史说明 |
| --- | --- | --- |
| `sspm` | 论文移植版、旧 BSDF 对照 | 运行时用 `--no-nrd` 关闭兼容 NRD |
| `rtpm` | 世界空间光子参考实现 | 可选兼容 NRD；实时结果不是离线真值 |
| `sspm-adaptive` | v5 表面感知自适应核 | 不使用 NRD |
| `sspm-v6` | 接收面覆盖、交叉拟合带宽与性能研究 | 不使用 NRD；历史模式与失败边界见对应报告 |
| `sspm-quality` | Q0–Q6 质量与物理参考实验 | 部分配置含重建、静态累积或历史；不是游戏主线 |
| `sspm-realtime` | RT0–RT2 单帧与 BSDF 消融 | 无 NRD；足迹实验未通过质量和性能目标 |
| `sspm-game` | 逐帧光子主线，默认 BAT 启用 J512 | 逐帧新光子，无 NRD、图像降噪和历史光照 |

## 文档与验证

- [阶段 J 表面光通量场与复杂度验证 PDF](docs/delivery/sspm-surface-flux-field-j/SSPM-Surface-Flux-Field-J.pdf) · [实测数据](docs/delivery/sspm-surface-flux-field-j/measurements.json)

- [阶段 F 画质与性能回退修复 PDF](docs/delivery/sspm-world-footprint-f/SSPM-World-Footprint-F.pdf) · [单帧、运动与性能数据](docs/delivery/sspm-world-footprint-f/measurements.json)
- [阶段 G 容量修正与绘制优化 PDF](docs/delivery/sspm-beam-performance-g/SSPM-Beam-Performance-G.pdf) · [对照与性能数据](docs/delivery/sspm-beam-performance-g/measurements.json)
- [阶段 E 同机位离线参考对齐 PDF](docs/delivery/sspm-reference-alignment-e/SSPM-Reference-Alignment-E.pdf) · [单帧、运动与性能数据](docs/delivery/sspm-reference-alignment-e/measurements.json)
- [阶段 D 盒面白点、斜视地面、焦散线宽与性能验收](docs/delivery/sspm-caustic-surface-d/SSPM-Caustic-Surface-D.pdf) · [分区、运动与性能数据](docs/delivery/sspm-caustic-surface-d/measurements.json)
- [阶段 C 内部表面彩噪验收 PDF](docs/delivery/sspm-surface-global-c/SSPM-Surface-Global-C.pdf) · [实测数据](docs/delivery/sspm-surface-global-c/measurements.json)
- [盒面白点与移动闪烁诊断](docs/delivery/sspm-box-white-review-c/SSPM-C-Box-White-Spots.pdf) · [分量与运动对照](docs/delivery/sspm-box-white-review-c/analysis.json) · [静止亮点复查](docs/delivery/sspm-box-white-review-c/static-peak-check.json)
- [阶段 B 单帧对照与推镜验收 PDF](docs/delivery/sspm-adaptive-guiding-b/SSPM-Adaptive-Guiding-B-20261102.pdf) · [实测数据](docs/delivery/sspm-adaptive-guiding-b/measurements.json)
- [V3 阶段的菜单整理及验证范围](docs/delivery/sspm-ui-defaults/README.md)
- [特性提交、验证范围及精选阶段结果](docs/delivery/README.md)
- [S2 首轮结果与已知问题](docs/optimization/SSPM-Game-S2-Review.md)
- [后续游戏路线开发计划](docs/review/SSPM-Game-Development-Plan.md)
- [模式、构建与基础运行检查](README-HRenderNew.md)
- [迁移资源契约](docs/migration/resource-contracts.md)

本次 Git 整理逐阶段构建了 Release 应用目标并在 D3D12 上运行检查；复用了已有 Falcor 9 库与固定依赖。
没有重新认证整个引擎、Vulkan、完整 Falcor 测试集或游戏画质。历史性能记录与本次运行检查分别标注。

## 资产与许可

包含程序生成的测试夹具及 **CC0 Water Caustic** 示例，其[来源及许可证](data/HRender/scenes/water-caustic/LICENSE.txt)随资产保留。
Pink Room、Mug 等旧资产不随此仓库分发。上游 Falcor 代码的 [LICENSE](LICENSE.md) 和第三方声明保持原样；本次未重新授权研究扩展代码。
构建产物、依赖缓存、原始 EXR/BIN、视频及逐帧截图不进入源码历史。
