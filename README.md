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
双击根目录 **`启动HRender-最新版.bat`** 查看最新效果；当前为 **V2：彩噪与细节修复**，1920×1080、260万光子、10跳。
旧入口统一收在 [历史启动入口](历史启动入口/README.md)，按 **01→07** 编号，数字越大版本越新；无需依次运行。
原名称和新位置的对应表也在该目录说明中，07与当前最新版使用相同预设。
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
| `sspm-game` | 逐帧光子主线，包含S2至V2对照预设 | 逐帧新光子，无 NRD、图像降噪和历史光照 |

## 文档与验证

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
