# 历史启动入口

日常查看最新效果，请双击项目根目录的 [启动HRender-最新版.bat](../启动HRender-最新版.bat)。当前对应 **08 / V3：本帧光子引导与近景支持**，完整优化参数默认一起开启。

这里按开发先后从 **01到08** 排列，数字越大开发时间越新。**08与主入口相同，07保留V2对照**。它们都是独立对照，**不需要按顺序运行，也不需要依次构建**。各入口使用同一个已构建的程序和各自固定的算法预设；完整旧源码和精确验收条件以Git历史、阶段报告和冻结档案为准。

| 顺序 | 双击入口 | 用途 | 光子数 / 最大跳数 | 原根目录名称 |
| --- | --- | --- | --- | --- |
| 01 | [S2-初始对照](01-S2-初始对照.bat) | 最早的Balanced单帧对照 | 300万 / 10 | `Start-HRender.bat` |
| 02 | [Stage1-预算优化](02-Stage1-预算优化.bat) | 第一阶段光子预算对照 | 260万 / 10 | `Start-HRender-Stage1.bat` |
| 03 | [Stage2-质量实验](03-Stage2-质量实验.bat) | 第二阶段单帧质量与采样实验 | 265万 / 10 | `Start-HRender-Stage2.bat` |
| 04 | [C1-亮度标定](04-C1-亮度标定.bat) | 世界表面面积与能量归一化 | 260万 / 10 | `Start-HRender-SurfaceFlux.bat` |
| 05 | [C2-方块边缘修复](05-C2-方块边缘修复.bat) | 几何约束接收面、方块边缘伪影对照 | 260万 / 10 | `Start-HRender-SurfaceBoundary.bat` |
| 06 | [V1-视角覆盖修复](06-V1-视角覆盖修复.bat) | 屏外接收补充、稳定光子序列和平滑Global核 | 260万 / 10 | `Start-HRender-ViewStability.bat` |
| 07 | [V2-彩噪与细节修复](07-V2-彩噪与细节修复.bat) | 上一版对照；修正世界图窄核尺度、降低Global彩噪 | 260万 / 10 | `Start-HRender-ViewQuality.bat` |
| 08 | [V3-近景引导实验](08-V3-近景引导实验.bat) | 当前最新版，与主入口相同；本帧引导和全部Global表面支持，保留焦散窄核 | 260万总发射路径 / 10 | 新增独立入口 |

所有入口保持1920×1080、每帧真实生成光子，不使用VR、NRD、RGB图像降噪或光照历史。原始低层PowerShell接口及其Control默认值保留；移动BAT入口没有改变渲染代码或各历史预设。

08将162,496条先导和2,437,504条主批发射路径合计为260万；先导只生成本帧提议分布，不沉积光照。界面显示`SSPM V3 / current-frame photon guiding`，无需手动找优化开关。版本对照区只提供完整V3/V2预设，早期`V3 surface support control`保留在源码/命令行中，不再作为普通菜单项。

V3仍有质量问题待研究，当前先保证渲染正确，等耗时仅作诊断。见 [V3近景结果](../docs/optimization/SSPM-NearField-V3-Results.md)；其中默认V2的说明是本次入口调整之前的历史状态，冻结PDF与数据不改写。

06入口使用当前正常不透明遮挡，冻结V1档案曾采用剖视；这两种可见性下的旧帧率不能直接相减。07的近景覆盖和彩噪仍待下一阶段研究，仰视约56FPS的画质修复代价已暂时接受，性能另行优化。各阶段质量取舍见 [V1结果](../docs/optimization/SSPM-View-Stability-V1-Results.md)、[V2结果](../docs/optimization/SSPM-Color-Visibility-V2-Results.md)和[后续计划](../docs/optimization/SSPM-View-Bugs-Next-Stage-Plan.md)。

旧报告和已生成PDF中的原入口名称是当时的记录，按上表查找现在的位置。移动后的入口可以从其他工作目录启动；例如：

```powershell
.\启动HRender-最新版.bat -FrameLimit 120
.\历史启动入口\01-S2-初始对照.bat -Receivers SurfaceB
```
