# 历史启动入口

日常查看最新效果，请双击项目根目录的 [启动HRender-最新版.bat](../启动HRender-最新版.bat)。当前对应 **07 / V2：彩噪与细节修复**；以后完成新一轮验收，只更新这个主入口的目标。

这里按开发先后从 **01到07** 排列，数字越大版本越新。它们都是独立对照，**不需要按顺序运行，也不需要依次构建**。各入口使用同一个已构建的程序和各自固定的算法预设，并非七份旧二进制。完整旧源码和精确验收条件以Git历史、阶段报告和冻结档案为准。

| 顺序 | 双击入口 | 用途 | 光子数 / 最大跳数 | 原根目录名称 |
| --- | --- | --- | --- | --- |
| 01 | [S2-初始对照](01-S2-初始对照.bat) | 最早的Balanced单帧对照 | 300万 / 10 | `Start-HRender.bat` |
| 02 | [Stage1-预算优化](02-Stage1-预算优化.bat) | 第一阶段光子预算对照 | 260万 / 10 | `Start-HRender-Stage1.bat` |
| 03 | [Stage2-质量实验](03-Stage2-质量实验.bat) | 第二阶段单帧质量与采样实验 | 265万 / 10 | `Start-HRender-Stage2.bat` |
| 04 | [C1-亮度标定](04-C1-亮度标定.bat) | 世界表面面积与能量归一化 | 260万 / 10 | `Start-HRender-SurfaceFlux.bat` |
| 05 | [C2-方块边缘修复](05-C2-方块边缘修复.bat) | 几何约束接收面、方块边缘伪影对照 | 260万 / 10 | `Start-HRender-SurfaceBoundary.bat` |
| 06 | [V1-视角覆盖修复](06-V1-视角覆盖修复.bat) | 屏外接收补充、稳定光子序列和平滑Global核 | 260万 / 10 | `Start-HRender-ViewStability.bat` |
| 07 | [V2-彩噪与细节修复](07-V2-彩噪与细节修复.bat) | 当前最新预设；修正世界图窄核尺度、降低Global彩噪 | 260万 / 10 | `Start-HRender-ViewQuality.bat` |

所有入口保持1920×1080、每帧真实生成光子，不使用VR、NRD、RGB图像降噪或光照历史。原始低层PowerShell接口及其Control默认值保留；移动BAT入口没有改变渲染代码或各历史预设。

06入口使用当前正常不透明遮挡，冻结V1档案曾采用剖视；这两种可见性下的旧帧率不能直接相减。07的近景覆盖和彩噪仍待下一阶段研究，仰视约56FPS的画质修复代价已暂时接受，性能另行优化。各阶段质量取舍见 [V1结果](../docs/optimization/SSPM-View-Stability-V1-Results.md)、[V2结果](../docs/optimization/SSPM-Color-Visibility-V2-Results.md)和[后续计划](../docs/optimization/SSPM-View-Bugs-Next-Stage-Plan.md)。

旧报告和已生成PDF中的原入口名称是当时的记录，按上表查找现在的位置。移动后的入口可以从其他工作目录启动；例如：

```powershell
.\启动HRender-最新版.bat -FrameLimit 120
.\历史启动入口\01-S2-初始对照.bat -Receivers SurfaceB
```
