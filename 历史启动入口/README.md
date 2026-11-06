# 历史启动入口

项目根目录的主入口默认启用**阶段 G 的足量容量与焦散绘制优化**，260 万条光路、最多 24 段。[启动HRender-最新版.bat](../启动HRender-最新版.bat)

这里的历史版本按开发顺序从 **01 到 14** 排列。**14 对应 F，13 对应 E，12 对应 D，11 对应 C，10 对应 B，09 对应 A，08 对应 V3，07 对应 V2**。各入口可独立启动同一个已构建程序并载入对应预设。

| 顺序 | 双击入口 | 用途 | 光子数 / 最大跳数 | 原根目录名称 |
| --- | --- | --- | --- | --- |
| 01 | [S2-初始对照](01-S2-初始对照.bat) | 最早的Balanced单帧对照 | 300万 / 10 | `Start-HRender.bat` |
| 02 | [Stage1-预算优化](02-Stage1-预算优化.bat) | 第一阶段光子预算对照 | 260万 / 10 | `Start-HRender-Stage1.bat` |
| 03 | [Stage2-质量实验](03-Stage2-质量实验.bat) | 第二阶段单帧质量与采样实验 | 265万 / 10 | `Start-HRender-Stage2.bat` |
| 04 | [C1-亮度标定](04-C1-亮度标定.bat) | 世界表面面积与能量归一化 | 260万 / 10 | `Start-HRender-SurfaceFlux.bat` |
| 05 | [C2-方块边缘修复](05-C2-方块边缘修复.bat) | 几何约束接收面、方块边缘伪影对照 | 260万 / 10 | `Start-HRender-SurfaceBoundary.bat` |
| 06 | [V1-视角覆盖修复](06-V1-视角覆盖修复.bat) | 屏外接收补充、稳定光子序列和平滑Global核 | 260万 / 10 | `Start-HRender-ViewStability.bat` |
| 07 | [V2-彩噪与细节修复](07-V2-彩噪与细节修复.bat) | 上一版对照；修正世界图窄核尺度、降低Global彩噪 | 260万 / 10 | `Start-HRender-ViewQuality.bat` |
| 08 | [V3-近景引导实验](08-V3-近景引导实验.bat) | V3 论文采样对照，含本帧引导、Global 表面支持与焦散窄核 | 260万总发射路径 / 10 | 新增独立入口 |
| 09 | [A-固定光子引导](09-A-固定光子引导.bat) | 用与 B 相同的材质、镜头、预算对比固定 75% 引导 | 260万总发射路径 / 10 | 原阶段 A 主入口 |
| 10 | [B-可变光子引导](10-B-可变光子引导.bat) | 用相同的本帧光子和材质对照 C 的间接 Global 表面估计 | 260万总发射路径 / 10 | 原阶段 B 主入口 |
| 11 | [C-近景间接光](11-C-近景间接光.bat) | 保留 C 的间接 Global 表面估计和原有屏幕焦散，供 D 同机位对照 | 260万总发射路径 / 10 | 原阶段 C 主入口 |
| 12 | [D-连续焦散光束](12-D-连续焦散光束.bat) | 保留 D 的采样、焦散重建与路径上限，供 E 同机位对照 | 260万总发射路径 / 10 | 原阶段 D 主入口 |
| 13 | [E-离线参考对齐](13-E-离线参考对齐.bat) | 保留 E 的屏幕光束核与低差异采样，供 F 同机位对照 | 260万总发射路径 / 24 | 原阶段 E 主入口 |
| 14 | [F-世界表面焦散](14-F-世界表面焦散.bat) | 保留 F 的世界核及原 1048576 条记录容量，供 G 对照 | 260万总发射路径 / 24 | 原阶段 F 主入口 |

所有入口保持1920×1080、每帧真实生成光子，不使用VR、NRD、RGB图像降噪或光照历史。原始低层PowerShell接口及其Control默认值保留；移动BAT入口没有改变渲染代码或各历史预设。

水面场景中，08 至 14 与最新 G 均用 162,496 条先导生成本帧方向分布，2,437,504 条主批路径参与光照沉积。在 `Version comparisons` 中选择 `G / full-capacity caustics` 或 `F / previous world caustics`，可在同一相机位置切换对照；最新版的优化已默认开启。

F 正面视角存在记录溢出后退回点核的情况，因此它和 G 的速度不能作为完全相同画质的对比。G 的正式报告同时列出原 F，以及只修正容量、不启用优化的对照，详见 [阶段 G PDF](../docs/delivery/sspm-beam-performance-g/SSPM-Beam-Performance-G.pdf)。

V3仍有质量问题待研究，当前先保证渲染正确，等耗时仅作诊断。见 [V3近景结果](../docs/optimization/SSPM-NearField-V3-Results.md)；其中默认V2的说明是本次入口调整之前的历史状态，冻结PDF与数据不改写。

06入口使用当前正常不透明遮挡，冻结V1档案曾采用剖视；这两种可见性下的旧帧率不能直接相减。07的近景覆盖和彩噪仍待下一阶段研究，仰视约56FPS的画质修复代价已暂时接受，性能另行优化。各阶段质量取舍见 [V1结果](../docs/optimization/SSPM-View-Stability-V1-Results.md)、[V2结果](../docs/optimization/SSPM-Color-Visibility-V2-Results.md)和[后续计划](../docs/optimization/SSPM-View-Bugs-Next-Stage-Plan.md)。

旧报告和已生成PDF中的原入口名称是当时的记录，按上表查找现在的位置。移动后的入口可以从其他工作目录启动；例如：

```powershell
.\启动HRender-最新版.bat -FrameLimit 120
.\历史启动入口\01-S2-初始对照.bat -Receivers SurfaceB
```
