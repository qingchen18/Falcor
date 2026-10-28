# SSPM RT0-RT2 实现评审

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

日期：2026-10-25。RT0/RT1 框架完成，RT2 足迹原型已实现但质量验收未通过。默认仍是 raw 对照，未进入 RT3。

1920×1080，每帧 200000 主光子，不运行 NRD、图像滤波、时间累积或历史光照复用。

## 三种子单帧质量与性能

| 模式 | 房间 nRMSE | 焦散墙 nRMSE | GPU P50 ms | GPU P95 ms | 移动无截图 FPS |
| --- | --- | --- | --- | --- | --- |
| RT1 原始单帧 | 0.2501 | 0.3170 | 43.61 | 45.67 | 22.99 |
| RT2 分层发射 | 0.2363 | 0.3279 | 42.77 | 43.75 | 23.58 |
| RT2 光子足迹 | 0.2739 | 0.5357 | 61.97 | 64.47 | 16.28 |

GPU 为三次交错运行分位数的中位值；256 帧、warmup 32，沿用同步 profiling。移动 FPS 单独不录屏、不 profiling 测量。不能把上述测试等同最终无等待计时或游戏整帧预算认证。

原始模式三次 GPU P50：43.57 / 49.38 / 43.61 ms。均保留；分层模式的小幅速度差异不视作已证明加速。

分层发射房间误差改善 5.5%，当前足迹反而退化。参考为独立高采样 PBRT SPPM，未断言完全收敛。固定 ROI 无曝光拟合。

## 通过与失败

- RT1 与冻结 R20 raw 最大绝对差 1.550e-06；无滤波输出与 raw 相同。
- 三种子解析平面能量最大误差 0.0120%，不同网格、薄墙、纯吸收遮挡和镜头/灯光/水面冷启动复现通过。
- 足迹质量门未通过；峰值与半高宽门未认证；同种子仍有 1661 个无有效相机终点的全黑受光像素。
- 足迹额外 621712 条探测射线段；资源估算 1248.9 MiB，未达到 256 MiB 目标。
- 早期混合探测着色器出现设备移除，失败日志保留。拆分为专门 Probe.rt.slang 后完成当前测试，未宣称底层驱动根因已被证明。
- 早期遮挡夹具使用 Standard 黑材质，有约 1.09e-6 微量反射；换成零反照率 PBRTDiffuse 纯吸收后深阴影为零，原结果仍保留。

## 黑点修复优先级

[完整黑点修复计划](../review/SSPM-Single-Frame-Black-Pixel-Fix-Plan.md)。先 B0 分支级归因，再 B1 多界面显式加权路径；不复制旧版固定 lobeSample，不重抽直到亮、不抬亮度、不做图像补洞。B0/B1 尚未实现。

## 运行与证据

`tools/run-sspm-realtime.ps1 -Mode Raw|Stratified|Footprints`；足迹模式是显式实验。

证据：`C:\Users\qingc\Documents\Codex\outputs\SSPM-RT0-RT2-20261025`。`analysis/review-metrics.json`、`analysis/final-summary.json`、`performance/*/result.json`、CSV、HDR、PNG、6 段 8 秒视频及原始录屏帧均保存。

PDF 评审（历史归档：`SSPM-Realtime-RT0-RT2-Review.pdf`，未随源码分发）。

原 v6/R20 冻结程序哈希不变；既有 75 个 HRender 源文件中 72 个未变，App.cpp、App.h 和 CMakeLists.txt 的接入差异保存于 current-turn-source.diff。临时录屏 target 已移除。

本轮停止在 RT2 评审点；未达到单帧画质和游戏实时目标，不用后期降噪或累积掩盖失败。
