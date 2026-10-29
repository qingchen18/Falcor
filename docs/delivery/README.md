# 2026-10-29 源码交付记录

后续的 [Balanced 采样优化与 A+B 候选](sspm-noise-ab/README.md)已单独记录；Surface B 未通过性能门槛，默认继续使用 Balanced 的 Legacy 接收路径。下文描述此前按特性导入的历史交付。

本次将现有开发内容按特性整理到 `qingchen18/SSPM`。保留 Falcor 9.0 基线与目标仓库初始化历史，使用 `codex/sspm-feature-import` 集成分支，不改写既有历史。

原开发目录保持原分支、原暂存状态和全部文件。源码整理在独立工作区完成，共用固定依赖和 Falcor 库；各中间提交均配置、编译 Release 应用目标并运行针对性 D3D12 检查。

## 提交顺序与检查范围

机器可读[验证索引](verification.json)列出实际提交号、检查命令、可执行文件和源码哈希；[证据来源清单](provenance.json)记录精选归档的原始及发布文件哈希。

对照标签：`sspm-thesis-falcor9` 保存论文移植入口，`sspm-v6-research` 保存 v6，`sspm-game-s2-candidate` 保存带启动和文档的 S2 首轮交付。后两者仍是研究/候选状态，不表示通过最终画质验收。

| 顺序 | 内容 | 本次检查 |
| --- | --- | --- |
| 0 | 合并 Falcor 9.0 和 SSPM 初始化历史 | 保留两边祖先，无强制推送 |
| 1 | 桌面应用、资源管理、材质探针 | 清屏、资源生命周期和材质探针 |
| 2 | 论文相机与旧 BSDF 策略 | 相机终点、非有限值检查 |
| 3 | SSPM 沉积与合成 | 无 NRD 运行 |
| 4 | RTPM 与光子加速结构 | RTPM、加速结构探针、旧版可选 NRD |
| 5 | 固定种子、FPS 与 GPU 计时 | 12 帧计时、相机运动、逐帧重发射 |
| 6 | v5 表面感知核 | 无 NRD 独立入口 |
| 7 | v6 接收面与带宽 | 参考遍历预设 |
| 8 | v6 遍历与辅助沉积 | 快速遍历与 cell-bin 预设 |
| 9 | Q0–Q6 | 不累积、不滤波配置运行 |
| 10 | RT0–RT2 | raw 单帧配置运行 |
| 11 | BSDF 相机消融 | 加权透射策略运行 |
| 12 | S2 首轮 | 游戏入口、玻璃与全反射夹具 |
| 13 | 启动、文档与精简证据 | 完整模式回归、源码保全、最终图像一致性检查 |

GPU 为 RTX 4070 Laptop，驱动 596.36。普通检查为 1920×1080、10 万光子、seed 1337、D3D12；生命周期探针专门执行小尺寸 framebuffer 变化。
本次检查使用 `FALCOR_DEVMODE=0`，确保着色器从所构建阶段的运行目录加载。复用已有 Falcor 9.0 库，未重新构建整个引擎。

```powershell
python tests/hrender/smoke_delivery.py --phase all
```

该脚本只依赖 Python 标准库。历史分析脚本另需 NumPy、OpenEXR、Pillow、Matplotlib 等，并可能需要先按记录重新采集已清理的本地原始数据。PBRT 高采样参考不在仓库内，不把运行检查当作新一轮画质或性能测量。

## 阶段结果

这些图片和数字来自各阶段原始验收，参数及失败结论见原报告；它们不是本次 Git 整理时重新测得的性能。

### v5 / v6

![v5 对照](images/v5-comparison.png)

![v6 对照](images/v6-comparison.png)

[v5 结果](../optimization/SSPM-Adaptive-Acceptance.md)、[v6 结果](../optimization/SSPM-v6-Acceptance.md)。表面感知核和 v6 改善了部分覆盖与带宽问题，但大幅镜头移动仍有失败边界；未认证游戏画质。

### Q0–Q6 与 RT0–RT2

![Q 阶段静态图](images/Q0-Q6-stages.png)

![Q 原始与重建](images/Q-dynamic-raw-reconstructed.png)

![RT 单帧实验](images/RT0-RT2-comparison.png)

[Q0–Q6 报告](../optimization/SSPM-Quality-Q0-Q6-Acceptance.md)、[RT 报告](../optimization/SSPM-Realtime-RT0-RT2-Review.md)、[BSDF 消融](../optimization/SSPM-BSDF-First-Review.md)。Q 含静态/重建实验，移动质量不足；RT 足迹原型有条纹与开销退化，保留失败结果。

### S2 首轮候选

![S2 单帧对照](images/S2-single-frame-comparison.png)

![S2 镜头端点](images/S2-motion-endpoints.png)

![S2 场景变化](images/S2-scene-changes.png)

[S2 报告](../optimization/SSPM-Game-S2-Review.md)记录 300 万光子下相机拒绝 1337→0、固定 ROI 全黑像素 6457→5110；后者含边界与物理零辐射，不能全部算作修复缺陷。历史 GPU 管线 P50 为旧版 10.357 ms、候选 10.494 ms，未测得加速，整体画质未通过。
`GameGather`、`GameSurface` 和已回退的投影开关不属于本次交付。确定性论文权重策略仍是有偏近似，省略非全反射相机反射贡献。

## 证据与磁盘策略

仅分发以上八张最终图片和必要 JSON 汇总，保留失败指标。完整 HDR、视频、逐帧截图、编译库及源码快照在本地归档，未加入 Git。
JSON 的本机路径替换为 `$DEVELOPMENT_ROOT`、`$S2_ARCHIVE`、`$Q_ARCHIVE`、`$RT_ARCHIVE`、`$BSDF_ARCHIVE` 和 `$PUBLICATION_CHECKS`；这些是归档来源标记，不是仓库路径，数字与原始哈希保留。

构建只使用一个增量目录；验证结束后清理本次临时构建与工作区，保留发布记录与检查日志。旧工程、现有构建和既有阶段最终记录保留。
