# SSPM 采样优化和表面检查候选交付

本批保存 Balanced 采样优化和 A+B 的实际实现。默认启动使用 Balanced、Legacy 接收路径；Surface B 是未通过性能门槛的可切换候选。所有主测试均为 1920×1080、300 万初始光子，每帧重新追踪，没有 NRD、图像降噪、历史光照或 VR。

## 结果和边界

Balanced 相对原始 S2 的整间房 Global 方差下降 86.80%，Caustic 下降 63.51%。这是第一轮采样测试，完整说明见[采样优化记录](../../optimization/SSPM-Photon-Noise-Optimization.md)。

随后 A+B 的配对测试中，Balanced GPU P50/P95 为 10.19/10.40 ms，Surface B 为 13.06/13.43 ms；B 增加约 28.22% 的 P50 耗时，未通过增加不超过 5% 的目标。窗口 P50 帧间隔为 10.65/13.60 ms。两批测试分别报告，不能把不同批次的时间拼成收益。

Surface B 通过薄片背光、纯漫反射入射沉积、标准镜头三个种子覆盖和光照变化首帧测试。它没有显著降低残余噪声，且近镜头仍有 11 个旧有的投影域外终点。独立入射修复只对明确的纯漫反射材质启用；当前水面场景的 Standard 混合材质不启用该路径。完整范围见[A+B 实施记录](../../optimization/SSPM-AB-Implementation-Review.md)。

![B 单帧对照](images/B-water-comparison.png)

![A 统计耗时](images/A-cost.png)

![B 定向测试](images/B-contracts.png)

## 启动

```powershell
.\Start-HRender.bat
.\Start-HRender.bat -Receivers SurfaceB
.\Start-HRender.bat -Receivers Legacy
```

UI 的 `A/B: Balanced control` 和 `A/B: Surface B candidate` 重置完整对照配置。统计模式 0 为关闭，1 为原始计数，2 为 wave 聚合；关闭后的事件数为 `null`。

## 验证来源

[机器可读汇总](summary.json)保存源码、程序及精选图片 SHA-256、配对运行分位数、正确性证明和失败门槛。测量基于 `5fece66d` 之上的工作树，实际被测版本由其中的源码哈希识别，不能将结果归给基线提交本身。

Release 构建、运行时着色器部署一致性、原版复现、统计交叉验证和定向 GPU 测试已完成。未重跑所有旧渲染器的完整验收，连续水面测试只检查最后一帧覆盖。原始 HDR、PDF、逐帧性能记录、日志和源码快照保留在本地阶段档案，未加入 Git。

历史采集入口为 `tests/hrender/run_photon_noise.py`、`run_surface_ab.py`，通过 `--output` 指定新的阶段目录。已有批次禁止覆盖，部分历史分析依赖已经清理的 HDR，须依据保存的命令重新采集。`finalize_surface_ab.py` 与 PDF 脚本是原测量目录的审计工具，包含本机路径及冻结状态约束，不作为通用 CI 命令。
