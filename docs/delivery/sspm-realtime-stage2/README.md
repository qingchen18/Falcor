# SSPM 第二阶段单帧优化数据

1920×1080，RTX 4070 Laptop，当前帧光子；不使用 VR、NRD、图像降噪或历史光照。该候选改善 Global，但没有通过全部质量和成本目标，原 Balanced、Stage 1、v6 继续保留。

| 项目 | 结果 |
| --- | --- |
| 房间 Global 方差 | -17.9% |
| 单帧误差 | -13.3% |
| 房间亮度 | +0.078% |
| 流水线 GPU P50 | 10.066 → 10.960 ms |
| 灯光变化帧，同一程序开关配对 | 29.42 → 12.42 ms |
| 新版镜头运动窗口 | 平均 82.0 FPS，P95 13.56 ms |
| 新版水面形变窗口 | 平均 62.9 FPS，P95 17.11 ms |

Global 使用两个启动预设：Stage 1 为 260 万光子，Stage 2 为 265 万。Caustic 则在同样 265 万光子下比较，方差基本不变。八组覆盖测试没有新增合成全黑像素；强度变化时复用的仅是完全相同的光源编号和整数配额。

原目标为 Global 方差至少降低 25%、误差至少降低 15%，GPU P50 不增加、P95 增幅不超过 5%，窗口 P95 不超过 16.667 ms。质量和 GPU 预算未达到，水面 P95 也未达到；不改门槛放行。

![单帧合成对照](images/Composite-Comparison.png)

![Global 单帧对照](images/Global-Comparison.png)

![发射条纹回归与修复](images/Emission-Correction.png)

## 数据和版本

- [汇总与全部门槛](summary.json)、[原始门槛](gates.json)、[细节门槛](detail-gates.json)。
- [逐种子 Global 统计](final-quality-statistics.json)、[Caustic 统计](final-caustic-statistics.json)、[覆盖及冷启动](contracts.json)。
- [固定剖面](caustic-profiles.json)、[焦散峰值和宽度](caustic-peaks.json)、[峰匹配恒等验证](peak-matching-validation.json)。旧匹配结果也保留。
- [逐帧 GPU 时间](performance/final-frames.jsonl)、[动态同步计时](performance/dynamic-frames.jsonl)、[窗口间隔](performance/app-frames.jsonl)、[布局开关配对](performance/light-cache-frames.jsonl)、[实际运行命令](performance/runs.json)。
- [测量源码](provenance.json)、[交付源码](delivery-source.json)、[CPU 布局修复与 HDR 验等](delivery-bridge.json)。静态质量和 GPU 测量对应测量版；交付版所有数学着色器字节不变，三分量与灯光变化后的 HDR 差异约 2e-8，窗口与候选视频使用交付版。
- [四页 PDF](review.pdf)、[PDF 校验](pdf-validation.json)、[源码和部署校验](source-verification.json)、[阶段详解](../../optimization/SSPM-Realtime-Stage2-Review.md)。

首个发射序列原型在平面产生同心条纹和 25042 个新增零值像素，已弃用。[失败原因](first-candidate-rejection.json)及截图仍保留。修正后同预算平面 HDR 与 Stage 1 完全一致。[实验数据](experiments.json)记录其他未选用方法，不把筛选结果当成最终验收。

误差参考继承论文 BSDF 和缩放，并非物理标定的离线真值。新旧归一化参考及其误差均保留，详见[独立参考验证](independent-reference-validation.json)。同步 GPU 水面计时存在场景更新长样本，未删除异常；窗口间隔另测，不能相互替换。

## 启动与复核

```powershell
.\Start-HRender-Stage2.bat
.\Start-HRender-Stage1.bat
.\Start-HRender.bat
python tests/hrender/verify_stage2_statistics.py --delivery docs/delivery/sspm-realtime-stage2
```

验证命令只检查文件哈希，重算逐种子统计及九组 GPU、六组窗口分位数，不运行 GPU。完整重采集脚本依赖本地场景及冻结档案，不作为通用 CI。

本地完整档案为 `E:/HRenderResults/SSPM-Realtime-Stage2-20261030`，约 0.4 GiB。只保留阶段最终截图、两段有效 8 秒视频、关键 HDR、计时、源码、配置、哈希和失败记录；删除清单见留存 JSON。原始视频帧不落盘，视频和构建产物不进入 Git。

最终视频位置见 [final-videos.json](final-videos.json)。同步回读与管道将采集限制在约 9–10 FPS，30 Hz 编码保持最近完成帧，没有插值或加速；不能用录像的采集速度判断上述正常窗口帧率。
