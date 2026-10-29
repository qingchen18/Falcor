# SSPM 实时单帧优化数据

本阶段分离后续反弹的间接 Global 光子密度，使用两次表面限制的一维估计。直接项和 Caustic 保留原 7×7 核；间接支持半径为 7 像素，只依据几何选择支持，不读取历史光照或对合成图像降噪。原 Balanced 启动入口仍为默认对照。

## 画质与成本

RTX 4070 Laptop，1920×1080，`waterCaustic.pyscene`，66 mm 镜头，固定曝光，VR/NRD/图像降噪/历史光照均关闭。八种子为 1337、2112、4099、7301、104729、65537、8191、12289。质量统计只在 CPU 离线计算。

| 预设 | 每帧初始光子数 | GPU P50 | GPU P95 | 房间 Global 方差相对对照 |
| --- | ---: | ---: | ---: | ---: |
| Balanced 对照 | 3,000,000 | 10.107392 ms | 10.463181 ms | 100% |
| Stage 1 帧预算 | 2,600,000 | 10.245632 ms | 10.936422 ms | 33.688% |
| Stage 1 画质 | 3,000,000 | 11.295744 ms | 12.059699 ms | 29.280% |

每种预设三轮交错测试，每轮 192 帧，排除前 48 帧；P50、P95 各自取三轮中位数。`pipelineGpuMs` 不包含场景更新，也不能直接换算为窗口 FPS。帧预算档的房间 Global 方差下降 **66.31%**，GPU P50 增加 **1.37%**、P95 增加 **4.52%**，房间平均亮度变化 **+0.282%**。

| 帧预算档 Global 区域 | 方差下降 | 平均亮度变化 |
| --- | ---: | ---: |
| 房间整体 | 66.31% | +0.282% |
| 焦散墙 | 73.51% | +0.046% |
| 水面边缘 | 51.37% | +1.215% |
| 接触区 | 71.03% | -1.328% |
| 地板细节 | 74.16% | -0.085% |

这些是 Global 分量的逐像素 RGB 样本方差，不能当作合成画面质量提升百分比。固定 ROI 不随候选改变，不做曝光或均值归一化。大带宽仍有偏差；同区域平均亮度接近不代表逐像素离线真值一致。帧预算档减少约 13% 的初始光子，Caustic 采样噪声可能增加。

![同曝光单帧合成对照](images/Composite-Comparison.png)

![同曝光 Global 分量](images/Global-Comparison.png)

![同 300 万光子的局部细节](images/Detail-Comparison.png)

## 动态与未解决项

镜头、灯光、水面变化后，与相同状态冷启动的 HDR 相对 L2 分别为 `2.10e-8`、`2.28e-8`、`2.13e-8`。相同 300 万光子的 Caustic 验等为 `4.67e-8`。

三组 768 帧的无窗口应用测试中，候选 P50 为 11.36–12.20 ms，对照为 11.15–12.29 ms。另一次 384 帧候选运行出现 P50 40.69 ms 的突增，后续三组未复现；初次异常没有同步遥测，原因未确定，原始间隔也入库，不能宣称已修复。

持续水面形变包含完整静态 BLAS 重建。场景更新加流水线 GPU P50/P95：对照 15.77/17.64 ms，候选 15.31/16.44 ms。该形变不是游戏流体模拟。

遮挡回归原始差分发现 20 个新暗像素。对实际接收点到光源的线段做几何相交测试后，20 个全部位于完全阴影，属于去除虚假光照；[逐像素证明](occlusion-analytic-proof.json)和失败的原始计数判据均保留。屏幕外接收面、多层折射覆盖、共面实例核截断及原版 BSDF 偏差仍有既有限制。

## 入库数据

- [完整汇总](summary.json)：八种子统计、平均能量、区域误差、动态响应、持续运行、异常及门槛。
- [门槛原始记录](gates.json)、[测量源码来源](measurement-provenance.json)、[阶段交付来源](provenance.json)。
- [逐帧 GPU 时间](performance/final-gpu-frames.jsonl)、[动态 GPU 时间](performance/dynamic-gpu-frames.jsonl)、[应用间隔与异常](performance/app-intervals.jsonl)、[运行配置和计时口径](performance/runs.json)。预热帧也保留，可独立重算。
- [未选用的实验](experiments.json)：方向序列和完整二维支持的质量统计；二维与可分离原型耗时另见 `performance/prototype-*-gpu-frames.jsonl`。
- [阶段 UI 版验等](delivery-bridge.json)、[入库前报告字段修正及验等](publication-verification.json)。
- [三页 PDF](review.pdf)与上述关键对照图。原始 HDR、视频、构建产物和完整运行目录留在本地档案，不进入 Git。

正式测量期间，`gameSurface` 中合成融合与核支持的状态文字没有覆盖新版分项路径；入库前已修正输出。原始耗时和方差没有追改。被测版本以源码/程序哈希识别，发布源码仅增加状态报告修正，算法着色器未变。

## 启动与复核

```powershell
.\Start-HRender-Stage1.bat
.\Start-HRender.bat
pwsh -File .\tools\run-sspm-game.ps1 -Estimate Stage1Quality
python .\tests\hrender\verify_realtime_evidence.py
```

前三条分别启动帧预算候选、原 Balanced 对照和 300 万光子的画质档。最后一条只重算 Git 数据中的计时分位数并检查数据完整性，不运行 GPU，也不重新生成质量统计。八种子质量复现需要依据 `tests/hrender/run_realtime_stage.py` 重新采集 HDR；历史采集与整理脚本依赖冻结目录，不作为通用渲染 CI。

详细算法与范围见[阶段验收说明](../../optimization/SSPM-Realtime-Stage1-Review.md)。本地完整档案为 `E:/HRenderResults/SSPM-Realtime-Stage1-20261029`。
