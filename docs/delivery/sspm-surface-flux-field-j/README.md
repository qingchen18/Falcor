# SSPM J 表面光通量场

J512 已按用户要求设为默认启动；G 保留为高开销对照。当前版本显著降低重建成本，但近景细节与彩色斑块尚未通过画质验收。

[图解、截图和限制 PDF](SSPM-Surface-Flux-Field-J.pdf) · [完整实测数据](measurements.json)

## 默认启动

- 根目录 `启动HRender-最新版.bat`：J512。
- `历史启动入口/15-G-足量焦散对照.bat`：G。
- 同机位在 `Version comparisons` 中选择 J512 / J1024 / G；“Restore selected defaults”会恢复所选版本。
- 1920×1080、260 万光路、24 段，NRD、图像降噪、历史光照与累积均关闭。

## GPU 计时

| 机位 | G 重建 | J512 重建 | G SSPM合计 | J512 SSPM合计 |
| --- | --- | --- | --- | --- |
| 盒外正面 | 59.44 ms | 13.12 ms | 84.97 ms | 35.07 ms |
| 近景方块 | 15.98 ms | 5.82 ms | 38.99 ms | 29.21 ms |
| 斜视地面 | 18.82 ms | 6.62 ms | 41.72 ms | 26.62 ms |

两轮交换顺序、每轮 36 个预热后同步 GPU 样本。合计仅覆盖 SSPM，不等于窗口帧率。

## 实际 BAT 窗口

- G: 中位 80.85 ms，约 12.4 FPS；P95 83.83 ms。
- J512: 中位 38.17 ms，约 26.2 FPS；P95 40.52 ms。

各运行 128 帧、排除前 24 帧，共 103 个帧间隔；一次窗口验证，RTX 4070 Laptop GPU。

## 复杂度范围

支持路径从逐光束覆盖遍历转为最多 20 次逻辑角点更新、方向场前缀积分及表面查询。期望成本 O(qN + M + KP)，q≤20、K=8；光子追踪仍为 O(NB)。原 G 不是 N²。CAS 重试、有色入射及不支持表面的 G 回退仍可能增加成本。

当前为固定 512 / 1024 分辨率，非自适应多尺度。J512 GPU 数据约 536 MiB，J1024 约 2084 MiB；仅当前受测三个机位的接收率达到 100%。

## 画质与后续任务

近景相对 G 的线性 RGB 相对 L2 为 4.24%；与有限高采样参考相比，J512 墙面、地面亮度 RMS 误差高于 G。更低的运动波动也受细节变软影响，不能用它宣称画质完全改善。

用户提供的小盒彩色斑块、大盒与墙面焦散变软已保存为两组后续机位。相机和截图出处记录在 measurements.json 的 userFeedback。后续先分离 Global / Caustic，再研究连续方向、更准确的核展开和局部更细的表面场；保持有限次更新，不使用 NRD、最终图像模糊、去色或曝光补偿。

## 复现

```powershell
python tests/hrender/run_surface_flux_field_j.py --output <new-directory> --phase pilot --modes 0 512 1024
# Other phases: performance, scaling, motion, contracts
```

完整数据在 `E:/HRenderResults/SSPM-Field-J-20261107/compact-*`。较早的 pilot2、highgrid、performance、final-performance 等是已替换的域布局/扫描实验；不参与本报告结论。仅保留阶段最终截图和原始 JSON/命令，滚动 EXR 已清理。
