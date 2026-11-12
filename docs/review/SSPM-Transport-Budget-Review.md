# SSPM 固定光路预算与有色焦散重建

2026-11-11 · NVIDIA GeForce RTX 4070 Laptop GPU · D3D12 Release

在相同 260 万条发射光路、1920×1080 和 24 段上限下，有色玻璃环 RingMixed 的窗口中位帧率从 **23.5 提升到 49.1 FPS**。RGB 焦散场在盒内近景与正面仍未达到 16.7 ms 窗口 P95 目标。它通过 `Start-HRender-SSPM-RGB-Caustics.bat` 单独启动，初始场景为 RingMixed。左上角显示当前算法，并可用 `Scene` 切换场景。

## 对照设置

每帧的发射预算包含引导预采样。光子逐帧重新追踪，NRD、图像降噪、光照历史和 VR 均关闭。除明确标注的深度消融，光子数、反弹上限、相机、场景和种子在对照组间一致。线性 HDR 误差在显示转换之前计算，截图采用同一曝光。快速累加对照对应 `Start-HRender-SSPM-Scatter.bat` 的 256 网格和原生累加路径。

窗口实验每组跑 96 帧，去除起始帧后使用 83 个帧间隔。FPS 是窗口帧间隔中位数的倒数。GPU 分项来自另一组同步计时，RingMixed 使用 32 个预热后样本。分项 P95 分别取分位数。

## 焦散的主要耗时转移

| 场景 | 快速累加 FPS | RGB 焦散场 FPS | 窗口 P95 快速累加 → RGB |
| --- | ---: | ---: | ---: |
| Cornell 盒内近景 | 55.2 | 53.4 | 18.80 → 20.62 ms |
| Cornell 正面 | 53.1 | 53.1 | 19.63 → 21.45 ms |
| RingMixed | 23.5 | 49.1 | 43.18 → 21.53 ms |
| Lens | 90.1 | 83.4 | 11.96 → 12.40 ms |
| Pool 连续水面形变 | 63.9 | 62.4 | 19.99 → 17.70 ms |

Pool 从第 9 帧起连续变形并更新加速结构，测量涵盖动态几何。该场景的窗口 P95 改善和中位帧率略降同时出现，测试样本只覆盖这一条水面形变序列。

RingMixed 的基线在全部 1,656,358 条记录中仅能把 812,256 条写入标量场。最终相机命中无法直接使用不完整的标量结果，终点回放覆盖全部记录。只压缩被拒绝的 844,102 条后，回放 GPU P95 从 0.55 降到 0.35 ms，整帧 GPU P95 仍约 42 ms。剩余屏幕重建的光束覆盖成本占主导。

RGB 版把可接收的光束写入三张线性差分图，通道为 `R`、`G-R` 和 `B-R`。每帧前缀扫描后按实际相机命中位置恢复 RGB，剩余记录仍走终点回放与屏幕重建。RingMixed 这帧的全部记录进入表面场，回放为 0，GPU 整帧 P95 从 41.99 降到 21.48 ms，密度与重建从 27.70 降到 6.36 ms。中性光束只更新第一张图，场中全为中性时只扫描一个通道。

对可接收的光束，每个投影矩形每通道最多更新 16 个差分位置。此部分从逐光束覆盖积分的 `O(Σ Aᵢ)` 变为按光束更新和按网格扫描的 `O(B·C + P·D·r²·C)`，其中 `Aᵢ` 是第 `i` 条光束在屏幕的覆盖像素数，`B` 是进入场的光束数，`P` 是接收平面数，`D` 是方向桶数，`r` 是内部网格边长，`C` 是通道数。终点采样和被拒绝光束的剩余覆盖成本另计。两种方法对固定覆盖上限下的光束数量都呈线性增长，这次主要消除了已接收光束的逐像素面积乘数。重建沿用 O256 的表面空间估计。

RingMixed 同种子下，合成图的线性 RGB 相对 L2 差异为 0.91%，仅焦散为 2.26%。仅焦散的全图平均亮度变化为 -0.009%。RGB 场的积分与网格范围内的入射通量相对差约 `8.25e-7`，该统计描述网格内的守恒。256 网格的场资源从 166.7 增至 456.3 MiB，增加约 289.6 MiB，主要来自两个额外色差通道的差分图和扫描缓冲。当前按最大平面容量预留，即使中性场景只处理一个通道也承担这部分存储。

有色 Lens 加曲面接收体的压力对照触发表面容量上限。1,693,875 条记录中，234,289 条进入 RGB 场，1,459,586 条进入回放，合计等于本帧全部记录。仅焦散的线性 RGB 相对 L2 差异为 2.75%。这个结果验证了场和回放可同时合成，也显示大部分光束回退时可避免的屏幕工作量有限。

## 盒内追踪与反弹

| 最大段数 | 追踪与沉积 GPU P50 | 整帧 GPU P95 | 间接光平均亮度变化 | 合成 RGB 相对 L2 |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 9.60 ms | 18.40 ms | 0% | 0% |
| 10 | 9.26 ms | 20.60 ms | -3.53% | 3.26% |
| 6 | 8.05 ms | 17.45 ms | -19.21% | 15.48% |

深度诊断使用初始 Release 的快速累加版。6 段少用 1.55 ms 的追踪与沉积中位耗时，主要光照损失来自间接 Global。这个机位的 Direct-only 输出为零，直接到达用路径计数核对。

24 段的主批共执行 1,331.03 万次求交，其中 845.16 万次发生在首次漫反射之后。首次漫反射后立即分队列，记录的路径和到达计数一致，两种子的单帧相对 L2 在 `4.3e-7` 内。后续队列变大，盒内 GPU 整帧 P95 从相同计时批次的 17.91 升到 20.52 ms。

均匀保留一半续段把求交减少 422.53 万次，盒内合成单帧相对 L2 差异为 3.66% 至 3.86%。当帧接收面权重按几何实例统计主、折射终点，再乘吞吐量及剩余深度的近似项。只对保留路径的续段按 `1/q` 加权。它减少 321.59 万次求交。匹配实际续段预算的均匀组保留 524.08 万段，接收面组保留 523.57 万段，相差约 0.10%。

| 盒内同预算 | 两种子合成 RGB 相对 L2 | 两种子墙面色差 RMS | 该帧间接入射通量变化 |
| --- | --- | --- | ---: |
| 均匀保留 62% | 3.01%、2.92% | 2.63%、2.36% | -0.0515% |
| 接收面加权 | 3.06%、2.89% | 2.58%、2.74% | +0.0015% |

| 同批窗口计时 | 盒内近景 P95 | 正面 P95 |
| --- | ---: | ---: |
| O256 正式版 | 20.42 ms | 19.71 ms |
| 快速累加 | 19.21 ms | 17.57 ms |
| 均匀保留 50% | 17.41 ms | 16.15 ms |
| 均匀保留 62% | 17.54 ms | 16.81 ms |
| 接收面加权 | 17.82 ms | 16.51 ms |

均匀保留 50% 和接收面加权在正面达到 16.7 ms，盒内仍有差距。接收面权重在盒内未取得一致画质优势。首次漫反射分队列和两种抽样保留为可复现实验。现有正式启动入口继续使用 O256。

## 相机运动与支持范围

盒内同机位前移约 0.19 世界单位和转头约 5.5°。对每条路径上的盒面、墙面和地面做世界坐标对齐，排除被遮挡的点。RGB 版相对于快速累加版的运动亮度变化 P95 最大绝对差分别为 `1.10e-6`、`6.96e-7`。停住后 RGB 版的帧差亮度 RMS 最大为 `4.75e-7`。这两条路径内未观察到新的闪烁。

Lens 同机位焦点 `32×32` 区域与 32,768 spp Mitsuba 光线追踪参考比较，两版合成图的相对 L2 均为 72.48%，平均线性亮度约低 10.0%。相机、分辨率、场景和参考图哈希已核对。该区域依然存在较大的光照偏差。

当前材质范围沿用一致输运。论文 SMS 双折射板在场景菜单中走经典 SSPM，RGB 焦散场在该论文场景上的效果待验证。

## 复现和数据

```powershell
python tests/hrender/run_surface_scatter.py --output output/SSPM-Transport-Recheck-Window --phase window --cases near front ring-mixed lens pool-motion --variants all-native rgb-caustics --frames 96
python tests/hrender/run_surface_scatter.py --output output/SSPM-Transport-Recheck-Stats --phase stats --cases near --variants all-native first-diffuse uniform-tail uniform-tail-62 receiver-tail --frames 1
python tests/hrender/run_transport_quality.py --output output/SSPM-Transport-Recheck-Ring --cases ring-mixed --components combined caustic --variants all-native partial-caustics rgb-caustics
python tests/hrender/run_transport_quality.py --output output/SSPM-Transport-Recheck-Motion --cases near --variants all-native rgb-caustics --motion forward yaw
python tests/hrender/run_transport_quality.py --output output/SSPM-Transport-Recheck-Lens --cases lens --components combined --variants all-native rgb-caustics --references output/SSPM-Fixed-Budget-S2-20261110
```

最终 Release 已分别用两份 BAT 启动窗口并完成 24 帧。实验入口打开 RingMixed 和模式 17，正式入口打开 Cornell 和模式 8。两个报告均确认 1920×1080、2.6M 发射和 24 段上限。

本机阶段证据位于 `output/SSPM-Transport-Budget-20261111`，保留逐组命令、程序报告、线性画质指标、窗口采样和代表截图。临时 EXR 随采样处理清理。带对照图的手机阅读版在 `output/pdf/SSPM-Transport-Budget-20261111.pdf`。
