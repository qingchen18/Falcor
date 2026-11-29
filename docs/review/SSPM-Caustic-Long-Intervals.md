# SSPM 跨块接收区间实验

上一轮的扫描线用 32 像素的块表达可见接收面。Lens 1× 要写入 1454 万个区间，散射 P95 为 40.54 ms。Cornell 盒内的 5576 万个区间把重建耗时从 197.07 ms 降到 112.88 ms。一个连续平面跨过多个块时，同一条光束仍要重复写系数。

本阶段的研究问题是，**把可见接收面的连续区间作为累加单位，能否让每条光束的重建成本随真正的几何边界增长**。每行相同法线的光束共享透视分母。相邻块上的接收面身份一致时，合并它们的区间，沿用共同的二次多项式和一次像素求值。跨块前缀和按几何边界重置。GPU 原型以 512 像素为一组，在同一组内合并连续区间。

| 模式 | 逐行调度 | 区间 | 写入 |
| --- | --- | --- | --- |
| 1 逐像素 | 光栅 | 像素 | 混合 |
| 2 上轮扫描线 | 光栅 | 32 像素块内 | FP32 比较交换 |
| 3 计算对照 | 计算 | 32 像素块内 | FP32 比较交换 |
| 4 原生累加 | 同模式 3 | 32 像素块内 | 原生 FP32 |
| 5 跨块区间 | 同模式 3 | 跨块，同接收面 | 原生 FP32 |

计算三组共用一个保守投影宽度判定。外接投影宽度不足 32 像素、跨裁剪面或不能稳定求根的光束使用同核逐像素求值。模式 3 与 4 分离写入方式的影响，模式 4 与 5 分离区间合并的影响。原生 FP32 取决于设备能力，报告记录实际执行的方式。

先用双精度用例检查跨块、换面、断开的同一接收面及末尾不足一组的像素。然后以 1920×1080、260 万条光路、24 次反弹上限测 Lens、斜面遮挡和 Cornell 近景。静态比对核对光束摘要，记录 HDR 误差、覆盖、亮度、端点数量和额外显存。运动取样跟踪墙面、地面和盒面的世界位置。GPU 和窗口计时分别运行，关闭图像降噪、光照历史和 VR。

本阶段希望 Cornell 近景重建 P95 较上轮降低至少 30%，同时将 Lens 默认足迹的开销控制在逐像素对照附近。完整窗口帧时和同核精度一起判断实际价值。原型使用可见主接收层和像素中心求值，离线参考用于核对物理差异。

Mara 等人的光子主序密度估计使用光栅包围几何调度逐像素贡献。这里检验的是透视投影下的二次核在同接收面区间内合并，以及可见边界对合并机会的影响。[Mara 等，2013](https://casual-effects.com/research/Mara2013Photon/Mara13Photon.pdf)

## GPU 实测

| 重建方式 | Lens 1× P95 | Cornell 盒内 P95 |
| --- | ---: | ---: |
| 1 逐像素 | 21.34 ms | 195.79 ms |
| 2 上轮扫描线 | 41.78 ms | 113.30 ms |
| 3 计算，比较交换 | 25.36 ms | 117.45 ms |
| 4 计算，原生 FP32 | 22.70 ms | 82.75 ms |
| 5 跨块区间，原生 FP32 | 22.40 ms | 64.41 ms |

模式 3 到 4 的盒内端点计算从 105.84 降至 71.02 ms。模式 4 到 5 的端点数从 7106 万降至 3779 万，下降 46.8%，端点计算降至 52.68 ms。比较使用相同光束和足迹路由。跨块合并所用的首尾边界缓冲增加 0.49 MiB，系数缓冲保持同一布局。原生 FP32 在 RTX 4070 Laptop 上实测启用。

窗口里，上轮扫描线到跨块区间，Lens 从 18.5 升至 29.2 FPS，帧间隔 P95 从 54.74 降至 35.08 ms。Cornell 盒内从 7.6 升至 12.2 FPS，帧间隔 P95 从 133.01 降至 82.72 ms。盒内焦散重建 P95 相较上轮降低 43.2%，Lens 默认足迹重建比逐像素多 4.9%。

| Lens 足迹压力测试 | 逐像素 P95 | 计算 32 像素 P95 | 跨块区间 P95 |
| --- | ---: | ---: | ---: |
| 2× | 66.00 ms | 60.48 ms | 57.90 ms |
| 4× | 217.38 ms | 79.45 ms | 52.49 ms |

放大测试只缩放光束椭圆轴。当前设计按实际可见区间枚举，仍有逐行成本和小足迹的逐像素工作。在连续接收面上，端点数量取决于区间与接收面的交集数及 512 像素组边界。每像素求值前的前缀和在 Lens 和 Cornell 的 P95 均低于 1 ms。

## 同核质量

| 静态机位 | 焦散通量相对 L2 差异 | 合成图相对 L2 差异 | 新增近黑像素（合成） |
| --- | ---: | ---: | ---: |
| Lens | 0.00007% | 0.00006% | 0 |
| Cornell 盒内 | 0.07647% | 0.03133% | 0 |
| 斜面遮挡 | 0.00006% | 0.00006% | 0 |
| 彩色玻璃环 | 0.00630% | 0.00258% | 0 |

四组静态光束记录摘要均一致。Lens 32×32 焦点区域相对 32768 spp 的离线参考仍有约 47.2% 的局部误差。当前原型验证重建方式，输出基于主接收层上的像素中心核。

Lens 4× 压力测试另采集 HDR 输出。两次运行核对了相同机位、种子和 1,657,893 条光束。跨块版的焦散通量相对差异为 0.100%，焦散层新增 248 个近黑像素，合成图新增为 0。压力测试抓帧关闭逐像素统计，光束摘要核对来自前述默认足迹四组。

Cornell 盒内取前移、转头轨迹的第 1、10、20、21 帧。按世界位置匹配盒面、墙面和地面时，相邻帧亮度变化 P95 为逐像素的 0.993 至 1.012 倍。复测的四帧中，模式 4 的焦散通量最大相对差异为 0.0091%，模式 5 为 0.516%。跨块版在第 20 帧的焦散层新增 8 个近黑像素，合成图新增为 0。误差增幅出现在跨块合并和求值路径，长区间的 FP32 系数抵消需要继续核查。

使用同一机位、预算和分辨率测得表面图集原生累加路径 Lens 为 88.6 FPS，Cornell 盒内为 54.2 FPS。该路径采用自己的表面估计器。跨块模式保留在本地作为同核重建实验。

## 复现

Release 下通过 `--game-caustic-scanline 5` 使用跨块原型。每次运行的完整参数写入实验目录的 `command.json`。

```powershell
python tests/hrender/test_scanline_caustics.py -v
python tests/hrender/run_caustic_scanline.py --phase quality --cases lens near tilt --modes pixel compute-short compute-long --output output/interval-quality
python tests/hrender/run_caustic_scanline.py --phase gpu --cases lens near --modes pixel scanline compute-cas compute-short compute-long --output output/interval-gpu
python tests/hrender/run_caustic_scanline.py --phase window --cases lens near --modes scanline compute-long --frames 96 --output output/interval-window
python tests/hrender/run_caustic_scanline.py --phase motion --cases near --modes pixel compute-short compute-long --output output/interval-motion
python tests/hrender/run_caustic_scanline.py --phase gpu --cases lens --scales 2 4 --modes pixel compute-short compute-long --output output/interval-scale
```
