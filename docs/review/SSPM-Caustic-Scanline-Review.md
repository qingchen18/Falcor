# SSPM 扫描线焦散验证

把同一接收面上的焦散椭圆分解为扫描线区间，可以在像素求值之前合并多个光束。实验比较两种执行方式。两者使用同一批光束、接收面匹配条件、归一化抛物核和像素中心位置。

## 算法

设投影到接收平面的光束中心为 \(b\)，主次轴为 \(a_0,a_1\)，RGB 通量为 \(\Phi\)。光束权重为 \(2\Phi\,\max(0,1-u^2-v^2)/(\pi\lVert a_0\times a_1\rVert)\)，其中 \(u,v\) 为交点相对于 \(b\) 的椭圆坐标。

- **逐像素**光栅化椭圆外接四边形，筛选命中同一接收面的像素，计算上述权重并混合。
- **扫描线**按可见实例、法线和量化平面位置切分每行，片段上限为 32 像素。沿一行，相机光线方向 \(r(x)\) 对像素横坐标 \(x\) 为一次函数。对于同法线 \(n\) 的所有光束，\(u,v\) 有同一个分母 \(D(x)=n\cdot r(x)\)。将核乘以 \(D(x)^2\) 后，分子是关于 \(x\) 的二次多项式。求其正值区间，和可见接收区间取交，在首端加系数，在需要取消贡献的尾端减系数。
- 对系数做分段前缀和，再按像素除以 \(D(x)^2\)。跨裁剪面和不适合求二次根的光束仍以同核光栅求值。当前实验处理主接收层，合成沿用已有的间接路径处理。

若 \(P\) 是逐像素光栅化产生的片段总数，\(R\) 是所有候选光束行数，\(I\) 是区间遍历次数，\(F\) 是回退片段数，\(N\) 是光束数，\(W,H\) 是分辨率，则重建工作由 \(O(N+P)\) 改为 \(O(WH+N+R+I+F)\)。\(I\) 包含未匹配接收面的区间，统计表只记录通过匹配的区间。平面连续区间能以一次系数更新覆盖多个像素，固定的 32 像素上限和几何分割会限制这一收益。每个端点当前写 9 个 FP32 系数，原子重试和光栅混合吞吐会影响实际交叉点。

## 验证条件

1920×1080，RTX 4070 Laptop，260 万条光路含先导，反弹上限 24。每帧追踪光子，关闭 NRD、图像降噪和光照历史。主接收层几何与光源设置成对冻结。固定视角比较读取线性 EXR，并用两个顺序无关的 64 位摘要核对输入光束记录。GPU 测试预热 12 帧后保留 32 帧，窗口测试关闭 GPU 计时与截图并保留 83 个帧间隔。统计和抓帧独立运行。

## 实测

| 场景 | 逐像素重建 GPU P95 | 扫描线重建 GPU P95 | 扫描区间平均覆盖 |
| --- | ---: | ---: | ---: |
| Lens，足迹 0.5× | 7.58 ms | 25.43 ms | 4.58 px |
| Lens，足迹 1× | 21.31 ms | 41.85 ms | 8.21 px |
| Lens，足迹 2× | 66.01 ms | 81.75 ms | 13.46 px |
| Lens，足迹 4× | 217.52 ms | 260.58 ms | 17.86 px |
| Cornell 盒内，足迹 1× | 197.07 ms | 112.88 ms | 21.22 px |

窗口 Lens 从 29.9 降至 18.5 FPS，帧间隔 P95 从 34.15 增至 54.97 ms。Cornell 盒内从 4.7 升至 7.6 FPS，帧间隔 P95 从 215.07 降至 133.03 ms。Lens 1× 扫描线重建的逐行散射 P95 为 40.54 ms，前缀和与像素求值为 0.74 ms。扫描线相对逐像素多用 71.19 MiB 的系数缓冲。

Lens 1× 有 1.19 亿次有效像素覆盖，扫描方式写入 1454 万个接收区间。盒内 11.83 亿次扫描覆盖压缩为 5576 万个区间，另有 3158 万次回退像素覆盖。重建耗时在这个盒内机位降低 42.7%。Lens 的四档足迹均更慢。覆盖像素数压缩后的收益还取决于逐行调度、尾端取消、写入冲突和回退面积。当前 RTX 上的端点用比较并交换实现 FP32 原子累加，计时对应这一实现。

| 静态机位 | 光束条数 | 焦散通量相对 L2 差异 | 合成图相对 L2 差异 | 新增近黑像素 |
| --- | ---: | ---: | ---: | ---: |
| Lens | 1,657,893 | 0.0043% | 0.0043% | 0 |
| 斜面遮挡 | 1,669,499 | 0.0448% | 0.0444% | 0 |
| Cornell 盒内 | 186,484 | 0.0084% | 0.0037% | 0 |

新增近黑像素以对照亮度大于 \(10^{-5}\)、候选亮度不高于 \(10^{-6}\) 计数。三组光束摘要均一致。Lens 焦点 32×32 区域相对同机位 32768 spp 离线参考的 L2 误差，两种模式均约 47.2%。重建等价可用于验证算法，焦点与物理参考之间的差异仍需独立解决。扫描线保留为实验对照。

Cornell 前移和转头测试取第 1、10、20、21 帧。四张焦散通量图的相对 L2 差异最高为 0.0100%。第 20 至 21 帧在盒面、墙面和地面分别匹配 64、3024 和 264 个世界位置。扫描线亮度变化 P95 为逐像素的 0.985 至 1.000 倍。这一短轨迹验证了改写重建没有引入明显额外的亮度跳变。

## 复现

在项目根目录使用 Release 构建。两种模式分别使用 `--game-caustic-scanline 1` 和 `--game-caustic-scanline 2`。每次实验的完整命令由脚本写入 `command.json`。

```powershell
python tests/hrender/test_scanline_caustics.py -v
python tests/hrender/run_caustic_scanline.py --output output/scanline-quality --phase quality --cases lens tilt near --offline output/SSPM-Fixed-Budget-S2-20261110
python tests/hrender/run_caustic_scanline.py --output output/scanline-gpu --phase gpu --cases lens --scales 0.5 1 2 4
python tests/hrender/run_caustic_scanline.py --output output/scanline-near --phase gpu --cases near
python tests/hrender/run_caustic_scanline.py --output output/scanline-window --phase window --cases lens near --frames 96
python tests/hrender/run_caustic_scanline.py --output output/scanline-work --phase work --cases lens --scales 0.5 2 4
python tests/hrender/run_caustic_scanline.py --output output/scanline-motion --phase motion --cases near
```
