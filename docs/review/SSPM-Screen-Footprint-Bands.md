# 屏幕空间焦散的采样密度与单帧性能

HRenderNew，2026-11-29。测试机为 RTX 4070 Laptop GPU，D3D12。最终 Release 重新从论文 BAT 打开水箱与透镜，并复核盒内和焦点的光束指纹、线性图像误差以及部署的着色器哈希。[本轮数据汇总](../delivery/sspm-research/SSPM-Screen-Bands-20261129/validation.json)

后续实验追踪了跨裁剪面的全分辨率开销，并把曲面上的实际光子落点与离线参考对齐。[大足迹工作量、曲面焦点与下一阶段计划](SSPM-Shared-Film-Footprints.md)

## 哪些光子值得逐像素计算

在 Cornell 水箱近景，逐足迹法每帧接收 186,484 个候选焦散足迹，产生约 12.15 亿次通过表面和核检查的像素求值。镜头拉近时，一条光束的世界空间大小相同，覆盖的屏幕像素却变多。透镜焦点暴露了另一种误差。核心位置已有大量独立落点，把每个落点继续铺成椭圆，会抹平真实的亮度峰。

为区分这两种情况，我们在同一帧投影光子，并在可见接收面上测量局部有效落点数。权重取光子 RGB 通量的最大分量。每个 4×4 屏幕格累加权重及其平方，查询时扣除当前光子，在同一接收面的相邻格间插值。每像素有效数量从 32 增至 128 时，落入当前像素的通量比例平滑地从 0 增至 1。像素接收的通量除以四条角射线在真实平面上围成的面积。这个数量衡量局部采样支撑，包含同一发射路径或相关采样时，仍可能高估独立样本数。

剩余通量沿光学椭圆分布。按椭圆投影的短半轴选择屏幕网格间距，并在相邻尺度之间连续分配通量。这样可以少算宽光斑，又能让窄焦线使用较密的网格。第二个候选在投影规则的细光束上使用两像素网格，先沿投影主轴拓宽欠采样的方向，再按扩大的面积归一化。读取网格时，两个方向各用一个中心二阶差分修正线性插值造成的展宽。单个未截断的二次抛物面可以由这一修正精确重建。足迹边界、透视变换和稀疏采样仍会引入误差。

```mermaid
flowchart LR
  A[本帧 260 万条光路] --> B[真实落点、通量与光学足迹]
  B --> C[投影到当前屏幕接收面]
  C --> D[同一面上有效落点数]
  D --> E[密集部分直接积入像素]
  D --> F[剩余通量按足迹短轴选屏幕网格]
  E --> G[相机实际命中点的单帧照度]
  F --> G
```

这些网格以当前相机的像素为坐标，每帧重建。实例、几何法线和量化平面距离限定共享范围。没有取得网格页的面走原逐像素路径。哈希冲突只能扩大保守可见边界，读取网格前还要核对接收面。只有当全部剩余足迹的三个通量分量完全相等时，才能用单通道累加并复原 RGB。彩色光源保留 RGB。追踪和间接 Global 沿用共同管线。屏幕算法验证的范围是主可见接收面上的焦散。

设有 D 个足迹，P 个屏幕像素，第 i 个剩余足迹面积为 Aᵢ，网格间距为 sᵢ。逐足迹求值的主要代价为 ΣAᵢ，新方法近似为 O(D + P·L + M + ΣAᵢ/sᵢ²)。L 为读取的尺度数，本次至多为 6。M 为需清空的接收面网格节点数，受页数和分辨率限制。对形状相似、整体放大的椭圆，间距随短轴增加，单足迹的网格求值量主要取决于长短轴比。极细的斜焦线、网格间距上限、曲面回退和裁剪面交叉仍可能使工作增长。显存、片元调度和混合带宽也影响 GPU 时间。

多尺度焦散重建已有先例。本轮值得继续检验的研究假设是，同一条光路的通量能否按当前像素的有效落点密度分配，从而在稀疏区域控制方差，在密集焦点降低足迹展宽偏差。[Hierarchical Caustic Maps](https://cwyman.org/papers/i3d08_hcm.pdf) · [Adaptive Caustic Maps Using Deferred Shading](https://cwyman.org/papers/eg09_adaptiveCaustics_small.pdf)

## 透镜焦点如何验证

冻结的一批 1,682,290 条完整光束中，有 1,077,429 个真实落点投到焦点的 96×96 裁剪区域。光源、相机、表面面积与其余照明固定，用同机位 32,768 spp 的离线光追作参照。直接计入像素的 RGB 相对 L2 误差为 2.01%，把原始光学椭圆精确积分到像素后为 46.36%。因此这个焦点的主要误差来自核的宽度。实际窗口使用的算法在两个独立光子种子上分别得到 1.98% 和 2.00%，原逐足迹法两次均为 46.37%。图中三张裁剪共用对数亮度显示，曲线是穿过参考峰值的线性亮度。[冻结光束实验](../delivery/sspm-research/SSPM-Screen-Bands-20261129/lens-impacts.json) · [实机线性图像与测量](../delivery/sspm-research/SSPM-Screen-Bands-20261129/release-quality/summary.json) · [第二个种子](../delivery/sspm-research/SSPM-Screen-Bands-20261129/independent-seed/summary.json)

![同一透镜焦点的光追参考、旧算法与密度自适应算法](../delivery/sspm-research/SSPM-Screen-Bands-20261129/lens-focus-comparison.png)

## 实际窗口能否实时

下表为完整窗口的中位 FPS，括号内为帧间隔 P95，单位毫秒。分辨率为 1920×1080，每帧按稳定的发射序列实际追踪 2,600,000 条光路，反弹上限 24，无 NRD、辐射历史和帧插值。所有分阶段计时与诊断计数在窗口测试中关闭。逐足迹对照使用 67 个预热后的帧间隔，新算法静止用 147 个，连续转头并前移用 83 个。将 P95 ≤33.33 ms 作为本轮的 30 FPS 交互指标，16.67 ms 对应 60 FPS。

| 镜头 | 逐足迹，静止 | 密度自适应，静止 | 密度自适应，持续移动 |
| --- | ---: | ---: | ---: |
| 水箱盒外全景 | 9.68（113.13） | 31.52（35.18） | 29.75（37.68） |
| 水箱盒内近景 | 4.59（239.90） | 42.28（25.02） | 38.57（28.26） |
| 透镜焦点 | 28.66（37.91） | 58.76（17.99） | 50.35（20.92） |

从论文 BAT 的普通入口启动两轮并核对相机矩阵、实际光路数和重建模式。水箱全景每轮 160 帧，得到 30.72、31.15 FPS，P95 为 34.31、33.26 ms。透镜每轮 96 帧，得到 55.36、55.14 FPS，P95 为 19.53、19.61 ms。盒外静止恰在 30 FPS 的边缘，持续移动时超过帧预算。六个机位的实测尚未达到持续 60 FPS。上一阶段在同硬件与机位测到 O256 的盒外、盒内、透镜分别为 38.64、35.86、12.44 FPS。水箱盒外的 O256 仍更快。[逐足迹窗口](../delivery/sspm-research/SSPM-Screen-Bands-20261129/windows/summary.json) · [静止窗口](../delivery/sspm-research/SSPM-Screen-Bands-20261129/release-window/summary.json) · [移动窗口](../delivery/sspm-research/SSPM-Screen-Bands-20261129/release-moving-window/summary.json) · [最终水箱 BAT](../delivery/sspm-research/SSPM-Screen-Bands-20261129/deployed-waterbox.json) · [最终透镜 BAT](../delivery/sspm-research/SSPM-Screen-Bands-20261129/deployed-lens.json) · [上一阶段对照](SSPM-Screen-Footprint-Groups.md)

三个彩色残余通量场景也各测了 96 帧。彩色玻璃环从 16.29 提升至 29.47 FPS，P95 35.50 ms。倾斜地面与遮挡板从 32.94 提升至 50.25 FPS，P95 20.86 ms。曲面接收从 34.98 提升至 40.19 FPS，P95 25.97 ms。在六个静止机位中，四个达到 30 FPS 的 P95 指标。彩色玻璃环与水箱盒外仍超出帧预算。[彩色场景实际窗口](../delivery/sspm-research/SSPM-Screen-Bands-20261129/color-window/summary.json)

单帧工作量比较固定相机、种子和光路传输，对每个场景核对了到达焦散光束的数量与双重指纹。计数为通过核函数检查的片元，另有落点直写、网格读取、追踪和呈现开销。

| 镜头 | 相同输入光束 | 逐足迹核求值 | 新算法核求值 | 求值量缩减倍数 |
| --- | ---: | ---: | ---: | ---: |
| 盒外全景 | 2,072,560 | 604,865,947 | 108,429,398 | 5.6× |
| 盒内近景 | 186,484 | 1,214,586,980 | 47,814,665 | 25.4× |
| 透镜 | 1,657,893 | 119,387,203 | 20,350,785 | 5.9× |
| 彩色光、曲面接收 | 1,675,652 | 37,101,034 | 26,910,650 | 1.4× |
| 倾斜地面与遮挡板 | 1,669,499 | 102,014,172 | 15,532,255 | 6.6× |
| 彩色玻璃环 | 1,536,053 | 303,291,889 | 73,127,478 | 4.1× |

透镜有 761,863 个记录全部落入像素，257,156 个部分落入像素。水箱近景没有记录达到直写条件，25.4× 的差异来自对宽足迹的多尺度求值。曲面上的收益最小。诊断关闭时，1080p 焦散重建的已分配资源从 47.46 MiB 增至 386.14 MiB，包含接收面页、颜色与中性光累积目标、光束索引和落点矩。此数仅统计该阶段的资源。[逐场景计数与输入校验](../delivery/sspm-research/SSPM-Screen-Bands-20261129/release-quality/summary.json)

再固定盒内相机与 186,484 个输入，把足迹两条轴同时乘以 0.5、1、2、4。逐足迹每帧的有效核求值依次为 3.60、12.15、37.12、94.67 亿次，新方法为 0.21、0.48、1.57、6.14 亿次。正常尺寸下减少 25.4 倍，4 倍轴长时仍减少 15.4 倍。新方法自身从正常尺寸到 4 倍轴长，工作量也增长了 12.8 倍。这个压力测试显示当前实现在极大足迹下仍受覆盖面积影响。非物理的轴长只用于观察工作量，画质和 FPS 都在正常尺寸测量。[面积压力测试](../delivery/sspm-research/SSPM-Screen-Bands-20261129/area-scaling/summary.json)

## 盒面、墙面与地面的画质

下列为线性 RGB 相对 L2 误差，参考为同机位 65,536 spp 离线光追。盒面大区域覆盖 680×890 像素。第二个光子种子的整帧误差由 13.19% 变为 13.38%，与主测趋势一致。图中可见部分细焦线在两个实时估计中都比参考宽，尤其是盒面中央的一条斜线。

| 同机位区域 | 逐足迹 | 密度自适应 |
| --- | ---: | ---: |
| 完整盒内画面 | 13.15% | 13.34% |
| 盒面大区域 | 11.86% | 11.88% |
| 盒面小区域 | 11.82% | 11.92% |
| 背墙 | 8.69% | 8.73% |
| 地面 | 9.49% | 9.56% |

![水箱内同机位，逐足迹、研究原型和 65536 spp 离线光追，并放大盒面](../delivery/sspm-research/SSPM-Screen-Bands-20261129/cornell-near-comparison.png)

六个机位的一帧对逐足迹图逐像素检查，亮度大于 1e−5 的位置在新算法中均未掉到 1e−6 以下。专门的彩色曲面接收场景在 16,384 spp 参考裁剪中，两种实时方法误差都为 58.24%，参考发亮而实时结果接近黑的像素仍有 8 个。倾斜面和玻璃环本轮验证的是输入一致、RGB 路径、图像有限性与覆盖。它们尚缺这两个镜头的独立真值评分。[全部裁剪与覆盖测量](../delivery/sspm-research/SSPM-Screen-Bands-20261129/release-quality/summary.json)

## 相机移动的代价

把固定的世界点投影到每个机位，双线性读取并检查同一接收面。对同时转头、前移的第 8→9、14→15、20→21 帧计算线性亮度绝对变化 P95。盒面、墙面、地面分别有 64、3024、264 个共同可见采样点。逐足迹的变化为 0.00062、0.00041、0.00089，新算法为 0.00371、0.00181、0.00413，分别约为各区域平均亮度的 0.59%、0.48%、0.63%。相机停止后同一区域的相邻帧变化均小于 4×10⁻⁸。单帧精度接近时，移动仍会暴露屏幕采样格的离散误差。[世界点运动测量](../delivery/sspm-research/SSPM-Screen-Bands-20261129/release-motion/summary.json)

透镜需要把物理亮度变化与闪烁分开。对第 20、21 帧的真实相机矩阵分别用 Mitsuba 光线追踪 8,192 spp，108×108 裁剪覆盖同一个焦点。独立半样本相对整份参考的误差均低于 0.04%。在 11,281 个共同可见位置，参考自身的重投影帧差范数相当于第 20 帧参考范数的 5.49%。实时帧差减去参考帧差后，逐足迹残差为 **5.54%**，新算法为 **0.46%**。单看两张实时图的亮度变化会把锐利焦点跨越像素的真实变化也计为闪烁。两次移动机位各自的单帧误差从 44.25% 和 43.22% 降至 1.72% 和 1.89%。此结果覆盖这一对移动机位。[移动光追参考、收敛与重投影误差](../delivery/sspm-research/SSPM-Screen-Bands-20261129/moving-focus/reference-comparison.json)

## 剩余帧时在哪里

单独启用 GPU 时间戳，预热后每个镜头取得 28 帧。表中单位为毫秒，各列取独立中位数。焦散绘制已包含在屏幕焦散重建中，屏幕焦散重建又包含在完整 GPU 帧中。

| 镜头 | 完整 GPU 帧 | 光路追踪与沉积 | 屏幕焦散重建 | 其中足迹绘制 |
| --- | ---: | ---: | ---: | ---: |
| 盒外全景 | 31.81 | 14.50 | 8.98 | 6.65 |
| 盒内近景 | 23.91 | 12.32 | 4.15 | 2.67 |
| 透镜 | 17.37 | 6.56 | 4.42 | 1.51 |

盒外可见约 207 万个焦散足迹，盒内近景仅约 19 万个。近景的屏幕覆盖代价已大幅下降，盒外的主要负担是追踪、准备和投影大量有效光束。对同一重建器还分别测试了齐次包围裁剪、内联光线查询、共享光学三角形数据，盒外中位 FPS 为 29.07、30.58、31.38，P95 为 36.94、36.14、47.90 ms。研究入口采用共同的追踪配置 48。[GPU 逐帧计时](../delivery/sspm-research/SSPM-Screen-Bands-20261129/release-gpu/summary.json) · [齐次裁剪](../delivery/sspm-research/SSPM-Screen-Bands-20261129/homogeneous-window/summary.json) · [内联光线查询](../delivery/sspm-research/SSPM-Screen-Bands-20261129/inline-window/summary.json) · [光学几何共享](../delivery/sspm-research/SSPM-Screen-Bands-20261129/optics-window/summary.json)

另以相同水箱全景各运行 128 帧，分别在第 3、6、10 次反弹后将仍存活的光路排入后半段，也测试了不分段、按材质分组与硬件着色重排。每种设置的总反弹上限均为 24。默认在第 6 次后分段的首尾两轮为 30.85 和 30.61 FPS，其余设置最高为 29.63 FPS。后续优先研究能否在写出光束时直接形成接收面所需的屏幕表示，减少盒外每帧两百多万个足迹的搬运和重复投影。验收同时观察盒外移动 P95、盒内细焦线宽度与曲面参考误差。[追踪调度的对照](../delivery/sspm-research/SSPM-Screen-Bands-20261129/trace-scheduling/summary.json)

## 使用与复现

双击项目根目录的 [Start-HRender-SSPM-Paper.bat](../../Start-HRender-SSPM-Paper.bat) 打开水箱，面板标题显示 `SSPM / density-adaptive screen caustics`。版本比较菜单中可以切回 `Screen caustics / density-adaptive`。同一入口支持 `-Scene Lens` 和 `-Scene RingMixed`。SMS 和 Plane 沿用原材质兼容预设。日常的「启动HRender-最新版」入口对应 O256。[启动设置](../../tools/run-sspm-paper.ps1)

以下命令在项目根目录运行。输出目录需要是新目录。画质测量使用同机位离线参考，渲染与逐帧计时分别运行。

```powershell
$env:PYTHONIOENCODING='utf-8'
cmake --build build/windows-vs2022 --config Release --target HRenderNew --parallel 8
python tests/hrender/run_caustic_scanline.py --phase window --cases front near lens --modes pixel density-filtered --frames 160 --output output/ScreenBands-Repro/window
python tests/hrender/run_caustic_scanline.py --phase window-motion --cases front near lens --modes density-filtered --frames 96 --output output/ScreenBands-Repro/moving-window
python tests/hrender/run_caustic_scanline.py --phase quality --cases near lens curved tilt ring-mixed front --modes pixel density-filtered --seeds 1337 58013 --offline output/SSPM-Fixed-Budget-S2-20261110 --box-reference E:/HRenderResults/SSPM-Box-GT-20261104/gpu-65536-unlimited/reference-65536.exr --output output/ScreenBands-Repro/images
python tests/hrender/run_caustic_scanline.py --phase motion --cases near lens --modes pixel density-filtered --output output/ScreenBands-Repro/motion
$env:PYTHONPATH=(Resolve-Path build/sspm-quality/mitsuba-replay-deps).Path
python tests/hrender/study_screen_band_impacts.py output/ScreenBands-Repro/motion/lens-1-1337 --moving-lens-inputs output/SSPM-Fixed-Budget-S2-20261110/reference-lens-final/lens-inputs.json --output output/ScreenBands-Repro/motion/moving-reference.json
```
