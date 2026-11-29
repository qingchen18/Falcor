# 屏幕空间共享光子足迹

2026-11-29 · HRenderNew · RTX 4070 Laptop GPU，D3D12

## 一组光子共用一个足迹

一条真实光路在三维场景中折射或反射，抵达漫反射接收面时产生一个带方向、大小和 RGB 通量的椭圆。镜头靠近时，椭圆在屏幕上覆盖更多像素。若一百个相似的椭圆几乎重合，逐足迹算法仍会在每个像素上做近一百次相似的求值。

本轮改动覆盖焦散重建。各同核候选共用现有的三维光路追踪和间接 Global 表面估计。下文的重建毫秒数只计焦散这一段，实际窗口 FPS 包括整条渲染管线。

```mermaid
flowchart LR
    A[本帧光路与落点] --> B[投影中心与两条足迹轴]
    B --> C[按屏幕位置、尺度、方向和接收面分组]
    C --> D[累加 RGB 通量、亮度重心和二阶矩]
    D --> E[每组绘制一个椭圆]
    B --> F[不适合合并或哈希表拥挤的光子]
    F --> G[绘制原始椭圆]
    E --> H[在本帧可见接收面上求值]
    G --> H
```

合并后保持整组的 RGB 总通量。对归一化核 `2(1−r²)/π`，世界空间两条半轴 `u,v` 对应的协方差为 `(uuᵀ+vvᵀ)/6`。合并时把单个椭圆的协方差与各中心相对重心的散布相加，再由两个特征值和特征向量恢复椭圆。它保留亮度分布的一阶、二阶矩。多峰形状、偏度，以及不同颜色各自的重心都可能变化。

细分组每个倍频程分两档，位置格距取该档半轴的一半。粗分组每个倍频程一档，格距取一条半轴。两者跨场景共用规则。法线、实例及量化平面键限制合并，像素着色时再检查接收面。单光子组原样绘制，投影退化和哈希探测耗尽的记录逐个绘制。每帧重新计算光照，主接收层以外的可见性仍受当前原型约束。[分组与矩计算](../../Source/HRender/Shaders/SSPM/ScreenFootprintGroups.slangh) · [绘制与表面检查](../../Source/HRender/Shaders/SSPM/CausticScanline.slang)

接收面键使用实例、法线与平面距离。同一实例中互不连通的共面薄片可能得到同一个键。弯曲接收面上相邻三角形的几何法线不同，也会失去共享机会。公开玻璃测试包含弯曲的折射体，评分对象是透射光落到的可见平面。隔着玻璃看接收面的多层重建仍待验证。

## 工作量如何变化

令 `D` 为输入足迹数，`P` 为屏幕像素数，`A` 为一个足迹造成的屏幕求值工作。逐足迹重建约需 `O(D + P + Σᵢ Aᵢ)`。分组限定每个输入至多探测 16 个哈希槽，然后绘制 `G` 个代表和回退的单个光子，约需 `O(D + P + Σ组 A组 + Σ回退 Aᵢ)`。固定形状、同一连续平面及适度透视下，格子随足迹变大，每像素邻近的同类代表数可以保持有界。方向、尺度、遮挡层数和回退比例决定能否在真实场景接近这一条件。测试机上分组比逐足迹多分配 **约 145 MiB** 的重建缓冲，按 260 万条记录的容量分配。此数字不含两个方案共用的光束存储和整个应用的其他资源。[缓冲与统计](../../Source/HRender/Passes/CausticScanline.cpp)

可在单个平面上估算这项节省。设某档的投影半轴为 `a,b`，格距为 `s·a,s·b`，屏幕内部至多约有 `P/(s²ab)` 个这种格子。每个非空格子绘制一个面积随 `ab` 增长的代表。两者相乘约为 `P/s²`，投影面积抵消了。这个推导还要求足迹的外接绘制成本与其有效面积同阶。极细的斜向椭圆、跨边界的透视足迹、多个接收层和回退记录都可能打破估算。真实近景上仍要数实际展开的格子和片元。

经典 SSPM 在落点投影后做固定 7×7 邻域重建。O256 使用表面光照场。第三项对照按 Mara 等人的分块收集思路构建 8×8 屏幕块的光子列表，在每个像素遍历完整列表，并使用与逐足迹绘制相同的抛物核和表面判定。跨裁剪面或超过 256 块的足迹交给原始光栅路径，列表空间用尽时完整回退。该对照检验共享光子列表与共享核求值的差别。原论文另测了列表抽样，使用的核函数和硬件也不同。[Mara 等，2013](https://mail.casual-effects.com/research/Mara2013Photon/Mara13Photon.pdf) · [分块对照](../../Source/HRender/Shaders/SSPM/ScreenFootprintTiles.slangh)

## 验证口径

实际渲染器使用 1920×1080、260 万条发射光路、24 次反弹上限，关闭图像降噪和光照历史。对同核方法核对到达光束的数量与顺序无关的双重指纹。固定镜头的人为 1×、2×、4× 压力测试只缩放两条足迹轴，用于隔离屏幕覆盖成本。实际窗口测量使用正常物理足迹，关闭 GPU 计时。研究原型和 O256 关闭诊断计数，经典路径按其原有设置运行。经典和 O256 按各自的原有算法追踪，在相同场景、相机与发射预算下作整机比较。

公开场景另从 Mitsuba/OptiX 追踪实际三角网格，把冻结的光子交给与窗口相同的 D3D12 分组函数。以独立高采样通量图评价直接可见的地面，分别检查两个光子种子的单帧误差、焦线半高全宽及九个机位的转头和平移。离线评分对有限像素做积分。单个光子用 256、1024 个积分点复算，合并后按每个代表携带的通量增加积分点，最高 131072。正常窗口按像素中心求值，窗口上的闪烁另用同一批世界点重投影测量。[公开场景回放与评分](../../tests/hrender/study_screen_groups.py) · [实际窗口与光束对照](../../tests/hrender/run_caustic_scanline.py)

相同光子、相同 1024 点积分下，D3D12 的逐足迹图相对独立 CUDA 实现的 L2 差异在镜面、折射板和玻璃分别为 0.019%、0.021%、0.029%。在玻璃上把积分点从 256 增至 1024，图像变化仍约为参考范数的 3%–4%。因此下文十分之一个百分点以内的静态差别只说明两种方法接近，解读时也要看线宽和运动。

## 细焦线与运动

每个公开场景的参考由两批独立的 268,435,456 条光路合成。下表给出第一种子的线性通量相对 L2 和重投影后的转头、平移残差，均为百分数，越低越好。

| 场景 | 逐足迹，静态 / 转头 / 平移 | 细分组 | 粗分组 |
| --- | ---: | ---: | ---: |
| 法线贴图镜面 | 7.81 / 2.44 / 2.78 | 7.78 / 2.47 / 2.83 | 8.08 / 3.59 / 3.68 |
| 双折射板 | 9.29 / 2.41 / 2.85 | 9.23 / 2.51 / 2.93 | 9.36 / 5.11 / 5.41 |
| 曲面玻璃，24° 面光源加遮挡 | 10.02 / 4.20 / 3.34 | 9.96 / 4.13 / 3.27 | 9.94 / 4.20 / 3.39 |

镜面参考焦线半高全宽为 **2.16 px**，三种重建均在 **2.15 px** 左右。双折射板的粗分组即使在静止截图里保住了线宽，转头残差也达到逐足迹的 **2.12 倍**。曲面玻璃的指定剖面在参考中宽 **21.16 px**，逐足迹和细分组只达到 **10.74 和 10.70 px**。这项误差已存在于输入足迹模型。三个场景中细分组与逐足迹的静态误差差距均小于 0.1 个百分点，第二个种子也得到相近结果。图中每行使用相同的固定曝光与显示曲线。[镜面数据](../delivery/sspm-research/SSPM-Screen-Groups-20261129/public/mirror/scores.json) · [折射板数据](../delivery/sspm-research/SSPM-Screen-Groups-20261129/public/slab/scores.json) · [曲面玻璃数据](../delivery/sspm-research/SSPM-Screen-Groups-20261129/public/wide-blocked/scores.json)

![公开场景同机位局部，从左到右为独立参考、逐足迹、细分组和粗分组](../delivery/sspm-research/SSPM-Screen-Groups-20261129/screen-groups-quality.png)

彩色构造用例将不同实例、相反法线和上下两层接收面放在相同屏幕位置。四个面的 RGB 总和、亮度一阶与二阶矩分别通过数值校验，未发生跨组合并。另把一簇光子的中心放在屏幕右侧之外，检查其伸入画面的尾部。两档分组的边缘可见通量均比逐足迹约低 **1.9%**。整组守恒仍允许裁剪后的小区域产生偏差。[边缘与分面校验](../delivery/sspm-research/SSPM-Screen-Groups-20261129/boundary-check.json)

## 实际渲染器中的五个视角

下表使用正常物理足迹和种子 1337。屏幕求值数是通过表面与核检查的光栅片元计数。整图误差为线性 RGB 相对逐足迹合成图的 L2。表中各方案共用同一核函数、接收面判定和输入光束。

| 场景 | 输入足迹 | 细分组代表数 | 粗分组代表数 | 细 / 粗整图误差 |
| --- | ---: | ---: | ---: | ---: |
| Cornell 盒外 | 2,072,560 | 1,174,205 | 531,043 | 0.13% / 0.48% |
| Cornell 盒内 | 186,484 | 113,306 | 56,692 | 0.31% / 0.94% |
| Lens | 1,657,893 | 80,526 | 28,230 | 1.96% / 7.62% |
| 倾斜接收面与遮挡片 | 1,669,499 | 71,933 | 29,977 | 2.17% / 4.53% |
| 混合材质玻璃环 | 1,536,053 | 237,972 | 85,575 | 0.51% / 2.15% |

Lens 的实际核求值从 1.19 亿次降至细分组的 2045 万次和粗分组的 1004 万次。Cornell 盒内从 12.15 亿次降至 8.63 亿次和 4.91 亿次。近景虽然只收到 18.65 万个待绘制足迹，细分组已经出现 **7169** 种形状档位，Lens 只有 **853** 种。细分组在 Lens 和倾斜面上分别新增 4 和 2 个近黑像素，粗分组分别新增 34 和 7 个。定义为逐足迹亮度超过 `1e−5` 而候选亮度降到 `1e−6` 以下。[各视角工作量、焦散层与合成图](../delivery/sspm-research/SSPM-Screen-Groups-20261129/quality/summary.json)

Lens 的 96×96 聚焦区域用相同相机的 32768 spp 独立光追核对。逐足迹、细分组、粗分组的相对 L2 分别为 **46.37%、46.76%、46.75%**。参考自身两个独立半样本的差异为 0.039%。可见最大的偏差在合并之前就已存在。Cornell 的盒面 / 墙面 / 地面用 65536 spp 参考评分，逐足迹分别为 **11.82% / 8.69% / 9.49%**，细分组为 **11.95% / 8.72% / 9.57%**。这张 Cornell 参考对应相机首交为 Lambert 的指定区域，其记录将整张图标为尚未收敛。[Lens 参考元数据](../delivery/sspm-research/SSPM-Fixed-Budget-S2-20261110/reference-lens-final/reference.json) · [分区比较](../delivery/sspm-research/SSPM-Screen-Groups-20261129/quality/summary.json)

用相同曝光观察盒内，O256 的盒面 / 墙面 / 地面误差为 **12.11% / 9.56% / 11.84%**。仓库经典路径按自身原始模式输出，三个区域的误差为 **99.82% / 99.44% / 98.93%**。盒面参考平均线性亮度为 0.653，经典路径只有 0.00122，画面存在严重欠照。下表的经典帧率须结合这项亮度差异解读。经典模式的旧报告只存相机位姿与镜头参数，另用它自己抓到的世界坐标核实投影，盒内抽取的 8040 个命中点全部落回原像素的 1.5 px 范围。[经典与 O256 图像及相机配准](../delivery/sspm-research/SSPM-Screen-Groups-20261129/controls-registered/summary.json)

![Cornell 盒内同机位、同曝光的盒面和地面](../delivery/sspm-research/SSPM-Screen-Groups-20261129/screen-groups-cornell.png)

在 Lens 聚焦区，经典路径、O256、细分组的相对 L2 分别为 **95.69%、72.17%、46.76%**。细分组的区域平均亮度达到参考的 **99.84%**，逐足迹也达到 **99.86%**。即使局部总亮度很接近，光在区域内具体集中到哪些像素仍有很大误差。下一步有必要直接比较同一批实际折射落点、逐足迹和独立参考的剖面，确定这项偏差出现在哪一步。[Lens 同机位对照](../delivery/sspm-research/SSPM-Screen-Groups-20261129/controls-registered/summary.json)

完整分块列表在 Lens 默认足迹上生成 1165 万个块内引用，1911 个大足迹直接绘制。和逐足迹相比，合成图的相对 L2 为 0.002%。Cornell 盒外需要 4177 万个引用，超过本实现的 3355 万容量，该帧整批回退为逐足迹绘制。Lens 的 2× 压力场景有 2860 万个引用，4× 则有 7361 万个引用并触发整帧回退。图中单独标出该点。盒外与 4× 的分块时间都包含回退，不能据此推断原论文在这些场景的速度。[分块回退与工作量](../delivery/sspm-research/SSPM-Screen-Groups-20261129/quality/summary.json) · [Lens 压力测试](../delivery/sspm-research/SSPM-Screen-Groups-20261129/lens-final/summary.json)

## 放大投影面积后节省了多少计算

下表是重建阶段 GPU P95，单位 ms。每组 48 帧，预热 12 帧，统计后 36 帧。1× 使用独占测试的反序复测，2×、4× 来自连续的倍率扫描。[1× 反序复测](../delivery/sspm-research/SSPM-Screen-Groups-20261129/lens-isolated/summary.json) · [2×、4× 原始计时](../delivery/sspm-research/SSPM-Screen-Groups-20261129/lens-final/summary.json)

| Lens 投影半轴 | 逐足迹 | 细分组 | 粗分组 | 8×8 分块全表 |
| --- | ---: | ---: | ---: | ---: |
| 1× | 23.15 | 9.81 | 7.94 | 136.29 |
| 2× | 71.36 | 12.56 | 9.27 | 229.05 |
| 4× | 218.31 | 18.10 | 16.13 | 231.36，超容回退 |

Lens 的相机、折射面、光路和接收面保持一致，只放大绘制用的足迹。两条轴各乘 4 时，落点数仍为 1,657,893。逐足迹的有效核求值从 1.19 亿次增到 **18.93 亿次**，细分组从 2045 万次增到 **7725 万次**。更多椭圆可以共用一个屏幕格子，精细档的代表数从 80,526 降至 14,021。粗分组在 4× 只留下 4895 个代表。[4× 计数和配对图像误差](../delivery/sspm-research/SSPM-Screen-Groups-20261129/quality-4x/summary.json)

在 4× 压力下，逐足迹和细分组的重建 GPU P95 分别为 **218.31 和 18.10 ms**，约快 12.1 倍。细分组相对同样放大后的逐足迹合成图有 **3.51%** 的线性 RGB 误差，粗分组为 **9.36%**。这些数字量化屏幕合并的开销与近似误差。真实 Lens 的参考误差和下文的帧率均取 1× 物理足迹。[GPU 分阶段计时](../delivery/sspm-research/SSPM-Screen-Groups-20261129/lens-final/summary.json)

Cornell 盒内提供了反例。相同真实光束下，逐足迹、上一轮跨块区间、细分组和粗分组的重建 GPU P95 分别为 **205.48、82.25、156.07、96.91 ms**。细分组的分组阶段中位仅 **0.22 ms**，重建中位为 **154.57 ms**。该镜头只有约 18.65 万个输入，但仍需在屏幕上计算 8.63 亿个有贡献的片元。继续加速哈希过程，对这一瓶颈的影响很小。[盒内四种重建逐帧计时](../delivery/sspm-research/SSPM-Screen-Groups-20261129/near-gpu/summary.json)

## 完整窗口的性能

下面每格为实际窗口中位 FPS / 帧间隔 P95（ms）。每次启动 64 帧，预热 12 帧，采到 51 个有效窗口帧间隔。所有方法都使用正常的物理足迹和相同机位。数字来自同一台 RTX 4070 Laptop 的一次完整复测。[窗口参数与逐帧数据](../delivery/sspm-research/SSPM-Screen-Groups-20261129/window-verified/summary.json)

| 方法 | Cornell 盒外 | Cornell 盒内 | Lens |
| --- | ---: | ---: | ---: |
| 经典 SSPM | 65.62 / 18.13 | 65.69 / 18.54 | 125.25 / 13.16 |
| O256 | 38.64 / 29.38 | 35.86 / 30.31 | 12.44 / 85.27 |
| 逐足迹 | 8.48 / 129.26 | 4.46 / 235.34 | 24.26 / 44.04 |
| 跨块区间 | 9.71 / 109.42 | 10.32 / 100.77 | 24.08 / 43.59 |
| 细分组 | 9.65 / 109.53 | 5.51 / 188.31 | 41.56 / 26.72 |
| 粗分组 | 12.69 / 84.09 | 8.20 / 127.34 | 44.52 / 24.09 |
| 8×8 分块全表 | 8.26 / 132.28 | 4.70 / 224.12 | 8.60 / 155.11 |

物理 Lens 上，细分组比逐足迹的整帧快 **1.71 倍**，比 O256 快 **3.34 倍**，聚焦区的参考误差也小于 O256。Cornell 盒内则只有 O256 帧率的 **15%**。Windows 按进程对全部 21 次启动采得 150 个专用显存读数，盒外逐足迹、细分组和 O256 的最高观测值分别为 **2097、2242、2043 MiB**。这是采样到的进程占用下界，精确的重建缓冲分配见上文。[显存采样](../delivery/sspm-research/SSPM-Screen-Groups-20261129/verified-window-memory.json)

![Lens 重建随足迹的增长和三种机位的真实窗口 FPS](../delivery/sspm-research/SSPM-Screen-Groups-20261129/screen-groups-performance.png)

## 盒内移动时的闪烁

在同一条平移并转头的轨迹上，将首帧的盒面、墙面、地面世界点投回各帧，剔除遮挡或位置不一致的样本。下表是最后两个移动帧之间的绝对线性亮度变化 P95。每个数对应同一表面上的点，单位为线性亮度。经典模式在这一镜头严重欠照，其绝对变化另列于原始记录。[含停住帧与对照残差的运动记录](../delivery/sspm-research/SSPM-Screen-Groups-20261129/motion-registered/summary.json)

| 表面 | 全方法共同有效点 | 逐足迹 | 细分组 | 粗分组 | O256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 盒面 | 64 | 0.000799 | 0.002109 | 0.004972 | 0.000573 |
| 墙面 | 3024 | 0.000480 | 0.001687 | 0.004846 | 0.000146 |
| 地面 | 264 | 0.000596 | 0.004035 | 0.011547 | 0.000224 |

地面的运动变化在细分组下是逐足迹的 **6.76 倍**，粗分组为 **19.4 倍**。扣除同一世界点在逐足迹中的变化后，细分组地面残差 P95 仍为 **0.00396**。相机停住后的相邻两帧，三个区域的细分组变化 P95 都小于 `5×10⁻⁷`。这条轨迹把问题定位在视角变化时的屏幕重建。屏幕格子的成员随投影变化，合并椭圆的高阶形状也随之变化。静止截图的低整图误差会掩盖这种运动误差。

## 阶段判断

细分组在重叠透镜足迹上同时提高了整帧速度和相对 O256 的聚焦区画质。Cornell 盒内的帧率与地面运动稳定性尚不足以支持通用替换。两档分组都保留为可复现实验，日常 BAT 使用 O256。下一轮先用独立参考分清实际折射落点与足迹形状各自的误差，再检验每块可见接收面是否只需少量方向核就能保持焦线和运动稳定性。[研究路线](SSPM-Receiver-Research-Roadmap.md) · [光路预算、输入指纹、相机与参考校验记录](../delivery/sspm-research/SSPM-Screen-Groups-20261129/validation.json)

## 如何复现

在项目根目录构建 Release。原型直接使用 `HRenderNew.exe`，实验参数 `--game-caustic-scanline 6`、`7`、`8` 分别选择细分组、粗分组及分块对照。每个窗口与抓帧目录里的 `command.json` 都保存了这个模式配套的完整运输配置。仓库日常启动项仍指向 O256。[默认启动脚本](../../启动HRender-最新版.bat)

```powershell
$env:PYTHONIOENCODING='utf-8'
cmake --build build/windows-vs2022 --config Release --target HRenderNew --parallel 8
python tests/hrender/run_caustic_scanline.py --phase gpu --cases lens --scales 1 2 4 --modes pixel groups-fine groups-coarse tiled --frames 48 --output output/ScreenGroup-Repro/lens
python tests/hrender/run_caustic_scanline.py --phase window --cases front near lens --modes pixel compute-long groups-fine groups-coarse tiled classic o256 --frames 64 --output output/ScreenGroup-Repro/windows
python tests/hrender/run_caustic_scanline.py --phase quality --cases near lens front tilt ring-mixed --modes pixel groups-fine groups-coarse tiled --offline output/SSPM-Fixed-Budget-S2-20261110 --box-reference E:/HRenderResults/SSPM-Box-GT-20261104/gpu-65536-unlimited/reference-65536.exr --output output/ScreenGroup-Repro/images
python tests/hrender/run_caustic_scanline.py --phase quality --cases near lens --modes o256 classic --offline output/SSPM-Fixed-Budget-S2-20261110 --box-reference E:/HRenderResults/SSPM-Box-GT-20261104/gpu-65536-unlimited/reference-65536.exr --output output/ScreenGroup-Repro/controls
python tests/hrender/run_caustic_scanline.py --phase quality --cases lens --scales 4 --modes pixel groups-fine groups-coarse --output output/ScreenGroup-Repro/wide
python tests/hrender/run_caustic_scanline.py --phase motion --cases near --modes pixel groups-fine groups-coarse classic o256 --output output/ScreenGroup-Repro/motion
python tests/hrender/study_screen_groups.py --check
python tests/hrender/study_screen_groups.py --case mirror slab wide-blocked
```
