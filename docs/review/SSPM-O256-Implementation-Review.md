# SSPM O256 实现审查

审查版本为 `24fa634f`，对应 `main` 上默认启动的 O256。Cornell 水面场景的正面和小盒近景已达到本阶段帧率目标。扩展测试复现了三项高优先级问题，触发条件分别是高度集中的焦斑、过大的场景包围盒和混合光源。[O256 阶段验收](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/docs/delivery/sspm-o256/README.md)

```mermaid
flowchart LR
    A[逐帧发射和追踪] --> B[Global 按矩形接收面沉积]
    A --> C[焦散光束记录]
    B --> D[面内密度重建]
    C --> E[焦散方向场]
    C --> F[屏幕与图表回退]
    D --> G[按相机终点合成]
    E --> G
    F --> G
```

## P1 集中焦斑使焦散场散射成本陡升

在单个玻璃球和一张平面的 `Lens` 场景中，1,682,290 条光束全部被终点场接收。散射阶段平均 **76.74 ms**，占 SSPM GPU 时间的 **90%**。`Ring` 有相近的光束数量，散射阶段仅 3.45 ms。焦散光束数相近时，两个场景的时间仍差约 22 倍。

同一玻璃球机位只开 Caustic，散射仍需 **71.69 ms**，只开 Global 时约 **0.11 ms**。计时区间包含清零、接收面索引与光束散射，前缀扫描仅约 0.04 ms。默认的差分图写入通过 CAS 循环完成。焦斑将光束角点压到少量地址，原子竞争是首要待验证的机制。需分开统计索引与写入耗时，并采集热点地址的更新次数和重试次数。若证实，优先对比按键合并写入与分块局部累加，保持 260 万光路与同一核定义。[散射计时区间](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Passes/SurfaceFluxField.cpp#L88) · [CAS 累加](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/SurfaceFluxField.cs.slang#L207) · [分数足迹写入](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/SurfaceFluxField.cs.slang#L306)

## P1 远处物体会改变房间内的 Global 画质与耗时

Global 每张面的有效网格边长按面长除以整个场景的最大边长计算。在小盒近景的视野外添加一块位于 `(1000, 1000, 0)` 的 2×2 世界单位玻璃板后，按公式推导，原来约 2 单位宽的墙面会缩到 **1×1 有效格**。场景内的 17 张接收面、1,828,463 个匹配像素和 5,201,584 次 Global 沉积都相同，照度分布却被压成每面近似常量。Global 单帧的线性 RGB 相对 L2 差达到 **35.0%**，墙面抽样区域平均亮度增加 **28.2%**。[场景尺度](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Passes/PlanarGlobalAtlas.cpp#L96) · [逐面网格计算](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/PlanarGlobalGeometry.cs.slang#L48) · [密度重建](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/PlanarGlobalDensity.cs.slang#L24)

同组无窗口 GPU 计时如下。每组 18 帧，去除预热与末帧后取 9 帧均值。

| Global 路径 | 原场景追踪与沉积 | 加入远处玻璃后 |
| --- | ---: | ---: |
| O256 矩形表面 | 13.51 ms | **584.70 ms** |
| 共享焦散＋旧 Global 对照 | 12.81 ms | 211.85 ms |

矩形沉积对每格 RGB 执行 CAS 原子累加。有效格数骤降会把大量光子挤到同一地址。计时证实两条路径都对尺度敏感，O256 的退化更大。当前计时把追踪和沉积记在一起，CAS 重试占比还需单独计数。焦散足迹的最小半径也从场景尺度推导，以上 Global-only 测试隔离了焦散的影响。[原子累加](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/PlanarGlobalAtlas.slangh#L66) · [焦散半径下限](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/WorldFootprint.slangh#L36) · [图表尺度](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Passes/SSPM.cpp#L780)

**修复顺序** 先让 Global 使用与无关场景边界独立的世界空间纹素尺寸。对超过尺度或容量预算的面，在写入前选定回退。再按面侧记录实际有效格、光子密度与 CAS 重试，评估是否需要分组汇聚。回归用同一房间加入或移除远处物体，并验证局部照度、沉积耗时和焦散线宽。

## P1 弱彩色灯会让整帧失去直接终点焦散

在原白色聚光灯旁添加同位置、同方向、同开角的弱灯。彩色弱灯强度为 `(0.02, 0.01, 0.005)`，RGB 强度之和约为主灯的 **0.146%**。中性对照给三个通道相同的值，保持弱灯的 RGB 强度之和。两者使用相同的光路总预算。

| 双灯条件 | 场接收光束 | 彩色回退光束 | SSPM GPU | 密度与重建 |
| --- | ---: | ---: | ---: | ---: |
| 弱中性灯 | 2,072,597 | 0 | 22.58 ms | 6.06 ms |
| 弱彩色灯 | 1,036,204 | 1,036,393 | **58.80 ms** | **44.50 ms** |

解析光源当前按灯数均分主批路径，因此第二盏灯获得 1,218,752 条主批路径。焦散场只接收 RGB 严格相等的光束。任一光束被拒收都会清除整帧的终点场有效状态，并启动光束回放，终点改走屏幕或图表合成。彩色条件下盒后墙抽样区域与单灯基准的相对 L2 差为 27.6%，其中包含新增灯和采样变化。性能对比采用上表的双灯控制。[按灯均分路径](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Passes/SSPM.cpp#L1072) · [单色判定](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/SurfaceFluxField.cs.slang#L345) · [整帧判定](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/SurfaceFluxField.cs.slang#L108) · [回放调度](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/SurfaceFluxField.cs.slang#L422) · [终点合成](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/PostProcess.cs.slang#L191)

**修复顺序** 保留可表示光束的终点场，让 RGB 补充层或局部回退使用同一个终点坐标系，并核对每条路径只贡献一次。随后按光源通量和实际接收率分配配额，用实际离散配额修正权重。用中性到彩色的连续扫色、少量彩色光束和遮挡后的终点做回归，记录颜色变化时的 P95 与分量亮度。

## P2 焦散通量的验收口径需要覆盖裁剪与局部亮度

阶段报告的约 `1e-6` 误差衡量焦散场积分与**落在网格范围内的预期通量**是否相符。O256 的两个原验收机位中，全部已接收光束的标量通量约为 28.8615，网格内约为 28.6446，相差 **0.75%**。这描述核覆盖的裁剪范围。小盒后墙比 L 暗约 **10.5%**，需要通过同机位的高采样参考、Global 与 Caustic 分量输出以及焦散线宽测量进一步归因。记录全输入、网格内、终点实际读取三层数据，并同时验收局部亮度和能量。[分数沉积](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/SurfaceFluxField.cs.slang#L306) · [统计积分](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/SurfaceFluxField.cs.slang#L532) · [误差分母](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Passes/SurfaceFluxField.cpp#L229)

## P2 表面分配与材质范围限制了扩展

- Global 先按实例顺序为最多 32 张面预留完整双面网格，再由 GPU 判断矩形。验证失败的候选也占用预留范围，后面的有效矩形可能进入回退。仅 Global 场在当前 17 面就占约 **85 MiB**，32 面的网格载荷约 **160 MiB**。适合先压紧通过验证的面，再按实际网格范围分配和清零，并记录活跃格与回退原因。[预留与容量判断](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Passes/PlanarGlobalAtlas.cpp#L62) · [完整双面分配](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Passes/PlanarGlobalAtlas.cpp#L78) · [GPU 矩形验证](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Shaders/SSPM/PlanarGlobalGeometry.cs.slang#L70)
- 默认 Transport A 会在场景加载时拒绝常见的不透明 Standard 材质和薄玻璃。矩形场还要求静态、严格的双三角矩形。现有阶段数据适用于这套材质和几何约束。扩展到游戏场景前，单独验收不透明粗糙材质、薄片、移动接收面和混合场景的回退成本。[材质校验](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/App/HRenderApp.cpp#L75) · [接收面筛选](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/Source/HRender/Passes/PlanarGlobalAtlas.cpp#L59)

## 下一次验收

先隔离焦散写入热点和场景尺度，再验证混合光源的局部回退。小盒探针固定相机、1920×1080、260 万光路和 24 段上限。实测场景、启动命令、截图和 JSON 保存在项目的 `output/SSPM-O256-Review-20261108`，其中 `measurements.json` 是两项主实验，`controls.json` 是旧 Global 与双中性光对照。玻璃球与玻璃环的对照数据见 `output/SSPM-Caustic-Benchmarks-20261108/measurements.json`。[新增场景目录](../../data/HRender/scenes/caustic-benchmarks/README.md)

当前 `run_fps_gate_m.py` 会写出窗口中位数、P95、亮度差和新增黑像素数量。把这批场景接入验收后，再将关键条件变成明确的通过或失败。至少覆盖默认 BAT 实际加载、远处无关几何、混合灯光、移动或变形接收面，以及原来的转头与前移轨迹。固定设备和画质后，沿用正面与小盒的阶段预算。[窗口计时](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/tests/hrender/run_fps_gate_m.py#L179) · [图像差值](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/tests/hrender/run_fps_gate_m.py#L200) · [保存结果](https://github.com/qingchen18/SSPM/blob/24fa634f016732ca44d4f68b64858fbd67c4d057/tests/hrender/run_fps_gate_m.py#L295)
