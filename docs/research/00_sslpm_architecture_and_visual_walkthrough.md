# 专题 00：SS-LPM 实时屏幕空间混合光子架构与去光子痕迹机理图解

> **对应架构版本**：SS-LPM Game GI（`Dual-Facet Screen VCM + 8-Level Emitter Tree + Scale-Space Line Pyramid`，Phase 6）
> **核心源码映射**：[VBufferPM.rt.slang](../../Source/HRender/Shaders/SSPM/VBufferPM.rt.slang)、[Generate.rt.slang](../../Source/HRender/Shaders/SSPM/Generate.rt.slang)、[DirectLighting.cs.slang](../../Source/HRender/Shaders/SSPM/DirectLighting.cs.slang)、[PureScreenGIDeposit.slangh](../../Source/HRender/Shaders/SSPM/PureScreenGIDeposit.slangh)、[PureScreenGI.cs.slang](../../Source/HRender/Shaders/SSPM/PureScreenGI.cs.slang)、[WorldFootprint.slangh](../../Source/HRender/Shaders/SSPM/WorldFootprint.slangh)、[ScaleSpaceLinePyramid.slangh](../../Source/HRender/Shaders/SSPM/ScaleSpaceLinePyramid.slangh)、[PostProcess.cs.slang](../../Source/HRender/Shaders/SSPM/PostProcess.cs.slang)、[ShortWindowStabilize.cs.slang](../../Source/HRender/Shaders/SSPM/ShortWindowStabilize.cs.slang)、[SSPM.cpp](../../Source/HRender/Passes/SSPM.cpp)、[CausticScanline.cpp](../../Source/HRender/Passes/CausticScanline.cpp)

---

## 一、架构定性：我们的算法仍然是 Screen-Space 吗？

**结论明确：是的。** 当前 SS-LPM 的接收流形构建、辐射度重建、多尺度滤波、上采样与短窗时域稳定全部运行在**固定屏幕分辨率网格**上，显存占用与着色计算复杂度严格受限于屏幕像素数与固定单帧光子预算，满足 $\mathcal{O}(N_{\text{pixels}} + N_{\text{photons}})$，与场景总三角形面片数及世界几何规模解耦。

需要准确区分的是“纯 2D 屏幕空间（如传统 SSGI）”与“屏幕空间主导的混合光子架构（Screen-Space Driven VCM + Line Pyramid）”之间的工程边界。纯 2D 屏幕空间方法仅能读取当前视锥内的 G-Buffer，一旦反射光线的墙面转出屏幕或被柱子遮挡，间接光立即丢失；而传统世界空间全局光照（如 Lightmap、DDGI 探针、Surfel GI、世界空间 HashGrid 缓存或经典 KD-Tree 渐进光子映射）则需要随场景尺寸或面片数膨胀的常驻世界数据结构。SS-LPM 采用**三层结构**兼顾两者的优势：

```mermaid
flowchart LR
    subgraph WorldCache["传统世界空间 GI 缓存（O(N_scene) 随场景膨胀）"]
        W1["常驻世界探针 / Surfel / 哈希网格"]
        W2["大场景显存与更新延迟不可控"]
        W1 --> W2
    end

    subgraph SSLPM["当前 SS-LPM 三层屏幕主导架构（O(N_pixels + N_photons)）"]
        S1["1. 双面元屏幕接收流形（主体，100% 屏幕空间）\n1080p VBuffer + 960x540 DI + 480x270 双面元 GI + 1080p 焦散金字塔"]
        S2["2. 单帧无状态 8 层瞬态光子反弹树（辅助桥梁）\n固定 650k 光子/帧，每帧清零，0 B 跨帧世界缓存"]
        S3["3. 屏幕发现 <=64 槽位切平面池（折射介质延拓）\n1/2 分辨率按需激活 512x512 焦散 / 64x64 GI；无焦散帧 0.02 ms 跳过"]
        S2 -->|"近场合并 + 4 条屏内射线采集屏外反弹"| S1
        S3 -->|"仅处理 Snell 折射偏离针孔屏幕的表面"| S1
    end
```

| 架构层次 | 空间域与生命周期 | 内存与计算复杂度 | 承担的物理职责 |
| :--- | :--- | :--- | :--- |
| **双面元屏幕接收流形** | 屏幕空间（每帧重建，`N <= 5..7` 屏幕短窗） | 仅与分辨率成正比 $\mathcal{O}(N_{\text{pixels}})$ | 所有漫反射/光泽着色、跨栏杆/窗棂双层遮挡隔离、解调流形滤波、短窗稳定 |
| **8 层瞬态光子反弹树** | 世界坐标瞬态索引（每帧清零，无跨帧持久状态） | 固定单帧预算 $\mathcal{O}(N_{\text{photons}})$ | 为 `480x270` 屏幕面元提供屏外与中远距多次反弹光源分布，避免纯 2D SSGI 屏外变黑 |
| **`<= 64` 切平面辅助池** | 由 `1/2` 屏幕扫描驱动的本帧确定性哈希池 | 固定上限（`<= 64` 槽位），无焦散时 `0.02 ms` 跳过 | 仅承接经水面/玻璃折射后偏离未折射针孔投影的可见焦散与跨介质 `D - S+ - D` 间接光 |

实际性能直接印证了这一解耦特性：在统一 `1920x1080`、`650,000` 光子、`8` 次弹射预算下，紧凑室内场景 `Arcade` 因无焦散跳过线金字塔（`0.02 ms`），实机帧耗时低至 **`14.78 ms`（`67.6 FPS`）**；而包含数百万三角面片与大量植被玻璃的室外街景 `BistroExterior` 也稳定维持在 **`20.6–22.5 ms`（`44.4–48.6 FPS`）**，未随几何复杂度急剧退化。

---

## 二、单帧端到端 GPU 渲染管线全景图解

以下流程图严格对应 [SSPM.cpp](../../Source/HRender/Passes/SSPM.cpp) 中 `SSPM::execute` 的真实 GPU 调度顺序与各阶段分辨率：

```mermaid
flowchart TD
    A["Stage A: VBufferPM.rt.slang (1920x1080)\n主视线与折射/反射终端几何 gPosW, sspmTerminalNormal, gPathInfo, gMVec"] --> B1
    A --> B2

    B1["Stage B1: CausticScanline::prepareLinePyramid\n1080p 屏幕像素世界面积 gSslpmLeafArea + 1/2 分辨率 64 槽位切平面发现"] --> C
    B2["Stage B2: preparePureScreenGI -> csInitScreenGiGrid (480x270)\n构建主面元 + 边缘/玻璃后次面元双层屏幕 GI 接收网格"] --> C

    C["Stage C: Generate.rt.slang (650,000 瞬态光子 / 最多 8 次弹射)\n40,624 先导光线 -> 4096 桶导引 CDF -> 609,376 主光子 + splitTail 延续"]

    C -->|"1. 漫反射/半透弹射顶点 (<= 2^21)"| D2A
    C -->|"2. 近场 VCM 合并 + 跨介质 D-S+-D 光子"| D2B
    C -->|"3. 光线微分焦散光束 mpBeamRecords"| D3A

    subgraph BranchDI["Stage D1: 双分辨率解耦直接光 (DirectLighting.cs.slang)"]
        D1A["960x540 解调平衡启发式 MIS\nStream 1A (EnvMap/解析光) + Stream 1B (2x2 天顶余弦) + LightBVH 自发光"]
        D1B["4 趟 {1,2,4,8} 共面流形滤波 + csTemporalStabilizeStochDI (M <= 6.5)"]
        D1C["csCompositeFullResDI (1920x1080)\n逐像素精确太阳硬阴影 + Split-Sum 重调制 + 2x2 分层反射 13 抽头 Karis 滤波"]
        D1A --> D1B --> D1C
    end

    subgraph BranchGI["Stage D2: 双面元屏幕 VCM 间接光 (PureScreenGI.cs.slang)"]
        D2A["csBinPhotonEmitters -> csMipPhotonClusters (L0..L7, 16B 真彩 + 零尖峰功率 RR) -> csBakeClusters"]
        D2B["480x270 双面元屏幕通量缓冲 + 64x64 跨介质切平面缓冲 mpSheetGiFlux"]
        D2C["csSelectGiReservoirs (480x270)\nLDS.128 预载 + C0 三维三角波 Gumbel-Max 选出 K=4 分层发射簇"]
        D2D["csResolveSheetGi (64x64) -> csTraceGiReservoirs (480x270)\n单次 RayQuery 可见性验证 + 近场光子合并 (yDsd 放宽 mergeCap) + 切平面 GI 注入"]
        D2E["4 趟 {1,3,9,1} hitT 引导流形滤波 -> csTemporalStabilizeGi (M <= 7) -> 1080p 双面元上采样"]
        D2A --> D2C
        D2C --> D2D
        D2B --> D2D
        D2D --> D2E
    end

    subgraph BranchCaustic["Stage D3: 尺度空间各向异性线金字塔焦散 (ScaleSpaceLinePyramid.slangh)"]
        D3A["0 光束时 GPU 间接派发 (0,0,0) 在 0.02 ms 内跳过"]
        D3B["有焦散时: 两折先导密度 -> 光线微分椭圆核 K <= 7 切比雪夫线沉积 (1080p 屏幕 + <=64x512^2 切平面)"]
        D3C["粗层 3x3 平滑 -> resolveSslpm (1920x1080) 输出逐像素终端焦散辐照度"]
        D3A --> D3B --> D3C
    end

    A --> D1A
    D1C --> E1
    D2E --> E1
    D3C --> E1

    E1["Stage E1: PostProcess.cs.slang (1920x1080)\n全分辨率 PBR 反照率/法线/粗糙度重调制 + 菲涅耳反射合成"] --> E2
    E2["Stage E2: ShortWindowStabilize.cs.slang (1920x1080)\n波前聚散度近轴虚像重投影 + 10x10 LDS Karis 短窗钳制 (N <= 5) + 线性 HDR Catmull-Rom -> ACES/sRGB"]
```

---

## 三、光路空间单位分解（Path-Space Partition of Unity）

传统光子映射之所以难以兼顾锐利阴影与干净墙面，根源在于企图用单一核密度估计器覆盖所有光路。SS-LPM 将完整渲染方程中的光路划分为互不重叠、权重之和严格为 1 的五类物理通道，每一类交由方差最低的估计器处理：

```mermaid
flowchart LR
    L["全部物理光路 L - (D|S)* - E"] --> P1["L - D - E 直接光与自发光\n1080p 精确阴影 + 960x540 解调 MIS"]
    L --> P2["L - D - D+ - E 常规多次漫反射"]
    L --> P3["L - ... - D - S+ - D 跨介质漫反射\npartition = 1 零额外射线互补沉积"]
    L --> P4["L - S+ - D - E 折射/反射焦散\n光线微分椭圆 + 尺度空间线金字塔"]
    L --> P5["L - ... - S - E 菲涅耳镜面反射\n2x2 分层采样 + 13 抽头曲面镜 Karis 滤波"]

    P2 -->|"近场 d < r0: 权重 w_m = r0^2 / (d^2 + r0^2)"| P2A["屏幕双面元光子合并\n消除 1/r^2 VPL 近场奇异尖峰"]
    P2 -->|"中远场 d >= r0: 权重 1 - w_m"| P2B["屏幕 VCM 最终聚集 (K=4 射线)\n采集 8 层发射树，保留精准接触阴影"]
    P3 -->|"向上出射 (天花板等屏内可见面)"| P3A["主屏幕双面元 GI + yDsd 精确放宽 mergeCap"]
    P3 -->|"向下入射 (水下方盒/背墙)"| P3B["64x64 切平面 GI -> 注入 kPureGiGlassBit 面元"]
```

这一单位分解的关键在于对常规二次及高阶漫反射（`L - D - D+ - E`）引入了连续的**屏幕空间 VCM 距离分治权重**：

$$w_{\text{merge}}(d) = \frac{r_0^2}{d^2 + r_0^2}, \qquad w_{\text{conn}}(d) = 1 - w_{\text{merge}}(d) = \frac{d^2}{d^2 + r_0^2}$$

当发射面与接收面距离 $d$ 较远时（占普通室内外墙面照度的绝大部分），$w_{\text{conn}} \to 1$，完全由屏幕面元发射的可见性射线采集平滑簇积分；仅当两个表面极度贴近（例如墙角接缝或机柜与地板夹角，$d \to 0$ 导致传统点连接产生 $1/d^2$ 奇异火点）时，$w_{\text{merge}} \to 1$，由屏幕双面元光子合并无偏接管。

---

## 四、为何 `Arcade` 与 `Bistro` 看不出光子痕迹，而 `WaterBox` 近景会显露点状与格子纹理？

对比用户在实时交互中观察到的两类鲜明画面——`Arcade`（`67.6 FPS / 14.78 ms`，画面极其细腻，完全看不出光子痕迹）与 `WaterBox` 近景特写（隔水放大及潜入水下视角，可见点状光子与网格纹理）——恰好揭示了 SS-LPM 内部**间接光最终聚集通道**与**直接焦散密度重建通道**的本质差异。

```mermaid
flowchart TD
    subgraph Classic["传统核密度光子映射 (KDE)"]
        C1["直接向墙面绘制圆形光子核 Phi / (pi * r^2)"]
        C2["半径小 -> 离散圆斑噪声\n半径大 -> 角落漏光与接触阴影模糊"]
        C1 --> C2
    end

    subgraph ArcadeGI["SS-LPM 漫反射/光泽路径 (Arcade / Bistro)"]
        G1["1. 直接光与自发光 (灯箱/屏幕/椅腿阴影) 100% 脱离光子核"]
        G2["2. 中远场间接光改为屏幕 VCM 最终聚集 (K=4 射线采集 8 层簇)\n墙面不直接渲染光子圆盘，天然保留机柜与椅腿接触 AO"]
        G3["3. 反照率/法线解调 + hitT 自适应流形滤波\n角落收紧保接缝，开阔墙面放宽平滑，1080p 乘回木纹地砖细节"]
        G4["4. 零克隆连续相位采样 + 16B 真彩 Gumbel + 短窗几何稳定 (N<=5..7)"]
        G1 --> G2 --> G3 --> G4
    end

    subgraph WaterClose["SS-LPM 折射焦散路径 (WaterBox 远景 vs 近景特写 · Phase 6b 已完善)"]
        W1["L - S - D 零测度路径无法由漫反射射线聚集\n直接将焦散光子沿光线微分长轴重建到 512x512 切平面与 1080p 金字塔"]
        W2["标准视距: 保持 L0 锐利高频主峰 -> Crop B gP95 = 15.37 对齐 PBRT-v4 15.11"]
        W3["近景放大 2x-4x / 潜入水下 (Phase 6b 四项重构):\n1. dirShare 增设 semiA 点聚焦门控\n2. 均匀四次钟形求积 + tapStep 超距平滑退出 L0\n3. 切平面/粗层 C2 均匀三次 B 样条 + L0 放大 Keys 门控\n4. {1,2,4,1} 收敛 À-Trous + 非玻璃微视元 5x5 yDsd 预聚集"]
        W1 --> W2
        W1 --> W3
    end
```

### 4.1 `Arcade` 与 `Bistro` 完全消除光子痕迹的六重机制

以 `Arcade` 实机截图（`67.6 FPS`）中的视觉细节为例，可以看到六重机制如何协同工作：

1. **直接光与自发光 100% 脱离光子核**：街机顶部红色灯箱、CRT 显示屏自发光与四条椅腿在红白格地砖上的锐利接触阴影，全部由 `DirectLighting.cs.slang` 的 `1080p` 精确硬阴影与 `960x540` 解调平衡启发式 MIS（LightBVH 自发光 + 天空余弦）计算，绝不经过光子半径模糊。
2. **中远场漫反射由屏幕最终聚集替代光子圆盘**：墙角柔和的红木墙裙溢色与街机背部的柔和间接阴影，并非将光子圆盘直接画在墙上，而是由 `480x270` 屏幕面元向单帧 8 层光子反弹树发射 `K = 4` 条分层可见性射线直接积分获得。因为可见性射线精确检测几何遮挡，所以街机背后与椅腿根部的接触遮挡（AO）保持锐利，且完全不存在“圆斑感”。
3. **反照率/法线完全解调与 `hitT` 引导流形滤波**：所有间接光与随机直接光滤波均在解调后的低频辐照度域完成，且 À-Trous 滤波器依据次级反弹命中距离 `hitT` 自适应缩放空间核宽——靠近角落接缝处 `hitT -> 0` 核自动收紧，开阔墙面 `hitT` 较大核自动平滑；最终在 `PostProcess.cs.slang` 以 `1920x1080` 原生分辨率乘回木纹凹凸、地砖裂纹与海报文字。
4. **各向异性光线微分线金字塔替代圆形焦散核**：在含焦散的场景中，光子不再作为各向同性圆盘沉积，而是按三维光线微分协方差 $\Sigma = c_{\text{diff}} A A^T + r_{\min}^2 I$ 沿焦散折痕主轴展开为 $K \le 7$ 个切比雪夫线抽头并按短轴连续匹配金字塔层级。
5. **时空去相关连续相位与顺序无关真彩归约**：移除会导致“混凝土云雾斑”的世界网格种子锁死，结合 $C^0$ 连续三维三角波/帐篷波相位、`16 B` 真彩 RGB 簇累加与 64 位 Gumbel-Max 确定性归约，消除低频团块与帧间色偏。
6. **解调域 + 合成域双级短窗三维几何稳定（`N <= 5..7`）**：在 `~100 ms` 短窗口内将有效样本量提升 `5–7` 倍，静止 5 帧即完全锁死，既抹平单帧残余蒙特卡洛颗粒，又避免了长时域累积的拖影和慢速漂移。

### 4.2 对比解析：为何 `WaterBox` 拉近特写会看到“点状光子”和“格子纹理”？

与 `Arcade` 不同，`WaterBox` 的水下焦散（`PointLight -> Water (S) -> Wall (D)`）属于理想折射零测度路径，屏幕面元发射漫反射可见性射线几乎不可能恰好经水面折射命中点光源，因此**必须由前向焦散光子直接重建表面辐射度**（同时跨水面漫反射 `D - S+ - D` 也依赖光子沉积补齐）。当相机在 `WaterBox` 中拉近 2–4 倍（隔水特写或直接飞入水下贴近背墙与高方盒）时，以下四项具体机制将离散光子与网格结构放大至肉眼可见：

1. **单点 `L0` 中心直通（`dirShare` 忽略光束长轴 `semiA`）造成孤立亮点**：
   - 在 [ScaleSpaceLinePyramid.slangh](../../Source/HRender/Shaders/SSPM/ScaleSpaceLinePyramid.slangh) 中，隔水切平面的 `depositBeamIntoActiveSheet`（`dirShare <= 0.65`）与水下主屏幕的 `scatterSslpmBeams`（`dirShare -> 1.0`）仅判断先导光子有效数 `neff`，未检查光束自身的光线微分长短轴 `semiA, semiB`。当相机大幅拉近、单个光束物理椭圆覆盖 `10–45` 像素且相邻光子间距被放大至 `8–15 px` 时，`dirShare` 仍将 `65%–100%` 的通量作为 `1x1` 单格点脉冲打入 `L0` 中心，把连续焦散丝线坍缩成一颗颗点状光子。
2. **`L0–L1` 宽度断层（`1.05` vs `4.30` 格）使 7 抽头切比雪夫线裂解为珠串**：
   - `L0` 为未平滑的 `1` 格原始原子沉积，而 `L1` 经过 `2x` 降采样与 `3x3` `[0.25, 0.5, 0.25]` 滤波后等效核宽骤增至 `4.30` 格（跨度 `4.1x`）。近景下长焦散光束 `sa = 10..45` 格时，7 个切比雪夫抽头中段间距达 $\frac{\pi}{8} s_a \approx 4\text{–}17$ 格；方差线性混合 `wLo * L0 + wHi * L1` 仍把 `30%–99%` 权重投入 `1` 格宽的 `L0`，在每个抽头中心形成离散尖峰，呈现出羽毛状/7 珠串点列。
3. **`C^0` 双线性放大折痕叠加水面网格 `Mesh001.ply` 自身的 `7.9 mm` 曲率网格**：
   - 隔水近景下，`512x512` 切平面与粗层金字塔（`L1..L5`）由 `2x2` 分段双线性插值直接放大至屏幕，单纹素跨越 `4–20` 像素时在横纵格线上产生一阶导数折痕（马赫带方格）；
   - 此外，场景物理水面模型 `Mesh001.ply` 为 `63,768` 顶点（约 `252x252`、格距 `7.9 mm`）的规则三角网格，其逐顶点法线线性插值对应的聚焦曲率在每条 `7.9 mm` 网格边处不连续。`scene-v4.pbrt` 设定了 `10 mm` SPPM 核半径将其平滑覆盖，而 Phase 6 将窄核下探至 `1.6–3.1 mm` 后，近景下便连同水面网格本身的曲率棱线一并解析出来。
4. **潜入水下近景时单格稀疏 `yDsd` 经三进 `{1, 3, 9, 1}` À-Trous 印出 `36x36 px` 方格**：
   - 当相机飞入水下直视高方盒与背墙时，主视线未穿越水面（`kPureGiGlassBit = 0`），跨水面 `L - D - S - D` 光子（`!hasEmitterParent`）不再进入经 `13x13` 高斯平滑的 `64x64` 切平面，而是直接沉积到 `480x270`（`4x4` 像素）屏幕 GI 单格中。近景下单格物理面积 `effArea` 极小，单个稀疏光子即可顶满 `mergeCap` 中的 `yDsd` 放宽上限（`16.0`），经三进 `{1, 3, 9, 1}` 的 `[0.25, 0.5, 0.25]` 滤波器卷积后（该滤波器在步长 `3` 与 `9` 处存在旁瓣峰值），在平滑的高方盒表面印出清晰可见的 `9x9` GI 格（约 `36x36 px`）方格纹理。

在 Phase 6b 中，上述四项近景重构均已落地并完成 3 视角验证（2 倍隔水、4 倍潜入水下及 `6.84 m` 标准机位）：通过 `pointFocus = smoothstep(1.35, 0.65, semiA)` 防止近景长光束塌缩为 `L0` 单点脉冲；将切比雪夫抽头升级为等距四次钟形求积并按 `tapStep` 自适应平滑衰减超距 `L0` 权重；将 `512x512` 切平面及粗层金字塔升级为非负保能 `C^2` 均匀三次 B 样条重建（辅以放大门控 Keys 滤波器）；并将水下 GI 滤波序列收敛至 `{1, 2, 4, 1}` 且为非玻璃微视元（`pxSide < 0.00135 m`）施加 `5x5` 共面 `yDsd` 预聚集。实测在保持标准视距焦散锐度（`Crop B gP95 15.37` vs PBRT `15.11`）与 `22.30 ms / 44.8 FPS` 性能的前提下，彻底消除了近景特写中的点状光子、7 珠串与高方盒 36 像素方块纹理。

---

## 五、典型场景实测 GPU 耗时与扩展性对照

在统一 `NVIDIA GeForce RTX 4070 Laptop GPU`、`1920x1080`、`650,000` 光子、`8` 次最大弹射配置下，三类差异极大的场景耗时构成如下：

| 典型场景 | 几何与光学特征 | 端到端帧耗时 / 实机帧率 | 关键耗时分化原因 |
| :--- | :--- | :---: | :--- |
| `Arcade`（室内单房间，Phase 6 基准） | 紧凑室内几何、强自发光灯箱与屏幕、无折射焦散 | **`14.78 ms`（`67.6 FPS`）** | 焦散光束为 0，`ScaleSpaceLinePyramid` 经 `(0,0,0)` 间接派发在 `0.02 ms` 跳过；紧凑 BVH 加速光线求交 |
| `BistroExterior`（室外街景，Phase 6b 实测） | 数百万面片复杂街区、玻璃橱窗、镂空植被、太阳硬阴影 | **`22.63 ms`（`44.2 FPS`，`300k` 为 `19.47 ms / 51.4 FPS`）** | 屏幕接收与滤波复杂度保持 $\mathcal{O}(N_{\text{pixels}})$；`PureScreenGI` 经功率相对俄罗斯轮盘稳定在 `9.78 ms`，无焦散 `0.02 ms` 跳过 |
| `WaterBox`（折射水箱，Phase 6b 实测） | 6.3 万顶点波浪水面、519k 折射焦散光束、跨水面多弹射 | **`22.30 ms`（`44.8 FPS`）** | `CausticScanline` 519k 光束线金字塔占 `11.48 ms`（`scatter 8.57 ms`），`PureScreenGI` 仅占 `4.23 ms`，近景与远景均可流畅实时交互 |
