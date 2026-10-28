# SSPM v6 优化验收记录

> 历史阶段记录：结果只归属于文中当时的配置。当前交付边界及精选图片见[交付记录](../delivery/README.md)。原始 HDR、视频、完整运行库和被清理的中间文件不进入源码仓库。

记录日期：2026-10-23。目标是修复屏幕空间光子映射的表面覆盖缺失、减小自适应带宽选择偏差，并降低光子沉积成本。所有本次图像测试关闭 NRD；v5 与旧 SSPM 保留为对照。VR 不在本次范围内。

覆盖修复、解析平面带宽校准、GPU 累加精度、Release/Debug 回归及静态和移动末帧的严格 A/B 均通过本轮门限。1920×1080、3M 光子下，相同 v6 估计器的重发与小幅移动 GPU 中位耗时分别下降约 33% 和 37%；3M 动态仍需约 41–44 ms，尚未达到 16.7 ms 预算，也未验证实际交互 FPS。旧相机兼容选项减少了黑点，但仍有偏。原浮点精度失败和大幅移动的屏外失败均保留，未放宽门限。

## 对照版本与固定取景

主验收水场景使用 1920×1080、66 mm 焦距、相机目标 Y=0.990944、Z=0，保留原场景纵横比。主要预算为 200,000 和 3,000,000 光子，截图 seed=1337。120 mm 裁剪图、1080×1080 方形图及早期 640×640 图仅供历史追溯，不参与当前主取景比较。完整图片和逐图 JSON 见阶段截图索引（历史归档：`README.md`，未随源码分发）。

| 版本 | 入口或开关 | 用途 |
| --- | --- | --- |
| 旧 SSPM | `--renderer sspm` | 旧算法保留检查 |
| v5 表面感知核 | `--renderer sspm-adaptive` | 冻结算法与当前可执行程序中的对照 |
| v6 覆盖修复 | `--renderer sspm-v6 --v6-coupled-bandwidth` | 单独观察覆盖变化，保持同样本带宽选择 |
| v6 交叉拟合 | `--renderer sspm-v6` | 默认带宽策略；覆盖修复启用 |
| 旧相机采样兼容 | 追加 `--legacy-camera-sampling` | 有偏的相机路径兼容策略，光子采样仍为 native mode 0 |
| 辅助面 cell 聚合 | 追加 `--v6-aux-cell-bins` | 沉积优化，默认关闭，便于原路径 A/B |

覆盖还可用 `--v6-disable-coverage` 单独关闭。光子遍历的旧式对照使用 `--reference-photon-traversal`；比较时应固定该选项，不能把遍历、带宽和相机策略的变化混为一次改进。

冻结资料保留了源文件、差异、运行时及哈希：

| 对照 | 位置 | 可执行文件 SHA256 |
| --- | --- | --- |
| v5，运行时约 1.61 GB | 冻结清单（历史归档：`manifest.json`，未随源码分发），运行时位于同目录 `runtime/Release` | `213046509516e67dd3cdab14b24e8cecaf6f192f2f9c428290d3c20bc88c7690` |
| 聚合前 v6 阶段 2 | `E:/BuildTmp/HRenderNew-SSPM-v6/v6-stage2-frozen-trial5/runtime/Release`，冻结根目录含 `manifest.json` | `d18b9fbdad30ce6bf7d10b0677e09df7ae922dba65660179c090f6cd3fb7cb3f` |
| 精度修复前 v6 阶段 3 | `E:/BuildTmp/HRenderNew-SSPM-v6/v6-stage3-preprecision-frozen-trial6/runtime/Release`，冻结根目录含 `manifest.json`，复制后哈希核验通过 | `4f5dc7f82115244e8bbf1215019d27ba99fce47980a498eeeb7c972c13771d66` |
| 当前 8 份私有累加 Release | trial7 验收使用的 `build/windows-vs2022/bin/Release/HRenderNew.exe`，哈希记录于新阶段截图与精度探针证据 | `0432917a9409ab12f3efd2c518e55e1e40a33b7d03a192b2050129da8b0f457d` |

阶段 2 冻结运行时与精度修复前 trial6 均作为历史对照保留。新聚合性能与画质的主对照改为同一可执行文件、相同 8 份私有累加精度的聚合关闭/开启版本，不能用较长的旧单链误差作为新版本的验收基准。旧算法保留检查的 `gPosW`、吞吐量和相关几何输入逐位一致；最终图像相对 RMSE 为 v5 `4.3389e-9`、旧 SSPM `7.3073e-6`，均通过原门限。证据保存在 `E:/BuildTmp/HRenderNew-SSPM-v6/stage2-regression-fast-trial5/summary.json` 的 `v5Preserved` 与 `legacyPreserved`。

## 阶段 1 表面覆盖修复

原查询要求终点投影附近存在同表面的有效接收面；折射终点、细小表面及几何边界会因无中心或四点支持不足而被拒绝。v6 按以下顺序建立真实的光通量与面积支持：

1. 保留几何约束的双线性查询。
2. 双线性支持不足时，以终点真实位置、表面标识和有向法线查询原始光通量与面积。半径最多 7 像素；零光子但几何有效的 bin 仍计入面积。
3. 附近完全没有同表面支持时，建立固定半径 7 的辅助接收面，将终点三角形裁剪到屏幕矩形并独立计算世界空间面积。光子通过 primitive、instance、material、有向法线及原平面距离门后才能沉积。

该路径不读取邻近最终颜色来补洞，也不跨表面插值。辅助面几何固定，不根据光子数量或亮度选择面积。每个符合条件的光子均尝试辅助沉积，即使主接收面沉积已成功；辅助能量在最终查询中单独使用，避免重复叠加。

| 主水场景，两个预算均适用 | v5 | v6 覆盖修复 |
| --- | ---: | ---: |
| 有效终点 | 971,664 | 971,664 |
| 终点查询缺失 | 18,246 | 0 |
| 双线性支持终点 | 953,418 | 953,418 |
| 终点原始核查询 | — | 7,714 |
| 三角形辅助接收面 | — | 10,532 |

终点掩码和几何与 v5 逐位一致。200k 时辅助链表共 2,369,700 个节点、1,189,730 次逻辑沉积；patch 与 node 溢出均为 0。独立 CPU 三角形裁剪面积最大绝对误差为 `6.4103e-8`，使用的门限为 `5e-9 + 2e-4 × 参考面积`。详见200k 覆盖记录（历史归档：`01-coverage-only-complete-room-200k.json`，未随源码分发）与3M 覆盖记录（历史归档：`01-coverage-only-complete-room-3m.json`，未随源码分发）。

验证还导出实际查询坐标与双线性权重。CPU 先对双精度投影参考检查合法浮点舍入误差界，再以这些离散输入独立重算完整核与合成，保持原 RGB 门限；不能将投影边界的 1 ULP 差异直接解释成算法误差或放宽颜色要求。

## 阶段 2 交叉拟合带宽

同一批光子既决定核半径又估计光通量，会产生带宽选择偏差。v6 将每个光源的预算拆成两个非空 fold，各自按该 fold 的精确配额归一为完整光源功率。用 fold 0 的计数选半径、fold 1 的功率估计，再交换两折并取均值；caustic 与 global 分别执行。总目标 24 对应每折目标 12。固定几何辅助面不选带宽，沉积时使用每折功率的 0.5 倍。

解析校准使用[点光源 Lambert 平面](../../tests/hrender/fixtures/AdaptiveLambertPlane.pyscene)，参考辐亮度直接由点光源与 Lambert 公式计算，不使用 SSPM 核公式。固定世界 ROI 为相机射线与 y=0 平面相交且 `|x|<0.5, |z|<0.5` 的全部像素；没有按查询成功或亮度筛除像素。

| 分辨率 | 光子数 | 独立 seed 数 | R 均值误差 | G 均值误差 | B 均值误差 | 三通道 2% 均值门 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 256×256 | 65,536 | 3 | +1.3764% | +1.3352% | +1.3352% | 通过 |
| 256×256 | 200,000 | 3 | −0.2737% | −0.3143% | −0.3143% | 通过 |
| 256×256 | 3,000,000 | 3 | −0.1957% | −0.2363% | −0.2363% | 通过 |
| 1024×1024 | 3,000,000 | 3 | −0.0959% | −0.1366% | −0.1366% | 通过 |
| 1920×1080 | 3,000,000 | 3 | −0.1521% | −0.1928% | −0.1928% | 通过 |

seed 为 1337、2112、2917。1024×1024、3M 的同样本策略 R 均值偏差为 +4.7729%，交叉拟合降到 −0.0959%。这些结果支持本次平面场景的能量校准；三个 seed 的均值通过，不表示每个像素误差小于 2%，也不构成任意焦散场景的无偏证明。

17 个交叉拟合用例与 3 个同样本对照均通过实现检查。17 个用例中的 16,385、65,537 奇数预算各只有一个 seed，验证了两折配额、功率和纹理闭合，未达到能量均值验收所需的独立 seed 数。完整结果位于：

- `E:/BuildTmp/HRenderNew-SSPM-v6/stage2-analytic-crossfit-trial4/summary.json`
- `E:/BuildTmp/HRenderNew-SSPM-v6/stage2-analytic-coupled-trial4/summary.json`
- `E:/BuildTmp/HRenderNew-SSPM-v6/stage2-analytic-crossfit-summary-trial4.json`

部分截图 JSON 在采集时标记解析校准待完成；后续解析校准的状态以上述独立汇总为准，原截图记录保留采集时状态。

## 阶段 2b 黑点分类与旧相机策略

查询缺失为 0 不等于最终黑像素为 0。相机光路没有到达有效漫反射终点时，增加光子或扩大接收核不能补出该路径。在覆盖修复的 native 相机图像中，200k 到 3M 的有效终点黑像素由 153 降到 1，但有直线深度命中、无有效终点的黑像素仍为 63,642；其掩码不随光子预算变化。辅助接收面本身在这两个预算下均有光子，未形成黑像素。

旧工程提交 `80a3f7e8226da1c08cd970da69c9a09fb32dfdca` 固定了介质反射/透射选择值 0.1 与 BSDF 混合选择值 0.2。v6 将该行为隔离为 `--legacy-camera-sampling`，沿用安全的失败终止与有效性检查，没有恢复旧代码中强制返回有效的行为。光子追踪继续使用 native mode 0。该相机策略改变了采样分布而未作完整概率补偿，必须视为有偏兼容选项。

| 当前 8 份私有累加，1920×1080，3M 光子 | Native 相机 | 旧相机兼容 |
| --- | ---: | ---: |
| 有效终点 | 971,664 | 1,033,959 |
| 有直线深度命中、无终点的黑像素 | 63,642 | 1,347 |
| 有效终点黑像素 | 1 | 1 |
| 终点查询缺失 | 0 | 0 |

阶段 2 的 5 个相机策略用例与 200k、3M 两组 A/B 已通过；当前 8 份私有累加版本重新完成 native、legacy 3M 与 legacy 生命周期检查，3M 严格相机 A/B 也通过。上表来自最新相机比较证据（历史归档：`03d-optimized-legacy-camera-3m.json`，未随源码分发），主验收图（历史归档：`03d-optimized-legacy-camera-3m.png`，未随源码分发）与[同曝光比较图](../delivery/images/v6-comparison.png)已保存。黑点明显减少，但总亮度也改变，不能以此宣称无偏能量或物理画质更准确。旧阶段 2 记录（历史归档：`02b-legacy-camera-complete-room-3m.json`，未随源码分发）保留，兼容实现位于 [LegacySampling.slang](../../Source/HRender/Shaders/LegacySampling.slang)。

## 阶段 3 辅助面沉积聚合

多个辅助接收面可能覆盖同一屏幕 cell，原路径会对同一光子重复执行沉积。新路径按 cell、instance、material、primitive 和有向法线的精确位值建立共享 bin，同时保留每个原 patch 的位置、面积、矩形与私有累加。

每次光子事件仍逐成员执行原平面谓词。所有成员均接受时，bin 只沉积一次，逻辑计数增加接受成员数；接受结果混合时，逐成员执行原私有沉积；均拒绝则不沉积。没有以 canonical plane 或额外容差代替原判断。Resolve 将共享 bin 与私有值合并，计数先以 uint 求和，再统一转为 float，保持每个终点的计数语义。RGB 加法顺序可能改变，仍需通过原浮点门限。

bin 上限为 1,048,576；任一 cell 分配失败时，该 cell 完整回退原链表路径，并放弃其部分构建的 bin，避免漏光子或双计。可用 `--v6-aux-bin-capacity 1` 或 `3` 强制触发回退；实际分配的缓冲区容量不变，报告记录有效容量及溢出、回退和逻辑/物理沉积计数。辅助 patch 上限仍为 65,536，node 上限为 14,745,600；这两类溢出仍视为验收失败。

| 精度修复前 trial6，200k 主水场景 | 原辅助沉积 | cell 聚合 |
| --- | ---: | ---: |
| 原 patch 数 | 10,532 | 10,532 |
| 逻辑沉积 | 1,189,730 | 1,189,730 |
| 物理沉积 | 1,189,730 | 28,621 |
| 发布的共享 bin | 0 | 98,536 |
| 回退 cell | 0 | 0 |

物理沉积次数减少约 97.59%，这是工作量指标，不能直接换算为 GPU 加速。200k 原路径与聚合路径、独立 oracle、严格 A/B 均通过。容量 1、3 的 GPU 测试分别回退 79,241、79,239 个 cell；两者逻辑与物理沉积均为 1,189,730，并与同一可执行文件的 200k 原路径严格比较通过。

精度修复前 trial6 的 3M 两个路径各自通过独立实现检查，但严格 A/B 失败：`sspmV6AuxCausticFlux` 的计数通道逐位一致、逐点 RGB 浮点容差通过，RGB 相对 RMSE 为 `2.9426e-5`，未通过既定整体误差门限；最大绝对 RGB 差为 `2.5108e-6`。该失败与完整帧比较（历史归档：`03a-trial6-precision-failure.png`，未随源码分发）、局部细节（历史归档：`03a-trial6-precision-failure-detail.png`，未随源码分发）和图像记录（历史归档：`03a-trial6-precision-failure.json`，未随源码分发）一同保留，该 trial6 版本未通过严格 3M 验收。

证据位置：

- `E:/BuildTmp/HRenderNew-SSPM-v6/stage3-aux-smoke-trial6/summary.json`
- `E:/BuildTmp/HRenderNew-SSPM-v6/stage3-aux-cap1-ab-trial6.json`
- `E:/BuildTmp/HRenderNew-SSPM-v6/stage3-aux-cap3-ab-trial6.json`
- `E:/BuildTmp/HRenderNew-SSPM-v6/stage3-aux-regression-trial6/summary.json`

### 8 份私有累加与独立 GPU 精度探针

新版本将每个辅助接收面的私有功率缓冲区拆成 8 份，以光子 dispatch 的 `flatIndex & 7` 固定选择一份。地址为 `(patchIndex × 8 + shard) × 16` 字节；caustic 与 global 各占 8 MiB，比原私有缓冲区合计增加 14 MiB。该选择不消耗随机数，不改变光子功率、表面面积或成员谓词。RayData 为 76 字节，保留已有 96 字节 payload 上限。

聚合关闭时，所有接受的原私有事件使用该规则；聚合开启时，mixed 和容量回退事件使用相同规则，all-pass 共享 bin 仍只保留一份。Resolve 对 8 份 RGB 使用固定、标记 `precise` 的平衡加法树，计数始终按 uint 求和后单次转换。共享 bin 的几何、功率和计数规则不变。报告的 `adaptiveSettings` 与 `adaptiveSspm.auxiliaryReceiver` 均增加 `numericalReductionVersion=2`、`privatePowerShards=8`；它是新的数值归并版本，不能标记为与原单链 raw 逐位相同。

[AuxiliaryPower.slangh](../../Source/HRender/Shaders/SSPMAdaptiveV6/AuxiliaryPower.slangh) 共用实际 CAS 浮点累加与 8 份归并代码，供生产辅助接收面和 [GPU 精度探针](../../Source/HRender/Shaders/SSPMAdaptiveV6/AuxPrecisionProbe.cs.slang) 调用。探针通过 `--aux-precision-probe --headless --clear-only` 运行，不加载 Scene 或 DXR：

1. GPU scatter 对旧单链及新 8 份同时沉积 4096 个相等事件。R 输入由精确位值 `0x378c89f9` 构造，约为 `1.675354906e-5`，G/B 为其一半和四分之一。
2. 第二个 GPU entry 使用生产代码的平衡树归并。报告保存旧桶加 8 个新桶的原始 RGB 位值、uint 计数和 GPU 归并结果；期望计数分别为 4096、每份 512、归并后 4096。
3. CPU 根据实际输入位值独立计算双精度 `4096 × power`。每通道新结果相对误差须不超过 `1e-5`，旧单链须显式暴露超门误差，新结果须更准确。另由[独立验证器](../../tests/hrender/validate_sspm_aux_precision.py)重算双精度参考，并从捕获的 8 桶独立核验 GPU 加法树。

Release 与 Debug 的真实 GPU 探针及独立 CPU 验证均通过。原单链的最大 RGB 绝对相对误差为 `2.236611572554e-5`，8 份私有累加降为 `6.514402638507e-7`；计数为旧桶 4096、每份 512、GPU 归并后 4096。旧单链超出 `1e-5` 是预期对照，新归并通过同一精度门。科学图（历史归档：`03b-precision-gpu-probe.png`，未随源码分发）及数值与来源记录（历史归档：`03b-precision-gpu-probe.json`，未随源码分发）来自 GPU 实测，不是渲染场景截图，也不替代图像 A/B。

探针独立证据分别位于 `E:/BuildTmp/HRenderNew-SSPM-v6/stage3-aux-precision-trial7/validation.json` 与 `E:/BuildTmp/HRenderNew-SSPM-v6/stage3-aux-precision-debug-trial7/validation.json`。当前同精度原私有路径和聚合路径随后通过独立 3M 严格 A/B：

| 当前 8 份私有累加，3M 主水场景 | 原私有路径 | cell 聚合 |
| --- | ---: | ---: |
| 逻辑辅助沉积 | 17,698,592 | 17,698,592 |
| 物理辅助沉积 | 17,698,592 | 429,395 |
| 共享 bin | 0 | 98,536 |
| 辅助 caustic 功率 RGB 相对 RMSE | 参考 | `1.228556731758e-6` |
| 辅助 global 功率 RGB 相对 RMSE | 参考 | `2.292764593543e-7` |

计数、面积与查询信息通过原精确比较，功率通过原逐点与整体误差门；没有放宽容差。证据见3M 实际截图记录（历史归档：`03c-aux-aggregate-native-3m.json`，未随源码分发）、比较图（历史归档：`03c-aux-comparison-3m.png`，未随源码分发）与 `E:/BuildTmp/HRenderNew-SSPM-v6/stage3-aux-3m-shards-trial7/summary.json`。沉积次数下降仍只是工作量指标，性能结果另行验收。

## 回归结果与失败证据

当前 Release 与 Debug 均已重新配置并编译通过；两种配置的 12 个 v6 shader/helper 部署与源文件逐字节一致。除上述 Release/Debug 精度探针和 3M 聚合 A/B，还完成了以下检查：

| 检查 | 当前结果 | 独立证据 |
| --- | --- | --- |
| Release 回归 | 11 个 case 全通过；含无光源、薄片背光、两种相机 3M、legacy 生命周期、200k 两路径、容量 1/3、两个 alpha 用例 | `E:/BuildTmp/HRenderNew-SSPM-v6/stage3-regression-shards-trial7/summary.json` |
| Release 严格比较 | 同一回归汇总的 3 组辅助沉积 A/B 与 3M 相机 A/B 全通过 | 同上汇总中的 `auxiliaryAggregationComparisons`、`cameraPolicyComparisons` |
| Alpha 快路径与参考遍历 | 严格比较通过 | `E:/BuildTmp/HRenderNew-SSPM-v6/stage3-alpha-traversal-shards-trial7.json` |
| Debug 运行时 | 无光源与 200k 聚合两个 case 均通过 | `E:/BuildTmp/HRenderNew-SSPM-v6/stage3-debug-runtime-shards-trial7/summary.json` |

原 trial6 的 3M 失败记录及冻结运行时继续保留；当前通过项来自新版本独立重跑，未用新结果覆盖旧失败。

阶段 2 原先的两个 alpha 用例失败记录完整保留，`stage2-regression-fast-trial5/summary.json` 仍为 false。原 fixture 将 `baseColor.a` 设为 0/1，但没有 alpha 纹理，Falcor 的 alpha-test 纹理采样回退值为 1，未触发所需遮罩测试；其副本保存在同目录 `alpha-fixture-original.pyscene`，SHA256 为 `982737b615529eb59159e3f6149b0326de3c632b08e59b843444b11bf5eafffc`。当前 [alpha fixture](../../tests/hrender/fixtures/AdaptiveAlphaMask.pyscene) 使用非均匀 PNG 并显式启用 `AlphaMode.Mask`；新结果独立存放，不覆盖原失败证据。

验证工具包括[完整核与合成检查](../../tests/hrender/validate_sspm_adaptive.py)、[解析汇总](../../tests/hrender/summarize_sspm_v6.py)、[相机 A/B](../../tests/hrender/compare_sspm_v6_camera.py)、[辅助沉积 A/B](../../tests/hrender/compare_sspm_v6_aux.py)及[聚合 CPU 谓词用例](../../tests/hrender/test_sspm_auxiliary_aggregation.py)。CPU 用例覆盖 all-pass、mixed、all-fail、跨 cell、精确法线分组、部分构建后溢出回退和 uint 计数求和。

## 受控性能结果

首轮 `E:/BuildTmp/HRenderNew-SSPM-v6/benchmark-controlled-trial7` 保留为失败采集。前 6 组 3M 缓存/重发测试通过各自计时与实现检查；大幅移动的第 7 组未通过末帧零缺失门，后续任务停止。失败时遥测有效、已停止，运行时哈希保持一致，未检出所列游戏或渲染器竞争进程。

原移动步长为每帧 +0.002 x，512 帧末相机 X=1.0219929，房间左侧已出画面。234 个有效光路终点均投影到左屏外，屏内漏支持为 0；其离屏距离为 0.629–68.411 像素，独立 FP32 投影误差界不能将它们解释为舍入边界。假设允许 R7 裁剪查询，仅 28 个仍有屏内几何支持，另 206 个无支持；当前投影判断先拒绝所有 234 个。本轮没有实现通用屏外光子缓存。详见失败截图（历史归档：`03e-large-motion-coverage-failure.png`，未随源码分发）、图像记录（历史归档：`03e-large-motion-coverage-failure.json`，未随源码分发）及 `E:/BuildTmp/HRenderNew-SSPM-v6/benchmark-controlled-trial7/moving-coverage-diagnosis.json`。

独立的 `E:/BuildTmp/HRenderNew-SSPM-v6/benchmark-bounded-motion-trial8` 采用每帧 +0.0002 x 的小幅轨迹，512 帧末相机 X 约 +0.1022，保持完整房间可见。9 个任务的采集、计时、遥测、运行时固定与末帧覆盖门均通过；原大幅轨迹仍为失败，两种轨迹没有混合统计。最终汇总使用原轮前 6 组已通过的静态结果和新轮 9 组运动结果，不重复采集静态用例。

主比较采用同一可执行文件、相同 8 份私有累加精度和 native 相机：reference 为强制 any-hit 遍历加私有沉积，optimized 启用 opaque 遍历加 cell 聚合。另有 opaque/private 用例，单独隔离聚合收益。阶段 2 冻结版本仅作历史对照。

设备为 NVIDIA GeForce RTX 4070 Laptop GPU，NRD 关闭。缓存测试共 4096 帧、热身 1024 帧，统计余下 3072 帧；重发和移动共 512 帧、热身 256 帧，统计余下 256 帧。以下均为管线 GPU **P50 / P95，单位 ms**，不包含 UI、present 及管线外场景更新，也不能换算为实测界面 FPS。

| 3M 光子场景 | v5 对照，画质条件不同 | v6 reference | v6 optimized |
| --- | ---: | ---: | ---: |
| 固定相机、缓存光子 | 1.70 / 1.98 | 2.32 / 2.71 | 2.35 / 2.83 |
| 固定相机、每帧重发 | 19.89 / 21.17 | 62.10 / 63.24 | 41.45 / 41.96 |
| 小幅移动，每帧 +0.0002 x | 21.53 / 23.07 | 69.31 / 80.09 | 43.60 / 45.32 |

3M 光子受控性能结果（历史归档：`04-performance-3m.png`，未随源码分发）

完整数值、配置、分段统计、来源哈希与旧失败状态见性能汇总 JSON（历史归档：`SSPM-v6-Performance.json`，未随源码分发）和图表记录（历史归档：`04-performance-3m.json`，未随源码分发）。主表是同一配置各一次采集的观测，不是独立重复实验的显著性结论。v5 仍有覆盖和带宽差异，不能以该列宣称相同画质下的加速。

重发的中位耗时下降 33.25%，小幅移动下降 37.10%。缓存帧约慢 1.06%，未观察到收益。移动的 opaque/private 为 **69.37 / 79.87 ms**，与 reference 接近：本场景没有显示 opaque 遍历的独立提速，主要收益来自沉积聚合。其与 optimized 的同遍历比较也是约 37% 的中位耗时下降。

| 补充的小幅移动用例 | P50 / P95，ms | 解释 |
| --- | ---: | --- |
| 200k，v5 | 14.16 / 14.35 | 画质条件不同的旧算法 |
| 200k，v6 reference | 25.79 / 26.50 | 同精度原沉积 |
| 200k，v6 optimized | 25.74 / 26.48 | 与 reference 接近，未观察到实质提速 |
| 3M，阶段 2 冻结 v6 | 75.14 / 80.36 | 历史单链累加版本，独立保留 |
| 3M，优化版加旧相机兼容 | 44.16 / 44.76 | 相机策略不同，只报告绝对时间 |

低预算的瓶颈已获得末帧证据：200k 的有效中心有 82.42% 达到半径 7，3M 为 10.48%；按选中半径计算的方形坐标循环数均值为 205.21 与 79.22，约差 2.59 倍。它支持低光子预算下宽核查询成本较高的解释，但不是实际纹理流量或 warp 耗时测量。单个末帧观察到的 kernel 15.45 ms、generation 4.40 ms 也不作为阶段中位数。原始时序、遥测与这项核统计的复核见独立复核记录（历史归档：`SSPM-v6-Independent-Review.json`，未随源码分发）。

原生相机的移动末帧还完成两段严格比较：reference → opaque/private → optimized。两段的计数、几何与功率均通过原门，最终图像相对 RMSE 分别为 `2.0447e-9`、`3.4762e-8`；聚合段辅助 caustic/global 功率误差分别为 `1.2054e-6`、`2.2341e-7`。证据为新运动目录中的 `bounded-moving-traversal-ab.json` 与 `bounded-moving-aux-ab.json`。末帧逻辑沉积均为 17,273,425，聚合使物理沉积从 17,273,425 降到 430,292；这些计数只描述末帧。

分段变化保留在汇总中：移动 reference 后半程中位数比前半程低 7.69%，四段中位数为 72.31、74.12、68.55、67.66 ms；optimized 后半程变化约 −0.11%，四段为 43.61、43.61、43.57、43.53 ms。不能将移动中的变化全部归为热漂移；当前没有逐帧辅助布局计数可作因果归因。固定相机重发 reference 的单帧最大值 89.993 ms 也未删除。

两轮的遥测有效、已停止，运行时与所固定输入在采集期间未变，前后快照未检出所列游戏或渲染器竞争进程。CSV 为约 1 秒的整卡采样，含启动和捕获阶段，不能当作每个后热身渲染帧的时钟记录。采集工具见 [run_sspm_v6_benchmark.py](../../tests/hrender/run_sspm_v6_benchmark.py)，旧 `.002` 默认轨迹仍可复现；新轨迹使用 `--only-moving --moving-step-x .0002`。

旧相机兼容在该移动末帧还通过独立相机 A/B：两支的主光子事件、rough 几何与计数相同，主功率最大相对 RMSE 为 `2.996e-9`。有深度命中但无终点的黑像素由 63,562 降到 1,324，有效终点黑像素均为 0，查询缺失均为 0。亮度总量约从 302,972 增到 613,954，进一步说明它仍是有偏兼容策略。证据为运动目录中的 `bounded-moving-camera-ab.json`；该检查不把两种相机的时间差解释为加速。

第 512 帧实际截图（历史归档：`04-bounded-moving-legacy-camera-3m.png`，未随源码分发）与逐图记录（历史归档：`04-bounded-moving-legacy-camera-3m.json`，未随源码分发）已保存，完整分辨率 1920×1080；相机实际 X≈0.1021995，房间仍完整可见。

### 打开本轮版本验收

运行 [run-sspm-v6.ps1](../../tools/run-sspm-v6.ps1)：默认 1920×1080、66 mm、完整房间、3M 光子、旧相机兼容和 cell 聚合。加 `-NativeCamera` 查看原生相机；加 `-ReferenceDeposition` 关闭聚合；加 `-ReferenceTraversal` 使用遍历对照。三个开关可组合。原通用启动脚本仍启动旧 SSPM，旧项目和现有修改保留。

## 当前验证边界

- CPU 独立重算查询、核、三角形裁剪面积与最终合成；没有导出并重建全部光子路径的每次辅助面成员判断。聚合等价性由原路径 A/B 与谓词用例补充。
- 主取景和小幅移动用例的覆盖检查在所捕获末帧为 0 缺失，不证明全部中间帧或任意镜头轨迹。大幅移动已明确发现屏外终点限制；边缘单侧核仍有有限支持近似。
- alpha 用例检查穿透与遮挡行为；辅助面积目前是几何三角形裁剪面积，没有按 alpha 遮罩积分有效面积。
- 薄片背光、表面隔离和无 NRD 已有指定 fixture 检查，尚不覆盖所有薄墙、曲面、动态场景与材质组合。
- 相机原生路径的单样本噪声尚无时域积累方案；旧相机选项有偏。无 NRD 可运行不等同于已达到全部实时画质目标，3M 动态成本仍高于 v5，200k 的本轮性能收益有限。
