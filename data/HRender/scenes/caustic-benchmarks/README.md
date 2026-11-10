# SSPM 焦散测试场景

Cornell 水面场景适合观察近墙、盒体与水下视角。这批补充场景拆开了三类论文常用的测试条件，让焦斑集中度、接收面形状、光源颜色和水面运动可以分别验证。

| 论文中的测试类型 | 新场景 | 重点观察 |
| --- | --- | --- |
| 透明球体或玻璃杯在漫反射面上的折射焦散。[Jensen，Photon Maps，1996](https://datarepo.eng.ucsd.edu/~henrik/papers/photon_map/) | `Lens` 玻璃球与单一平面 | 焦斑位置、峰值、线宽、光束沉积集中时的最坏耗时 |
| 环形物体与多界面传播。[Purcell 等，GPU Photon Mapping，2003，图 7](https://graphics.stanford.edu/papers/photongfx/photongfx.pdf) · [Hachisuka 等，Progressive Photon Mapping，2008，图 7](https://graphics.ucsd.edu/~henrik/papers/progressive_photon_mapping/progressive_photon_mapping.pdf) | `Ring` 与 `RingMixed` 玻璃环、平面与曲面接收体 | 焦散曲线、接收面切换、白光与彩光条件下的同机位回退开销 |
| 泳池、反射平面与双折射界面。[Hong 等，PSMS-ReSTIR，2025](https://graphics.cs.utah.edu/research/projects/psms-restir/) | `Pool` 有深浅区和台阶的水池 | 水底与侧壁的焦散连续性、台阶边界和水面变形后的更新成本 |

这三套几何使用 Falcor 程序生成。玻璃球和玻璃环是闭合介质，泳池是单一波浪界面。接收体使用 PBRTDiffuse，透射体使用当前 Transport A 支持的理想电介质。`RingMixed` 只修改第二盏灯的 RGB 强度，强度总和和其余场景参数与 `Ring` 相同。论文中更复杂的镜面金属和双折射板留作后续扩展。

## 启动

在 `D:\Thesis\HRenderNew` 中运行以下任意一条命令。也可以在渲染器的 `Load scene` 中加载同目录的 `.pyscene`。双击最新版 BAT 会进入原来的 Cornell 水面场景。

```powershell
.\启动HRender-最新版.bat -Scene Lens
.\启动HRender-最新版.bat -Scene Ring
.\启动HRender-最新版.bat -Scene RingMixed
.\启动HRender-最新版.bat -Scene Pool
```

`Pool` 启动时使用固定波形，动态对照使用当前程序的受控水面顶点变形参数。实测命令存于 `output/SSPM-Caustic-Benchmarks-20261108/PoolMotion/command.json`。

## 获取公开论文场景

在项目根目录运行以下脚本。它们按固定的上游提交获取资源，在项目的 `output/SSPM-Paper-Scenes` 保存模型、纹理、许可和来源清单。

```powershell
python tests/hrender/fetch_sms_fig18.py
python tests/hrender/fetch_psms_plane.py
```

第一条准备 SMS 2020 图 18 的双折射板。重新启动应用后，场景下拉菜单会出现 `Double refraction (paper)`，选择时使用经典 SSPM。第二条准备 PSMS-ReSTIR 的 `Reflective Plane`，可以在经典 SSPM 下打开 `output/SSPM-Paper-Scenes/PSMS-2025-Plane/plane_falcor9.pyscene`。 [SMS 原始场景](https://github.com/tizian/specular-manifold-sampling/tree/1f0e40342a8760450d5aa6202ea096feaa70256a/results/Figure_18_DoubleRefraction) · [PSMS-ReSTIR 原始场景](https://github.com/Utah-Graphics-Lab/PSMS-ReSTIR/tree/b2c0d425034e6b6c45e083285d6374dda9d54e84/scenes/ReflectivePlane)

## 验证范围

四个入口均通过实际 BAT 启动检查。性能采样统一使用 O256、1920×1080、每帧 260 万光路和 24 段上限。每组运行 18 帧，统计第 9–17 帧的无窗口 GPU 均值。计时覆盖 SSPM 阶段，窗口帧率需单独测量。预览为实际的单帧结果，关闭 NRD 和光照历史。

| 场景 | 每帧焦散光束 | 焦散场散射 | SSPM GPU |
| --- | ---: | ---: | ---: |
| `Lens` | 1,682,290 | **76.74 ms** | **85.16 ms** |
| `Ring` | 1,656,358 | 3.45 ms | 19.30 ms |
| `RingMixed` | 1,656,358 | 2.01 ms | 45.52 ms |
| `Pool` | 1,884,883 | 3.24 ms | 15.54 ms |
| `PoolMotion` | 1,884,733 | 4.91 ms | 25.22 ms |

`Lens` 仅开焦散时，焦散场散射仍需 71.69 ms。仅开 Global 时，该阶段约 0.11 ms。`RingMixed` 有 844,102 条光束被标量场拒收，触发整帧终点焦散回退。散射写入的光束变少了，包含回放的密度阶段却由 6.07 增至 31.18 ms。问题与修复顺序见 [O256 实现审查](../../../../docs/review/SSPM-O256-Implementation-Review.md)。

`Pool` 在静态和连续变形下均通过终点场完整性检查。动态实测触发了顶点更新和 BLAS 重建。离线参考和长时间运动画质仍待单独验收。

相机、逐阶段计时、光束数量与完整启动参数保存在项目的 `output/SSPM-Caustic-Benchmarks-20261108`。`measurements.json` 汇总各组结果。同目录保留每种条件的一张预览和原始计时记录。
