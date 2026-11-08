# SSPM O256 阶段验收

O256 将受支持的 Global 光子到达写入矩形接收面，并在实际的相机终点读取照度。焦散使用独立的 256 网格。最新版 BAT 默认选择 O256，版本菜单可同机位切回 L。

## 窗口实测

RTX 4070 Laptop GPU，1920×1080，每帧发射 260 万条光路，追踪上限 24 段。每组统计 111 个窗口帧间隔。L 与 O256 使用同一场景、相机、曝光和种子，关闭 NRD、图像降噪和光照历史。

| 机位 | L 中位 FPS | L P95 | O256 中位 FPS | O256 P95 | SSPM GPU 阶段合计 L → O256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 盒外正面 | 20.93 | 54.42 ms | 52.04 | 20.68 ms | 47.56 → 19.87 ms |
| 小盒近景 | 22.84 | 49.49 ms | 46.69 | 23.53 ms | 36.95 → 18.40 ms |

GPU 阶段合计来自另一次启用 GPU 计时的静帧测试。O256 在两个窗口机位均达到中位 45 FPS、P95 不超过 25 ms 的阶段目标。

## 画质与回退

- Cornell 水面场景有 17 个矩形接收面走新路径。两个机位的矩形终点匹配缺失数为零，焦散场积分相对误差分别为 `1.64e-6` 和 `9.74e-7`。
- 小盒画面顶部、左侧、盒后墙和地面共抽查 40,753 个像素，均走实际终点的焦散场。盒后墙平均亮度比 L 低约 10.5%。
- 四组相同种子 `1337, 2112, 4099, 7301` 下，间接 Global 色度标准差在小盒正面、侧面、墙面、地面分别下降 17.3%、10.9%、18.5%、19.4%。
- 固定场景短轨迹中，转头时小盒侧面、墙面和地面的亮度跳变 P95 分别下降约 27%、26%、26%。前移时小盒正面和地面的亮度跳变 P95 分别增加约 6%、3%。
- 彩色灯测试有 2,072,560 条光束走 RGB 回退。梯形墙测试有 1 个实例走原有 Global 路径，其余 6 个实例走矩形场。两组同机位测试均无新增黑像素。
- 双击入口对应的默认设置通过 Release 运行验证。显式 `-PlanarGlobal` 和 L 对照参数也通过启动验证。

## 复现

以下命令在仓库根目录运行，输出目录需是 `output` 下的新目录。

```powershell
python tests/hrender/run_fps_gate_m.py --output output/o256-window-check --poses front small --cases L planar-global-grid256 --window --frames 120
python tests/hrender/run_fps_gate_m.py --output output/o256-quality-check --poses small front --cases L planar-global-grid256 --marked --frames 22
python tests/hrender/run_fps_gate_m.py --output output/o256-motion-check --poses small --cases L planar-global-grid256 --motion
python tests/hrender/run_fps_gate_m.py --output output/o256-global-check --poses small --cases L planar-global-grid256 --global-seeds
```

本机阶段原始记录位于 `output/SSPM-O-20261108-release-window`、`output/SSPM-O-20261108-final-quality`、`output/SSPM-O-20261108-final-motion`、`output/SSPM-O-20261108-final-seeds`。对比截图和时间图收在 `output/pdf/SSPM-O-1080p-Acceptance-20261108.pdf`。
