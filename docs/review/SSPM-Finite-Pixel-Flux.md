# 有限像素焦散通量的跨场景验证

**2026-11-28 · 阶段结论**　在双层折射板上，沿光束的一个方向连续积分，把 Falcor/D3D12 的焦散重建从 46.59 ms 降到 7.14 ms，整幅相对 L2 误差从 7.29% 降到 7.19%。同样的规则在公开镜面上用了 44.23 ms，误差从 10.50% 升到 10.97%。两组实验均在 RTX 4070 Laptop 上以 1920×1080 运行。各场景内的方法共用同一批 260 万条光路。此处计时为积分通道。当前证据支持它在折射板上的加速，尚不足以将它设为通用 SSPM 的论文主方法。[镜面原生计时](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/mirror/native-fixed64.json) · [折射板原生计时](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/slab/native-fixed64.json)

一束光经过弯曲的镜面映射后，一个屏幕像素接收到多少通量，能否在实时预算内把它算准？首要观察量为独立光追的整幅线性误差、窄焦线位置与半高宽，以及转动和平移时同一表面点的亮度残差。

| 里程碑 | 完成时留下的证据 |
| --- | --- |
| 数学基准 | 已知解的仿射、透视、退化点线和视口截断例子，验证单位、非负性和通量守恒 |
| 跨场景质量 | 每个候选每帧 260 万条光路，1920×1080。相机、材质、光路与已有强对照一致。在两组独立高采样参考和九个机位上测量 |
| 成本与替代 | 在实际 GPU 上计时，拆开追踪、投影、通量积分和输出，统计所访问的像素或边界。对主要成本试验计算结构不同的替代 |
| 论文决策 | 根据精度、细节、运动稳定性和 GPU 开销决定是否接入原生窗口。核对既有方法，记录仍需证明的部分 |

节点分配、误差度量与比较机位沿用上一阶段。全部辅助光路计入 260 万预算，独立参考和准确性核验另计。静止与运动使用同一估计器，每帧重新计算，无图像降噪或光照历史。[上一阶段的参考与对照](SSPM-Receiver-Research-Roadmap.md#receiver-interior)

## 一条光束怎样贡献到像素

每个光源位置有一张首个镜面接口的二维参数网格。六条共享光路给出三角形三个角和三条边中点处的落点、通量及可达性。六点都有效时，在接收平面上拟合二次落点映射。源通量密度在四个子三角形上分片线性。部分节点失效时沿用上一阶段的可达性和加权位置一阶矩，保证对照只改变积分。所有方法共用 64 个面光源位置和 1,285,632 个源三角形。

```text
同一组三角形光路节点           像素通量的三种求法                    同一张 1080p 胶片
                         ┌─ 在源三角形内取点，累加落入像素的通量 ──┐
光源 → 镜面 → 接收面 ─────┼─ 把像素边界拉回源域，积分覆盖的面积 ──┼─→ 与独立光追逐像素比较
                         └─ 在源三角形内取线，积分各像素截到的线段 ─┘
```

**面积积分给出可检验的基准。** 以源三角形中的坐标 $u$ 表示均匀发射面积，$w(u)$ 为源通量密度，$H(u)=(U,V,W)$ 为落点在胶片上的齐次坐标。像素 $p$ 的通量是 $\int_T w(u)\,\mathbf 1[\pi(H(u))\in p]du$。对于仿射落点，像素左边界对应 $U-xW\geq0$，右边界对应 $U-(x+1)W<0$。与上下边界共同裁出源域多边形，就可按面积与一阶矩精确积分。落点退化成线或点时，源域仍有面积。对弯曲光束，用二次 Bézier 控制点给出同一源点在胶片上偏离三角形线性插值的上界，按统一的 0.25 像素容差细分，并单独统计达到细分上限的单元。容差衡量已拟合曲片的近似误差，对真实光学映射的误差由独立光追检验。[CUDA 面积积分](../../tests/hrender/finite_pixel_flux.cu)

**线积分只离散一个方向。** 在源三角形上，从一个顶点向对边作平行截线。用 $s$ 表示到顶点的相对距离，$t$ 表示沿线位置，归一化源面积为 $2s\,ds\,dt$。横向分成八带，每带以其准确面积为权重，在面积重心取线。方向由三个节点中接收平面上的最长边确定。沿线的曲率决定将其分成 1 至 8 段。对每一段求与像素边界相交的准确参数，累加该参数区间上源通量的积分。折射板与镜面使用相同规则与参数，相机运动时仍独立求当前帧。[CUDA 线积分](../../tests/hrender/finite_pixel_lines.cu) · [Falcor 原生 Slang 实现](../../tests/hrender/FinitePixelReplay.cs.slang)

## 画质、运动和真实 GPU 成本

公开镜面采用 Hong 等人的 Plane & Slab，隔离白色面光源经法线贴图镜面反射到可见地板的路径。折射板采用 Zeltner 等人的图 18，隔离两次透射后到可见地板的路径。图像量为线性入射亮度通量，几何遮挡掩码在所有方法间一致。独立参考在连续面光源上每场景追踪 536,870,912 条光路，等分成两个独立序列。另有相同规模的固定 64 个发光位置的参考，用于分离发光位置积分与落点模型的误差。[Plane & Slab 公开资源](https://graphics.cs.utah.edu/research/projects/psms-restir/) · [双层折射板公开资源](https://rgl.epfl.ch/publications/Zeltner2020Specular) · [参考生成器](../../tests/hrender/receiver_residual_transport.py)

![两幅公开场景的参考与候选局部、对应的焦线剖面和 CUDA 耗时曲线](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/comparison.png)

每行左侧两图共用曝光，橙线标记剖面位置。右图纵轴使用完整可见地板，横轴使用 CUDA 积分与输出时间。紫色水平虚线是上一阶段把部分光路用于细分路径边界所得的整幅误差。镜面候选图上方仍能看到参考中较弱或缺失的细纹，单条剖面的宽度不足以代表整幅画质。[九个连续机位的同曝光动图](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/motion.png)

| 原生 D3D12 重建 | 镜面耗时 | 镜面误差 | 镜面转动 / 平移残差 | 折射板耗时 | 折射板误差 | 折射板转动 / 平移残差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 每源三角形 256 个点 | 14.31 ms | 11.86% | 4.12% / 5.08% | 10.96 ms | 7.91% | 3.41% / 3.90% |
| 每源三角形 1,024 个点 | 60.62 ms | 10.50% | 3.26% / 3.80% | 46.59 ms | 7.29% | 2.64% / 3.11% |
| 每个子三角形八条截线 | 44.23 ms | 10.97% | 3.52% / 4.15% | **7.14 ms** | **7.19%** | **2.46% / 2.96%** |
| 上阶段部分光路细分路径边界，1,024 个积分点 | — | **10.20%** | 3.29% / 4.12% | — | **6.15%** | 2.55% / 2.98% |

前三行使用同一份驻留显存的真实落点。12 组交错的原生 GPU 时间戳取中位数，三个方法共用 64 位硬件原子加。镜面八条截线的 P95 为 45.84 ms，折射板为 7.55 ms。清屏与投影另约 0.4–0.5 ms。原生回放不含追光、构建可见面或窗口呈现，不能用这些时间推算游戏 FPS。CUDA 端另测了每帧重新追光、投影、积分和同步的墙钟中位数，八条截线在镜面为 61.3 ms，在折射板为 16.6 ms。核验帧在两个场景均实发一个 2,600,000 路的 OptiX 内核。原生八线结果与 CUDA 在九个机位上的最大相对差分别为 0.012% 和 0.0093%。[CUDA 镜面计时](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/mirror/paired-timing.json) · [CUDA 折射板计时](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/slab/paired-timing.json) · [原生回放程序](../../tests/hrender/replay_finite_pixel_falcor.py)

运动序列先分四步转动 0.35°，再分四步平移。每次重建整张 1920×1080 胶片，运动评分取相邻图像共同可见的焦散局部，对同一世界位置的辐照度进行重投影，扣除参考自身的真实变化。独立参考两半相对于合并参考的运动残差尺度为镜面 1.55% / 1.48%、折射板 2.02% / 2.28%。镜面参考窄焦线位于 x=998，半高宽 2.16 像素。八条截线给出 2.19 像素。折射板两条剖面的参考宽度为 7.52 和 23.33 像素，八条截线给出 8.07 和 23.24。所有列都保留了各独立参考、整幅误差、总通量及剖面记录。[逐方法评分](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/summary.json)

## 哪一部分值得继续

1. **仿射像素通量可以作为正确性基准。** 八个已知解或独立多边形矩校验覆盖透视、线性权重、视口裁剪、穿越眼平面、退化点线及单个有效角。双精度 GPU 单像素最大绝对差为 $4.52\times10^{-14}$ 以内。68 条独立射影线段的逐像素积分最大差为 $1.12\times10^{-16}$ 以内。可解析折叠 $x=2.24+18(b-0.37)^2$ 的通量总和为 1，单边细分上限从 1、2、4 提到 8 时，其通量 L1 误差为 0.738、0.146、0.049、0.0096。该测试同时覆盖了同一像素有两个发射域原像的情形。[校验程序](../../tests/hrender/check_finite_pixel_flux.py) · [校验结果](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/analytic.json)
2. **缩减面积遍历保住了通量，但边界仍然昂贵。** 在仿射镜面测试中，逐像素求交检查 13.17 亿个像素。对完全位于三角形内的一段像素，共享一组世界平面密度系数，只在行区间的首尾累加。这样将显式求交降到 3.50 亿次，另写 6,952 万个行区间，两幅图相对差 $3.34\times10^{-8}$。GPU 积分从 689 ms 降到 470 ms。几何近似的整幅误差仍为 22.21%。每个子三角形一边最多细分四段后，镜面误差降到 10.75%，耗时增至 3.83 秒。[直接积分的工作量](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/mirror/clip-n1-t0.25-v1.json) · [行区间工作量](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/mirror/range-n1-t0.25.json)
3. **降一维能省多少，取决于光束在屏幕上穿过多少像素。** 设有效源单元数为 $B$、横向截线数为 $K$，每根截线最多分 $J$ 段，所有线段实际跨越的像素总数为 $C$。该实现工作量为 $O(BKJ+C)$。固定八条截线时，镜面需积 7.73 亿个像素区间，折射板为 1.29 亿个，相差六倍。另一种正权重近似在每个微三角形内放置三条内接线，以 $1/\sqrt{2}$ 为缩放因子可匹配源域二阶矩。每条父边分八段时它在镜面和折射板的误差为 10.60% / 7.27%，CUDA 耗时为 73.9 / 19.4 ms。廉价的帐篷核控制也有独立价值，256 点档在折射板误差为 6.99%，但把镜面焦线从参考 2.16 像素拓宽到 2.32 像素。[镜面八线计数](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/mirror/slice8-n8-t0.25.json) · [折射板八线计数](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/slab/slice8-n8-t0.25.json)
4. **剩余误差中有一部分在投向像素之前就已经形成。** 稠密点积分每个三角形从 4,096 点提高到 16,384 点，两次输出的相对差只有镜面 0.47%、折射板 0.49%。最高档对连续光源独立参考仍差 10.36% / 7.16%，对同 64 个发光位置的独立高采样参考仍差 10.34% / 6.38%。这个实验支持把研究重心转向真实光路、拟合映射和部分可达区域之间的偏差。固定光源参考仍含蒙特卡洛噪声，单凭剩余误差不能断定可见性、几何插值或通量插值各占多少。[积分收敛及两种参考](../delivery/sspm-research/SSPM-Finite-Pixel-Flux-20261128/summary.json)

**论文取舍。** 保留仿射积分作为可解析基准，保留八线作为正权重快速对照。通用 SSPM 的实时入口继续使用已有方案。下一项实验固定像素积分精度，把额外光路只用于检验六节点模型的预测误差，再在相同 260 万条光路内，比较“均匀采样”和“将光路分配给预计通量误差较大的单元”。先在两组场景冻结同一条分配规则，再用另一种接收几何及不同相机运动验证。若留出场景的误差、焦线或速度优势消失，就停止把这条规则作为论文贡献。当前两组均为平面接收、指定镜面链，完整 RGB、多接收面、遮挡轮廓及原生窗口 FPS 都仍是独立的验证问题。

Mara 等人比较了多种 GPU 光子密度估计并给出分块延迟收集的结果。Wyman 与 Davis 已提出连接相邻光子构造焦散多边形，Frisvad 等人研究了随光学微分变化的光子足迹，Manson 与 Schaefer 也已给出边界积分形式的解析光栅化。将这几项组合起来不足以支持新颖性声明。论文仍需证明一个可预言的误差机制和一条跨场景有效的估计规则，并与同物理分量的公开方法比较。[Mara 等](https://mail.casual-effects.com/research/Mara2013Photon/Mara13Photon.pdf) · [图像空间焦散多边形](https://cwyman.org/papers/i3d06_imgSpaceCaustics.pdf) · [光子微分足迹](https://orbit.dtu.dk/en/publications/photon-differential-splatting-for-rendering-caustics/) · [解析光栅化](https://people.engr.tamu.edu/schaefer/research/scanline.pdf)

## 复现

在项目根目录运行。Mitsuba 3.9.1、两组已核对版本的公开资源，以及上一阶段的独立光追、掩码和已保存对照按照其复现段准备。两个 Python 解释器分别使用自身版本的依赖。所有场景与实验输出位于项目 D 盘。下面的命令生成本页图表、九机位序列、交错计时和 D3D12 核验。[上阶段参考准备方法](SSPM-Receiver-Research-Roadmap.md#receiver-interior)

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python -m pip install --target build/sspm-quality/pixel-flux-deps --only-binary=:all: --no-deps cupy-cuda12x==13.6.0 fastrlock==0.8.4
python -m pip install --target build/sspm-quality/pixel-flux-falcor-py310 --platform win_amd64 --abi cp310 --python-version 3.10 --implementation cp --only-binary=:all: --no-deps numpy==1.26.4
python tests/hrender/check_finite_pixel_flux.py
$study = 'tests/hrender/study_finite_pixel_flux.py'
foreach ($scene in 'mirror','slab') {
    foreach ($method in 'q8','q16','tent4','tent8','tent16','line2','line4','line8') {
        python $study --case $scene --method $method --stats
    }
    foreach ($method in 'slice2','slice4','slice8','slice16') {
        python $study --case $scene --method $method --subdiv 8 --stats
    }
    python $study --case $scene --method q32 --views 1
    foreach ($method in 'q64','q128') {
        python $study --case $scene --method $method --views 1 --repeats 1 --batch 2511
    }
    python $study --case $scene --method clip --subdiv 1 --views 1 --repeats 2 --stats
    foreach ($n in 1,2,4) {
        python $study --case $scene --method range --subdiv $n --repeats 2 --stats --batch 2511
    }
    python $study --case $scene --method range --subdiv 8 --views 1 --stats --repeats 1 --batch 1255
    python $study --case $scene --method benchmark --repeats 12
    python $study --case $scene --method export
    build/windows-vs2022/bin/Release/pythondist/python.exe tests/hrender/replay_finite_pixel_falcor.py --case $scene --repeats 13
}
python tests/hrender/analyze_finite_pixel_flux.py
```

原生主表让三种算法使用相同的定点累加比例，由最大源通量给出避免溢出的上界。可另用 `--use-cas` 复算浮点比较交换对照。该对照在高竞争像素上会显著拖慢稠密点积分，因此主表采用硬件原子加的交错计时。GPU 型号、节点哈希、每次时间戳和 CUDA 比对均记录在原生 JSON 中。
