# HRenderNew SSPM

Falcor 9.0 desktop migration and screen-space photon-mapping research. No VR path is included.
The Water Caustic scene is bundled under its CC0 license; other legacy scenes remain external.

## Build and run

```powershell
git submodule update --init --recursive
.\tools\build-hrender.ps1
.\build\windows-vs2022\bin\Release\HRenderNew.exe --renderer sspm --no-nrd --width 1920 --height 1080
```

The executable defaults to the material preview. Select a renderer explicitly for photon rendering.
Optional NRD is retained for the thesis comparison path. Adaptive/game renderers have their own
documented contracts; the game candidate uses current-frame photons without NRD or radiance history.

Available modes in this commit: `preview`, `vbuffer`, `sspm`, `rtpm`, `sspm-adaptive`, `sspm-v6`, `sspm-quality`, `sspm-realtime`, `sspm-game`.

## Verification

```powershell
python tests/hrender/smoke_delivery.py --phase all
```

For intermediate feature commits, select the implemented phase, such as `--phase foundation`,
`--phase camera`, or `--phase rtpm`. The complete `all` suite is intended for the final delivery.
Checks use 1920x1080; the lifecycle probe intentionally exercises a smaller framebuffer resize.
These are bounded build/runtime checks, not certification of game image quality or 60 FPS.

GPU profiling is synchronized. Its pass sum and an unprofiled application frame interval have
different scopes; neither should be inferred from capture/encoding speed.

## Current photon sampling presets

Double-click `启动HRender-最新版.bat` for stage C surface Global on adaptive photon guiding B at 1920x1080,
2.6M total emitted paths and 10 bounces. Numbered comparison launchers are collected in
[历史启动入口](历史启动入口/README.md), from 01 (oldest) to 10 (B with adaptive guiding).
Stage C pools the current frame's indirect photon flux and receiver area on visible planar patches.
Only compatible surface support contributes to the wider estimate. Direct photons and caustics
keep their existing kernel widths. See the [B/C quality and performance measurements](docs/delivery/sspm-surface-global-c/measurements.json).
Entry 08 retains the V3 thesis comparison and entry 07 retains V2.
For each analytic light with a proposal, B mixes at most 75% guided directions with uniform sampling.
The fraction is 0.75 times the mean near-surface blending weight of valid receiver samples times
`smoothstep(0, 32, sqrt(pilotHits * occupiedDirectionBins))`. Geometry is sampled once per 8x8 tile
before photon deposition. An empty proposal uses uniform sampling. Both sampling branches divide
flux by their full mixture density. The A preset uses its original 75% mixture with a valid proposal.
See the [three camera positions, dolly and timings](docs/delivery/sspm-adaptive-guiding-b/measurements.json).
The main panel shows the active version, FPS, photon components and budget. Version comparisons,
diagnostics, debug outputs and scene/camera settings are collapsed by default.
Transport A imports the bundled scene's diffuse materials as actual PBRT Lambert materials, uses
native BSDF branch probabilities and importance/flux weights for photons, and deposits Lambert
arrivals independently of continuation. Standard dielectric radiance weights are converted to flux;
PBRT dielectric camera weights are converted to radiance. Photon continuation also applies the
adjoint shading-normal correction. The density estimator still uses Lambert `rho/pi` exactly once.
The default camera retains weighted deterministic transmission and total internal reflection;
non-TIR camera reflection is still omitted. This is a documented real-time approximation, not a
complete physical camera solution. `启动HRender-最新版.bat -Camera FullBSDF` selects the complete
single-sample BSDF camera for diagnostics; it may show additional sampling noise.
`Version comparisons` switches the bundled water scene and sampler together, preserving the camera pose.
Transport A currently accepts PBRTDiffuse receivers, PBRTDielectric, and non-thin fully transmissive
Standard materials. It rejects unsupported mixed materials rather than silently treating them as Lambert.
Transport A keeps the near-field coverage and caustic kernel widths of its V3 control.
Calibration covers flat Lambert receivers. Arbitrary normal-mapped diffuse receivers, nested dielectric
media and a full physical camera solution remain outside this stage's acceptance scope.
In the four-seed Stage A acceptance run, near-wall red/green fluctuation fell by 56.9%, while
the near-block value increased by 54.3% as its mean luminance doubled. See the
[calibration, fixed-view measurements and frame timings](docs/delivery/sspm-transport-a/measurements.json).

The low-level `tools/run-sspm-game.ps1` retains its Balanced Control default. On Control,
`-PhotonSampling Fast` selects the lower-cost stratified preset and `-PhotonSampling Reference`
restores original S2 sampling. The original executable defaults and other renderers remain available. See
[single-frame noise results](docs/optimization/SSPM-Photon-Noise-Optimization.md) for component
variance, moving-camera timings, the approximately equal-time comparison, and remaining surface leaks.

## Surface B comparison

The [curated sampling and A/B delivery](docs/delivery/sspm-noise-ab/README.md) includes measured
results, source hashes, final screenshots, and the failed Surface B performance gates.

`历史启动入口\01-S2-初始对照.bat -Receivers SurfaceB` enables current-frame receiver geometry checks,
independent deposits on purely diffuse materials, and a bounded sparse receiver fallback.
The default remains the prior Balanced control (`-Receivers Legacy`). The UI buttons
`A/B: Balanced control` and `A/B: Surface B candidate` reset the complete comparison configuration.
`-StatisticsMode 0` disables SSPM event counters; unavailable counts are reported as null.
See [A/B implementation and limits](docs/optimization/SSPM-AB-Implementation-Review.md).

## Stage 2 quality experiment

`历史启动入口\03-Stage2-质量实验.bat` opens the Stage 2 quality candidate at 1920x1080.
It uses geometry-selected indirect photon kernels and subsequent-path sampling, without NRD,
image denoising or radiance history. The original Balanced and Stage 1 launchers remain available.
This candidate improves measured Global error but misses the original quality and GPU-cost targets;
it does not replace the default. See the [Stage 2 review](docs/optimization/SSPM-Realtime-Stage2-Review.md)
and [saved comparison data](docs/delivery/sspm-realtime-stage2/README.md).

The [Stage 3 plan](docs/optimization/SSPM-Realtime-Stage3-Plan.md) focuses on Global single-frame
quality at equal cost, tracing overhead, and dynamic water frame times.

## SurfaceFlux C1 energy calibration

`历史启动入口\04-C1-亮度标定.bat` enables world receiver area normalization at 1920x1080.
The original launchers remain available. Calibration covers Lambert receivers; SurfaceBoundary C2
addresses cube boundary artifacts. See the [C1 review](docs/optimization/SSPM-SurfaceFlux-C1-Review.md)
and [saved calibration and performance data](docs/delivery/sspm-surface-flux-c1/README.md).

## SurfaceBoundary C2 geometry candidate

`历史启动入口\05-C2-方块边缘修复.bat` opens the 1920x1080 calibrated surface-boundary candidate.
It uses current-frame geometric receivers and real photon flux, without NRD, image denoising,
or radiance history. The eight single-frame boundary errors improve by 66.94%; GPU P50 costs
an extra 0.639 ms, above the 0.5 ms target, so the default remains unchanged.
See the [C2 review](docs/optimization/SSPM-SurfaceBoundary-C2-Review.md),
[saved evidence](docs/delivery/sspm-surface-boundary-c2/README.md), and
[next-stage side/upward/rotation bug plan](docs/optimization/SSPM-View-Bugs-Next-Stage-Plan.md).

## ViewStability V1 candidate

`历史启动入口\06-V1-视角覆盖修复.bat` opens the 1920x1080 current-frame view correction at
2.6M photons / 10 bounces, with stable light samples. Opaque wall backsides now retain normal
occlusion; the archived V1 used enclosure cutaway, which is available only with explicit `-CutawayCamera`.
The matched-width indirect Global photon kernel is enabled in this candidate and can be switched off in the UI.
Existing launchers retain their comparison settings. No NRD, image denoising or lighting history is used.
The archived V1 tests have no missing receiver representation in three fixed poses; its upward
cutaway motion test was about 57 FPS. That historical timing is not a measurement of the corrected launcher.
This remains an independent candidate.
See the [V1 results](docs/optimization/SSPM-View-Stability-V1-Results.md) and
[curated evidence](docs/delivery/sspm-view-stability-v1/README.md).

## ViewQuality V2 candidate

`历史启动入口\07-V2-彩噪与细节修复.bat` retains V2 at 1920x1080, 2.6M photons
and 10 bounces. It preserves normal opaque occlusion, matches the world-chart direct/caustic
kernel to local projected scale, and evaluates the existing indirect Global kernel with separable
world-chart computation. Global bandwidth is preserved; shrinking every component exposed coarse
color cells and was rejected.

The candidate keeps the first two diffuse continuations before applying Max RGB roulette. The
eight-seed front-wall Global color-direction variance falls about 40% at the same photon count;
this uses additional tracing work. Existing launchers and renderer comparisons remain available.
No NRD, RGB image filtering, accumulated film, or lighting history is used. See the
[V2 results and limits](docs/optimization/SSPM-Color-Visibility-V2-Results.md) for formal timing,
quality tradeoffs, regression checks and retained evidence.

## NearField V3 experiment

`历史启动入口\08-V3-近景引导实验.bat` selects the 1920x1080 V3 comparison preset with 2.6M total
emitted paths, including the independent current-frame pilot. All Global events use the surface-aware
Global support; Caustic photons keep the original narrow kernel. The proposal retains a uniform
component and applies the complete mixture PDF. No lighting history or image denoising is used.
Entry 09 combines V3 guiding with Transport A's materials and path weights.
See [V3 results](docs/optimization/SSPM-NearField-V3-Results.md) for the frozen measurements.
Its earlier V2-default description records the configuration before this launcher/UI update.
