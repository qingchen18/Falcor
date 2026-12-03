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

Double-click `启动HRender-最新版.bat` to launch O256 at 1920x1080 with 2.6M emitted paths
per frame and a 24-segment limit. O256 deposits Global photons directly on supported
rectangular receivers and uses a 256-cell internal caustic grid per axis. The preset
disables lighting history and image denoising.
Use the `Scene` dropdown below the FPS display to switch between Cornell and the
caustic benchmarks. The local SMS double-refraction scene uses classic SSPM while
selected. Switching away restores the previous renderer settings.
Pass `-Scene Lens`, `-Scene Ring`, `-Scene RingMixed` or `-Scene Pool` to the latest BAT
to load a procedural [caustic benchmark](data/HRender/scenes/caustic-benchmarks/README.md).

`Start-HRender-SSPM-Scatter.bat` launches the optional fast accumulation path on NVIDIA D3D12.
See the [surface scatter review](docs/review/SSPM-Surface-Scatter-Review.md) for the window
measurements, image comparisons and motion checks. `Start-HRender-SSPM-Paper.bat` opens the
[real-time screen-space receiver field](docs/review/SSPM-Receiver-Selection.md) for Cornell, Lens and RingMixed.
Use `-Mode DenseField` to reproduce the [previous receiver-field release](docs/review/SSPM-Receiver-Realtime.md).
Use `-Scene RingMixed` to open the two-light ring or `-Mode Screen` for the
[earlier screen-space estimator](docs/review/SSPM-Screen-Footprint-Bands.md).
`-Mode ImpactDensity` blends visible photon impacts with optical footprints. `-Mode ResidualPyramid`
distributes the remaining flux through a screen-space hierarchy. See the [reference images and moving-window measurements](docs/review/SSPM-Visible-Impacts.md).
`-Mode OpticalSpans` evaluates wide projected caustics along screen rows or columns. The
[optical-interval study](docs/review/SSPM-Optical-Spans.md) compares the same footprints, moving frame times and public refraction scene.
Use `-Scene Lens` for the focused caustic or `-Mode A` for the previous
[fixed-budget estimator](docs/review/SSPM-Paper-GPU-Prototype.md). SMS and Plane retain their earlier preset.
`Start-HRender-SSPM-RGB-Caustics.bat` opens RingMixed with the experimental RGB caustic field.
Use the `Scene` dropdown or pass `-Scene Lens`, `-Scene Ring`, `-Scene Pool` or `-Scene Default`
to compare another scene. See the [fixed-budget transport review](docs/review/SSPM-Transport-Budget-Review.md).

Select O256, L, J512, J1024 or G under `Version comparisons`. The explicit launch
argument `-FieldResolution 1024` selects J1024. See
[J measurements and limitations](docs/delivery/sspm-surface-flux-field-j/README.md).
Numbered comparison launchers are collected in [历史启动入口](历史启动入口/README.md),
from 01 (oldest) to 15 (G full-capacity comparison, 24 segments).
G removes the one-million-record overflow that silently mixed point and beam reconstruction.
It allocates at least one record per actual emitted main path, skips provably invisible primary
receiver support, batches record reservations, and compacts nonzero fine/wide draws. Projection
geometry is computed once per beam. Conservative receiver depth rejects occluded fragments;
the original instance/normal/plane checks remain authoritative. Exactly neutral incident beam
flux uses FP32 scalar accumulation; any colored beam switches the whole frame back to FP32 RGB.
Receiver albedo and colored Global illumination are unchanged. Every list is rebuilt each frame.
The historical F capacity and estimator remain available in entry 14 and `Version comparisons`.
CLI mode `--game-world-footprint 3` is a diagnostic control: F reconstruction with sufficient
capacity, without G acceleration. It separates acceleration from the cost of fixing overflow.
See [G measurements, comparisons and remaining limits](docs/delivery/sspm-beam-performance-g/SSPM-Beam-Performance-G.pdf).
The H interior-kernel aggregation experiment is opt-in through `--game-beam-aggregation` on G.
It combines quadratic coefficients on compatible 4x4 primary receiver interiors and retains G
integration at kernel boundaries. Colored flux and list overflow fall back to G without truncation.
Sampled image parity passes, but the extra boundary records make this prototype slower and add
263.9 MiB of GPU payload at 1080p. It is not enabled by the latest launcher. See the
[H experiment, screenshots and negative performance result](docs/delivery/sspm-kernel-aggregation-h/SSPM-Kernel-Aggregation-H.pdf)
and [machine-readable measurements](docs/delivery/sspm-kernel-aggregation-h/measurements.json).
Reproduce with `python tests/hrender/run_beam_aggregation_h.py --output <new-directory> --phase <inventory|pilot|performance|contracts>`;
`--performance-order HG` reverses the default G-then-H performance order. This phase does not
establish a new ground-truth match or a complete dynamic-quality acceptance.
The I source-domain mesh experiment is opt-in through `--game-structured-caustics 1024`
on G, with H aggregation disabled. It traces a uniform light-direction lattice and replaces
validated single-transmission caustics with continuous piecewise-linear receiver triangles;
unsupported cells and paths retain G. The original 2.6M path budget is unchanged and the grid
adds 4,198,401 short source samples. At the measured fixed poses, front SSPM GPU time falls
from 81.81 to 74.51 ms, but near-box time rises from 43.54 to 45.96 ms and turning instability
regresses substantially. This prototype is not accepted and is not enabled by the latest launcher.
See the [I experiment and measured limitations](docs/delivery/sspm-structured-caustics-i/README.md)
and [visual report](docs/delivery/sspm-structured-caustics-i/SSPM-Structured-Caustics-I.pdf).
F defines a normalized kernel in world-space receiver coordinates. Its minimum radius follows the
photon budget, not the camera distance. It removes the 24-pixel axis cap and the point/beam split.
For efficiency, broad kernels use a 4x4 evaluation grid with a continuous split at projected minor
radii of 4-8 pixels. Narrow kernels and geometry boundaries retain full-resolution integration;
coarse interpolation requires all four samples to match the receiver instance, normal and plane.
An early stencil test excludes surface interiors from the expensive boundary pass. This is
current-frame irradiance-kernel evaluation, not final-image denoising or lighting-history reuse.
E remains available unchanged through entry 13 and `Version comparisons`.
E uses a digitally shifted 32D Sobol sequence for the complete photon path, with a hashed tail and
an independent pilot shift. It reconstructs each primary caustic beam once, dividing flux by actual
receiver area at composition. Four-point pixel quadrature integrates the photon kernel itself,
without reading neighboring pixel colors. A geometry-only continuous split between point and beam kernels
preserves their combined flux. The beam pass reuses the consumed indirect scratch texture.
The deeper path limit recovers truncated indirect energy; exposure and Lambert albedo are unchanged.
The offline reference validates the fixed primary-Lambert view; this does not certify arbitrary
specular camera paths. See the [E comparison and limitations](docs/delivery/sspm-reference-alignment-e/SSPM-Reference-Alignment-E.pdf).
Stage D uses both axes of the projected receiver footprint to select the world-space indirect estimate.
Its analytic-light specular prefixes carry optical differentials. The final receiver draws each sufficiently
wide beam as a normalized ellipse onto compatible primary geometry. Narrow, unsupported or overflowing
arrivals retain a normalized subpixel deposit. The current-frame beam buffer holds at most 1,048,576 records.
The D pilot covers scene receivers independently of the camera. Its current-frame proposal and mixture
stay identical across camera-only motion at a fixed seed. Coarse indirect Global integrates ray-validated
surface area. The report records a per-light CDF fingerprint for motion checks. Residual single-frame
color patches, bright outliers and secondary-path receiver quality remain acceptance limitations.
Paired opposite rays exclude near receiver cells inside another closed opaque Lambert instance.
Beam rasterization tests each covered receiver pixel, including overlap from occluded beam centers.
See the [fixed-view, moving-camera and timing results](docs/delivery/sspm-caustic-surface-d/measurements.json).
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
