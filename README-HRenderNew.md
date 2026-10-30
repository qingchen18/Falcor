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

Double-click `Start-HRender.bat` to run the built 1920x1080 game renderer with Balanced photon
sampling (fresh photons, no NRD or radiance history). `-PhotonSampling Fast` selects the lower-cost
stratified preset; `-PhotonSampling Reference` restores original S2 sampling. The original executable
defaults and the other renderers remain available. See
[single-frame noise results](docs/optimization/SSPM-Photon-Noise-Optimization.md) for component
variance, moving-camera timings, the approximately equal-time comparison, and remaining surface leaks.

## Surface B comparison

The [curated sampling and A/B delivery](docs/delivery/sspm-noise-ab/README.md) includes measured
results, source hashes, final screenshots, and the failed Surface B performance gates.

`Start-HRender.bat -Receivers SurfaceB` enables current-frame receiver geometry checks,
independent deposits on purely diffuse materials, and a bounded sparse receiver fallback.
The default remains the prior Balanced control (`-Receivers Legacy`). The UI buttons
`A/B: Balanced control` and `A/B: Surface B candidate` reset the complete comparison configuration.
`-StatisticsMode 0` disables SSPM event counters; unavailable counts are reported as null.
See [A/B implementation and limits](docs/optimization/SSPM-AB-Implementation-Review.md).

## Stage 2 quality experiment

`Start-HRender-Stage2.bat` opens the current-frame quality candidate at 1920x1080.
It uses geometry-selected indirect photon kernels and subsequent-path sampling, without NRD,
image denoising or radiance history. The original Balanced and Stage 1 launchers remain available.
This candidate improves measured Global error but misses the original quality and GPU-cost targets;
it does not replace the default. See the [Stage 2 review](docs/optimization/SSPM-Realtime-Stage2-Review.md)
and [saved comparison data](docs/delivery/sspm-realtime-stage2/README.md).

The [Stage 3 plan](docs/optimization/SSPM-Realtime-Stage3-Plan.md) focuses on Global single-frame
quality at equal cost, tracing overhead, and dynamic water frame times.

## SurfaceFlux C1 energy calibration

`Start-HRender-SurfaceFlux.bat` enables world receiver area normalization at 1920x1080.
The original launchers remain available. Calibration covers Lambert receivers; SurfaceBoundary C2
addresses cube boundary artifacts. See the [C1 review](docs/optimization/SSPM-SurfaceFlux-C1-Review.md)
and [saved calibration and performance data](docs/delivery/sspm-surface-flux-c1/README.md).

## SurfaceBoundary C2 geometry candidate

`Start-HRender-SurfaceBoundary.bat` opens the 1920x1080 calibrated surface-boundary candidate.
It uses current-frame geometric receivers and real photon flux, without NRD, image denoising,
or radiance history. The eight single-frame boundary errors improve by 66.94%; GPU P50 costs
an extra 0.639 ms, above the 0.5 ms target, so the default remains unchanged.
See the [C2 review](docs/optimization/SSPM-SurfaceBoundary-C2-Review.md),
[saved evidence](docs/delivery/sspm-surface-boundary-c2/README.md), and
[next-stage side/upward/rotation bug plan](docs/optimization/SSPM-View-Bugs-Next-Stage-Plan.md).
