# HRenderNew

Falcor 9.0 desktop migration of HRender. The application has no VR entry point.

This first feature commit contains the desktop preview, explicit GPU resource registry,
single-camera pass scheduler and material/resource probes. Photon renderers are added
by subsequent feature commits.

Build on Windows with Visual Studio 2022 and the repository-pinned dependencies:

```powershell
git submodule update --init --recursive
.\tools\build-hrender.ps1
python tests/hrender/smoke_delivery.py --phase foundation
```

The application target is `HRenderNew`. Run it from `build/windows-vs2022/bin/Release`.
The delivery checks render at 1920x1080; the lifecycle probe also exercises resize.
