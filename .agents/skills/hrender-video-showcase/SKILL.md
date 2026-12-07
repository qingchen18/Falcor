---
name: hrender-video-showcase
description: >-
  Fast zero-disk-IO hardware-accelerated 1080p 30fps H.264 MP4 camera-motion video recording
  and milestone video-document delivery workflow for HRenderNew. Always activate this skill
  whenever recording camera-motion showcase videos or preparing milestone deliverables in
  HRenderNew.
---

# HRenderNew 高速相机运动视频录制与阶段文档交付规范

## 一、固定阶段性交付标准

在本工作区中，所有阶段性算法改进或画质优化交付结果，均固定采用**包含内嵌 `1920×1080 30fps` H.264 `.mp4` 相机镜头运动演示视频的结构化 Markdown Artifact 文档**交付：

1. 视频文件必须直接生成或复制至当前会话的 `<Artifact Directory Path>/<unique_cache_busting_name>.mp4`（同时在 `d:\Thesis\HRenderNew\local_data\` 留存本地副本），在 Artifact Markdown 顶部以 `![视频说明](C:/Users/.../<name>.mp4)` 语法内嵌。
2. 每次更新视频内容时，使用带版本或主题标识的新文件名（避免前端播放器缓存旧视频）。
3. 文档语言须严格遵循根目录 `AGENTS.md` 中的中文学术与工程书面语规范。

---

## 二、严禁使用 `--capture-frames` 录制视频序列

- **原因**：`--capture-frames` 逐帧触发 `HRenderApp::saveEvidence()`，每帧同步执行 `33 MB` FP32 `finalOutput.exr` OpenEXR 压缩、`desktop-preview.png` zlib 压缩、GPU 计数器同步回读以及数千行 `result.json` 序列化（单帧耗时约 `3.6 s`，录制 `555` 帧耗时超过 `30` 分钟）。
- **`--capture-frames` 仅限用于**：少量离散诊断帧（如 5 帧闪烁分析或单帧/双帧原始通道回读）。

---

## 三、标准高速视频录制管线（内存命名管道 + NVENC 硬件编码，全流程 < 1 分钟）

工程已在 C++ 端与脚本端内置零磁盘中间文件的流式硬件编码管线：

1. **引擎端原生流式帧输出（`Source/HRender/App/HRenderApp.cpp`）**：
   - `--video-raw-out=<file_or_named_pipe>`：仅在 `[--video-start-frame, --video-end-frame]` 区间回读 `8.29 MB` `BGRA8` 显示帧缓冲并写入目标文件或 Win32 命名管道 `\\.\pipe\...`，完全跳过 `.exr`、`.png`、逐帧 `.json` 及结束时的冗余 `saveEvidence`。
2. **独立硬件 H.264 编码器（`Source/HRender/Tools/HRenderEncodeMp4.cpp` -> `bin/Release/HRenderEncodeMp4.exe`）**：
   - 由 CMake 随 `HRenderNew` 自动构建，启用 `MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS`（GPU NVENC 硬件编码），支持从标准输入管道 `"-"` 边渲染边编码输出 High Profile MP4。
3. **一键多镜头分镜与局部 HUD 合成脚本（`scripts/record_showcase_video.py`）**：
   - 预渲染 `92×1132` 局部 HUD 贴片并在内存中仅对该 5% 区域做 NumPy 原位混合（`~0.08 ms/帧`），同步在内存中提取关键帧拼合 `3×2` 分镜图，无需落盘任何单帧文件。

### 标准调用命令

- **录制完整五镜头实机演示视频与六宫格分镜图（555 帧 / 18.5 秒，约 50–75 秒完成）**：
  ```powershell
  python "d:\Thesis\HRenderNew\scripts\record_showcase_video.py" `
    --preset full `
    --out-mp4 "<ArtifactDir>\sspm_game_gi_<milestone>_showcase.mp4" `
    --copy-mp4 "d:\Thesis\HRenderNew\local_data\sspm_game_gi_<milestone>_showcase.mp4" `
    --out-storyboard "<ArtifactDir>\sspm_game_gi_<milestone>_storyboard.png"
  ```

- **单镜头快速冒烟验证（`Waterbox` 120 帧移动→驻停，约 5 秒完成）**：
  ```powershell
  python "d:\Thesis\HRenderNew\scripts\record_showcase_video.py" `
    --preset waterbox-bench `
    --out-mp4 "<ArtifactDir>\scratch\waterbox_fast_smoke.mp4"
  ```

- **自定义分镜序列**：
  在 Python 脚本中 `from scripts.record_showcase_video import ShotSpec, record_shots`，构造 `ShotSpec` 列表并调用 `record_shots(...)` 即可。
