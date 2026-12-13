---
name: hrender-video-showcase
description: >-
  Fast single-process zero-disk-IO hardware-accelerated 1080p 30fps H.264 MP4 camera-motion video
  recording, unified batch verification, and milestone video-document delivery workflow for
  HRenderNew. Always activate this skill whenever running multi-scene verification, recording
  camera-motion showcase videos, or preparing milestone deliverables in HRenderNew.
---

# HRenderNew 单进程高速验证、相机运动视频录制与阶段文档交付规范

## 一、固定阶段性交付标准

在本工作区中，所有阶段性算法改进或画质优化交付结果，均固定采用**包含内嵌 `1920×1080 30fps` H.264 `.mp4` 相机镜头运动演示视频的结构化 Markdown Artifact 文档**交付：

1. 视频文件必须直接生成或复制至当前会话的 `<Artifact Directory Path>/<unique_cache_busting_name>.mp4`（同时在 `d:\Thesis\HRenderNew\local_data\` 留存本地副本），在 Artifact Markdown 顶部以 `![视频说明](C:/Users/.../<name>.mp4)` 语法内嵌。
2. 每次更新视频内容时，使用带版本或主题标识的新文件名（避免前端播放器缓存旧视频）。
3. 文档语言须严格遵循根目录 `AGENTS.md` 中的中文学术与工程书面语规范。

---

## 二、严禁多进程冷启动串行测试与 `--capture-frames` 录制视频

- **严禁在测试脚本中对同一批次任务反复调用 `subprocess.run([HRenderNew.exe, ...])`**：
  多进程重启会反复销毁内存中的 `ProgramManager::mProgramPool`、`slang::ISession` 模块缓存以及已构建的百万三角面 BLAS，导致十余次子进程累计空耗十余分钟于重复前端编译与场景重载。所有多任务验证与多镜头录制必须通过 `--batch-jobs <json>`（由 `scripts/fast_verify_and_record.py` 与 `scripts/record_showcase_video.py` 自动驱动）在**单个 `HRenderNew.exe` 进程内**完成。
- **严禁使用 `%TEMP%` 临时 `.pyscene` 包装脚本**：临时目录下的 `.pyscene` 会绕过 Falcor `SceneCache`，应直接使用工作区固定场景配合 `--batch-jobs` 中的 `"cameraPos"`、`"cameraTarget"`、`"cameraFocalLength"` 覆写相机姿态，并使用 `--screenshot-out` 导出单张 PNG 替代 `33 MB` OpenEXR 全量落盘。
- **严禁使用 `--capture-frames` 录制视频序列**：`--capture-frames` 逐帧触发 `33 MB` OpenEXR + PNG + JSON 同步回读（单帧约 `3.6 s`），仅限极少量离线单帧原始缓冲诊断使用。

---

## 三、单进程批处理验证与硬件视频录制管线

工程在 C++ 端与脚本端内置了单进程多任务批处理调度与零中间文件流式硬件编码管线：

1. **单进程多任务批处理与会话缓存（`ProgramManager.cpp` + `HRenderApp.cpp`）**：
   - `ProgramManager` 按编译配置缓存 `slang::ISession`，避免相同宏配置下的重复模块前端解析。
   - `HRenderNew.exe --batch-jobs <jobs.json>` 在单进程内按场景分组连续执行任意数量的帧率统计、闪烁原始流捕获、`--screenshot-out` 收敛截图与多镜头视频管道流输出；同一场景下的连续任务零场景重载、零着色器重编译。
2. **内存命名管道 + GPU NVENC 硬件 H.264 编码（`HRenderEncodeMp4.exe`）**：
   - 预先建立多路 Win32 命名管道 `\\.\pipe\...`，单进程渲染器按序流式输出 `BGRA8` 帧，Python 在内存中完成 `92×1132` 局部 HUD 混合与关键帧分镜提取并实时送入 `HRenderEncodeMp4.exe` 硬件编码。

### 标准调用命令

- **一键单进程完成全量定量验证（FPS + 运动闪烁 + PSNR + WaterBox 稳态）与五镜头 1080p30 视频录制（推荐阶段交付直接调用）**：
  ```powershell
  python "d:\Thesis\HRenderNew\scripts\fast_verify_and_record.py" `
    --mode full `
    --out-dir "<ArtifactDir>\scratch\fast_suite" `
    --gt-root "<ArtifactDir>\scratch\step5_full_benchmark" `
    --out-mp4 "<ArtifactDir>\sspm_<milestone>_showcase.mp4" `
    --copy-mp4 "d:\Thesis\HRenderNew\local_data\sspm_<milestone>_showcase.mp4" `
    --out-storyboard "<ArtifactDir>\sspm_<milestone>_storyboard.png"
  ```

- **日常开发内循环快速定量冒烟 / 完整定量验证（不录视频，单进程秒级迭代）**：
  ```powershell
  # 快速内循环（WaterBox 稳态/黑面 + Bistro Interior 帧率与运动闪烁）：
  python "d:\Thesis\HRenderNew\scripts\fast_verify_and_record.py" --mode quick --out-dir "<ArtifactDir>\scratch\quick_check"

  # 完整定量验证（WaterBox + Bistro Interior + Bistro Exterior 全指标）：
  python "d:\Thesis\HRenderNew\scripts\fast_verify_and_record.py" --mode verify --out-dir "<ArtifactDir>\scratch\verify_check" --gt-root "<ArtifactDir>\scratch\step5_full_benchmark"
  ```

- **单独录制五镜头实机演示视频（单进程 `--batch-jobs` 模式）**：
  ```powershell
  python "d:\Thesis\HRenderNew\scripts\record_showcase_video.py" `
    --preset full `
    --out-mp4 "<ArtifactDir>\sspm_<milestone>_showcase.mp4" `
    --copy-mp4 "d:\Thesis\HRenderNew\local_data\sspm_<milestone>_showcase.mp4" `
    --out-storyboard "<ArtifactDir>\sspm_<milestone>_storyboard.png"
  ```

---

## 四、每轮存档与清理

- 在项目的 `output\<课题-日期>` 中保留最终视频、分镜、结论、测量结果、复现配置和对照页实际引用的图片。记录代码版本、场景、机位、种子和采样设置。同一基准图可由多轮实验共用，避免重复复制。按上文约定保留交付视频的 `local_data` 副本。
- 录屏优先走命名管道。`fast_verify_and_record.py` 默认在本次运行的临时子目录中写入验证帧，统计完成或异常退出时自动清理。仅在需要逐帧排查时使用 `--keep-raw`，排查结束后清理本次生成的 `frames-*` 目录。
- 自定义批处理也应隔离本轮的原始帧、全幅 BIN/EXR 和调试预览。需要复算时先保存无损裁剪和统计量，核对复算结果、成片及对照页依赖后，按本轮清单清理中间文件。中断后只核查本轮临时目录，不跨实验按扩展名批量删除。
