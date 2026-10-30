# SSPM C1 面积与能量标定资料

固定 1920×1080、逐帧新光子、论文 BSDF，无 VR、NRD、图像降噪或光照历史。

calibration.json 保存十二场景的八种子区域均值、解析值、置信区间和独立角点面积校验。summary.json 保存门槛与配对计时；performance/ 保留原始逐帧数据。图片均为实际单帧或明确标注的解析参考。

Source hash 与程序版本见 source-after.json；重要 HDR 和程序快照位于 `E:/HRenderResults/SSPM-SurfaceFlux-C1-20261030`，不纳入 Git。

运行 `python tests/hrender/verify_surface_flux_c1.py --delivery docs/delivery/sspm-surface-flux-c1` 可无 GPU 复核已存数据，不替代 HDR 重新采集。
