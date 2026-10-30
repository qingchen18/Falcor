# SSPM C2 表面边界验收资料

固定 1920×1080、260 万光子、论文 BSDF，无 VR、NRD、图像降噪或光照历史。

八独立单帧边界误差下降约 66.94%；主视角、近远位置无新增全黑像素。新增 GPU P50 为 0.639488 ms，略超 0.5 ms 目标，故保持独立候选、不替换默认。近视角仍有 11 个已有的屏外投影终点；原始状态计数保留在 views.json。

contracts.json 保留细分平面逐像素 0.2% 门槛未通过的记录，另存独立解析亮度的网格边缘诊断。performance/ 保存全部 GPU 与窗口逐帧数据。source-after.json 固定程序及源码身份。HDR、源码/程序快照、8 秒视频及无损日志在 `E:/HRenderResults/SSPM-SurfaceBoundary-C2-20261030`，不复制进 Git。

运行 `python tests/hrender/verify_surface_boundary_c2.py --delivery docs/delivery/sspm-surface-boundary-c2` 可无 GPU 复核数据哈希、独立种子统计和原始逐帧分位数。它不替代全部 HDR 重新采集。
