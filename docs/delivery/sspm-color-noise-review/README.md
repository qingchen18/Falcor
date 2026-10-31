# 彩噪CPU诊断

复用V1保存的8种子、Global-only仰视局部原始浮点值，不启动GPU渲染。原档案与V1数据未改动，本目录只有约4KiB的统计JSON及本说明。

`roi-stats.json` 记录原文件SHA256、固定区域、归一化RGB/亮度/颜色方向方差。颜色方向波动通过去除沿该像素8种子平均RGB方向的幅度变化得到；它不是CIE感知色差，也不是相对物理真值的误差。区域平均分量对照和逐像素局部统计分开记录，不将Global结果扩大为Caustic结论。

旧/新核的颜色方向方差为0.018533/0.016274，下降12.19%，新核的归一化颜色方向RMS约12.76%。这些是既有V1结果的重新量化，不是新算法实现后的收益。

复核：`C:/Python313/python.exe tools/quality/analyze_photon_color_noise.py --archive E:/HRenderResults/SSPM-View-Stability-V1-20261031 --output <新的JSON路径>`。工具包含已知固定颜色只改变强度时颜色方向波动为零的检查。

待实施方向和验收约束见[后续计划](../../optimization/SSPM-View-Bugs-Next-Stage-Plan.md)。
