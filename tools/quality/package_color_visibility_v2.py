"""生成可提交的V2小型验收包；大ROI/视频留在有界外部档案。"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/hrender'))
from run_view_stability_v1 import identity
from run_surface_flux_c1 import save,sha,storage


def main(out):
    s=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    delivery=ROOT/'docs/delivery/sspm-color-visibility-v2';delivery.mkdir(parents=True,exist_ok=True)
    current=identity();save(out/'source-after.json',current)
    with zipfile.ZipFile(out/'source-after.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in current['rendererSources']:z.write(ROOT/name,name)
        for name in ['tools/run-sspm-game.ps1','tools/start-hrender.bat','启动HRender-最新版.bat',
                     '历史启动入口/07-V2-彩噪与细节修复.bat',
                     'tests/hrender/run_color_visibility_v2.py','tools/quality/summarize_color_visibility_v2.py']:
            z.write(ROOT/name,name)
    for name in ['summary.json','performance-summary.csv','source-after.json','before.json',
                 'environment-observation.json','domain-regression.json','bounded-kernel-loop-parity.json']:
        shutil.copy2(out/name,delivery/name)
    images={'global-before.jpg':'baseline-global-main-crop.jpg','global-after.jpg':'rr3-global-main-crop.jpg',
            'combined-before.jpg':'baseline-combined-main.jpg','combined-after.jpg':'quality-combined-main.jpg',
            'blur-before.jpg':'v1-normal-rotate/preview.jpg','blur-after.jpg':'v2-detail-rotate/preview.jpg',
            'side-final.jpg':'domain-final-side/preview.jpg','side-material.png':'domain-final-side/material-visibility.png',
            'up-final.jpg':'domain-final-up/preview.jpg','rotate-final.jpg':'domain-final-rotate/preview.jpg',
            'up-global-before.jpg':'baseline-global-up-crop.jpg','up-global-after.jpg':'rr3-global-up-crop.jpg',
            'rejected-all-scale-up.jpg':'r1-all-final-up/preview.jpg'}
    for name,source in images.items():shutil.copy2(out/source,delivery/name)
    g=s['quality']['rr3'];q=s['quality']['combined'];budget=s['quality']['equal-budget']
    p=lambda x:f'{x*100:.2f}%'
    rows=['| 姿态 | 正常V1 GPU P50 | 仅细节修正 GPU P50 | 质量候选 GPU P50 | V1窗口FPS | 新版窗口FPS / P95 |',
          '| --- | ---: | ---: | ---: | ---: | ---: |']
    names={'main':'正面前后移动','up':'仰视移动','rotate':'旋转固定姿态移动'}
    for pose,title in names.items():
        a=s['gpu'][pose];w=s['window'][pose]
        rows.append(f"| {title} | {a['v1']['p50']:.3f} ms | {a['detail']['p50']:.3f} ms | {a['quality']['p50']:.3f} ms | {w['v1']['meanFps']:.2f} | {w['quality']['meanFps']:.2f} / {w['quality']['p95']:.3f} ms |")
    ci=g['pairedSeedJackknife95ReductionInterval']
    failed=[names[k] for k,v in s['window'].items() if v['quality']['p95']>16.667]
    diag=s['contracts']['photonDiagnostics']['categories'];family=diag['indirectWithSpecularAfterDiffuse'];indirect=diag['indirectIncoming']
    ratio=family['maxPacketChannelFlux']/diag['causticIncoming']['maxPacketChannelFlux']
    up=s['quality']['upGlobal'];bc=s['quality']['budget-caustic'];bm=s['quality']['budget-combined']
    text=f'''# SSPM V2：遮挡、世界图细节与Global彩噪

2026-10-31。工作分支 `main`，基于 `4554d24d5b18e1285d10b4f161b0ba0e2f032113` 的现有未提交V1继续实施。旧项目、旧入口、v6/C2/V1对照保留；本阶段没有提交或推送。

已恢复不透明墙背面的遮挡，并修正旋转视角世界图窄核过宽导致的模糊。新质量入口使用已有的延后随机终止策略；在相同260万光子下，主墙Global颜色方向方差下降 **{p(g['colorVarianceReduction'])}**，合成单帧nRMSE下降 **{p(-q['singleFrameNrmseRelativeChange'])}**。这不是全图的感知改善比例，也不意味着已达到离线质量。

保持1920×1080、10跳、论文BSDF与固定曝光；每帧生成真实光子。VR、NRD、RGB图像降噪、参考film平均和跨帧光照历史均关闭。独立种子均值仅在CPU用于评价，不反馈渲染。

## 对照与启动

- `历史启动入口/07-V2-彩噪与细节修复.bat`：260万，10跳，`surfaceBoundary=4`，`rouletteMode=3`，稳定序列2，平滑Global核，统计关闭。保留前两次有效漫反射继续，到第三次才应用Max RGB随机终止；BSDF失败/miss等仍正常终止。
- `历史启动入口/06-V1-视角覆盖修复.bat`：正常不透明遮挡的V1估计器对照，`surfaceBoundary=3`、RR1。历史冻结V1曾默认剖视，此处已撤掉；显式 `-CutawayCamera` 仅供诊断。不能把旧剖视FPS直接拿来相减。
- `surfaceBoundary=5`：全分量一起匹配带宽的失败研究原型，不作为启动预设；方向分层3同样保持关闭。

新入口为独立候选，不替换通用Balanced默认。质量提高需要更多追踪工作；具体帧率以以下窗口实测为准。

## 三项修正

1. **墙背面遮挡。** 撤去启动脚本默认的cutaway参数。相机和接收深度保留不透明背面真实命中，光子仍看到完整遮挡。侧视材质图确认红墙背面挡住内部；最终光照中未受外部光照的背面呈黑，不将其补亮或算作缺失。
2. **世界图窄核尺度。** 原512格世界图与针孔屏幕图使用相同格数，却覆盖不同表面范围。`BoundaryDensity.cs.slang` 根据局部平面投影雅可比换算直接/焦散支持，并对世界单元覆盖积分，通量和几何面积使用相同的正权重。保留实例、法线、平面、真实三角形与面积约束，不按本帧RGB/光子数选带宽。度量只匹配局部对角尺度，受单格与halo限制；不是精确的折射相机像素足迹。
3. **Global密度成本。** 间接Global保留V1带宽，世界块改为共享内存横向/纵向两次卷积。完整indirect-only HDR对原二维相对L2为 `{s['loopParity']['relativeL2']:.3e}`。随后把屏内/世界域编译为专用程序，屏内不携带额外世界卷积共享数组；没有增加工作buffer。三姿态的局部HDR与拆分前相对L2均低于3e-9，整图valid/status/instance完全一致。

Global与Caustic的尺度分开：全分量都缩窄会在仰视暴露512格的粗颜色单元，该原型已拒绝并留存。新窄核仍有分辨率限制，不能宣称极端仰视完全没有颗粒。

## 固定单帧质量

8个种子为1337、2112、4099、7301、104729、65537、8191、12289。主墙区域预先固定为 `[750,450,1250,700]`；两组相同带宽、曝光和预算。颜色方向统计从RGB偏差中去除沿像素八种子均值方向的纯幅度变化，再除以均值图能量；不是感知Delta E或真值色差。均值方向由同8样本估计，只用于匹配有限样本比较。

| 主墙指标 | RR1对照 | RR3质量候选 |
| --- | ---: | ---: |
| Global颜色方向RMS | {p(g['colorDirectionRmsBefore'])} | {p(g['colorDirectionRmsAfter'])} |
| Global单帧nRMSE，8种子平均 | {g['singleFrameNrmseBefore']:.5f} | {g['singleFrameNrmseAfter']:.5f} |
| 合成单帧nRMSE，8种子平均 | {q['singleFrameNrmseBefore']:.5f} | {q['singleFrameNrmseAfter']:.5f} |
| Caustic八组ROI差异 | 参考 | 逐值相同 |

Global彩噪方差下降的配对删一种子jackknife近似95%区间为 **{p(ci[0])} - {p(ci[1])}**，仅8个独立种子，不能扩展为跨场景置信度。主墙RGB均值变化最大约 {p(max(abs(x) for x in g['wallMeanRgbRelativeChange']))}。

nRMSE沿用冻结V1的高光子/更深路径SSPM CPU参考，继承同一估计器和论文采样约定，不是无偏物理真值。当前正面与冻结图的主墙相对L2约6.33e-10；最终代码对已保存质量ROI的回归误差为 `{s['contracts']['mainQualityRoiRegression']:.3e}`。10跳相对更深路径的原有截断误差没有用曝光补偿。

本场景主墙Caustic颜色方向方差约3.65e-16，主要是亮度噪声。不能仅凭它推断所有Caustic材质都没有彩噪。

仰视区域 `[1390,640,1660,900]`，相同V2核宽与预算下，Global彩噪方差下降 **{p(up['colorVarianceReduction'])}**，颜色方向RMS从 {p(up['colorDirectionRmsBefore'])} 降到 {p(up['colorDirectionRmsAfter'])}。仍有明显残余；该区域没有独立真值，不据此判断绝对误差。

## 路径诊断

独立诊断中，D后再经过S的后续Global事件为 {family['events']:,} / {indirect['events']:,}，约 {p(family['events']/indirect['events'])}。该族最大包通量约为未着色Caustic前缀包的 {ratio:.2f} 倍。RGB二阶矩和最大权重已保存。

这类路径仍属Global，因为现有 `wasSpecular` 只表示光源侧镜面前缀；有色焦散外观不等于Caustic开关中的同名分量。这是分类事实，不是已证明的分类错误。统计覆盖全场事件，不能把事件占比/二阶矩直接当成主墙像素噪声贡献率，也尚未证明高权重的唯一成因。后续应核查这些路径的BSDF/PDF和继续权重，再设计低成本覆盖。

## 正式GPU与窗口

{chr(10).join(rows)}

GPU每轮192帧、舍48、144个样本，表中为三轮P50中位数；逐轮P50和P95保存在JSON/CSV。窗口各960帧、舍启动48帧，不录制、不启用同步GPU分析。三组固定姿态均做相同z方向平移；8秒旋转演示是另一次记录。GPU时间与窗口FPS分别测量，不用1000/GPU时间代替实际FPS。

期间检测到Chrome视频解码/3D活动，没有关闭用户应用。记录在 `environment-observation.json`；数据对应该桌面负载，轮间小差异不代表稳定加速，也不按采样占用率对时间做修正。

60FPS尾帧目标：{('未通过：'+ '、'.join(failed)+' 的质量候选P95超过16.667ms。') if failed else '本轮三条窗口轨迹均通过，不能扩大到任意场景。'} 可选GPU工作buffer载荷两组均为117,508,772字节（约112.1MiB）；不含所有驱动/程序分配和全应用VRAM。诊断额外327,680字节仅在诊断运行启用，正式计时关闭。

## 预算和拒绝项

220万/RR3主墙Global彩噪方差下降 {p(budget['colorVarianceReduction'])}，GPU P50相对260万/RR1为 {s['gpu']['main']['budget']['p50']/s['gpu']['main']['v1']['p50']*100-100:+.2f}%。早期目录名equal-budget是预选名称，是否近似等耗时以最终实测为准。焦散/合成代价独立统计，新质量入口保持260万以保留焦散预算。

该220万组的Caustic RGB方差增加 {p(-bc['rgbVarianceReduction'])}，Caustic单帧nRMSE增加 {p(bc['singleFrameNrmseRelativeChange'])}，合成nRMSE增加 {p(bm['singleFrameNrmseRelativeChange'])}。虽然接近相同GPU耗时，整幅画质保护条件没有通过，因此不把31%的Global彩噪收益当作可默认替换的结论。

有界前两次漫反射方向分层只改善约1%，初筛增加约1.4ms，没有选入。RGB L2不如延后终止；没有把已有RR1/2/4开关称为本轮新发明。首次混合屏内/世界程序的计时与源码保留在 `pre-domain-r2`，不能与最终r3数据混用。

## 正确性、限制与交付

- 三个固定姿态未表示终点均0，最终容量溢出/平面槽冲突均0。侧视未受照的墙背面约309,722个零RGB像素是正常遮挡；仰视本轮代表帧有表示但全零像素为0，不推广成所有种子/运动帧都无黑点。
- 旋转姿态灯光减半相对L2 `{s['contracts']['lightHalfRelativeL2']:.3e}`；水面变形冷热启动相对L2 `{s['contracts']['waterWarmColdRelativeL2']:.3e}`，实际画面响应幅度约 {p(s['contracts']['waterChangeMagnitude'])}；背光薄片漏光0；6帧生命周期最终317×191通过。
- 仍有极端仰视的粗采样颗粒、局部带宽近似和未达标的尾帧；尚未达到离线光追整体质量。下一阶段优先研究有色Global高权重路径和局部世界接收/沉积的效率，不先加NRD、图像降噪或光照历史。
- 外部档案：`{out.as_posix()}`。原始ROI、计时、参数、源码快照、失败原型、最终图和8秒视频保留；过程HDR逐批删除，不保存整段原始视频帧。
- [便携验收小包](../delivery/sspm-color-visibility-v2/README.md)与手机PDF：`output/pdf/SSPM-ViewQuality-V2-Mobile.pdf`。完整源码/运行入口和小型记录留在本项目，原V1档案未改动。

## 复现入口

`tests/hrender/run_color_visibility_v2.py` 管理视角、分量、独立种子、契约、三轮GPU与窗口计时；`tools/quality/summarize_color_visibility_v2.py` 汇总CPU统计。命令参数和实际报告均存各case，正式计时不捕获图像。

关键实现：`tools/run-sspm-game.ps1`、`Source/HRender/Passes/SSPM.cpp` 的 `createPrograms()/estimateBoundaryDensity()`、`BoundaryDensity.cs.slang`、`Generate.rt.slang` 的诊断与可选方向分层。默认质量候选仍使用原方向采样。源文件/可执行文件身份见source-after.json。
'''
    (ROOT/'docs/optimization/SSPM-Color-Visibility-V2-Results.md').write_text(text,encoding='utf-8')
    (delivery/'README.md').write_text(f'''# SSPM V2 验收小包

固定1920×1080、260万光子、10跳，NRD/图像降噪/光照历史/VR关闭。正常不透明遮挡，两次有效漫反射继续，世界图窄核尺度修正与Global等价可分离计算。

结果、限制和复现方法见 [阶段报告](../../optimization/SSPM-Color-Visibility-V2-Results.md)。本小包包含最终截图、汇总、逐轮性能CSV和源码身份；原始八种子ROI、逐帧日志、失败对照与视频在 `{out.as_posix()}`。不重复复制大数组和视频。

主墙Global彩噪方差下降 {p(g['colorVarianceReduction'])}；合成nRMSE下降 {p(-q['singleFrameNrmseRelativeChange'])}。这是指定ROI的匹配比较；世界图颗粒与尾帧限制仍须验收。没有提交或推送本阶段修改。
''',encoding='utf-8')
    save(delivery/'images.json',{name:{'source':source,'sha256':sha(delivery/name)} for name,source in images.items()})
    print(f'Archive {storage(out)/2**20:.2f} MiB; portable package {sum(p.stat().st_size for p in delivery.rglob("*") if p.is_file())/2**20:.2f} MiB')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    main(p.parse_args().archive.resolve())
