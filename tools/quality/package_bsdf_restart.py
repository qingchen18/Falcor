"""Package the measured BSDF restart, including failed controls, for mobile review."""
import json
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path('D:/Thesis/HRenderNew')
OUT = Path('C:/Users/qingc/Documents/Codex/outputs/SSPM-BSDF-Restart-20261025')
DATA = json.loads((OUT / 'analysis/metrics.json').read_text(encoding='utf-8'))
SUMMARY = DATA['summary']
assert all(r['seedCount'] == 3 and r['profileRepeatCount'] == 3 for r in SUMMARY.values())
assert len(DATA['historicalProfile']) == 12 and len(DATA['moving']) == 4
assert DATA['contracts']['parallelSlab']['passed'] and DATA['contracts']['totalInternalReflection']['passed']
LABELS = {'original': '原始双路径', 'native-single': '原生随机单路径',
          'legacy-single': '旧 BSDF 相机单路径', 'transmission-single': '加权透射单路径'}
ORDER = ['original', 'native-single', 'legacy-single', 'transmission-single']
pdfmetrics.registerFont(TTFont('Deng', 'C:/Windows/Fonts/Deng.ttf'))
pdfmetrics.registerFont(TTFont('DengBold', 'C:/Windows/Fonts/Dengb.ttf'))
styles = {
    'body': ParagraphStyle('body', fontName='Deng', fontSize=11, leading=16, spaceAfter=9, wordWrap='CJK', textColor=colors.HexColor('#243247')),
    'small': ParagraphStyle('small', fontName='Deng', fontSize=9, leading=13, spaceAfter=7, wordWrap='CJK', textColor=colors.HexColor('#526174')),
    'title': ParagraphStyle('title', fontName='DengBold', fontSize=22, leading=29, spaceAfter=15, wordWrap='CJK', textColor=colors.HexColor('#14263e')),
    'heading': ParagraphStyle('heading', fontName='DengBold', fontSize=14, leading=20, spaceAfter=10, wordWrap='CJK', textColor=colors.HexColor('#14263e')),
    'cell': ParagraphStyle('cell', fontName='Deng', fontSize=9, leading=13, wordWrap='CJK'),
}
story = []
WIDTH = 511


def para(text, style='body'):
    story.append(Paragraph(escape(str(text)).replace('\n', '<br/>'), styles[style]))


def table(rows, widths):
    data = [[Paragraph(escape(str(x)), styles['cell']) for x in row] for row in rows]
    t = Table(data, colWidths=widths, hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eaf0f6')),
                          ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                          ('TOPPADDING', (0, 0), (-1, -1), 7), ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
                          ('LINEBELOW', (0, 0), (-1, 0), .7, colors.HexColor('#acbdcf')),
                          ('LINEBELOW', (0, 1), (-1, -1), .3, colors.HexColor('#dbe3ec'))]))
    story.extend([t, Spacer(1, 11)])


def page(title):
    if story:
        story.append(PageBreak())
    para(title, 'title')


def grid(items, prefix):
    cells = []
    for i, (label, path) in enumerate(items):
        dest = OUT / 'analysis' / f'{prefix}-{i}.jpg'
        with PILImage.open(path) as im:
            im.crop((450, 26, 1470, 1046)).convert('RGB').save(dest, quality=92, subsampling=0)
        cells.append([Paragraph(escape(label), styles['cell']), Image(str(dest), width=248, height=248)])
    t = Table([[cells[0][0], cells[1][0]], [cells[0][1], cells[1][1]],
               [cells[2][0], cells[3][0]], [cells[2][1], cells[3][1]]], colWidths=[255.5, 255.5])
    t.setStyle(TableStyle([('LEFTPADDING', (0, 0), (-1, -1), 0), ('RIGHTPADDING', (0, 0), (-1, -1), 4),
                          ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
    story.append(t)
    story.append(Spacer(1, 8))


original, candidate = SUMMARY['original'], SUMMARY['transmission-single']
speed_gain = (1 - candidate['gpuP50'] / original['gpuP50']) * 100
page('SSPM 实时优化方案与首轮验证')
para('BSDF 优先路线 | 2026-10-25 | S0 基准与 S1 相机消融', 'small')
para('目标：在有限帧时间内改善单帧画质和运动稳定性。保持 1920×1080、完整房间取景，不做 VR，不使用 NRD、图像降噪或历史光照累积。')
para(f'本轮已实现四种相机策略。加权透射单路径将完整受光区域黑像素从 {original["blackPixels"]} 降至 {candidate["blackPixels"]}；GPU P50 相对原始双路径变化 {speed_gain:.1f}%（正值表示缩短）。它减少了相机侧黑点，尚未改善主要光子颗粒感。')
para('旧工程、v6、R20 和失败足迹实验保留。主程序默认仍是原始对照；新近似需显式选择，尚未认定为游戏画质通过。')
para('本轮完成同光子预算的相机消融与历史预设复现。同 GPU 时间、同质量后的速度排名尚未完成，因此不宣称新模式已经超过论文算法。', 'small')
para('后续底座回到论文的直接沉积与局部查询。当前 RT 大范围查询流程保留作参考；加权相机策略独立迁入旧流程后，再评估总成本。', 'small')
table([['阶段', '工作', '放行依据'],
       ['S0 已测量', '恢复论文算法移植版、v6 兼容相机与 RT 基准；每帧重追踪光子。', '明确相机与光子策略、预算、场景和滤波状态。'],
       ['S1 已实现', '只切换相机 BSDF，光子和查询保持一致；三种子、三次计时。', '区分黑点收益、能量偏差和真实总成本；保留失败控制。'],
       ['S2 下一阶段', '在论文直接沉积流程中接入相机策略；核对通量/权重接口与边缘。', '优于完整旧基线；阴影和全反射正确，不重复缩放亮度。'],
       ['S3 后续', '稳定采样索引并逐帧重追踪；提高有效光子比例。', '同预算和同时间均有质量收益，无新条纹或亮度漂移。'],
       ['S4 后续', '从胜出基线优化沉积、查询、无效工作和存储。', '同质量总耗时下降，包含预处理与回退。'],
       ['S5 后续', '镜头、水面、遮挡物、灯光和复杂材质动态验收。', '完整帧目标 16.67 ms；SSPM 专项争取 4-6 ms。']], [65, 238, 208])
para('60 FPS 与专项预算均为目标。当前结果不满足完整游戏验收，不把平均误差或一次测试通过当作最终成功。', 'small')

page('对照身份与相机近似')
para('论文的核心取舍是限制每像素路径数并固定材质散射类型。本轮先验证这一思路，不再把增加分支与足迹复杂度视为默认方向。')
table([['模式', '本轮行为'],
       ['论文算法移植版', 'Falcor 9 的 sspm + sampling-mode 1；相机和光子均用旧策略，保留旧光子求和及研究归一化。不是原 Falcor 5.2 二进制。'],
       ['v6 兼容相机', '只有相机使用旧选择；光子保持原生采样。不能作为完整论文 BSDF 版本。'],
       ['原始双路径', '首个理想透明界面分开计算反射、透射，后续界面随机采样；保持现有对照。'],
       ['原生随机单路径', '控制路径数变化的成本；仍按概率随机选择散射。'],
       ['旧 BSDF 相机单路径', '相机接入旧固定选择与旧权重，光子及新合成不变。用来发现接口和能量约定差异。'],
       ['加权透射单路径', '纯 Standard 非薄面理想透明介质固定透射；保留 (1-F) × transmission × eta²。全反射仍反射，其他材质原生处理。']], [110, 401])
para('加权透射有意省略非全反射情况下的相机反射贡献，是受限的材质近似。它不等价于完整 BSDF；粗糙透明材质、复杂分层材质尚未获得同样保证。')
para('单路径按完整权重输出，并清空第二终点；没有乘额外亮度、重抽直到亮或对最终图像补洞。当前仍保留双层资源布局，以便隔离策略变化，尚未完成显存优化。')
para('历史场景与物理校准场景分别测量。质量数值使用校准场景的独立高采样 PBRT 参考，参考收敛仍属暂定；旧场景图片不套用该参考进行排名。')
para('后续同时比较相同光子预算、相同 GPU 时间与达到相同质量后的速度。固定曝光，不事后拟合亮度；焦散线宽、峰值、黑点、闪烁和漏光均独立验收。')

page('相机策略的单帧画面')
para('校准场景，种子 1337，每帧 20 万主光子。以下裁出房间区域并轻度压缩用于 PDF 排版；原始输出均为 1920×1080，HDR 与全帧 PNG 已保存。', 'small')
grid([(LABELS[k], OUT / f'quality/{k}-s1337/desktop-preview.png') for k in ORDER], 'pdf-camera')
para('旧 BSDF 一栏只是相机消融。其明显变亮不能算质量提升，也不能代表完整论文移植版。加权透射减少内部黑点，但焦散颗粒与低预算估计噪声仍然明显。', 'small')

page('论文路线与现有版本的原始对照')
para('历史场景，同一分辨率、镜头和曝光，无 NRD、无额外双边滤波，每帧重新追踪。预算标在图中，未将不同预算或不同算法的图像宣称为等价质量。', 'small')
grid([('论文算法移植版 / 20 万', OUT / 'historical/thesis-port-200000/desktop-preview.png'),
      ('论文算法移植版 / 300 万', OUT / 'historical/thesis-port-3000000/desktop-preview.png'),
      ('v6 兼容相机 / 300 万', OUT / 'historical/v6-legacy-3000000/desktop-preview.png'),
      ('RT 加权透射 / 20 万', OUT / 'historical/transmission-single-200000/desktop-preview.png')], 'pdf-history')
para('论文最终展示包含滤波条件；这里保存的是关闭降噪后的本帧输出。原 Falcor 5.2 程序未在本轮重建成 1080p 进行计时，因此下面的速度属于 Falcor 9 移植与实验版本。', 'small')

page('质量与性能实测')
para('RTX 4070 Laptop GPU；原生 1920×1080。RT 表使用校准场景、20 万光子；GPU 为三次交错运行分位数的中位值，256 帧中排除前 32 帧。', 'small')
rows = [['模式', '房间误差', '焦散墙误差', 'GPU P50 / P95 ms', '移动 FPS']]
for mode in ORDER:
    r = SUMMARY[mode]
    rows.append([LABELS[mode], f'{r["roomNrmse"]:.4f}', f'{r["wallNrmse"]:.4f}',
                 f'{r["gpuP50"]:.2f} / {r["gpuP95"]:.2f}', f'{r["movingFps"]:.2f}'])
table(rows, [132, 72, 77, 137, 93])
para('GPU 计时范围为渲染管线，采用同步读回；移动 FPS 来自另跑的不计时、不截图、无窗口呈现的基准。它不是游戏完整帧预算认证，不能用编码帧率替代。', 'small')
rows = [['模式', '相机 ms', '生成 ms', '查询 ms', '合成 ms']]
for mode in ['original', 'transmission-single']:
    runs = [x for x in DATA['profile'] if x['mode'] == mode]
    rows.append([LABELS[mode]] + [f'{median(x["stageMedians"][key] for x in runs):.2f}'
                                 for key in ['cameraMs', 'generationMs', 'gatherMs', 'composeMs']])
table(rows, [175, 84, 84, 84, 84])
para('历史场景持续移动的管线计时', 'heading')
rows = [['版本与预算', 'GPU P50 ms', 'GPU P95 ms']]
for mode, photons in [('thesis-port', 200000), ('thesis-port', 3000000), ('v6-legacy', 3000000), ('transmission-single', 200000)]:
    runs = [r for r in DATA['historicalProfile'] if r['mode'] == mode and r['photons'] == photons]
    assert len(runs) == 3
    label = {'thesis-port': '论文移植', 'v6-legacy': 'v6 兼容相机', 'transmission-single': 'RT 加权透射'}[mode]
    rows.append([f'{label} / {photons//10000} 万', f'{median(r["gpuP50"] for r in runs):.2f}', f'{median(r["gpuP95"] for r in runs):.2f}'])
table(rows, [257, 127, 127])
para('历史表每次 128 帧、排除前 32 帧，镜头每帧移动 0.001；三次交错重复。材质、预算和估计器不同，只能结合上一页画质解读，不能跨表作同质量排名。所有计时均包含本帧光子生成。', 'small')

page('黑点定位与验证边界')
rows = [['模式', '完整受光区域黑点（三种子）', '内部区域黑点（三种子）']]
for mode in ORDER:
    r = SUMMARY[mode]
    rows.append([LABELS[mode], ' / '.join(map(str, r['blackPixels'])), ' / '.join(map(str, r['innerBlackPixels']))])
table(rows, [149, 185, 177])
para('完整统计沿用固定 room ROI 与参考亮度 ≥0.05 条件。内部统计另排除 10 像素外轮廓边带，是首种子之后增加的定位诊断；没有用它替换完整区域验收。参考尚未完全收敛，轮廓采样差异不能全部定性为算法错误。')
para('加权透射在三个种子内部剩余 0 / 0 / 1 个全黑像素；整幅受光区域仍有约 600 个。黑点问题没有宣称全面解决，移动画面与剩余路径还需继续检查。')
para('动态复查：视频约 4 秒处，墙面和方块出现明显三角形亮度接缝，三种相机模式均存在。根因尚未确定；下一阶段优先核对相邻三角形过滤、核边界归一化及接收点/法线数据。该缺陷同样阻止画质验收通过。')
table([['检查', '结果与范围'],
       ['原始模式回归', f'对冻结 RT1 最大绝对差 {DATA["contracts"]["originalMaxAbsVsFrozenRT1"]:.2e}。'],
       ['单路径权重', '四种模式在不透明 Lambert 平面数值一致；未丢失一半贡献。'],
       ['玻璃平板', f'与所保留两次透射解析值最大差 {DATA["contracts"]["parallelSlab"]["maxAbsVsDirectTransmission"]:.2e}；相对含全部内部反射的完整解均值差 {DATA["contracts"]["parallelSlab"]["meanRelativeErrorVsFullReflectionSeries"]:.3%}。'],
       ['全反射', '相机在介质内的测试中央区域保持零辐射；不会强制透射到外部发光体。'],
       ['本帧与光子对照', '每帧光子重新追踪；相同种子各相机策略的发射、存储、命中及主射线段计数一致。']], [104, 407])
para('下一步以论文的直接沉积流程建立增量分支，接入独立相机策略并核对旧通量与新权重接口；随后研究稳定采样、表面隔离与归一化。大范围世界空间查询不继续作为默认主线。只减少相机黑点尚不足以改善光子颗粒。')
para('8 秒视频采用真实完成帧和时间戳；保留停帧，没有插帧或加速。录屏包含读回与磁盘开销，性能以独立未录制运行判断。', 'small')
para('源码入口：tools/run-sspm-bsdf-comparison.ps1；详细方案：docs/review/SSPM-BSDF-First-Optimization-Plan.md。原始数据与复现参数位于 SSPM-BSDF-Restart-20261025 输出目录。论文依据：Real-time Caustics Rendering for VR Headsets，3.2.3 节；其材质固定散射思路与现有代码阈值策略分开验证。', 'small')


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('Deng', 8)
    canvas.setFillColor(colors.HexColor('#65758a'))
    canvas.drawString(42, 23, 'SSPM | 1920×1080 | 无 NRD，无历史累积 | 2026-10-25')
    canvas.drawRightString(553, 23, str(doc.page))
    canvas.restoreState()


pdf = ROOT / 'output/pdf/SSPM-BSDF-Optimization-Plan-and-First-Review.pdf'
pdf.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(pdf), pagesize=(595, 842), rightMargin=42, leftMargin=42,
                        topMargin=38, bottomMargin=39, title='SSPM 实时优化方案与首轮验证', author='HRenderNew')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
lines = ['# SSPM BSDF 优先路线首轮结果', '', '日期：2026-10-25。S0 与 S1 首轮测量完成；没有宣称游戏画质验收通过。', '',
         '[优化方案](../review/SSPM-BSDF-First-Optimization-Plan.md)。1920×1080，无 NRD、图像降噪或历史累积。', '',
         '| 相机策略 | 房间 nRMSE | 焦散墙 nRMSE | GPU P50 ms | GPU P95 ms | 无录屏移动 FPS |',
         '| --- | --- | --- | --- | --- | --- |']
for mode in ORDER:
    r = SUMMARY[mode]
    lines.append(f'| {LABELS[mode]} | {r["roomNrmse"]:.4f} | {r["wallNrmse"]:.4f} | {r["gpuP50"]:.2f} | {r["gpuP95"]:.2f} | {r["movingFps"]:.2f} |')
lines += ['', '历史场景持续移动，三次交错运行，每帧重新追踪光子；GPU 计时范围为渲染管线：', '',
          '| 版本 | 每帧主光子 | GPU P50 ms | GPU P95 ms |', '| --- | --- | --- | --- |']
for mode, photons in [('thesis-port', 200000), ('thesis-port', 3000000), ('v6-legacy', 3000000), ('transmission-single', 200000)]:
    runs = [r for r in DATA['historicalProfile'] if r['mode'] == mode and r['photons'] == photons]
    label = {'thesis-port': '论文算法 Falcor 9 移植', 'v6-legacy': 'v6 兼容相机', 'transmission-single': 'RT 加权透射'}[mode]
    lines.append(f'| {label} | {photons} | {median(r["gpuP50"] for r in runs):.2f} | {median(r["gpuP95"] for r in runs):.2f} |')
lines += ['', '第一张表使用校准场景、20 万光子，三种子质量与三次交错 GPU 计时；第二张表使用历史场景，不套用校准场景参考进行质量排名。同步计时范围为管线；移动 FPS 来自无截图、无 profiling 的独立 headless 运行。', '',
          f'加权透射完整 ROI 黑点：{candidate["blackPixels"]}；内部诊断 ROI：{candidate["innerBlackPixels"]}。完整 ROI 始终保留，内部边带排除只用于定位。', '',
          '新模式省略非全反射情况下的相机反射贡献，限制为纯 Standard 非薄面理想透明介质；其他材质仍为原生采样。未改善主要光子颗粒，未达到 60 FPS 游戏目标。', '',
          '视频约 4 秒处，三种相机模式都出现墙面和方块的三角形亮度接缝。根因未确定；后续核对相邻三角形过滤、核边界归一化和接收点/法线数据。该动态缺陷单列，不以静态黑点改善放行。', '',
          '本轮为同光子预算相机消融与历史预设复现；同 GPU 时间和同质量速度排名尚未完成，不能据此宣称超过论文算法。', '',
          '后续以论文直接沉积和局部查询作为底座。当前 RT 查询框架保留参考；加权相机策略独立迁入旧流程，再核对通量、权重与总耗时。', '',
          '原 Falcor 5.2 程序未在本轮以 1080p 重建计时。论文路线对照使用保留研究策略的 Falcor 9 移植版；v6 兼容开关只影响相机。旧版、R20 和 RT2 原型均保留。', '',
          '[PDF 方案与实测](../../output/pdf/SSPM-BSDF-Optimization-Plan-and-First-Review.pdf)。', '',
          f'[8 秒相机消融视频]({OUT.as_posix()}/SSPM-BSDF-Comparison-8s.mp4)。中间仅改变相机 BSDF，不代表完整论文算法；录制帧率包含读回与磁盘开销。', '',
          f'完整证据：`{OUT.as_posix()}`。']
(ROOT / 'docs/optimization/SSPM-BSDF-First-Review.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps({'pdf': str(pdf), 'bytes': pdf.stat().st_size, 'pipelineReductionPercent': speed_gain}, ensure_ascii=False))
