"""H 核合并实验的最终记录：保存否定结果，不能将其包装成加速验收。"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, Flowable


ROOT = Path(__file__).resolve().parents[2]
BASE = Path('E:/HRenderResults/SSPM-Kernel-Aggregation-H-20261106')
OUT = ROOT / 'docs/delivery/sspm-kernel-aggregation-h'
RUNTIME = ROOT / 'build/windows-vs2022/bin/Release'
POSES = {'front': '正面', 'nearbox': '近景方块', 'floor': '近景地面'}
read = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    quality = read(BASE / 'refined-pilot/parity.json')
    timing = read(BASE / 'refined-cost/timing.json')
    contracts = read(BASE / 'contracts/contracts.json')
    assert contracts['lifecycleCompleted']
    assert all(v['newZeroPixels'] == 0 and v['relativeL2'] < .0012 for v in quality.values())
    assert contracts['overflow']['aggregation']['overflowFallback']
    assert contracts['colored']['aggregation']['visitedTiles'] == 0
    poses, counts, inventory = {}, {}, {}
    for name in POSES:
        pair = [read(BASE / f'refined-pilot/{mode}-{name}/result.json') for mode in ['G', 'H']]
        for r in pair:
            assert r['success'] and (r['width'], r['height']) == (1920, 1080)
            assert r['photonCount'] == 2600000 and r['photonMaxBounces'] == 24
            assert not r['denoise'] and not r['vrEnabled'] and not r['referenceFilmMean']['enabled']
            assert not r['photonNoiseReduction']['imageDenoising'] and not r['photonNoiseReduction']['radianceHistory']
            assert r['surfaceBoundary']['beamRecordsOverflow'] == 0
        assert pair[0]['camera'] == pair[1]['camera']
        poses[name] = pair[0]['camera']
        counts[name] = pair[1]['surfaceBoundary']['kernelAggregation']
        counts[name]['interiorFractionOfVisitedTiles'] = counts[name]['interiorTiles'] / counts[name]['visitedTiles']
        r = read(BASE / f'inventory/G-inventory-{name}/result.json')
        inventory[name] = {k: v for k, v in r['surfaceBoundary'].items()
                           if k.startswith(('beamRecords', 'projected', 'nearPlane'))}
        for mode in ['G', 'H']:
            source = BASE / f'refined-pilot/{mode}-{name}.jpg'
            with PILImage.open(source) as image:
                assert image.size == (1920, 1080)
            shutil.copy2(source, OUT / source.name)
    source_hashes = {}
    for relative in ['Source/HRender/App/HRenderApp.cpp', 'Source/HRender/App/HRenderApp.h',
                     'Source/HRender/Passes/SSPM.cpp', 'Source/HRender/Passes/SSPM.h',
                     'Source/HRender/Shaders/SSPM/CausticBeamSplat.slang',
                     'Source/HRender/Shaders/SSPM/BeamAggregation.slangh',
                     'tests/hrender/run_beam_aggregation_h.py', 'tools/quality/build_beam_aggregation_h_report.py',
                     '启动HRender-最新版.bat', 'tools/run-sspm-game.ps1']:
        source_hashes[relative] = sha(ROOT / relative)
    for path in (ROOT / 'Source/HRender/Shaders').rglob('*'):
        if path.is_file():
            deployed = RUNTIME / 'shaders/HRender/Shaders' / path.relative_to(ROOT / 'Source/HRender/Shaders')
            assert sha(path) == sha(deployed), path
    result = {
        'stage': 'H experimental 4x4 interior quadratic-kernel aggregation',
        'verdict': 'Quality parity passed in sampled views; performance target failed; default remains G.',
        'adapter': pair[0]['adapter'],
        'configuration': {'resolution': [1920, 1080], 'emittedPaths': 2600000, 'maxSegments': 24,
                          'seed': 1337, 'NRD': False, 'imageDenoising': False,
                          'lightingHistory': False, 'filmAccumulation': False, 'VR': False},
        'qualityParityAgainstG': quality, 'cameras': poses, 'aggregationCounts': counts,
        'inventory': inventory, 'primaryGpuTiming': timing,
        'timingScope': 'One G-then-H run per pose; 48 frames, first 12 excluded; arithmetic mean of 36 GPU samples. Nested beam substages are already inside densityMs. Not window FPS.',
        'excludedReverseOrderTiming': read(BASE / 'reverse-cost/timing.json'),
        'excludedReverseOrderReason': 'DeltaForceClient-Win64-Shipping.exe started 2026-11-06 22:10:38 +08:00; reverse run ended 22:21:26. Primary run ended 21:58:11 before this game process. Excluded reverse run is not an independent performance acceptance.',
        'contracts': contracts, 'defaultLauncherChanged': False, 'extraGpuPayloadBytes': 276729888,
        'limits': [
            'No new ground-truth render; this phase compares H with current G, retaining existing G bias.',
            'Motion check samples frames 1, 9 and 17 of one 17-frame translate-and-turn path; no complete flicker or long-video acceptance.',
            'Eligible subset is neutral-flux, safe-projection, planar primary geometry, fine/coarse transition footprints; remaining work follows G.',
            'Visited tile counts are recorded after early geometric and UV rejection, not all raster fragments or all scene work.',
            'Projected ellipse areas are unclipped geometric proxies; near-plane singularities make them unsuitable as actual GPU workload.',
            'Quality parity uses one fixed seed, not arbitrary-scene mathematical or perceptual equivalence.',
            'Resource bytes exclude driver alignment, allocator overhead and shader caches.'
        ],
        'gitHead': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'workingTreeChangesIncluded': True, 'runtimeExecutableSHA256': sha(RUNTIME / 'HRenderNew.exe'),
        'sourceSHA256': source_hashes, 'allDeployedShaderHashesMatch': True,
        'evidenceRoot': BASE.as_posix(),
    }
    (OUT / 'measurements.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return result


INK = colors.HexColor('#193c44')
TEAL = colors.HexColor('#087e82')
ORANGE = colors.HexColor('#b56a30')
PALE = colors.HexColor('#eaf3f4')


class WorkDiagram(Flowable):
    def __init__(self):
        super().__init__()
        self.width, self.height = 523, 116

    def draw(self):
        c = self.canv
        boxes = [(0, 66, 158, '同一帧 G 光束', '保持光通量与世界核'),
                 (183, 66, 158, '检查 4 × 4 接收面块', '同物体、同平面、完整覆盖'),
                 (365, 66, 158, '内部：累加 6 个系数', '每个像素统一求值'),
                 (183, 6, 340, '边界：继续原来的逐像素精确积分', '本轮大部分候选落在这里，新增了大量绘制记录')]
        for x, y, w, a, b in boxes:
            c.setFillColor(PALE)
            c.roundRect(x, y, w, 46, 5, fill=1, stroke=0)
            c.setFillColor(INK)
            c.setFont('YaHeiBold', 9)
            c.drawString(x + 8, y + 28, a)
            c.setFont('YaHei', 8)
            c.drawString(x + 8, y + 12, b)
        c.setStrokeColor(TEAL)
        for x in [161, 344]:
            c.line(x, 88, x + 18, 88)
            c.line(x + 18, 88, x + 14, 91)
            c.line(x + 18, 88, x + 14, 85)
        c.line(261, 66, 261, 53)
        c.line(261, 53, 258, 57)
        c.line(261, 53, 264, 57)


class TimingBars(Flowable):
    def __init__(self, data):
        super().__init__()
        self.width, self.height, self.data = 523, 79, data

    def draw(self):
        c = self.canv
        for y, mode in [(49, 'G'), (17, 'H')]:
            c.setFillColor(INK)
            c.setFont('YaHeiBold', 10)
            c.drawString(0, y + 4, mode)
            r = self.data[f'{mode}-front']
            mask, fine = r['beam']['maskMs'], r['beam']['fineMs']
            parts = [(mask, '#b56a30'), (fine, '#087e82'), (r['densityMs']-mask-fine, '#9bb7ba')]
            x = 24
            for value, color in parts:
                c.setFillColor(colors.HexColor(color))
                w = value * 6.5
                c.rect(x, y, w, 19, fill=1, stroke=0)
                x += w
            c.setFillColor(INK)
            c.setFont('YaHei', 9)
            c.drawString(x + 6, y + 4, f"{r['densityMs']:.2f} ms")


def document(data):
    pdfmetrics.registerFont(TTFont('YaHei', 'C:/Windows/Fonts/msyh.ttc'))
    pdfmetrics.registerFont(TTFont('YaHeiBold', 'C:/Windows/Fonts/msyhbd.ttc'))
    pdfmetrics.registerFontFamily('YaHei', normal='YaHei', bold='YaHeiBold')
    styles = {
        'title': ParagraphStyle('title', fontName='YaHeiBold', fontSize=22, leading=31, textColor=INK, spaceAfter=10),
        'h': ParagraphStyle('h', fontName='YaHeiBold', fontSize=13, leading=20, textColor=TEAL, spaceBefore=6, spaceAfter=6),
        'body': ParagraphStyle('body', fontName='YaHei', fontSize=10, leading=16, textColor=INK, spaceAfter=8, wordWrap='CJK'),
        'small': ParagraphStyle('small', fontName='YaHei', fontSize=8.4, leading=13, textColor=INK, spaceAfter=6, wordWrap='CJK'),
        'cell': ParagraphStyle('cell', fontName='YaHei', fontSize=9, leading=14, textColor=INK, wordWrap='CJK'),
    }
    story = []
    def p(text, style='body'):
        story.append(Paragraph(text, styles[style]))
    def table(rows, widths):
        cells = [[Paragraph(str(v), styles['cell']) for v in row] for row in rows]
        t = Table(cells, colWidths=widths, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), PALE),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f6f8f8')]),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 7),
            ('RIGHTPADDING', (0, 0), (-1, -1), 7), ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
        story.extend([t, Spacer(1, 7)])
    def photo(name, width=523):
        story.append(Image(str(OUT / name), width=width, height=width * 1080 / 1920))
        story.append(Spacer(1, 6))

    p('SSPM H · 核合并实验', 'title')
    p('<b>结果：画面对齐通过，性能目标未达成。</b> 默认启动仍是 G。H 作为独立实验保留，没有新增日常启动入口。')
    p('1920 × 1080 / 260 万条新光路 / 24 段路径上限 / RTX 4070 Laptop GPU。NRD、图像降噪、光照历史与 VR 均关闭。', 'small')
    story.append(WorkDiagram())
    p('正面：密度估计阶段仍然更慢', 'h')
    story.append(TimingBars(data['primaryGpuTiming']))
    p('橙色：准备与分类；深青：精细绘制（H 含边界绘制和系数求值）；浅青：密度阶段其余工作。子阶段已经包含在总密度耗时中。', 'small')
    rows = [['固定机位', 'G 密度耗时', 'H 密度耗时', '变化']]
    for pose, label in POSES.items():
        g = data['primaryGpuTiming'][f'G-{pose}']['densityMs']
        h = data['primaryGpuTiming'][f'H-{pose}']['densityMs']
        rows.append([label, f'{g:.2f} ms', f'{h:.2f} ms', f'+{(h/g-1)*100:.1f}%'])
    table(rows, [163, 120, 120, 120])
    p('为什么合并没有获益', 'h')
    rows = [['机位', '完全内部比例', '新增边界记录']]
    for pose, label in POSES.items():
        r = data['aggregationCounts'][pose]
        rows.append([label, f"{100*r['interiorFractionOfVisitedTiles']:.1f}%", f"{r['boundaryTiles']/1e6:.2f} 百万"])
    table(rows, [163, 170, 190])
    p('内部比例仅指经过前置剔除后的候选光束-块对，不是全部光子或像素。细长光斑与严格表面边界使大多数候选仍需精确绘制；拆分记录的成本超过省下的核计算。H 额外占用约 263.9 MiB GPU 数据内存，G 不分配这部分资源。', 'small')
    p('计时为每组 48 帧、剔除前 12 帧后的 36 个 GPU 样本均值；一轮 G→H，不能换算为窗口 FPS。后续反向复测遇到游戏进程争用，未混入本表。', 'small')

    story.append(PageBreak())
    p('同一机位的实际单帧', 'title')
    p('同场景、同相机、同曝光、同种子。图片直接来自运行结果；此次只验证 H 是否保持 G 的画质，不是新的 ground truth 对齐。', 'small')
    p('G · 当前默认版本', 'h')
    photo('G-nearbox.jpg')
    p('H · 内部核合并实验', 'h')
    photo('H-nearbox.jpg')
    p(f"近景方块的线性 HDR 相对 L2 差异为 {100*data['qualityParityAgainstG']['nearbox']['relativeL2']:.5f}%，新增全黑像素为 0。现有 G 的残余颜色斑块与核偏差仍然存在。", 'small')

    story.append(PageBreak())
    p('回归证据与下一步', 'title')
    image_rows = []
    for pose, label in [('front', '正面'), ('floor', '近景地面')]:
        image_rows.append([Paragraph(f'G / {label}', styles['h']), Paragraph(f'H / {label}', styles['h'])])
        image_rows.append([Image(str(OUT/f'{mode}-{pose}.jpg'), width=255, height=255*1080/1920) for mode in ['G','H']])
    t = Table(image_rows, colWidths=[263, 260])
    t.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),5),
                          ('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
    story.extend([t, Spacer(1, 7)])
    rows = [['验证', '本轮结果与范围']]
    rows += [
        ['三机位单帧', '正面 L2 0.04288%；方块 0.00174%；地面 0.00048%；新增全黑像素均为 0。'],
        ['移动与停止', '17 帧平移+转头；检查第 1、9、17 帧与 G 的差异。最大 L2 0.00175%；不等于完整动态验收。'],
        ['仰视', 'L2 0.00294%；新增全黑像素 0。'],
        ['有色与溢出', '有色通量不进入 H；强制容量不足时完整回退 G。没有截断能量。'],
        ['资源生命周期', '场景加载与尺寸变化检查通过。Release 构建、运行时 shader 编译及部署文件哈希核对通过。']]
    table(rows, [102, 421])
    p('下一步应减少边界工作本身', 'h')
    p('保持长条光束为紧凑记录，研究按世界表面建立自适应层级：内部区域在较大块聚合，只有真正的核边缘和几何边缘细分。先统计“每条光束需要多少层级记录”和边界比例，再决定实现，避免再次把逐像素工作变成海量小图元。', 'small')
    p('这次没有把整个算法降为 O(光子数 + 像素数)。仍包含候选块遍历、边界精确积分和未改动的 G 绘制。无加速收益，因此不替换默认版本。', 'small')

    def footer(canvas, doc):
        canvas.setFillColor(INK)
        canvas.setFont('YaHei', 8)
        canvas.drawString(36, 22, 'HRenderNew / 2026-11-06 / 单帧核合并实验')
        canvas.drawRightString(A4[0]-36, 22, str(doc.page))
    SimpleDocTemplate(str(OUT/'SSPM-Kernel-Aggregation-H.pdf'), pagesize=A4,
                      rightMargin=36, leftMargin=36, topMargin=32, bottomMargin=35,
                      title='SSPM H 核合并实验', author='HRenderNew').build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == '__main__':
    data = collect()
    document(data)
    print(OUT / 'SSPM-Kernel-Aggregation-H.pdf')
