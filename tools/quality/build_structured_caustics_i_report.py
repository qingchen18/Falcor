"""I 源域面片原型：记录收益、画质退步和未通过的运动验收。"""
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, Flowable,
)


ROOT = Path(__file__).resolve().parents[2]
BASE = Path('E:/HRenderResults/SSPM-Structured-I-20261106')
OUT = ROOT / 'docs/delivery/sspm-structured-caustics-i'
RUNTIME = ROOT / 'build/windows-vs2022/bin/Release'
REFERENCE = Path('E:/HRenderResults/SSPM-Box-GT-20261104/gpu-65536-unlimited')
POSES = {'front': '盒外正面', 'nearbox': '近景方块', 'floor': '近景地面'}
REGIONS = {'front': '方块正面', 'side': '方块侧面', 'wall': '墙面', 'floor': '地面'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    quality = read(BASE / 'continuous/pilot.json')
    timing = read(BASE / 'continuous-performance/timing.json')
    contracts = read(BASE / 'contracts/contracts.json')
    motion = read(BASE / 'motion/motion.json')
    reference = read(REFERENCE / 'execution.json')
    assert reference['completedSpp'] == 65536 and reference['maxDepth'] == -1
    assert contracts['lifecycleCompleted'] and contracts['rough']['mesh']['acceptedCells'] == 0
    assert contracts['globalOnlyMaxAbs'] < 1e-5
    cameras, summary, commands = {}, {}, {}
    for pose in POSES:
        pair = []
        summary[pose] = {}
        for mode in ['G', 'I1024']:
            label = f'{mode}-{pose}'
            r = read(BASE / f'continuous/{label}/result.json')
            assert r['success'] and (r['width'], r['height']) == (1920, 1080)
            assert r['photonCount'] == 2600000 and r['photonMaxBounces'] == 24
            assert not r['denoise'] and not r['vrEnabled'] and not r['referenceFilmMean']['enabled']
            assert r['gameS2']['freshPhotonsEveryFrame'] and not r['gameS2']['radianceHistory']
            assert not r['gameS2']['imageDenoising'] and not r['gameS2']['beamAggregation']
            assert r['gameS2']['structuredCaustics'] == (1024 if mode != 'G' else 0)
            assert r['surfaceBoundary']['beamRecordsOverflow'] == 0
            pair.append(r)
            commands[label] = read(BASE / f'continuous/{label}/command.json')
            src = BASE / f'continuous/{label}.jpg'
            with PILImage.open(src) as image:
                assert image.size == (1920, 1080)
            shutil.copy2(src, OUT / src.name)
            runs = []
            for repeat in range(2):
                perf = read(BASE / f'continuous-performance/{label}-{repeat}/result.json')
                rows = [v for v in perf['performance']['sspmStages'] if v['frame'] > 12]
                assert len(rows) == 36
                assert perf['camera'] == r['camera']
                runs.append(timing[f'{label}-{repeat}'])
            means = {k: statistics.mean(v[k] for v in runs) for k in runs[0] if k.endswith('Ms')}
            summary[pose][mode] = {
                'mean': means,
                'runMeanRangeMs': [min(v['sumSSPMMs'] for v in runs), max(v['sumSSPMMs'] for v in runs)],
            }
        assert pair[0]['camera'] == pair[1]['camera']
        cameras[pose] = pair[0]['camera']
        summary[pose]['relativeCostChange'] = (
            summary[pose]['I1024']['mean']['sumSSPMMs'] / summary[pose]['G']['mean']['sumSSPMMs'] - 1
        )
    assert cameras['nearbox'] == reference['camera']
    ratios = {}
    for region in REGIONS:
        g, i = motion['G'][region], motion['I1024'][region]
        assert g['points'] == i['points'] and g['points'] > 200
        ratios[region] = i['motionRmsY'] / g['motionRmsY']
    source_paths = [
        'Source/HRender/CMakeLists.txt', 'Source/HRender/App/HRenderApp.cpp', 'Source/HRender/App/HRenderApp.h',
        'Source/HRender/Passes/SSPM.cpp', 'Source/HRender/Passes/SSPM.h',
        'Source/HRender/Passes/StructuredCaustics.cpp', 'Source/HRender/Passes/StructuredCaustics.h',
        'Source/HRender/Shaders/SSPM/StructuredCaustics.slangh',
        'Source/HRender/Shaders/SSPM/StructuredTrace.rt.slang', 'Source/HRender/Shaders/SSPM/StructuredMesh.slang',
        'Source/HRender/Shaders/SSPM/Generate.rt.slang', 'tests/hrender/run_structured_caustics_i.py',
        'tools/quality/build_structured_caustics_i_report.py', '启动HRender-最新版.bat', 'tools/run-sspm-game.ps1',
    ]
    for source in (ROOT / 'Source/HRender/Shaders').rglob('*'):
        if source.is_file():
            deployed = RUNTIME / 'shaders/HRender/Shaders' / source.relative_to(ROOT / 'Source/HRender/Shaders')
            assert sha(source) == sha(deployed), source
    launcher = ROOT / '启动HRender-最新版.bat'
    assert 'Structured' not in launcher.read_text(encoding='utf-8-sig')
    assert '-EfficientWorld' in launcher.read_text(encoding='utf-8-sig')
    git_launcher = subprocess.check_output(['git', 'show', 'HEAD:启动HRender-最新版.bat'], cwd=ROOT)
    # Git 使用 LF 存储，而 Windows 工作区允许 CRLF。
    assert git_launcher.replace(b'\r\n', b'\n') == launcher.read_bytes().replace(b'\r\n', b'\n')
    code = (
        'from pathlib import Path; import sys; '
        'sys.path.insert(0,str(Path(sys.argv[1])/"tools/quality")); '
        'from analyze_images import read,srgb; from PIL import Image; '
        'Image.fromarray(srgb(read(Path(sys.argv[2])))).save(sys.argv[3],quality=94,subsampling=0)'
    )
    subprocess.run(['C:/Python313/python.exe', '-c', code, str(ROOT),
                    str(REFERENCE / 'reference-65536.exr'), str(OUT / 'reference-65536.jpg')], check=True)
    result = {
        'stage': 'I experimental source-domain caustic mesh, continuous P1 density',
        'verdict': 'Not accepted: motion instability and local reference error regress. Default remains G.',
        'measurementDates': ['2026-11-06', '2026-11-07'],
        'adapter': pair[0]['adapter'],
        'configuration': {'resolution': [1920, 1080], 'originalEmittedPaths': 2600000, 'maxSegments': 24,
                          'additionalStructuredSamples': 4198401, 'structuredMaxSegments': 2,
                          'seed': 1337, 'NRD': False, 'imageDenoising': False,
                          'lightingHistory': False, 'filmAccumulation': False, 'VR': False},
        'cameras': cameras, 'quality': quality, 'gpuRunMeans': timing, 'gpuSummary': summary,
        'timingScope': 'Synchronized GPU timers; two reverse-order runs per mode and pose; 48 frames each, first 12 excluded; mean of 36 samples per run. Sum of SSPM timers, not full application frame time or FPS. Structured trace/classify are inside traceDepositMs; mesh raster is inside densityMs. Floor run variation prevents a robust speedup claim.',
        'motion': motion, 'motionRatioToG': ratios,
        'motionScope': '17 frames, yaw 0.003 per moving frame, movement frames 2..9; same primary world points at frames 1,2,9; frames 9,17 held comparison. Two motion differences at one fixed path, not long-video acceptance.',
        'contracts': contracts,
        'reference': {'path': str(REFERENCE / 'reference-65536.exr'),
                      'sha256': sha(REFERENCE / 'reference-65536.exr'), 'execution': reference,
                      'scope': 'Reused Mitsuba ptracer 65536 spp, unlimited max depth, finite noisy reference; execution referenceConverged=false. All camera first hits Lambert; not camera-side specular-chain ground truth.'},
        'defaultLauncherChanged': False, 'allDeployedShaderHashesMatch': True,
        'extraGpuPayloadBytes': quality['I1024-front']['mesh']['storageBytes'],
        'limitations': [
            'Uniform 1024x1024 source cells, no adaptive refinement.',
            'Only first supported hard-edged spot, one ideal transmission to a Lambert primary receiver. Other paths stay G.',
            'G tracing budget unchanged; extra grid samples are additional work, not a reduction of original photon paths.',
            'Nodal global flux conservation is not proof of correct projected pixel integration or local image agreement.',
            'Pixel-center mesh rasterization does not reproduce G finite-area footprint integration; mixed representation boundaries remain.',
            'Some polygonal caustics also exist in the reference; shape alone is insufficient to label an artifact.',
            'No new window FPS measurement, no interactive acceptance of I, no complete arbitrary-scene verification.',
            'Extra GPU payload excludes driver/allocator overhead and shader caches.',
        ],
        'gitHead': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'workingTreeChangesIncluded': True,
        'runtimeExecutableSHA256': sha(RUNTIME / 'HRenderNew.exe'),
        'sourceSHA256': {p: sha(ROOT / p) for p in source_paths},
        'evidenceRoot': BASE.as_posix(), 'captureCommands': commands,
    }
    (OUT / 'measurements.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return result


INK = colors.HexColor('#193c44')
TEAL = colors.HexColor('#087e82')
PALE = colors.HexColor('#eaf3f4')
ORANGE = colors.HexColor('#b56a30')


class SourceDiagram(Flowable):
    def __init__(self):
        super().__init__()
        self.width, self.height = 523, 122

    def draw(self):
        c = self.canv
        boxes = [(0, 68, 159, '灯光方向网格', '每帧追踪到真实接收面'),
                 (182, 68, 159, '九点连续性检查', '同水面、同接收面、低弯曲'),
                 (364, 68, 159, '18.48% 单元通过', '以连续面片替代对应 G 光束'),
                 (182, 10, 341, '其余单元和其他光路继续 G', '反射、粗糙透射、多次镜面链不在本轮替代范围')]
        for x, y, w, title, sub in boxes:
            c.setFillColor(PALE)
            c.roundRect(x, y, w, 47, 5, fill=1, stroke=0)
            c.setFillColor(INK)
            c.setFont('YaHeiBold', 9)
            c.drawString(x + 8, y + 29, title)
            c.setFont('YaHei', 7.6)
            c.drawString(x + 8, y + 13, sub)
        c.setStrokeColor(TEAL)
        for x in [161, 343]:
            c.line(x, 92, x + 18, 92)
            c.line(x + 18, 92, x + 14, 95)
            c.line(x + 18, 92, x + 14, 89)
        c.line(260, 68, 260, 57)


class TimingBars(Flowable):
    def __init__(self, data):
        super().__init__()
        self.width, self.height, self.data = 523, 91, data

    def draw(self):
        c = self.canv
        for y, mode in [(54, 'G'), (24, 'I1024')]:
            r = self.data['gpuSummary']['front'][mode]['mean']
            c.setFillColor(INK)
            c.setFont('YaHeiBold', 9)
            c.drawString(0, y + 5, 'G' if mode == 'G' else 'I')
            x = 24
            for value, color in [(r['traceDepositMs'], ORANGE), (r['densityMs'], TEAL),
                                 (r['sumSSPMMs']-r['traceDepositMs']-r['densityMs'], colors.HexColor('#a3b8bb'))]:
                c.setFillColor(color)
                c.rect(x, y, value * 5.25, 21, fill=1, stroke=0)
                if value > 7:
                    c.setFillColor(colors.white)
                    c.setFont('YaHei', 9)
                    c.drawCentredString(x + value * 2.625, y + 6, f'{value:.2f}')
                x += value * 5.25
            c.setFillColor(INK)
            c.setFont('YaHeiBold', 9)
            c.drawString(x + 5, y + 5, f"{r['sumSSPMMs']:.2f} ms")
        c.setFont('YaHei', 8)
        c.drawString(24, 5, '橙：追踪与沉积    青：密度重建    灰：SSPM 其余阶段')


def document(data):
    pdfmetrics.registerFont(TTFont('YaHei', 'C:/Windows/Fonts/msyh.ttc'))
    pdfmetrics.registerFont(TTFont('YaHeiBold', 'C:/Windows/Fonts/msyhbd.ttc'))
    pdfmetrics.registerFontFamily('YaHei', normal='YaHei', bold='YaHeiBold')
    styles = {
        'title': ParagraphStyle('title', fontName='YaHeiBold', fontSize=22, leading=31, textColor=INK, spaceAfter=9),
        'h': ParagraphStyle('h', fontName='YaHeiBold', fontSize=13, leading=20, textColor=TEAL, spaceBefore=5, spaceAfter=5),
        'body': ParagraphStyle('body', fontName='YaHei', fontSize=10, leading=16, textColor=INK, spaceAfter=7, wordWrap='CJK'),
        'small': ParagraphStyle('small', fontName='YaHei', fontSize=8.5, leading=13.5, textColor=INK, spaceAfter=6, wordWrap='CJK'),
        'cell': ParagraphStyle('cell', fontName='YaHei', fontSize=9, leading=14, textColor=INK, wordWrap='CJK'),
    }
    story = []

    def p(text, style='body'):
        story.append(Paragraph(text, styles[style]))

    def table(rows, widths):
        t = Table([[Paragraph(str(x), styles['cell']) for x in row] for row in rows], colWidths=widths, hAlign='LEFT')
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), PALE),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f6f8f8')]),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 7),
            ('RIGHTPADDING', (0, 0), (-1, -1), 7), ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ]))
        story.extend([t, Spacer(1, 6)])

    def photo(name, width=523):
        story.extend([Image(str(OUT / name), width=width, height=width * 1080 / 1920), Spacer(1, 5)])

    p('SSPM I · 源域连续面片实验', 'title')
    p('<b>结果：正面有局部加速，近景和运动质量未通过。</b><br/>默认 BAT 继续使用 G；I 只保留为可复现的实验。')
    p('1920 × 1080 / RTX 4070 Laptop GPU / 每帧新光路。NRD、图像降噪、光照历史、累积成片与 VR 全部关闭。', 'small')
    story.append(SourceDiagram())
    p('实测正面 GPU 耗时拆解', 'h')
    story.append(TimingBars(data))
    rows = [['机位', 'G 均值 / 两轮范围', 'I 均值 / 两轮范围', '均值变化']]
    for pose, label in POSES.items():
        r = data['gpuSummary'][pose]
        cells = [label]
        for mode in ['G', 'I1024']:
            m, limits = r[mode]['mean']['sumSSPMMs'], r[mode]['runMeanRangeMs']
            cells.append(f'{m:.2f} ms<br/>{limits[0]:.2f} - {limits[1]:.2f}')
        cells.append(f"{100*r['relativeCostChange']:+.1f}%")
        rows.append(cells)
    table(rows, [95, 160, 160, 108])
    p('每个机位各两轮，先 G→I、再 I→G；每组 48 帧，剔除前 12 帧，表中为其余 36 个 GPU 样本均值。地面两轮波动超过表中平均收益，暂不能确认稳定加速。', 'small')
    p('范围：同步计时下的 SSPM 阶段之和，不是完整窗口帧耗时，不能直接换算窗口 FPS。I 的网格追踪、分类已计入追踪沉积，面片绘制已计入密度重建，图中不重复相加。', 'small')
    p('新增的工作也需要计入预算', 'h')
    p('原有 260 万条光路、24 段上限保持不变。I 另追踪约 420 万个源域采样点，每点最多两段；通过的单元生成约 77.5 万片三角形，额外 GPU 数据约 316.3 MiB。未实现自适应细分。', 'small')

    story.append(PageBreak())
    p('同一近景的实际单帧', 'title')
    p('相机、场景、材质、曝光与原有光子预算一致；从原始线性输出使用同一 sRGB 变换生成，未做图像降噪。', 'small')
    p('G · 当前默认版本', 'h')
    photo('G-nearbox.jpg')
    p('I · 连续源域面片原型', 'h')
    photo('I1024-nearbox.jpg')
    p('近景整体平均 RGB 仅变化 +0.12%，但像素级相对 L2 差异为 10.10%。这说明平均亮度相近不能证明局部画质对齐。', 'small')

    story.append(PageBreak())
    p('与高采样离线参考对照', 'title')
    p('Mitsuba ptracer，65,536 spp，无固定最大路径深度；复用已保存的相同机位参考。', 'small')
    photo('reference-65536.jpg')
    p('参考图也存在多边形状焦散，因此不能把所有棱角或亮斑都判为伪影。应核对位置、强度、宽度和移动稳定性。', 'body')
    rows = [['固定观察区域', 'G 相对 RMS 亮度误差', 'I 相对 RMS 亮度误差']]
    for region, label in REGIONS.items():
        rows.append([label] + [f"{100*data['quality'][f'{mode}-nearbox']['referenceRegions'][region]['pixelRelativeRmsY']:.2f}%" for mode in ['G', 'I1024']])
    table(rows, [163, 180, 180])
    p('相对 RMS 在原始线性 HDR 上计算；不是平均亮度偏差，也不是主观质量分数。墙面与地面的局部误差增加，方块正面也略退步，不能据此宣布画质升级。', 'small')
    p('参考范围与限制', 'h')
    p('参考文件的 referenceConverged 仍为 false，残余采样噪声存在；它是较高采样的对照，不是已证明收敛的精确答案。该固定近景的相机首交点都是 Lambert 表面；ptracer 不覆盖相机端镜面链。此次没有重新渲染参考。', 'small')

    story.append(PageBreak())
    p('运动结果决定暂不启用', 'title')
    p('固定场景下转头 8 帧，再停止。把不同画面配准到同一批世界表面点，避免把相机位移直接当作噪声。')
    rows = [['区域 / 配准点数', 'G 波动 RMS', 'I 波动 RMS', 'I / G']]
    for region, label in REGIONS.items():
        g, i = data['motion']['G'][region], data['motion']['I1024'][region]
        rows.append([f"{label} / {g['points']:,}", f"{g['motionRmsY']:.6f}",
                     f"{i['motionRmsY']:.6f}", f"{data['motionRatioToG'][region]:.1f} 倍"])
    table(rows, [187, 112, 112, 112])
    p('停止后的 RGB 最大差异均小于 4×10^-7；但转头时所有测区都明显退步。这里仅抽取第 1、2、9 帧的两个运动差分，并比较第 9、17 帧静止结果，属于一个短路径的明确失败证据，不是完整视频验收。', 'small')
    p('为什么“源域连续”仍会闪', 'h')
    p('当前实现用三角形内线性插值计算照度，在像素中心取值；它尚未具备 G 的有限世界核与像素面积积分。很细的亮线扫过像素、有效面片与 G 回退区域交接时，会暴露采样差异。源码与本轮现象支持这一重点排查方向，具体来源占比尚未逐项隔离。')
    p('已经验证的基础行为', 'h')
    table([
        ['检查', '结果与边界'],
        ['面片离散通量', '积分相对差异 3.48×10^-8；只验证接受面片的全局积分，不证明屏幕像素或每个局部区域正确。'],
        ['不支持的粗糙水面', '接受单元为 0，回退 G；相对 L2 约 2.72×10^-8。'],
        ['Global 与有色光', 'Global-only 最大 RGB 差异约 1.19×10^-7；有色光的面片通量保留 8:2:1 比例。'],
        ['当前帧更新', '灯光强度翻倍输出均值翻倍；水面形变后输出与引导表响应。尺寸变化、场景重载通过。'],
        ['构建与部署', 'Release 构建和实际 shader 执行通过；部署 shader 哈希一致。默认启动文件保持 G。'],
    ], [112, 411])
    p('后续的最小验证目标', 'h')
    p('先在单块平面、单个折射面验证有限像素覆盖与面片/G 交接，要求转头波动不退步，再决定是否值得做自适应细分。当前仍需 O(原光路追踪 + 网格采样 + 面片覆盖 + G 回退覆盖) 的工作，并未变成 O(光子数 + 像素数)。', 'small')

    def footer(canvas, doc):
        canvas.setStrokeColor(PALE)
        canvas.line(36, 38, A4[0]-36, 38)
        canvas.setFillColor(INK)
        canvas.setFont('YaHei', 8)
        canvas.drawString(36, 23, 'HRenderNew / SSPM I 实验记录 / 2026-11-06 至 11-07')
        canvas.drawRightString(A4[0]-36, 23, str(doc.page))

    target = OUT / 'SSPM-Structured-Caustics-I.pdf'
    SimpleDocTemplate(str(target), pagesize=A4, rightMargin=36, leftMargin=36, topMargin=28,
                      bottomMargin=48, title='SSPM I 源域连续面片实验', author='HRenderNew').build(
                          story, onFirstPage=footer, onLaterPages=footer)
    print(target)


if __name__ == '__main__':
    document(collect())
