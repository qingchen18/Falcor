"""汇总 J 的复杂度实验、默认入口验证及未解决的画质退步。"""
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
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, Flowable

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('E:/HRenderResults/SSPM-Field-J-20261107')
OUT = ROOT / 'docs/delivery/sspm-surface-flux-field-j'
RUNTIME = ROOT / 'build/windows-vs2022/bin/Release'
REF = Path('E:/HRenderResults/SSPM-Box-GT-20261104/gpu-65536-unlimited')
POSES = {'front': '盒外正面', 'nearbox': '近景方块', 'floor': '斜视地面'}
REGIONS = {'front': '方块正面', 'side': '方块侧面', 'wall': '墙面', 'floor': '地面'}
INK = colors.HexColor('#193c44')
TEAL = colors.HexColor('#087e82')
PALE = colors.HexColor('#eaf3f4')
ORANGE = colors.HexColor('#b56a30')
WIDTH = A4[0] - 72


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def percentile(v, q):
    a = sorted(v)
    f = (len(a)-1)*q
    i = int(f)
    return a[i] if i+1 == len(a) else a[i] + (a[i+1]-a[i])*(f-i)


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    quality = read(BASE / 'compact-quality/pilot.json')
    timing = read(BASE / 'compact-performance/timing.json')
    scaling = read(BASE / 'compact-scaling/scaling.json')
    motion = read(BASE / 'compact-motion/motion.json')
    contracts = read(BASE / 'compact-contracts/contracts.json')
    reference = read(REF / 'execution.json')
    assert contracts['lifecycleCompleted'] and contracts['global']['maxAbs'] < 1e-5
    assert contracts['coloredMaxAbs'] < 1e-5
    assert reference['completedSpp'] == 65536 and reference['maxDepth'] == -1
    summary, cameras, commands = {}, {}, {}
    for pose in POSES:
        summary[pose] = {}
        camera = None
        for mode in ['G', 'J512', 'J1024']:
            label = f'{mode}-{pose}'
            r = read(BASE / f'compact-quality/{label}/result.json')
            assert r['success'] and (r['width'], r['height']) == (1920, 1080)
            assert (r['photonCount'], r['photonMaxBounces']) == (2600000, 24)
            assert not r['denoise'] and not r['vrEnabled'] and not r['referenceFilmMean']['enabled']
            assert not r['gameS2']['imageDenoising'] and not r['gameS2']['radianceHistory']
            assert r['gameS2']['freshPhotonsEveryFrame']
            assert not r['gameS2']['structuredCaustics'] and not r['gameS2']['beamAggregation']
            assert r['surfaceBoundary']['beamRecordsOverflow'] == 0
            if camera is None:
                camera = r['camera']
            else:
                assert camera == r['camera']
            commands[label] = read(BASE / f'compact-quality/{label}/command.json')
            src = BASE / f'compact-quality/{label}.jpg'
            with PILImage.open(src) as im:
                assert im.size == (1920, 1080)
            shutil.copy2(src, OUT / src.name)
            runs = [timing[f'{label}-{i}'] for i in range(2)]
            for i in range(2):
                perf = read(BASE / f'compact-performance/{label}-{i}/result.json')
                assert perf['camera'] == camera
                assert len([f for f in perf['performance']['sspmStages'] if f['frame'] > 12]) == 36
            mean = {k: statistics.mean(v[k] for v in runs) for k in runs[0] if k.endswith('Ms')}
            substages = {}
            if mode != 'G':
                substages = {k: statistics.mean(v['fluxFieldSubstages'][k] for v in runs)
                             for k in runs[0]['fluxFieldSubstages']}
                assert quality[label]['field']['acceptedBeams'] == quality[label]['beams']
                assert quality[label]['field']['fluxRelativeError'] < 1e-3
            summary[pose][mode] = {'mean': mean, 'fieldStages': substages,
                'runMeanRangeMs': [min(v['sumSSPMMs'] for v in runs), max(v['sumSSPMMs'] for v in runs)]}
        cameras[pose] = camera
    assert cameras['nearbox'] == reference['camera']
    window = {}
    for mode in ['G', 'J512']:
        r = read(BASE / f'window-{mode}.json')
        assert r['success'] and r['gameS2']['fluxField'] == (512 if mode == 'J512' else 0)
        assert not r['performance']['gpuProfiling']
        assert r['width'] == 1920 and r['height'] == 1080
        assert (r['photonCount'], r['photonMaxBounces']) == (2600000, 24)
        assert not r['denoise'] and not r['gameS2']['radianceHistory']
        assert r['gameS2']['freshPhotonsEveryFrame'] and not r['referenceFilmMean']['enabled']
        v = [t['appFrameMs'] for t in r['performance']['appFrameIntervals'] if t['completedFrame'] > 24]
        assert len(v) == 103
        window[mode] = {'medianMs': statistics.median(v), 'p95Ms': percentile(v, .95),
                        'fpsFromMedian': 1000/statistics.median(v), 'samples': len(v),
                        'camera': r['camera'], 'rawPerformance': r['performance']}
    assert window['G']['camera'] == window['J512']['camera']
    assert '-SurfaceFluxField' in (ROOT / '启动HRender-最新版.bat').read_text(encoding='utf-8')
    assert '-SurfaceFluxField' not in (ROOT / '历史启动入口/15-G-足量焦散对照.bat').read_text(encoding='utf-8')
    for src in (ROOT / 'Source/HRender/Shaders').rglob('*'):
        if src.is_file():
            dst = RUNTIME / 'shaders/HRender/Shaders' / src.relative_to(ROOT / 'Source/HRender/Shaders')
            assert sha(src) == sha(dst), src
    shutil.copy2(ROOT / 'docs/delivery/sspm-structured-caustics-i/reference-65536.jpg', OUT / 'reference-65536.jpg')
    feedback = [
        {'source': 'E:/BuildTmp/codex-clipboard-c3d0b610-5ab1-4597-a4cb-f2568479d229.png',
         'file': 'user-small-box.jpg', 'position': [.9840, .7378, 2.8409],
         'target': [.6788, .5143, 1.9152], 'up': [.0003, 1, .0009],
         'issue': 'Small box and walls show coarse colored patches; caustic detail weak.'},
        {'source': 'E:/BuildTmp/codex-clipboard-82461f67-7125-4918-a228-2beef3073468.png',
         'file': 'user-large-box.jpg', 'position': [1.0279, .7225, -.4523],
         'target': [.1831, .6001, -.0687], 'up': [0, 1, 0],
         'issue': 'Large box and wall fine caustics excessively soft.'},
    ]
    for item in feedback:
        with PILImage.open(item['source']) as im:
            im.convert('RGB').save(OUT / item['file'], quality=94, subsampling=0)
    source_paths = [
        'Source/HRender/Passes/SurfaceFluxField.cpp', 'Source/HRender/Passes/SurfaceFluxField.h',
        'Source/HRender/Shaders/SSPM/SurfaceFluxField.cs.slang', 'Source/HRender/Shaders/SSPM/CausticBeamSplat.slang',
        'Source/HRender/Passes/SSPM.cpp', 'Source/HRender/Passes/SSPM.h',
        'Source/HRender/App/HRenderApp.cpp', 'Source/HRender/App/HRenderApp.h', 'Source/HRender/CMakeLists.txt',
        'tests/hrender/run_surface_flux_field_j.py', 'tools/quality/build_surface_flux_field_j_report.py',
        'tools/run-sspm-game.ps1', '启动HRender-最新版.bat', '历史启动入口/15-G-足量焦散对照.bat',
    ]
    data = {
        'stage': 'J bounded-work directional surface flux field', 'measurementDate': '2026-11-07',
        'verdict': 'J512 default requested for speed. Reconstruction cost improved; near-view fine detail regresses. Not final game-quality acceptance.',
        'adapter': r['adapter'], 'configuration': {'resolution': [1920, 1080], 'photons': 2600000, 'maxSegments': 24,
            'seed': 1337, 'NRD': False, 'imageDenoising': False, 'lightingHistory': False, 'filmAccumulation': False, 'VR': False},
        'complexity': {'G': 'O(sum covered sample areas + screen pixels)',
            'J_supported': 'Expected O(q*N + M + K*P), q<=20 logical corner updates, K=8 fields; fixed shader group scan.',
            'qualifications': 'Tracing O(N*B) unchanged. CAS retries depend on contention. Unsupported or colored beams retain G cost. Not a claim of N-squared before, or full-renderer linearity after.'},
        'cameras': cameras, 'quality': quality, 'gpuRunMeans': timing, 'gpuSummary': summary,
        'gpuScope': 'Two reverse-order runs per mode and pose; 48 frames, first 12 excluded. 36 synchronized GPU samples per run. SSPM sum excludes other renderer stages and UI; cannot convert it to application FPS.',
        'scaling': scaling,
        'scalingScope': 'Separate 32-frame diagnostic runs, first 8 excluded. Radius changes replay the same already-culled records; not a production quality configuration or worst-case complexity proof.',
        'motion': motion,
        'motionScope': '17 frames, yaw .003 for frames 2..9; reproject identical primary world points from frames 1,2,9. Frames 9 vs17 test held view. Only two moving differences, not broad motion acceptance; softness also lowers measured variation.',
        'contracts': contracts, 'window': window,
        'windowScope': 'Actual BAT launchers from E:/BuildTmp; 128 windowed frames, exclude first 24, 103 preceding-frame intervals. Profiling off; UI/presentation included. One run each, hardware load dependent.',
        'reference': {'path': str(REF / 'reference-65536.exr'), 'sha256': sha(REF / 'reference-65536.exr'),
            'execution': reference, 'scope': 'Finite Mitsuba ptracer 65536 spp, unlimited depth; referenceConverged=false. Same camera and exposure; not a proven noise-free ground truth.'},
        'default': {'mode': 'J512', 'launcher': '启动HRender-最新版.bat',
                    'comparison': '历史启动入口/15-G-足量焦散对照.bat', 'runtimeVerified': True},
        'userFeedback': feedback,
        'limitations': [
            'Five positive rectangles approximate the elliptical kernel; direction is quantized into eight banks.',
            '512/1024 fields are fixed resolution, not adaptive multiscale fields. Small footprints are rounded outward to cells.',
            'Chart domains derive from per-instance AABBs, so loose bounds and large instances waste resolution.',
            'Neutral incident caustics only; colored incident beams and unsupported receivers retain G.',
            'Up to32 plane fields per frame. Hash collisions and overflow fall back rather than discard.',
            'Integrated atlas flux agrees with deposited in-domain flux; cropped support outside the domain is not renormalized.',
            'The Global estimator is unchanged; colored patches in the new user views require component isolation.',
            'J512 allocation about536MiB, J1024 about2084MiB, excluding driver overhead. Field-grid work and tracing remain substantial.',
            'No 60/80 FPS or complete arbitrary-view image-quality acceptance.',
        ],
        'gitHead': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'workingTreeChangesIncluded': True, 'runtimeExecutableSHA256': sha(RUNTIME / 'HRenderNew.exe'),
        'allDeployedShaderHashesMatch': True, 'sourceSHA256': {p: sha(ROOT / p) for p in source_paths},
        'captureCommands': commands, 'evidenceRoot': BASE.as_posix(),
    }
    (OUT / 'measurements.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return data


class Timeline(Flowable):
    def __init__(self, data):
        super().__init__()
        self.width, self.height, self.data = WIDTH, 104, data

    def draw(self):
        c = self.canv
        for y, mode in [(65, 'G'), (33, 'J512')]:
            r = self.data['gpuSummary']['front'][mode]['mean']
            c.setFillColor(INK); c.setFont('YHB', 10); c.drawString(0, y+6, mode)
            x = 40
            for value, color in [(r['traceDepositMs'], ORANGE), (r['densityMs'], TEAL),
                    (r['sumSSPMMs']-r['traceDepositMs']-r['densityMs'], colors.HexColor('#93b0b5'))]:
                c.setFillColor(color); c.rect(x, y, value*4.9, 23, fill=1, stroke=0)
                if value > 6:
                    c.setFillColor(colors.white); c.setFont('YH', 9)
                    c.drawCentredString(x+value*2.45, y+7, f'{value:.2f}')
                x += value*4.9
            c.setFillColor(INK); c.setFont('YH', 9); c.drawString(x+7, y+7, f'{r["sumSSPMMs"]:.2f} ms')
        c.setFont('YH', 9); c.drawString(40, 11, '橙：光子追踪与沉积   绿：密度重建   灰：其余 SSPM 阶段')


class Algorithm(Flowable):
    def __init__(self):
        super().__init__(); self.width, self.height = WIDTH, 192

    def draw(self):
        c = self.canv
        boxes = [(0, 127, 158, '同一批 G 光子', '保留路径、通量和足迹'),
                 (182, 127, 158, '每光子最多 20 个角点', '5 个矩形近似椭圆核'),
                 (364, 127, 159, '每张场统一积分', '两次前缀扫描 + 转置'),
                 (182, 52, 341, '每个屏幕接收点查询 8 个方向场', '同实例、同平面；当前帧重建，不读取光照历史')]
        for x, y, w, title, sub in boxes:
            c.setFillColor(PALE); c.roundRect(x, y, w, 49, 4, fill=1, stroke=0)
            c.setFillColor(INK); c.setFont('YHB', 10); c.drawString(x+8, y+30, title)
            c.setFont('YH', 8.3); c.drawString(x+8, y+12, sub)
        c.setStrokeColor(TEAL)
        for x in [158, 340]:
            c.line(x+3, 151, x+22, 151); c.line(x+22, 151, x+17, 154); c.line(x+22, 151, x+17, 148)
        c.line(444, 127, 444, 103); c.line(444, 103, 440, 108); c.line(444, 103, 448, 108)
        c.setFillColor(ORANGE); c.setFont('YH', 9)
        c.drawString(0, 75, '不支持的记录')
        c.drawString(0, 59, '完整回退到 G')
        c.setFillColor(INK); c.setFont('YHB', 11)
        c.drawString(0, 15, 'G：O(总覆盖面积 + P)      J：期望 O(qN + M + KP)')


def make_pdf(d):
    pdfmetrics.registerFont(TTFont('YH', 'C:/Windows/Fonts/msyh.ttc'))
    pdfmetrics.registerFont(TTFont('YHB', 'C:/Windows/Fonts/msyhbd.ttc'))
    pdfmetrics.registerFontFamily('YH', normal='YH', bold='YHB')
    body = ParagraphStyle('body', fontName='YH', fontSize=10.2, leading=16, textColor=INK, spaceAfter=9)
    small = ParagraphStyle('small', parent=body, fontSize=8.7, leading=13, spaceAfter=7)
    title = ParagraphStyle('title', parent=body, fontName='YHB', fontSize=21, leading=29, spaceAfter=12)
    subtitle = ParagraphStyle('sub', parent=body, fontName='YHB', fontSize=12, leading=18, spaceAfter=8)
    story = []

    def p(text, style=body):
        story.append(Paragraph(text, style))

    def photo(file, width=WIDTH):
        with PILImage.open(OUT/file) as im:
            height = width*im.height/im.width
        story.append(Image(str(OUT/file), width=width, height=height)); story.append(Spacer(1, 8))

    def table(rows, widths):
        t = Table([[Paragraph(str(v), small) for v in row] for row in rows], colWidths=widths)
        t.setStyle(TableStyle([('BACKGROUND', (0,0), (-1,0), PALE), ('VALIGN',(0,0),(-1,-1),'TOP'),
                              ('BOTTOMPADDING',(0,0),(-1,-1),6), ('TOPPADDING',(0,0),(-1,-1),5),
                              ('LINEBELOW',(0,0),(-1,0),.6,TEAL)]))
        story.append(t); story.append(Spacer(1,9))

    p('J512 成为默认启动版本', title)
    p('1920 × 1080 · 260 万光路 · 24 段 · 每帧重建，无 NRD / 光照历史', small)
    g = d['gpuSummary']['front']['G']['mean']; j = d['gpuSummary']['front']['J512']['mean']
    p(f'盒外正面的密度重建从 {g["densityMs"]:.2f} ms 降至 {j["densityMs"]:.2f} ms，约快 '
      f'{g["densityMs"]/j["densityMs"]:.2f} 倍。支持的光子不再逐个访问所有覆盖像素。'
      '默认入口改为 J512；G 保留作对照。近景细线变软和彩色斑块仍需后续修正，不能视为画质验收通过。')
    story.append(Timeline(d))
    table([['固定机位', 'G 重建 / SSPM', 'J512 重建 / SSPM', 'J1024 重建 / SSPM']]+[
        [label]+[f'{d["gpuSummary"][pose][m]["mean"]["densityMs"]:.2f} / {d["gpuSummary"][pose][m]["mean"]["sumSSPMMs"]:.2f} ms'
                 for m in ['G','J512','J1024']] for pose,label in POSES.items()], [90,144,144,WIDTH-378])
    p('上表是同步 GPU 计时；每组两轮交换顺序，各统计预热后的 36 帧。SSPM 合计不包含全部相机渲染、UI 与呈现。', small)
    w = d['window']
    p(f'实际 BAT 窗口：G 中位 {w["G"]["medianMs"]:.2f} ms（{w["G"]["fpsFromMedian"]:.1f} FPS）；'
      f'J512 中位 {w["J512"]["medianMs"]:.2f} ms（{w["J512"]["fpsFromMedian"]:.1f} FPS）。'
      '各运行 128 帧、去除前 24 帧；单次窗口测量，尚未恢复 60 / 80 FPS。', small)
    photo('J512-front.jpg', 430)
    story.append(PageBreak())

    p('工作量从覆盖面积转向网格', title)
    story.append(Algorithm())
    p('N 是待重建的光束数，P 是屏幕接收像素数，M 是本帧全部方向场的网格单元数；q ≤ 20，K = 8。'
      '追踪仍为 O(NB)。原 G 也不是光子数的平方；它慢在每条光束都要重复处理自己的覆盖区域。')
    p('把同一批光束的半径缩放，检查面积敏感度', subtitle)
    rows = [['半径 / 面积倍数', 'G 重建', 'J512 重建', '同一批记录']]
    for scale in [.5, 1, 2]:
        suffix = f'N1300000-R{scale}'
        a,b = d['scaling']['G-'+suffix],d['scaling']['J512-'+suffix]
        rows.append([f'{scale:g} / {scale*scale:g}', f'{a["timing"]["densityMs"]:.2f} ms',
                     f'{b["timing"]["densityMs"]:.2f} ms', f'{a["beams"]:,}'])
    table(rows, [147,110,110,WIDTH-367])
    p('覆盖面积扩大 16 倍时，G 从约 25 ms 增至 69 ms，J512 仍约 12 ms。'
      '这说明本场景中已去掉主要的面积增长项；不是对所有场景、GPU 或最坏情况的复杂度证明。', small)
    p('固定半径，增加发射光子数', subtitle)
    rows = [['发射路径', 'G 重建', 'J512 重建', 'J512 接受率']]
    for n in [650000,1300000,2600000]:
        a,b = [d['scaling'][f'{m}-N{n}-R1'] for m in ['G','J512']]
        rows.append([f'{n/1e6:g} M', f'{a["timing"]["densityMs"]:.2f} ms',
                     f'{b["timing"]["densityMs"]:.2f} ms', '100%'])
    table(rows, [147,110,110,WIDTH-367])
    p('范围与成本', subtitle)
    p('最多 32 个平面、每面 8 个方向场。J512 额外 GPU 数据约 536 MiB，J1024 约 2084 MiB；'
      '内存分配和前缀扫描仍贵。只有中性入射焦散及支持的接收面走 J，有色入射、容量不足及不支持的表面完整走 G。')
    p('“20 次”是逻辑角点更新上限；原子浮点累加可能重试。当前是固定分辨率方向场，尚未实现自适应多尺度。'
      '半径实验在光束生成、可见性剔除之后修改同一批记录；仅用于成本诊断，普通启动不启用。', small)
    story.append(PageBreak())

    p('近景画质：速度提升的代价', title)
    p('同一机位、同一批光路、同曝光；下方为完整 1920 × 1080 帧。', small)
    p('G / 足量光束重建', subtitle); photo('G-nearbox.jpg')
    p('J512 / 当前默认', subtitle); photo('J512-nearbox.jpg')
    p('墙面细焦散被摊宽；盒面仍有低频斑块。J512 相对 G 的整帧线性 RGB 相对 L2 误差为 '
      f'{100*d["quality"]["J512-nearbox"]["versusG"]["relativeL2"]:.2f}%。平均亮度接近，不代表细节正确。', small)
    story.append(PageBreak())

    p('与同机位高采样参考核对', title)
    p('Mitsuba ptracer，65536 spp，无路径深度上限。有限采样参考，记录中 referenceConverged=false；'
      '它不是已证明无噪声的真值。', small)
    photo('reference-65536.jpg')
    p('区域亮度相对 RMS 误差，越低越好', subtitle)
    rows = [['区域', 'G', 'J512', 'J1024']]
    for region,label in REGIONS.items():
        rows.append([label]+[f'{100*d["quality"][m+"-nearbox"]["referenceRegions"][region]["pixelRelativeRmsY"]:.2f}%'
                            for m in ['G','J512','J1024']])
    table(rows, [145,126,126,WIDTH-397])
    p('J512 在墙面和地面区域比 G 偏差更大。提高到 1024 能挽回一部分细节，但内存和扫描代价明显上涨，'
      '并不能解决方向量化、矩形核形状和 Global 彩色斑块的全部问题。')
    p('为什么会变软', subtitle)
    p('椭圆足迹被五个矩形近似，方向取八档；足迹边界还要向网格单元取整。近景把这些世界空间误差放大。'
      '当前方案的收益来自改变重建工作量，同时也引入了近似偏差，不能称为与 G 完全等价的加速。')
    p('正面、近盒、地面 J512 相对 G 的全帧误差依次为 1.93%、4.24%、4.27%。这些是单种子、固定机位结果，'
      '后续必须同时检查局部细线、色差和运动。', small)
    story.append(PageBreak())

    p('斜视地面的同机位对照', title)
    p('G / 同预算和曝光', subtitle); photo('G-floor.jpg')
    p('J512 / 表面场重建', subtitle); photo('J512-floor.jpg')
    p('Global 的间接光估计没有在本阶段更换。地面的彩色纹理需要独立的 Global / Caustic 输出确认来源；'
      '不能把本帧场重建误当成解决全部噪声的方案。', small)
    story.append(PageBreak())

    p('运动、能量和回退检查', title)
    p('短程转头：在同一批表面点上测波动', subtitle)
    rows = [['区域', 'G 亮度波动 RMS', 'J512 亮度波动 RMS', 'J512 / G']]
    for region,label in REGIONS.items():
        a,b = d['motion']['G'][region]['motionRmsY'],d['motion']['J512'][region]['motionRmsY']
        rows.append([label,f'{a:.6f}',f'{b:.6f}',f'{b/a:.2f}'])
    table(rows, [115,146,146,WIDTH-407])
    p('17 帧、每步偏航 0.003，2 至 9 帧移动；在 1、2、9 帧做重投影，两次移动差分。'
      '停住后的最大 RGB 差小于 4e-7。波动减少也部分来自细节变软；这个短轨迹不能代替用户近景运动验收。', small)
    p('检查结果', subtitle)
    table([['检查', '结果与解释'],
        ['光通量', '三机位的场积分与域内沉积量相对差约 1e-6；域外支持截去后不重新归一化。该检查不证明局部核形状正确。'],
        ['有色入射回退', f'8:2:1 光源全部回退 G，最大 RGB 差 {d["contracts"]["coloredMaxAbs"]:.2g}。'],
        ['Global-only', f'切换 J 前后最大 RGB 差 {d["contracts"]["global"]["maxAbs"]:.2g}。'],
        ['动态与生命周期', '光强翻倍对应亮度约翻倍；水面变化后更新引导与结果；窗口缩放、场景重载通过。'],
        ['记录完整性', '三机位无记录溢出，J 接受记录与回退分类总数等于输入光束数。'],
        ['默认入口', '实际 BAT 已运行 128 帧，报告确认 J512、1080p、260 万光路、24 段，NRD 和光照历史关闭。'],
    ], [115,WIDTH-115])
    p('下一阶段先恢复画质，再减少固定成本', subtitle)
    p('1. 复现用户新提供的小盒、近大盒两个机位，固定相机和曝光，拆开 Global / Caustic，分别测局部色差、核宽及覆盖。')
    p('2. 优先研究连续方向插值与更准确的低阶核展开，并让细焦散采用局部更细的表面场；保持有限次更新，避免全部回到 G 的覆盖遍历。')
    p('3. 对 Global 检查有效样本数量、带宽与表面分配。目标是减少彩色方块且保留真实红绿互反射；不用去色、曝光补偿或图像降噪掩盖偏差。')
    p('4. 在细节和运动回归通过之后，再减少空方向场、固定扫描及显存成本。', small)
    story.append(PageBreak())

    p('用户新反馈保留为后续回归机位', title)
    p('以下是用户截图，未当作本次自动测试输出。相机数值来自截图，按四位小数记录在数据文件中。', small)
    p('小盒：彩色斑块与弱化的焦散', subtitle); photo('user-small-box.jpg', 500)
    p('大盒与墙面：细焦散过软', subtitle); photo('user-large-box.jpg', 500)
    p('两项都进入后续画质优化范围。默认继续 J512，G 只作为对照；本次不宣称这些问题已经修复。', small)

    def footer(c, doc):
        c.setFont('YH', 8); c.setFillColor(colors.HexColor('#647a7e'))
        c.drawString(36, 22, 'HRenderNew  |  J512  |  1920 × 1080  |  2026-11-07')
        c.drawRightString(A4[0]-36, 22, str(doc.page))
    doc = SimpleDocTemplate(str(OUT/'SSPM-Surface-Flux-Field-J.pdf'), pagesize=A4,
        leftMargin=36, rightMargin=36, topMargin=30, bottomMargin=36,
        title='SSPM J512 表面光通量场', author='HRenderNew')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def make_readme(d):
    lines = ['# SSPM J 表面光通量场', '',
        'J512 已按用户要求设为默认启动；G 保留为高开销对照。当前版本显著降低重建成本，但近景细节与彩色斑块尚未通过画质验收。', '',
        '[图解、截图和限制 PDF](SSPM-Surface-Flux-Field-J.pdf) · [完整实测数据](measurements.json)', '',
        '## 默认启动', '',
        '- 根目录 `启动HRender-最新版.bat`：J512。',
        '- `历史启动入口/15-G-足量焦散对照.bat`：G。',
        '- 同机位在 `Version comparisons` 中选择 J512 / J1024 / G；“Restore selected defaults”会恢复所选版本。',
        '- 1920×1080、260 万光路、24 段，NRD、图像降噪、历史光照与累积均关闭。', '',
        '## GPU 计时', '', '| 机位 | G 重建 | J512 重建 | G SSPM合计 | J512 SSPM合计 |', '| --- | --- | --- | --- | --- |']
    for pose,label in POSES.items():
        g,j = [d['gpuSummary'][pose][m]['mean'] for m in ['G','J512']]
        lines.append(f'| {label} | {g["densityMs"]:.2f} ms | {j["densityMs"]:.2f} ms | {g["sumSSPMMs"]:.2f} ms | {j["sumSSPMMs"]:.2f} ms |')
    lines += ['', '两轮交换顺序、每轮 36 个预热后同步 GPU 样本。合计仅覆盖 SSPM，不等于窗口帧率。', '', '## 实际 BAT 窗口', '']
    for mode in ['G','J512']:
        w = d['window'][mode]
        lines.append(f'- {mode}: 中位 {w["medianMs"]:.2f} ms，约 {w["fpsFromMedian"]:.1f} FPS；P95 {w["p95Ms"]:.2f} ms。')
    lines += ['', '各运行 128 帧、排除前 24 帧，共 103 个帧间隔；一次窗口验证，RTX 4070 Laptop GPU。', '',
        '## 复杂度范围', '',
        '支持路径从逐光束覆盖遍历转为最多 20 次逻辑角点更新、方向场前缀积分及表面查询。期望成本 O(qN + M + KP)，q≤20、K=8；光子追踪仍为 O(NB)。原 G 不是 N²。CAS 重试、有色入射及不支持表面的 G 回退仍可能增加成本。', '',
        '当前为固定 512 / 1024 分辨率，非自适应多尺度。J512 GPU 数据约 536 MiB，J1024 约 2084 MiB；仅当前受测三个机位的接收率达到 100%。', '',
        '## 画质与后续任务', '',
        '近景相对 G 的线性 RGB 相对 L2 为 4.24%；与有限高采样参考相比，J512 墙面、地面亮度 RMS 误差高于 G。更低的运动波动也受细节变软影响，不能用它宣称画质完全改善。', '',
        '用户提供的小盒彩色斑块、大盒与墙面焦散变软已保存为两组后续机位。相机和截图出处记录在 measurements.json 的 userFeedback。后续先分离 Global / Caustic，再研究连续方向、更准确的核展开和局部更细的表面场；保持有限次更新，不使用 NRD、最终图像模糊、去色或曝光补偿。', '',
        '## 复现', '', '```powershell',
        'python tests/hrender/run_surface_flux_field_j.py --output <new-directory> --phase pilot --modes 0 512 1024',
        '# Other phases: performance, scaling, motion, contracts', '```', '',
        '完整数据在 `E:/HRenderResults/SSPM-Field-J-20261107/compact-*`。较早的 pilot2、highgrid、performance、final-performance 等是已替换的域布局/扫描实验；不参与本报告结论。仅保留阶段最终截图和原始 JSON/命令，滚动 EXR 已清理。', '']
    (OUT/'README.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    data = collect()
    make_pdf(data)
    make_readme(data)
    print(str(OUT/'SSPM-Surface-Flux-Field-J.pdf'))
    print(json.dumps({k: {a:b for a,b in v.items() if a not in ['rawPerformance','camera']}
                      for k,v in data['window'].items()}))
