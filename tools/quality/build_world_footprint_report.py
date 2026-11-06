"""汇总 F 阶段已完成的测量与截图；不启动渲染或桌面自动化。"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parents[2]
REGIONS = {'front': '方块正面', 'side': '方块侧面', 'wall': '后墙', 'floor': '地面'}
RUNTIME = ROOT / 'build/windows-vs2022/bin/Release'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def stats(values):
    a = np.asarray(values, dtype='f8')
    assert a.size and np.isfinite(a).all()
    return {'count': len(a), 'median': float(np.median(a)), 'p95': float(np.quantile(a, .95))}


def gpu(report, warmup):
    assert report['performance']['gpuProfiling']
    rows = [r for r in report['performance']['sspmStages'] if r['frame'] > warmup]
    names = [k for k in rows[0] if k.endswith('Ms')]
    result = {k: stats([r[k] for r in rows]) for k in names}
    result['sspmStageSumMs'] = stats([sum(r[k] for k in names) for r in rows])
    if 'worldBeamSubstages' in rows[0]:
        result['worldBeamSubstages'] = {
            k: stats([r['worldBeamSubstages'][k] for r in rows])
            for k in rows[0]['worldBeamSubstages']}
    return result


def aggregate(base, out):
    out.mkdir(parents=True, exist_ok=True)
    quality = read(base / 'final-quality/quality.json')
    gpu_files = ['final-performance/E-0/result.json', 'final-performance/F-world-0/result.json',
                 'final-performance/F-world-1/result.json', 'final-performance/E-1/result.json']
    performance = {name.split('/')[1]: gpu(read(base / name), 32) for name in gpu_files}
    performance['F-full-before'] = gpu(read(base / 'perf-probe/F/result.json'), 12)
    windows = {}
    window_files = {'front1': 'launcher-window.json', 'front2': 'launcher-window-verified.json',
                    'nearbox': 'final-window/nearbox/result.json'}
    for name, file in window_files.items():
        r = read(base / file)
        assert r['success'] and not r['performance']['gpuProfiling']
        assert (r['width'], r['height']) == (1920, 1080)
        assert r['photonCount'] == 2600000 and r['photonMaxBounces'] == 24
        assert r['gameS2']['worldFootprint'] == 1 and not r['denoise'] and not r['vrEnabled']
        assert not r['gameS2']['imageDenoising'] and not r['gameS2']['radianceHistory']
        assert not r['referenceFilmMean']['enabled']
        interval = stats([x['appFrameMs'] for x in r['performance']['appFrameIntervals']
                          if x['completedFrame'] > 64])
        windows[name] = {'completedFrames': r['frames'], 'warmupExcluded': 64,
                         'appFrameMs': interval, 'fpsFromMedian': 1000 / interval['median'],
                         'camera': r['camera'], 'source': file,
                         'scope': r['performance']['appFrameIntervalScope']}
    compact_motion = {}
    for name, file in [('E', 'motion/E-motion.json'), ('F-full', 'motion-final/F-world-motion.json'),
                       ('F-fast', 'final-motion/F-world-motion.json')]:
        compact_motion[name] = {route: {'frames': r['frames'], 'regions': r['regions'], 'scope': r['scope']}
                               for route, r in read(base / file).items()}
    source_hashes = {}
    deployed = {}
    for p in sorted((ROOT / 'Source/HRender').rglob('*')):
        if p.is_file() and p.suffix in {'.cpp', '.h', '.slang', '.slangh'}:
            source_hashes[p.relative_to(ROOT).as_posix()] = sha(p)
    for p in sorted((ROOT / 'Source/HRender/Shaders').rglob('*')):
        if p.is_file():
            target = RUNTIME / 'shaders/HRender/Shaders' / p.relative_to(ROOT / 'Source/HRender/Shaders')
            assert target.is_file() and sha(p) == sha(target), target
            deployed[p.relative_to(ROOT).as_posix()] = sha(target)
    asset_map = {'E.jpg': base / 'final-quality/E.jpg', 'F.jpg': base / 'final-quality/F-world.jpg',
                 'reference.jpg': ROOT / 'docs/delivery/sspm-reference-alignment-e/reference.jpg',
                 'launcher-front-ui.png': base / 'launcher-front-ui.png',
                 'F-far.jpg': base / 'final-motion/F-world-far-to-near-1.jpg',
                 'F-near.jpg': base / 'final-motion/F-world-far-to-near-41.jpg'}
    for name, p in asset_map.items():
        shutil.copy2(p, out / name)
        if name.endswith('.jpg'):
            with Image.open(out / name) as image:
                assert image.size == (1920, 1080)
    compact_motion['scopeNote'] = 'Linear-luminance RMS on matched visible first-diffuse world points; not percentage. No refraction registration. Far-to-near route has no common points and no aggregate RMS claim.'
    parity = read(base / 'final-parity/pilot.json')['E']['controlMaxAbs']
    assert parity < 1e-5
    result = {
        'stage': 'F world caustic footprint and performance regression repair',
        'generatedAt': datetime.now().astimezone().isoformat(),
        'adapter': read(base / window_files['nearbox'])['adapter'],
        'configuration': {'resolution': [1920, 1080], 'photonPaths': 2600000, 'maxPathSegments': 24,
                          'pilotPaths': 162496, 'mainPaths': 2437504, 'lightingHistory': False,
                          'imageDenoising': False, 'NRD': False, 'filmAccumulation': False, 'VR': False,
                          'worldMinimumRadius': .004, 'coarseGridStride': 4,
                          'coarseShareSmoothstepPixels': [4, 8], 'geometryEdgesFullResolution': True},
        'reference': read(ROOT / 'docs/delivery/sspm-reference-alignment-e/measurements.json')['reference'],
        'quality': quality,
        'speedupImageDifference': read(base / 'grid-balanced/comparison.json')['vsFullResolutionF'],
        'motion': compact_motion, 'gpu': performance, 'window': windows,
        'timingScope': 'GPU pass timings use synchronous benchmark readback; nested beam subpasses are already inside densityMs and are not added again. SSPM sum excludes other application work. Window FPS uses separate unprofiled application intervals.',
        'contracts': {'lifecycle': read(base / 'final-contracts/contracts.json'),
                      'dynamicScene': read(base / 'final-contracts/dynamic-scene.json'),
                      'EParityMaxAbsoluteDifference': parity,
                      'kernelIntegral': read(base / 'kernel-integral.json')},
        'provenance': {'gitHead': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                       'workingTreeChangesIncluded': True, 'runtimeExecutableSHA256': sha(RUNTIME / 'HRenderNew.exe'),
                       'sourceSHA256': source_hashes, 'deployedShaderSHA256': deployed,
                       'measurementSHA256': {file: sha(base / file) for file in gpu_files + list(window_files.values())},
                       'imageSHA256': {name: sha(out / name) for name in asset_map},
                       'archiveRoot': str(base)},
        'limitations': [
            'Actual front window 15.5-16.4 FPS, near box about 22.2 FPS; not 60 FPS acceptance.',
            'F ridge widths about 1.78x/1.83x reference on front/wall. Not a ground-truth match.',
            'Independent-seed red-minus-green variation remains nearly unchanged; indirect Global color noise is unresolved.',
            'Grid approximation adds motion error relative to full-resolution F; floor yaw RMS is about 14% worse than E.',
            'Four-region mean brightness and zero coverage statistics are not a full-image correctness proof.',
            'No claim of matched interior-motion RMS for refracted pixels or full far-to-near route.']}
    (out / 'measurements.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return result


def build_pdf(m, out):
    pdfmetrics.registerFont(TTFont('CN', 'C:/Windows/Fonts/msyh.ttc', subfontIndex=0))
    pdfmetrics.registerFont(TTFont('CNBold', 'C:/Windows/Fonts/msyhbd.ttc', subfontIndex=0))
    w, h = A4
    margin, width = 34, w - 68
    teal, ink, muted = colors.HexColor('#0b6964'), colors.HexColor('#18383c'), colors.HexColor('#53686d')
    style = ParagraphStyle('body', fontName='CN', fontSize=10.4, leading=16, textColor=ink, wordWrap='CJK')
    small = ParagraphStyle('small', parent=style, fontSize=8.8, leading=13, textColor=muted)
    c = canvas.Canvas(str(out / 'SSPM-World-Footprint-F.pdf'), pagesize=A4)
    c.setTitle('SSPM F - 世界表面焦散与帧率回退修复')
    c.setAuthor('HRenderNew')
    page = 0

    def para(text, top, small_text=False):
        p = Paragraph(text, small if small_text else style)
        _, ph = p.wrap(width, h)
        assert top + ph < h - 40, ('Paragraph overflow', page, top, ph)
        p.drawOn(c, margin, h - top - ph)
        return top + ph + 10

    def heading(title, subtitle):
        nonlocal page
        page += 1
        c.setFillColor(colors.HexColor('#edf5f5'))
        c.rect(0, h - 89, w, 89, fill=1, stroke=0)
        c.setFillColor(teal); c.setFont('CNBold', 21)
        c.drawString(margin, h - 40, title)
        c.setFont('CN', 9.5); c.setFillColor(muted)
        c.drawString(margin, h - 65, subtitle)
        c.setStrokeColor(colors.HexColor('#d1dddd')); c.line(margin, 31, w-margin, 31)
        c.setFont('CN', 8); c.drawString(margin, 17, 'HRenderNew / 1920 × 1080 / 2026-11-06')
        c.drawRightString(w-margin, 17, str(page))
        return 106

    def label(text, top):
        c.setFont('CNBold', 11); c.setFillColor(teal)
        c.drawString(margin, h-top-12, text)
        return top + 23

    def picture(name, top, image_width=None, x=None):
        iw = image_width or width
        with Image.open(out / name) as image:
            ih = iw * image.height / image.width
        assert top + ih < h - 40, ('Image overflow', page, top, ih)
        c.drawImage(str(out / name), x if x is not None else margin, h-top-ih, width=iw, height=ih)
        return top + ih + 12

    def table(rows, top, widths=None):
        cells = [[Paragraph(str(v), small) for v in row] for row in rows]
        t = Table(cells, colWidths=widths or [width/len(rows[0])] * len(rows[0]), hAlign='LEFT')
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#dceceb')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f8f8')]),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING', (0, 0), (-1, -1), 8), ('TOPPADDING', (0, 0), (-1, -1), 7),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 7)]))
        _, th = t.wrap(width, h)
        assert top + th < h - 40, ('Table overflow', page, top, th)
        t.drawOn(c, margin, h-top-th)
        return top + th + 14

    t = heading('帧率回退已定位并提速', 'F 阶段结果 / 实际窗口与 GPU 分别计时')
    t = para('5 FPS 的主要原因是宽焦散核在完整分辨率上重复覆盖大量像素。此次保留世界表面核，改为按核宽度分级计算，并在几何边界使用完整分辨率。', t)
    old = m['gpu']['F-full-before']['densityMs']['median']
    new = np.mean([m['gpu'][r]['densityMs']['median'] for r in ['F-world-0', 'F-world-1']])
    t = label(f'密度阶段 {old:.2f} → {new:.2f} ms；耗时降低 {(1-new/old)*100:.1f}%', t)
    rows = [['实际窗口 / 无 GPU 同步分析', '帧间隔中位数', '折算 FPS', 'P95 帧间隔']]
    for key, name in [('front1', '正面第一次 / 1200 帧'), ('front2', '正面第二次 / 2000 帧'), ('nearbox', '方块近景 / 1400 帧')]:
        a = m['window'][key]
        rows.append([name, f"{a['appFrameMs']['median']:.2f} ms", f"{a['fpsFromMedian']:.1f}", f"{a['appFrameMs']['p95']:.2f} ms"])
    t = table(rows, t, [211, 105, 75, width-391])
    t = para('每次剔除前 64 帧。正面由最新版 BAT 启动；近景通过同一构建与同一 F 参数直接加载固定机位。约 16-22 FPS 仍未达到 60 FPS，不能作为游戏实时性能验收通过。', t)
    t = label('最新版 BAT 的实际窗口（此前已保存）', t)
    t = picture('launcher-front-ui.png', t)
    para('保持 260 万条光路、24 段路径上限；NRD、图像降噪、光照历史与画面累积关闭。', t, True)
    c.showPage()

    t = heading('同机位单帧画面对照', '同光子预算、同材质、同曝光；图像未做后期降噪')
    t = label('E / 上一阶段：尖锐纹理与孤立亮点较多', t)
    t = picture('E.jpg', t)
    t = label('F / 当前默认：世界表面核 + 分级计算', t)
    t = picture('F.jpg', t)
    para('F 抑制了密集亮粒和刷状纹理，但部分细焦散变宽，彩色低频斑块仍可见。', t, True)
    c.showPage()

    t = heading('距离离线参考仍有差距', '高采样离线单张参考；不参与实时结果的累积或降噪')
    t = label('同机位高采样离线光线追踪参考', t)
    t = picture('reference.jpg', t)
    t = para('参考图本身也存在尖锐的三角形焦散。当前 F 更平滑，但尚未对齐参考中的细线宽度和局部颜色；画面更干净不能直接等同于更准确。', t)
    rows = [['区域', 'F 平均亮度偏差', 'F 单帧 RMS', 'F 焦散宽度 / 参考']]
    for key, name in REGIONS.items():
        r = m['quality']['F-world']['regions'][key]
        rows.append([name, f"{r['meanYBias']*100:+.2f}%", f"{r['singleFrameRmsY']*100:.2f}%",
                     f"{r['medianWidthRatio']:.2f} 倍" if r['medianWidthRatio'] is not None else '未统计'])
    t = table(rows, t)
    t = para('统计使用 8 组独立光子种子，逐帧评价；展示图只使用其中一帧。F 的亮度标准差较 E 降低约 23%-54%，但红绿颜色差的标准差几乎没变，间接 Global 彩噪仍需单独解决。四个区域没有零覆盖像素，不代表任意视角都无覆盖缺陷。', t)
    para('参考：Mitsuba 3.9.1 / CUDA ptracer / 65536 spp / 不限路径深度 / RR 从第 5 段开始。材质、光源、相机与显示变换沿用阶段 E 的参考配置。', t, True)
    c.showPage()

    t = heading('提速保留了哪些画质', '同一 F 核的完整分辨率版本作为数值对照')
    t = para('宽核使用 4×4 网格求值；窄核仍逐像素积分。只有四个相邻接收点属于同一物体和平面时才插值，物体边界保持完整计算。分级权重在投影短轴 4-8 像素之间连续变化。', t)
    rows = [['与慢速 F 的单帧差异', '平均亮度变化', '逐像素亮度 RMS']]
    for key, name in REGIONS.items():
        r = m['speedupImageDifference'][key]
        rows.append([name, f"{r['meanYRelativeDifference']*100:+.4f}%", f"{r['pixelRelativeRmsY']*100:.3f}%"])
    t = table(rows, t)
    t = label('GPU 计时 / 固定方块近景 / 单位 ms', t)
    labels = {'traceDepositMs': '追踪与沉积', 'densityMs': '密度估计（含焦散）',
              'receiverCoverageMs': '接收面覆盖', 'sspmStageSumMs': 'SSPM 已计时阶段合计'}
    rows = [['阶段', 'E 对照', '慢速 F', '当前 F']]
    for key, name in labels.items():
        e = np.mean([m['gpu'][x][key]['median'] for x in ['E-0', 'E-1']])
        f = np.mean([m['gpu'][x][key]['median'] for x in ['F-world-0', 'F-world-1']])
        rows.append([name, f'{e:.2f}', f"{m['gpu']['F-full-before'][key]['median']:.2f}", f'{f:.2f}'])
    t = table(rows, t, [210, 100, 100, width-410])
    t = para('E 与当前 F 各测两次、交替顺序，每次 160 帧并剔除前 32 帧；慢速 F 为同机位此前的 48 帧测量，剔除前 12 帧。GPU 分析启用同步读回，因此这些数值与第 1 页实际窗口帧间隔分开报告。', t)
    t = para('慢速版本的大量世界核投影跨过相机平面，产生极大包围区域。分级计算已减少重复工作，但仍须处理约 21.5 万个核；追踪沉积与宽核栅格化仍是主要成本。', t)
    para('这里报告的是近景的实测结果。正面更慢的具体阶段尚未单独定位，不能将近景的 GPU 分项直接当成正面瓶颈证明。', t, True)
    c.showPage()

    t = heading('运动检查与下一步', '相机运动按相同可见表面点比较；没有使用光照历史')
    rows = [['区域', '转头 E', '转头 F', '平移 E', '平移 F']]
    for key, name in REGIONS.items():
        rows.append([name] + [f"{m['motion'][v][r]['regions'][key]['motionRmsY']*1000:.3f}"
                             for r, v in [('inside-turn', 'E'), ('inside-turn', 'F-fast'),
                                          ('inside-translate', 'E'), ('inside-translate', 'F-fast')]])
    t = table(rows, t)
    t = para('表中为线性亮度变化 RMS ×1000，越低越好，不是百分比。F 在多数区域更稳定；地面转头的误差比 E 约高 14%，分级计算也比慢速 F 引入了额外运动误差。停住后的最大 RGB 差约 2.2×10^-7。', t)
    t = label('远近移动的两个端点', t)
    iw = (width-12)/2
    bottom = picture('F-far.jpg', t, iw)
    picture('F-near.jpg', t, iw, margin+iw+12)
    t = para('该路径受折射影响，没有贯穿全程的有效共同表面点；这里只给出端点截图，不宣称整段运动的 RMS 已通过。', bottom, True)
    t = label('下一步优先顺序', t)
    t = para('1. 定位正面视角的额外开销，继续减少宽核覆盖与无效绘制；以实际窗口帧间隔衡量收益。<br/>2. 在相同离线参考下收窄焦散，处理地面掠射角和跨分辨率切换误差。<br/>3. 单独改进间接 Global 的颜色估计；本轮不能宣称已系统消除彩色斑块。', t)
    t = label('验证与启动', t)
    t = para('Release 构建成功；动态灯光、动态水面、窗口尺寸变化检查通过。E 对照最大像素差低于 10^-6；部署的着色器与源文件逐一核对一致。双击根目录“启动HRender-最新版.bat”即可启用 F；E 保留在“历史启动入口/13-E-离线参考对齐.bat”。', t)
    para('本次产物：PDF、六张最终画面和 measurements.json。性能数据与原始测试记录分开保留；无视频帧序列。当前工作区尚未提交。', t, True)
    c.save()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--evidence', type=Path, default=Path('E:/HRenderResults/SSPM-World-Footprint-F-20261105'))
    p.add_argument('--output', type=Path, default=ROOT / 'docs/delivery/sspm-world-footprint-f')
    args = p.parse_args()
    measurement = aggregate(args.evidence.resolve(), args.output.resolve())
    build_pdf(measurement, args.output.resolve())
    print(json.dumps({'output': str(args.output.resolve()),
                      'windowFPS': {k: v['fpsFromMedian'] for k, v in measurement['window'].items()},
                      'shaderCount': len(measurement['provenance']['deployedShaderSHA256'])}, ensure_ascii=False))
