"""C2 最终单帧图片与验收汇总；不对被测渲染结果拟合曝光或降噪。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests/hrender'))
from run_surface_flux_c1 import rgba, save, sha, storage

FONT = 'C:/Windows/Fonts/simhei.ttf'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def strip(images, labels, *, scale=1, gap=16):
    font = ImageFont.truetype(FONT, 28)
    images = [im.convert('RGB').resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST) for im in images]
    height = max(im.height for im in images)
    width = sum(im.width for im in images) + gap * (len(images) + 1)
    canvas = Image.new('RGB', (width, height + 70), '#eff4f7')
    draw = ImageDraw.Draw(canvas); x = gap
    for im, label in zip(images, labels):
        draw.text((x, 12), label, font=font, fill='#17334a')
        canvas.paste(im, (x, 54)); x += im.width + gap
    return canvas


def images(out, candidate):
    destination = out / 'final'; destination.mkdir(exist_ok=True)
    before = Image.open(out / 'c1-water/desktop-preview.png')
    after = Image.open(out / (candidate + '-water/desktop-preview.png'))
    strip([im.crop((430, 0, 1490, 1080)) for im in [before, after]], ['C1 对照', 'C2 表面边界修复']).save(destination / 'Room-Comparison.png')
    top = strip([im.crop((570, 650, 860, 1020)) for im in [before, after]], ['C1：高方块', 'C2：高方块'], scale=2)
    bottom = strip([im.crop((1070, 840, 1360, 1050)) for im in [before, after]], ['C1：矮方块', 'C2：矮方块'], scale=2)
    canvas = Image.new('RGB', (top.width, top.height + bottom.height), '#eff4f7')
    canvas.paste(top, (0, 0)); canvas.paste(bottom, (0, top.height)); canvas.save(destination / 'Cube-Closeups.png')
    from analyze_images import read
    reference = read(out / 'analytic-reference.exr')
    srgb = np.where(reference <= .0031308, reference * 12.92,
                    1.055 * np.maximum(reference, 0) ** (1 / 2.4) - .055)
    ref_image = Image.fromarray(np.uint8(np.round(np.clip(srgb, 0, 1) * 255)))
    ref_image.save(destination / 'Analytic-Reference.png')
    band = np.load(out / 'analytic-masks.npz')['band']; yy, xx = np.nonzero(band)
    bounds = (max(0, int(xx.min()) - 60), max(0, int(yy.min()) - 40),
              min(1920, int(xx.max()) + 61), min(1080, int(yy.max()) + 41))
    actual = [Image.open(out / (name + '/desktop-preview.png')) for name in ['analytic-c1', 'analytic-c2']]
    strip([im.crop(bounds) for im in [*actual, ref_image]], ['C1 单帧', 'C2 单帧', '独立解析参考']).save(destination / 'Analytic-Comparison.png')
    save(destination / 'image-contract.json', {'resolution': [1920, 1080], 'roomCrop': [430, 0, 1490, 1080],
        'cubeCrops': [[570, 650, 860, 1020], [1070, 840, 1360, 1050]], 'analyticCrop': list(bounds),
        'display': 'Original exposure 0 and sRGB clipping. No exposure matching; only crop/layout/nearest enlargement.',
        'analyticReference': 'Exact Lambert, segment/AABB shadow and recorded camera throughput; explicitly labeled.'})


def summarize(out, candidate):
    performance, window, quality, contracts, views = [load(out / name) for name in
        ['performance.json', 'window.json', 'analytic-quality.json', 'contracts.json', 'views.json']]
    coverage = load(out / (candidate + '-water/coverage.json'))
    baseline = rgba(out / 'c1-water/finalOutput.exr')[..., :3].astype('f8')
    current = rgba(out / (candidate + '-water/finalOutput.exr'))[..., :3].astype('f8')
    region = np.s_[26:1046, 450:1470, :]
    new_zero = int((np.all(current == 0, axis=-1) & np.any(baseline > 0, axis=-1)).sum())
    resource_delta = performance['c2']['runs'][0]['resourcePayloadBytes'] - performance['c1']['runs'][0]['resourcePayloadBytes']
    ci = lambda values: float(2.365 * np.std(values, ddof=1) / np.sqrt(len(values)))
    quality_stats = {name: {'mean': row['boundaryNRMSEMean'],
        'mean95HalfWidth': ci([v['boundaryNRMSE'] for v in row['singleFrames']])}
        for name, row in quality.items() if isinstance(row, dict)}
    checks = {
        'boundarySingleFrameErrorReductionAtLeast20Percent': quality['boundaryImprovement'] >= .2,
        'eightSeedsNoNewLitZeroPixels': not any(quality['c2']['newLitZeroPixelsPerSeed']),
        'mainNoMissingReceivers': coverage['missingSurfacePixels'] == 0,
        'mainNoNewZeroPixels': new_zero == 0,
        'nearFarInFrustumNoMissingReceiversOrNewZeros': all(v['coverage']['missingSurfacePixels'] == v['newAllZeroPixels'] == 0 for v in views.values()),
        'boundedReceiverAllocation': all(v['coverage']['allocation']['capacityOverflow'] == v['coverage']['allocation']['planeSlotCollisions'] == 0 for v in views.values()),
        'lambertMeanErrorAtMost5Percent': contracts['worstAnalyticMeanError'] <= .05,
        'distanceDriftAtMost2Percent': contracts['worstDistanceDrift'] <= .02,
        'noBackfaceLeak': contracts['backlit']['maxAbs'] == 0,
        'meshEdgeMeanGapAtMost2Percent': contracts['tessellation']['geometryBandDiagnostic']['scaleGap'] <= .02,
        'gpuP50ExtraAtMost0p5Ms': performance['extraP50Ms'] <= .5,
        'extraResourcesAtMost16MiB': resource_delta <= 16 * 2**20,
        'windowP95AtMost16p667Ms': window['c2']['p95'] <= 16.667,
    }
    result = {'resolution': [1920, 1080], 'initialPhotons': 2600000, 'vr': False, 'nrd': False,
        'imageDenoising': False, 'radianceHistory': False, 'defaultReplaced': False,
        'baseCommit': load(out / 'performance-source.json')['head'], 'candidate': candidate,
        'quality': quality_stats, 'boundarySingleFrameImprovement': quality['boundaryImprovement'],
        'mainCoverage': coverage, 'mainNewZeroPixels': new_zero,
        'mainRoomMeanRelativeChangeRGB': (current[region].mean((0, 1)) / baseline[region].mean((0, 1)) - 1).tolist(),
        'gpu': performance, 'window': window, 'extraResourcePayloadBytes': resource_delta,
        'contracts': {key: contracts[key] for key in ['worstDistanceDrift', 'worstAnalyticMeanError', 'backlit', 'tessellation', 'lifecycle', 'controlParity']},
        'views': views, 'checks': checks, 'allC2TargetsMet': all(checks.values()),
        'remaining': ['GPU P50 budget exceeded: keep opt-in candidate.',
            '0.2% same-seed tessellation pixel diagnostic failed; analytic mean mesh-edge check is separate.',
            'Current legacy camera/BSDF approximations and HDR display clipping remain.',
            'Full water/light-motion joint acceptance belongs to C3.']}
    save(out / 'summary.json', result)
    images(out, candidate)
    print(json.dumps({'checks': checks, 'archiveMiB': storage(out) / 2**20}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate', default='candidate-r6')
    args = parser.parse_args(); summarize(args.output.resolve(), args.candidate)
