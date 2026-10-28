"""Fixed-exposure BSDF comparisons; retain unsuccessful modes and raw timing rows."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze_images import read, metrics, srgb, ROIS
from run_bsdf_restart import DEFAULT_OUT, ROOT

MODES = ['original', 'native-single', 'legacy-single', 'transmission-single']
OUT = DEFAULT_OUT
ANALYSIS = OUT / 'analysis'
ANALYSIS.mkdir(exist_ok=True)
REFERENCE = ROOT / 'build/sspm-quality/Q0-reference-seed1337-4096/water.exr'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def raw4(path):
    return np.fromfile(path, '<f4').reshape(1080, 1920, 4)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def main():
    reference = read(REFERENCE)
    mask = np.zeros((1080, 1920), dtype=bool)
    x0, y0, x1, y1 = ROIS['room']
    mask[y0:y1, x0:x1] = True
    ref_y = reference @ np.array([.2126, .7152, .0722], dtype=np.float32)
    mask &= ref_y >= .05
    data = {'reference': str(REFERENCE), 'referenceStatus': 'independent high-sample PBRT; provisional convergence',
            'quality': [], 'profile': [], 'moving': [], 'historical': [], 'contracts': {}}
    for case in sorted((OUT / 'quality').glob('*')):
        if not (case / 'validation.json').exists():
            continue
        assert load(case / 'validation.json')['passed']
        rgb = read(case / 'finalOutput.bin')
        diagnostic = raw4(case / 'qualityDiagnostic.bin')
        report = load(case / 'result.json')
        mode = load(case / 'invocation.json')['mode']
        zero = mask & np.all(np.abs(rgb) <= 1e-8, axis=-1)
        y = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
        dark = mask & (y <= .01) & (y < .1 * ref_y)
        no_receiver = diagnostic[..., 1] == 0
        row = {'case': str(case), 'mode': mode, 'seed': report['seed'], 'metrics': metrics(rgb, reference),
               'referenceLitPixels': int(mask.sum()), 'exactBlackPixels': int(zero.sum()),
               'blackWithoutReceiver': int((zero & no_receiver).sum()),
               'blackWithReceiver': int((zero & ~no_receiver).sum()), 'nearBlackPixels': int(dark.sum()),
               'innerRoomBlackPixels': int(zero[y0+10:y1-10, x0+10:x1-10].sum()),
               'innerRoomScope': 'post-first-seed localization diagnostic only; full fixed ROI remains the primary black count',
               'counters': report['realtimeSspm']['counters']}
        data['quality'].append(row)
        if report['seed'] == 1337:
            picture = srgb(rgb)
            Image.fromarray(picture).save(ANALYSIS / f'{mode}-full.png')
            overlay = picture.copy()
            overlay[zero] = [0, 255, 255]
            Image.fromarray(overlay).save(ANALYSIS / f'{mode}-black-mask.png')
    data['historicalProfile'] = []
    for folder, key in [('profile', 'profile'), ('moving', 'moving'), ('historical-profile', 'historicalProfile')]:
        for case in sorted((OUT / folder).glob('*')):
            if not (case / 'validation.json').exists():
                continue
            assert load(case / 'validation.json')['passed']
            report = load(case / 'result.json')
            perf = report['performance']
            gpu = [r['pipelineGpuMs'] for r in perf['timingFrames'] if r['frame'] > 32]
            app = [r['appFrameMs'] for r in perf['appFrameIntervals'] if r['completedFrame'] > 32]
            stages = report.get('realtimeSspm', {}).get('stageGpuTimingFrames', [])
            row = {'case': str(case), 'mode': load(case / 'invocation.json')['mode'],
                   'photons': report['photonCount'],
                   'gpuP50': float(np.median(gpu)) if gpu else None,
                   'gpuP95': float(np.percentile(gpu, 95)) if gpu else None,
                   'appMeanFps': float(1000 / np.mean(app)), 'appP95Ms': float(np.percentile(app, 95)),
                   'stageMedians': {s: float(np.median([r[s] for r in stages if r['frame'] > 32]))
                                    for s in ['cameraMs', 'generationMs', 'gatherMs', 'composeMs']} if stages else {}}
            data[key].append(row)
            with (case / 'timings.csv').open('w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['completed_frame', 'app_ms', 'pipeline_gpu_ms', 'scene_gpu_ms'])
                gpu_rows = {r['frame']: r['pipelineGpuMs'] for r in perf['timingFrames']}
                scene_rows = {r['frame']: r['sceneUpdateGpuMs'] for r in perf['sceneUpdateTimingFrames']}
                for r in perf['appFrameIntervals']:
                    i = r['completedFrame']
                    writer.writerow([i, r['appFrameMs'], gpu_rows.get(i), scene_rows.get(i)])
    for case in sorted((OUT / 'historical').glob('*')):
        if not (case / 'validation.json').exists():
            continue
        report = load(case / 'result.json')
        rgb = read(case / 'finalOutput.bin')
        data['historical'].append({'case': str(case), 'mode': load(case / 'invocation.json')['mode'],
                                  'photons': report['photonCount'], 'scene': report['scene'],
                                  'meanRGB': rgb[y0:y1, x0:x1].mean((0, 1)).tolist()})
    for seed in [1337, 2112, 4099]:
        rows = [q for q in data['quality'] if q['seed'] == seed]
        if len(rows) == len(MODES):
            for k in ['emitted', 'stored', 'causticHits', 'globalHits', 'mainRaySegments']:
                assert len({q['counters'][k] for q in rows}) == 1, f'Photon workload differs: {seed} {k}'
    old = Path('C:/Users/qingc/Documents/Codex/outputs/SSPM-RT0-RT2-20261025/quality/rt1-quality-s1337/finalOutput.bin')
    new = OUT / 'quality/original-s1337/finalOutput.bin'
    if new.exists():
        delta = read(new) - read(old)
        data['contracts']['originalMaxAbsVsFrozenRT1'] = float(np.max(np.abs(delta)))
        assert np.max(np.abs(delta)) < 1e-4
    plane = OUT / 'contracts/lambert-original/finalOutput.bin'
    if plane.exists():
        baseline = read(plane)
        plane_results = {}
        for mode in MODES:
            path = OUT / f'contracts/lambert-{mode}/finalOutput.bin'
            if path.exists():
                diff = read(path) - baseline
                plane_results[mode] = {'maxAbs': float(np.max(np.abs(diff))),
                                       'relativeL2': float(np.linalg.norm(diff) / max(np.linalg.norm(baseline), 1e-20))}
        data['contracts']['singlePathLambertEquivalence'] = plane_results
        assert all(x['relativeL2'] < 1e-5 for x in plane_results.values()), 'Single path weighting/jitter regression'
    slab = OUT / 'contracts/slab-transmission'
    if (slab / 'validation.json').exists():
        report = load(slab / 'result.json')
        ior = next(m['ior'] for m in report['runtimeMaterials'] if m['name'] == 'OpticalSlab')
        matrix = np.asarray(report['camera']['viewProjectionIndexedRows'], dtype=np.float64)
        y, x = np.mgrid[300:780, 640:1280]
        ndc = np.stack([(x+.5)*2/1920-1, 1-(y+.5)*2/1080, np.zeros_like(x), np.ones_like(x)], axis=-1)
        world = ndc @ np.linalg.inv(matrix).T
        ray = world[..., :3] / world[..., 3, None] - np.asarray(report['camera']['position'])
        c = abs(ray[..., 2]) / np.linalg.norm(ray, axis=-1)
        ct = np.sqrt(1-(1-c*c)/(ior*ior))
        fresnel = .5 * (((c-ior*ct)/(c+ior*ct))**2 + ((ior*c-ct)/(ior*c+ct))**2)
        direct = .5 * (1-fresnel)**2
        full = .5 * (1-fresnel)/(1+fresnel)
        actual = read(slab / 'finalOutput.bin')[300:780, 640:1280].astype(np.float64)
        err = float(np.max(np.abs(actual - direct[..., None])))
        data['contracts']['parallelSlab'] = {
            'expected': 'two weighted transmissions: 0.5*(1-F)^2; eta factors cancel',
            'maxAbsVsDirectTransmission': err,
            'meanRelativeErrorVsFullReflectionSeries': float(actual.mean()/full.mean()-1),
            'passed': err < 2e-5}
        assert err < 2e-5, 'Transmission weight/emission error'
    tir = OUT / 'contracts/tir-transmission'
    if (tir / 'validation.json').exists():
        actual = read(tir / 'finalOutput.bin')[460:620, 880:1040]
        reasons = raw4(tir / 'qualityDiagnostic.bin')[460:620, 880:1040, 0].astype(np.uint32)
        result = {'centralMaximum': float(actual.max()), 'depthLimitFraction': float(np.mean((reasons & 32) != 0)),
                  'photonCoverageHoleFraction': float(np.mean((reasons & (8|16)) != 0))}
        result['passed'] = result['centralMaximum'] <= 1e-7 and result['depthLimitFraction'] > .99 and result['photonCoverageHoleFraction'] == 0
        data['contracts']['totalInternalReflection'] = result
        assert result['passed'], 'TIR was incorrectly replaced by transmission'
    summary = {}
    for mode in MODES:
        rows = [q for q in data['quality'] if q['mode'] == mode]
        if not rows:
            continue
        prof = [q for q in data['profile'] if q['mode'] == mode]
        move = [q for q in data['moving'] if q['mode'] == mode]
        summary[mode] = {
            'seedCount': len(rows), 'roomNrmse': float(np.median([r['metrics']['room']['nrmse'] for r in rows])),
            'wallNrmse': float(np.median([r['metrics']['causticWall']['nrmse'] for r in rows])),
            'blackPixels': [r['exactBlackPixels'] for r in rows],
            'innerBlackPixels': [r['innerRoomBlackPixels'] for r in rows],
            'gpuP50': float(np.median([r['gpuP50'] for r in prof])) if prof else None,
            'gpuP95': float(np.median([r['gpuP95'] for r in prof])) if prof else None,
            'profileRepeatCount': len(prof), 'movingFps': move[0]['appMeanFps'] if move else None}
    data['summary'] = summary
    save(ANALYSIS / 'metrics.json', data)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 22)
    selected = [('original', 'Original two paths'), ('legacy-single', 'Legacy BSDF single'),
                ('transmission-single', 'Weighted transmission single')]
    if all((ANALYSIS / f'{k}-full.png').exists() for k, _ in selected):
        panel = Image.new('RGB', (1536, 594), '#101827')
        draw = ImageDraw.Draw(panel)
        for i, (k, label) in enumerate(selected):
            im = Image.open(ANALYSIS / f'{k}-full.png').crop(tuple(ROIS['room'])).resize((512, 512))
            panel.paste(im, (i * 512, 42))
            draw.text((i * 512 + 12, 10), label, fill='white', font=font)
            q = next(r for r in data['quality'] if r['mode'] == k and r['seed'] == 1337)
            draw.text((i * 512 + 12, 563), f'Black: {q["exactBlackPixels"]} | room error: {q["metrics"]["room"]["nrmse"]:.3f}',
                      fill='white', font=font)
        panel.save(ANALYSIS / 'camera-policy-comparison.png')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
