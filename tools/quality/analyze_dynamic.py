"""Independent time-series checks on raw, linear full-HD renderer evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from analyze_images import ROIS, read as read_image, srgb, metrics

FLOAT_EVIDENCE = {}


def load(path):
    values = np.fromfile(path, dtype='<f4').reshape(1080, 1920, 4)
    assert np.isfinite(values).all(), str(path)
    key = str(path.resolve())
    entry = {'path': key, 'bytes': int(values.nbytes), 'sha256': hashlib.sha256(values).hexdigest(), 'allFinite': True}
    if key in FLOAT_EVIDENCE:
        assert FLOAT_EVIDENCE[key] == entry, 'Input changed during analysis'
    FLOAT_EVIDENCE[key] = entry
    return values


def read(path):
    return load(path)[..., :3] if path.suffix == '.bin' else read_image(path)


def frame_path(case, frame):
    report = json.loads((case / 'result.json').read_text(encoding='utf-8'))
    return case if frame == report['frames'] else case / f'frame-{frame}'


def snapshots(case):
    found = [p for p in case.glob('frame-*') if p.is_dir()]
    found.append(case)
    return sorted(found, key=lambda p: json.loads((p / 'result.json').read_text(encoding='utf-8'))['frames'])


def region(a, bounds):
    x0, y0, x1, y1 = bounds
    return a[y0:y1, x0:x1]


def means(a):
    return {name: region(a, bounds).mean(axis=(0, 1)).tolist() for name, bounds in ROIS.items()}


def panel(output, images, title):
    canvas = Image.new('RGB', (960 * len(images), 600), '#151515')
    draw = ImageDraw.Draw(canvas)
    for i, (label, rgb) in enumerate(images):
        canvas.paste(Image.fromarray(srgb(rgb)).resize((960, 540)), (i * 960, 60))
        draw.text((i * 960 + 12, 38), label, fill='white')
    draw.text((12, 12), title, fill='white')
    canvas.save(output)


def temporal(case, reference, output):
    names = ['rawC', 'rawG', 'filteredC', 'filteredG', 'rawTotal', 'filteredTotal']
    fields = ['qualityBatchCaustic', 'qualityBatchGlobal', 'qualityCaustic', 'qualityGlobal']
    mean = [np.zeros((1080, 1920, 3), np.float64) for _ in names]
    m2 = [np.zeros_like(mean[0]) for _ in names]
    evidence = []
    for count, frame in enumerate(range(49, 81), 1):
        folder = frame_path(case, frame)
        report = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
        assert report['success'] and report['qualitySspm']['valid'] and not report['denoise']
        assert report['qualitySspm']['photonEpoch'] == frame
        values = [load(folder / (f + '.bin'))[..., :3] for f in fields]
        values.extend([values[0] + values[1], values[2] + values[3]])
        for i, value in enumerate(values):
            delta = value - mean[i]
            mean[i] += delta / count
            m2[i] += delta * (value - mean[i])
        evidence.append({'frame': frame, 'path': str(folder.resolve()), 'allFieldsFinite': True,
                         'cameraEpoch': report['qualitySspm']['cameraEpoch'],
                         'photonEpoch': report['qualitySspm']['photonEpoch']})
    variance = [v / 31 for v in m2]
    result = {'case': str(case.resolve()), 'frames': evidence, 'count': 32, 'rois': {}}
    for name, bounds in ROIS.items():
        result['rois'][name] = {}
        for raw, filtered, label in [(0, 2, 'caustic'), (1, 3, 'global'), (4, 5, 'total')]:
            rv = region(variance[raw], bounds).mean(axis=(0, 1))
            fv = region(variance[filtered], bounds).mean(axis=(0, 1))
            rm = region(mean[raw], bounds).mean(axis=(0, 1))
            fm = region(mean[filtered], bounds).mean(axis=(0, 1))
            result['rois'][name][label] = {'rawMeanVarianceRGB': rv.tolist(), 'filteredMeanVarianceRGB': fv.tolist(),
                'varianceReduction': float(1 - fv.sum() / max(rv.sum(), 1e-20)),
                'rawMeanRGB': rm.tolist(), 'filteredMeanRGB': fm.tolist(),
                'relativeMeanShiftRGB': ((fm - rm) / np.maximum(rm, 1e-20)).tolist()}
    result['rawMeanAgainstReference'] = metrics(mean[4], reference)
    result['filteredMeanAgainstReference'] = metrics(mean[5], reference)
    raw = sum(load(case / (f + '.bin'))[..., :3] for f in fields[:2])
    filtered = sum(load(case / (f + '.bin'))[..., :3] for f in fields[2:])
    panel(output / f'{case.name}-raw-filtered.png', [('Raw independent batch', raw), ('Own C/G reconstruction', filtered)],
          f'{case.name}: frame 80; no NRD; fixed display, exposure 0')
    noise_raw = np.sqrt(variance[4].mean(axis=-1))
    noise_filtered = np.sqrt(variance[5].mean(axis=-1))
    for label, value in [('raw', noise_raw), ('filtered', noise_filtered)]:
        Image.fromarray(np.uint8(np.clip(value / .1, 0, 1) * 255)).save(output / f'{case.name}-{label}-stddev.png')
    return result


def diagnostic(folder):
    report = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
    q = report['qualitySspm']
    assert report['success'] and q['valid'] and not report['denoise'] and not report['vrEnabled']
    d = load(folder / 'qualityDiagnostic.bin')
    mask = d[..., 0].astype(np.uint32)
    valid = d[..., 1] > 0
    ages = d[..., 3][valid]
    return {'path': str(folder.resolve()), 'frame': report['frames'], 'cameraEpoch': q['cameraEpoch'], 'photonEpoch': q['photonEpoch'],
        'historyEpoch': q['historyEpoch'], 'historySamples': q['historySamples'],
        'sourceAllocationBuilds': q['sourceAllocationBuilds'], 'cumulativeEmitted': q['cumulativeEmitted'],
        'counters': q['counters'], 'validPixelCount': int(valid.sum()),
        'maximumHistoryAge': float(ages.max(initial=0)),
        'historyAgeOneFraction': float(np.mean(ages == 1)) if len(ages) else None,
        'maskFractions': {name: float(np.mean((mask & bit) != 0)) for name, bit in q['diagnosticMaskBits'].items()},
        'controlledWaterChange': report.get('controlledWaterChange'),
        'controlledLightChange': report.get('controlledLightChange')}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--water-control', type=Path, required=True)
    p.add_argument('--water-step', type=Path)
    p.add_argument('--water-continuous', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    a.output.mkdir(parents=True)
    reference = read(a.reference)
    result = {'contract': 'Fixed ROIs; unbiased sample variance over 32 consecutive independent photon/camera epochs; no gain fit; total includes C/G covariance',
              'reference': str(a.reference.resolve()), 'temporal': [], 'dynamic': {}}
    for seed in [1337, 2112, 4099]:
        case = temporal(a.root / f'temporal-{seed}', reference, a.output)
        result['temporal'].append(case)
        print(json.dumps({'seed': seed, 'roomVarianceReduction': case['rois']['room']['total']['varianceReduction']}), flush=True)
    stationary = result['temporal'][0]['rois']
    for name in ['light-step', 'water-step', 'water-continuous', 'camera-pan', 'coverage-world', 'coverage-screen', 'coverage-reference-query']:
        case = a.root / name
        if name == 'water-step' and a.water_step:
            case = a.water_step
        if name == 'water-continuous' and a.water_continuous:
            case = a.water_continuous
        series = []
        for folder in snapshots(case):
            item = diagnostic(folder)
            raw = read(folder / 'qualityRaw.bin')
            filtered = read(folder / 'finalOutput.bin')
            item['rawMeanRGB'] = means(raw)
            item['filteredMeanRGB'] = means(filtered)
            if name == 'light-step' and item['frame'] >= 49:
                item['responseResidualByRoi'] = {}
                for roi in ROIS:
                    baseline = np.asarray(stationary[roi]['total']['filteredMeanRGB'])
                    residual = abs(np.asarray(item['filteredMeanRGB'][roi]) - .25 * baseline) / np.maximum(.75 * baseline, 1e-20)
                    item['responseResidualByRoi'][roi] = residual.tolist()
            if name == 'water-step' and item['frame'] in [49, 50, 51, 52]:
                control = read(frame_path(a.water_control, item['frame']) / 'finalOutput.bin')
                baseline = sum(load(frame_path(a.root / 'temporal-1337', item['frame']) / (f + '.bin'))[..., :3]
                               for f in ['qualityCaustic', 'qualityGlobal'])
                residuals = {}
                for roi, bounds in ROIS.items():
                    difference = region(filtered - control, bounds).astype(np.float64)
                    change = region(control - baseline, bounds).astype(np.float64)
                    residuals[roi] = float(np.linalg.norm(difference) / max(np.linalg.norm(change), 1e-20))
                item['responseResidualAgainstSpatialOnlyControl'] = residuals
            series.append(item)
        result['dynamic'][name] = series
        if name in ['light-step', 'water-step', 'water-continuous']:
            first = frame_path(case, 49)
            before = frame_path(case, 48)
            after = frame_path(case, 52)
            panel(a.output / f'{name}.png', [('Before / frame 48', read(before / 'finalOutput.bin')),
                  ('Change / frame 49', read(first / 'finalOutput.bin')), ('Frame 52', read(after / 'finalOutput.bin'))],
                  f'{name}; no NRD; exposure 0; water is a controlled vertex deformation')
    world = a.root / 'coverage-world'
    screen = a.root / 'coverage-screen'
    query = a.root / 'coverage-reference-query'
    result['coverageFastAgainstCompleteQuery'] = metrics(read(world / 'finalOutput.bin'), read(query / 'finalOutput.bin'))
    panel(a.output / 'coverage.png', [('Screen only', read(screen / 'finalOutput.bin')),
          ('World support', read(world / 'finalOutput.bin')), ('Complete query control', read(query / 'finalOutput.bin'))],
          'Q5 offscreen stress: camera translated 1.02 world units; 32 fresh batches')
    variance_pass = all(t['rois'][roi]['total']['varianceReduction'] >= .5 for t in result['temporal']
                        for roi in ['room', 'causticWall', 'contact'])
    light_first = next(x for x in result['dynamic']['light-step'] if x['frame'] == 49)
    water_first = next(x for x in result['dynamic']['water-step'] if x['frame'] == 49)
    result['gates'] = {'varianceAtLeast50PercentAllThreeSeedsAndSelectedRois': variance_pass,
        'light90PercentWithinFourFrames': all(max(light_first['responseResidualByRoi'][r]) <= .1 for r in ['room', 'causticWall', 'contact']),
        'waterImmediateHistoryReset': water_first['maximumHistoryAge'] == 1 and water_first['counters']['temporalAccepted'] == 0,
        'water90PercentWithinFourFramesAgainstSpatialOnlyTarget': all(water_first['responseResidualAgainstSpatialOnlyControl'][r] <= .1 for r in ['room', 'causticWall', 'contact']),
        'coverageNoUnexplainedMissingSupport': all(x['counters']['coverageMissing'] == 0 for name, series in result['dynamic'].items() if name != 'coverage-screen' for x in series)}
    result['limitations'] = ['Water response target is a contemporaneous spatial-only rendering of the deformed geometry, not an offline converged dynamic reference.',
        'Variance reduction is insufficient for acceptance if mean, detail or frame-rate gates fail.',
        'Capture-heavy case timings are evidence only, excluded from performance ranking.']
    result['analysisSourceSha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['verifiedFloatFields'] = list(FLOAT_EVIDENCE.values())
    (a.output / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(a.output), 'gates': result['gates']}))


if __name__ == '__main__':
    main()
