"""Linear-HDR sampling variance and complete render-pass timing analysis."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/quality'))
from analyze_images import read, ROIS, srgb


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def relative(a, b):
    return float(np.sqrt(np.sum((a.astype('f8')-b)**2)/max(np.sum(b.astype('f8')**2), 1e-20)))


def image_difference(a, b, tolerance=2e-6):
    return {'relativeL2': relative(a, b), 'maxAbs': float(abs(a-b).max()), 'passed': relative(a, b) < tolerance}


def distribution(values):
    a = np.asarray(values, dtype='f8')
    assert len(a) and np.isfinite(a).all() and np.all(a > 0)
    return {'samples': len(a), 'p50': float(np.median(a)), 'p95': float(np.percentile(a, 95)), 'mean': float(a.mean())}


def analyze_sweep(out):
    jobs = load(out/'sweep-commands.json')
    assert len(load(out/'sweep-status.json')) == len(jobs)
    results = {}
    for variant in dict.fromkeys(j['variant'] for j in jobs):
        results[variant] = {}
        for component in ['global', 'caustic']:
            matches = [j for j in jobs if j['variant'] == variant and j['component'] == component and '-s' in j['name']]
            if len(matches) != 3:
                continue
            images = np.stack([read(Path(j['directory'])/'finalOutput.exr') for j in matches])
            regions = {}
            for roi in ['room', 'causticWall', 'waterEdge', 'contact', 'floorDetail']:
                x0, y0, x1, y1 = ROIS[roi]
                a = images[:, y0:y1, x0:x1].astype('f8')
                average = a.mean(0)
                variance = float(a.var(0, ddof=1).mean())
                regions[roi] = {'variance': variance, 'meanRGB': a.mean(axis=(0, 1, 2)).tolist(),
                                'relativeRmsNoise': float(np.sqrt(variance/max(np.mean(average**2), 1e-20))),
                                'zeroCounts': [int(np.all(x == 0, axis=-1).sum()) for x in a]}
                if variant != 'reference':
                    base = results['reference'][component]['regions'][roi]
                    regions[roi].update(varianceReduction=1-variance/base['variance'],
                        meanChangeRGB=(np.array(regions[roi]['meanRGB'])/np.array(base['meanRGB'])-1).tolist())
            results[variant][component] = {'regions': regions, 'seeds': [j['seed'] for j in matches],
                 'counters': [load(Path(j['directory'])/'result.json')['sspm'] for j in matches]}
    proof = {'baselineParity': image_difference(read(out/'sweep/reference-both/finalOutput.exr'), read(out/'pre-baseline/finalOutput.exr')),
             'rrCausticPrefix': image_difference(read(out/'sweep/rr1-caustic-control/finalOutput.exr'), read(out/'sweep/reference-caustic-s1337/finalOutput.exr')),
             'strataRrCausticPrefix': [image_difference(read(out/f'sweep/strata-caustic-s{s}/finalOutput.exr'),
                                              read(out/f'sweep/balanced-caustic-s{s}/finalOutput.exr')) for s in [1337, 2112, 4099]]}
    assert proof['baselineParity']['passed'] and proof['rrCausticPrefix']['passed']
    assert all(r['passed'] for r in proof['strataRrCausticPrefix'])
    final = out/'final'
    final.mkdir(exist_ok=True)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 22)
    labels = [('reference', 'Original S2'), ('retention100', '100% Global retention'), ('strata', 'Retention + light strata'),
              ('rr1', 'Retention + max RGB RR'), ('balanced', 'Retention + strata + RR'), ('rr2', 'Retention + later RR')]
    panel = Image.new('RGB', (1530, 1120), '#111827')
    draw = ImageDraw.Draw(panel)
    for i, (variant, label) in enumerate(labels):
        path = out/f'sweep/{variant}-global-s1337/finalOutput.exr'
        if not path.exists():
            continue
        x, y = (i % 3)*510, (i // 3)*560
        im = Image.fromarray(srgb(read(path))).crop(tuple(ROIS['room'])).resize((510, 510), Image.Resampling.LANCZOS)
        panel.paste(im, (x, y+50))
        draw.text((x+10, y+12), label, font=font, fill='white')
    panel.save(final/'Global-sampling-stages.png')
    caustic = Image.new('RGB', (1360, 730), '#111827')
    draw = ImageDraw.Draw(caustic)
    for i, (variant, label) in enumerate([('reference', 'Original Caustic'), ('strata', 'Stratified emission Caustic')]):
        im = Image.fromarray(srgb(read(out/f'sweep/{variant}-caustic-s1337/finalOutput.exr'))).crop(tuple(ROIS['room']))
        caustic.paste(im.resize((680, 680), Image.Resampling.LANCZOS), (i*680, 50))
        draw.text((i*680+12, 12), label, font=font, fill='white')
    caustic.save(final/'Caustic-sampling-stages.png')
    return {'variants': results, 'contracts': proof,
            'scope': 'Three independent photon seeds at fixed camera; linear RGB per-pixel sample variance. No exposure fit, history, image denoising, or kernel change.'}


def analyze_performance(out, phase='performance'):
    jobs = load(out/(phase+'-commands.json'))
    assert len(load(out/(phase+'-status.json'))) == len(jobs)
    results = []
    for job in jobs:
        if job['frames'] == 1:
            continue
        r = load(Path(job['directory'])/'result.json')
        p = r['performance']
        row = {'name': job['name'], 'variant': job['variant'], 'profiled': p['gpuProfiling'], 'windowed': job.get('windowed', False)}
        if p['gpuProfiling']:
            assert [x['frame'] for x in p['timingFrames']] == list(range(1, job['frames']+1))
            for frame in p['timingFrames']:
                assert abs(frame['pipelineGpuMs']-sum(x['gpuMs'] for x in frame['passes'])) < 1e-6
            kept = [x for x in p['timingFrames'] if x['frame'] > 48]
            row['gpuMs'] = distribution([x['pipelineGpuMs'] for x in kept])
            row['passes'] = {name: distribution([next(v['gpuMs'] for v in x['passes'] if v['name'] == name) for x in kept])
                             for name in [v['name'] for v in kept[0]['passes']]}
        row['appFrameMs'] = distribution([x['appFrameMs'] for x in p['appFrameIntervals'] if x['completedFrame'] > 48])
        results.append(row)
    summary = []
    for variant in dict.fromkeys(j['variant'] for j in jobs):
        runs = [x for x in results if x['variant'] == variant and x['profiled']]
        if len(runs) == 3:
            summary.append({'variant': variant, 'p50GpuMs': float(np.median([x['gpuMs']['p50'] for x in runs])),
                            'p95GpuMs': float(np.median([x['gpuMs']['p95'] for x in runs])),
                            'runP50Range': [min(x['gpuMs']['p50'] for x in runs), max(x['gpuMs']['p50'] for x in runs)]})
    return {'cases': results, 'summary': summary,
            'scope': '1920x1080, 3M primary photons, each frame freshly traced, camera step z .001, 48 warmup frames. GPU pass sum excludes presentation; headless and windowed unprofiled frame intervals reported separately.'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['sweep', 'performance', 'final', 'contracts', 'matched'], required=True)
    p.add_argument('--candidate', default='balanced')
    a = p.parse_args()
    out = a.output.resolve()
    target = out/'metrics.json'
    m = load(target) if target.exists() else {}
    if a.phase == 'sweep':
        m['sweep'] = analyze_sweep(out)
    elif a.phase == 'performance':
        m['performance'] = analyze_performance(out)
    elif a.phase == 'matched':
        m['matched'] = analyze_performance(out, 'matched')
        jobs = load(out/'matched-commands.json')
        m['matched']['candidatePhotonCount'] = next(j['photons'] for j in jobs if j['variant'] == a.candidate)
        m['matched']['scope'] = 'Approximate equal-GPU-time validation: original 3M primary photons versus the recorded reduced candidate budget. Same 1920x1080 moving-camera timing path; three interleaved runs. Actual timings, not an assumed exact match, determine the comparison.'
        images = np.stack([read(out/f'matched/{a.candidate}-both-s{s}/finalOutput.exr') for s in [1337, 2112, 4099]])
        m['matched']['quality'] = {}
        for roi in ['room', 'causticWall', 'waterEdge', 'contact', 'floorDetail']:
            x0, y0, x1, y1 = ROIS[roi]
            subset = images[:, y0:y1, x0:x1].astype('f8')
            variance = float(subset.var(0, ddof=1).mean())
            base = m['combinedQuality']['reference'][roi]
            m['matched']['quality'][roi] = {'variance': variance,
                'varianceReduction': 1-variance/base['variance'],
                'meanChangeRGB': (subset.mean(axis=(0, 1, 2))/np.array(base['meanRGB'])-1).tolist()}
    else:
        jobs = load(out/(a.phase+'-commands.json'))
        assert len(load(out/(a.phase+'-status.json'))) == len(jobs)
        m[a.phase] = []
        for job in jobs:
            case = Path(job['directory'])
            rgb = read(case/'finalOutput.exr')
            r = load(case/'result.json')
            m[a.phase].append({'name': job['name'], 'settings': r['photonNoiseReduction'],
                              'meanRGB': rgb.astype('f8').mean(axis=(0, 1)).tolist(),
                              'maxRGB': float(rgb.max()), 'camera': r['camera'], 'vbuffer': r['vbuffer'], 'sspm': r['sspm']})
        if a.phase == 'final':
            m['combinedQuality'] = {}
            for variant in ['reference', a.candidate]:
                images = np.stack([read(out/f'final/{variant}-both-s{s}/finalOutput.exr') for s in [1337, 2112, 4099]])
                m['combinedQuality'][variant] = {}
                for roi in ['room', 'causticWall', 'waterEdge', 'contact', 'floorDetail']:
                    x0, y0, x1, y1 = ROIS[roi]
                    subset = images[:, y0:y1, x0:x1].astype('f8')
                    m['combinedQuality'][variant][roi] = {'variance': float(subset.var(0, ddof=1).mean()),
                        'meanRGB': subset.mean(axis=(0, 1, 2)).tolist()}
            panel = Image.new('RGB', (2040, 1080), '#111827')
            draw = ImageDraw.Draw(panel)
            font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 27)
            for i, (variant, label) in enumerate([('reference', 'Original S2'), (a.candidate, 'Improved single-frame photon sampling')]):
                im = Image.fromarray(srgb(read(out/f'final/{variant}-both-s1337/finalOutput.exr'))).crop(tuple(ROIS['room']))
                panel.paste(im, (1020*i, 60))
                draw.text((1020*i+15, 12), label, font=font, fill='white')
            panel.save(out/'final/Final-comparison.png')
        else:
            m['contractChecks'] = {}
            for variant in ['reference', a.candidate]:
                u, v = read(out/f'contracts/light-step-{variant}/finalOutput.exr'), read(out/f'contracts/light-cold-{variant}/finalOutput.exr')
                m['contractChecks']['light-'+variant] = image_difference(u, v)
                u = read(out/f'contracts/QualityLambertPlane-{variant}/finalOutput.exr')
                v = read(out/f'contracts/RealtimeLambertTessellated-{variant}/finalOutput.exr')
                m['contractChecks']['triangulation-'+variant] = image_difference(u, v, .001)
                u = read(out/f'contracts/AdaptiveThinSheetBacklight-{variant}/finalOutput.exr')
                m['contractChecks']['thinSheetBackface-'+variant] = {'maxRGB': float(u.max()),
                    'passed': bool(u.max() < 1e-6),
                    'scope': 'Physical boundary diagnostic. Shared legacy screen-depth-only deposit can leak backside flux; sampling reduction does not repair it.'}
    save(target, m)
    print(json.dumps({'phase': a.phase, 'metrics': str(target)}, indent=2))
    if a.phase == 'sweep':
        for variant, components in m['sweep']['variants'].items():
            print(variant, json.dumps({c: x['regions']['room'] for c, x in components.items()}))
    if a.phase == 'performance':
        print(json.dumps(m['performance']['summary'], indent=2))


if __name__ == '__main__':
    main()
