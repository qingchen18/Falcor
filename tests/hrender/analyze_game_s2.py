"""Fixed-exposure S2 evidence; camera failures and photon holes stay separate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/quality'))
from analyze_images import read, metrics, srgb, ROIS, OpenEXR


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rgba(path):
    if path.suffix == '.bin':
        value = np.fromfile(path, dtype='<f4').reshape(1080, 1920, 4)
    else:
        with OpenEXR.File(str(path), separate_channels=True) as image:
            value = np.stack([image.channels()[c].pixels for c in 'RGBA'], axis=-1)
    assert value.shape == (1080, 1920, 4) and np.isfinite(value).all(), path
    return value


def relative(a, b):
    return float(np.sqrt(np.sum((a.astype('f8')-b)**2)/max(np.sum(b.astype('f8')**2), 1e-20)))


def black_counts(case, reference=None):
    rgb = read(case/'finalOutput.exr')
    room = np.zeros((1080, 1920), bool)
    room[26:1046, 450:1470] = True
    zero = np.max(abs(rgb), axis=-1) <= 1e-8
    value = {'roomPixels': int(room.sum()), 'roomExactZero': int(np.sum(room & zero)),
             'meanRGB': rgb[room].astype('f8').mean(0).tolist(),
             'scope': 'Fixed room rectangle includes boundaries and physical zero-radiance paths; not all zeros are defects.'}
    if (case/'gPosW.exr').exists():
        terminal = rgba(case/'gPosW.exr')[..., 3] > .5
        atlas = rgba(case/'gDiffuseDepth.exr')[..., 3] < 1
        value.update({'terminalPixels': int(np.sum(room & terminal)),
                      'zeroWithTerminal': int(np.sum(room & zero & terminal)),
                      'zeroWithoutTerminal': int(np.sum(room & zero & ~terminal)),
                      'pinholeAtlasWithoutCameraTerminal': int(np.sum(room & atlas & ~terminal))})
    if reference is not None:
        lum = rgb @ np.array([.2126, .7152, .0722])
        ref = reference @ np.array([.2126, .7152, .0722])
        lit = room & (ref >= .05)
        dark = lit & (lum <= .01) & (lum < .1*ref)
        value.update({'referenceLitPixels': int(lit.sum()), 'referenceLitExactZero': int(np.sum(lit & zero)),
                      'referenceLitDarkOutliers': int(dark.sum()),
                      'darkDefinition': 'Reference Y >= .05; candidate Y <= .01 and < .1 reference; no exposure fit.'})
    return value


def contracts(root):
    legacy = root/'sanity/legacy'
    control = root/'sanity/control'
    candidate = root/'continuity/deterministic'
    before = read(root/'scratch/pre-legacy/finalOutput.bin')
    after = read(legacy/'finalOutput.exr')
    plain = read(control/'finalOutput.exr')
    # Two FP16 multiplicands: conservatively allow a full ULP per conversion,
    # plus a small absolute floor for subnormals and final FP32 arithmetic.
    half_product_bound = (1+2**-10)**2-1
    quantization_bound = half_product_bound*abs(plain)+2**-20
    result = {'baselinePreserved': {'maxAbs': float(abs(after-before).max()),
              'relativeL2': relative(after, before), 'passed': bool(np.array_equal(after, before))},
              'gameControl': {'maxAbs': float(abs(plain-after).max()), 'relativeL2': relative(plain, after),
              'passed': bool(np.all(abs(plain-after) <= quantization_bound)),
              'quantizationRelativeBound': half_product_bound, 'quantizationAbsoluteFloor': 2**-20,
              'explanation': 'Legacy composition passes through RGBA16Float; game composition reads RGBA32Float.'},
              'historical': {}, 'glass': {}, 'tir': {}}
    for label, case in [('legacy', legacy), ('control', control), ('radianceWeighted', root/'sanity/weighted'),
                        ('deterministicThesis', candidate)]:
        result['historical'][label] = {'black': black_counts(case), 'vbuffer': load(case/'result.json')['vbuffer'],
                                      'sspm': load(case/'result.json')['sspm']}
    for phase, label in [('sanity', 'radianceWeighted'), ('continuity', 'deterministicThesis')]:
        glass = root/phase/'glass-slab'
        actual = read(glass/'finalOutput.exr')[536:544, 956:964].astype('f8').mean(axis=(0, 1))
        ior = next(m['ior'] for m in load(glass/'result.json')['runtimeMaterials'] if m['name'] == 'OpticalSlab')
        F = ((ior-1)/(ior+1))**2
        expected = .5*(1-F)**2 if phase == 'sanity' else .5
        result['glass'][label] = {'meanRGB': actual.tolist(), 'expected': expected, 'ior': ior,
                                 'relativeError': (actual/expected-1).tolist(),
                                 'passed': bool(np.max(abs(actual/expected-1)) < .001),
                                 'scope': 'Central 8x8, first-order Fresnel radiance for policy 1; biased thesis weight for policy 2. No internal-reflection sum.'}
        tir = root/phase/'total-internal-reflection'
        info = rgba(tir/'gPathInfo.exr')[536:544, 956:964]
        rgb = read(tir/'finalOutput.exr')[536:544, 956:964]
        passed = np.all(info[..., 0] == 10) and np.all(info[..., 2] == 0) and np.all(info[..., 3] == -5) and np.all(rgb == 0)
        result['tir'][label] = {'centerPathLength': np.unique(info[..., 0]).tolist(),
                               'centerTransmissionCount': np.unique(info[..., 2]).tolist(),
                               'centerTermination': np.unique(info[..., 3]).tolist(), 'passed': bool(passed),
                               'scope': 'Central 8x8 trapped TIR path reaches depth cap with no transmission; black is expected here. This does not certify off-axis fixture paths.'}
    result['passed'] = (result['baselinePreserved']['passed'] and result['gameControl']['passed']
                        and all(x['passed'] for x in result['glass'].values())
                        and all(x['passed'] for x in result['tir'].values()))
    return result


def quality(root, reference):
    result = []
    for job in load(root/'quality-commands.json'):
        case = Path(job['directory'])
        if not (case/'result.json').exists():
            continue
        report = load(case/'result.json')
        rgb = read(case/'finalOutput.exr')
        ref = reference if job['scene'] == 'calibration' else None
        row = {key: job[key] for key in ['name', 'variant', 'scene', 'seed', 'photons']}
        row.update({'black': black_counts(case, ref), 'vbuffer': report['vbuffer'], 'photonCounters': report['sspm'],
                    'finalSha256': sha(case/'finalOutput.exr')})
        if ref is not None:
            row['referenceMetrics'] = metrics(rgb, ref)
        result.append(row)
    return result


def distribution(values):
    a = np.asarray(values, dtype='f8')
    assert len(a) and np.isfinite(a).all() and np.all(a > 0)
    return {'samples': len(a), 'p50': float(np.median(a)), 'p95': float(np.percentile(a, 95)),
            'mean': float(a.mean()), 'maximum': float(a.max())}


def performance(root):
    results = []
    for job in load(root/'performance-commands.json'):
        case = Path(job['directory'])
        if not (case/'result.json').exists():
            continue
        report = load(case/'result.json')
        p = report['performance']
        warmup = max(48, p['warmupFrames'])
        row = {key: job[key] for key in ['name', 'variant', 'photons']}
        assert report['sspm']['generatedFrames'] == report['frames']
        assert not report['denoise'] and not report['vrEnabled']
        times = p['timingFrames']
        if times:
            assert [t['frame'] for t in times] == list(range(1, report['frames']+1))
            for t in times:
                assert abs(t['pipelineGpuMs']-sum(x['gpuMs'] for x in t['passes'])) < 1e-6
            kept = [t for t in times if t['frame'] > warmup]
            row['pipelineGpuMs'] = distribution([t['pipelineGpuMs'] for t in kept])
            names = [x['name'] for x in kept[0]['passes']]
            row['passesGpuMs'] = {name: distribution([next(x['gpuMs'] for x in t['passes'] if x['name'] == name) for t in kept]) for name in names}
        row['appFrameMs'] = distribution([t['appFrameMs'] for t in p['appFrameIntervals'] if t['completedFrame'] > warmup])
        row['gpuProfiling'] = p['gpuProfiling']
        scene_times = {t['frame']: t['sceneUpdateGpuMs'] for t in p['sceneUpdateTimingFrames'] if t['frame'] > warmup}
        if scene_times:
            row['sceneUpdateGpuMs'] = distribution(list(scene_times.values()))
            row['renderPlusSceneGpuMs'] = distribution([t['pipelineGpuMs']+scene_times[t['frame']] for t in kept])
        results.append(row)
    summary = []
    for photons in [200000, 3000000]:
        for variant in ['legacy', 'deterministic', 'weighted']:
            group = [r for r in results if r['photons'] == photons and r['variant'] == variant and r['gpuProfiling']]
            if len(group) == 3:
                summary.append({'photons': photons, 'variant': variant,
                                'medianOfRunP50GpuMs': float(np.median([r['pipelineGpuMs']['p50'] for r in group])),
                                'medianOfRunP95GpuMs': float(np.median([r['pipelineGpuMs']['p95'] for r in group])),
                                'runP50Range': [min(r['pipelineGpuMs']['p50'] for r in group), max(r['pipelineGpuMs']['p50'] for r in group)]})
    return {'cases': results, 'summary': summary,
            'scope': 'Three interleaved runs; 48 warmup frames removed. GPU = sum of render passes, not complete application frame; scene update separate. Unprofiled headless frame intervals are not windowed game FPS.'}


def panel(root):
    final = root/'final'
    final.mkdir(exist_ok=True)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 26)
    canvas = Image.new('RGB', (2040, 1090), '#111827')
    draw = ImageDraw.Draw(canvas)
    for i, (label, path) in enumerate([
            ('Thesis port | first frame | 3M photons', root/'sanity/legacy/finalOutput.exr'),
            ('S2 candidate | no NRD / no history | 3M', root/'continuity/deterministic/finalOutput.exr')]):
        rgb = read(path)
        canvas.paste(Image.fromarray(srgb(rgb)).crop(tuple(ROIS['room'])), (i*1020, 70))
        draw.text((i*1020+16, 12), label, font=font, fill='white')
        draw.text((i*1020+16, 42), 'Same 1920x1080 render; room crop; fixed exposure', font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 19), fill='#cbd5e1')
    canvas.save(final/'S2-single-frame-comparison.png')


def motion_panels(root):
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 24)
    groups = [('S2-motion-endpoints.png', [('Near - thesis', 'near-legacy'), ('Near - S2', 'near-deterministic'),
                                         ('Far - thesis', 'far-legacy'), ('Far - S2', 'far-deterministic')]),
              ('S2-scene-changes.png', [('Unchanged - S2', 'unchanged-deterministic'), ('Light x 0.25 - next frame', 'light-step'),
                                       ('Water warp - next frame', 'water-step'), ('Light + water - next frame', 'combined-step')])]
    for filename, cases in groups:
        canvas = Image.new('RGB', (1920, 1160), '#111827')
        draw = ImageDraw.Draw(canvas)
        for i, (label, case) in enumerate(cases):
            x, y = (i % 2)*960, (i // 2)*580
            im = Image.open(root/'motion'/case/'desktop-preview.png').convert('RGB')
            assert im.size == (1920, 1080)
            canvas.paste(im.resize((960, 540), Image.Resampling.LANCZOS), (x, y+40))
            draw.text((x+16, y+8), label, font=font, fill='white')
        canvas.save(root/'final'/filename)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--section', choices=['contracts', 'quality', 'performance', 'motion'], required=True)
    a = p.parse_args()
    root = a.root.resolve()
    destination = root/'metrics.json'
    result = load(destination) if destination.exists() else {'contract': '1920x1080; fresh single-frame photons; no NRD/image denoising/radiance history; fixed exposure.'}
    if a.section == 'contracts':
        result['contracts'] = contracts(root)
        panel(root)
    elif a.section == 'quality':
        refpath = ROOT/'build/sspm-quality/Q0-reference-seed1337-4096/water.exr'
        result['reference'] = {'path': str(refpath), 'sha256': sha(refpath), 'status': 'Provisional PBRT high-sample reference, not certified converged. Calibration scene only.'}
        result['quality'] = quality(root, read(refpath))
    elif a.section == 'performance':
        result['performance'] = performance(root)
    else:
        result['motion'] = []
        for job in load(root/'motion-commands.json'):
            case = Path(job['directory'])
            if not (case/'result.json').exists():
                continue
            report = load(case/'result.json')
            result['motion'].append({'name': job['name'], 'camera': report['camera'],
                                     'frames': report['frames'], 'generatedFrames': report['sspm']['generatedFrames'],
                                     'black': black_counts(case), 'vbuffer': report['vbuffer'],
                                     'controlledLightChange': report.get('controlledLightChange'),
                                     'controlledWaterChange': report.get('controlledWaterChange'),
                                     'finalSha256': sha(case/'finalOutput.exr')})
        result['dynamicContracts'] = {}
        for kind in ['light', 'water', 'combined']:
            step = root/'motion'/(kind+'-step')
            cold = root/'motion'/(kind+'-cold')
            u, v = read(step/'finalOutput.exr'), read(cold/'finalOutput.exr')
            r = load(step/'result.json')
            if kind in ['light', 'combined']:
                assert r['controlledLightChange']['frame'] == 2
                assert np.allclose(r['runtimeLights'][0]['intensity'], [2, 2, 2])
            if kind in ['water', 'combined']:
                assert r['controlledWaterChange']['latestFrame'] == 2 and r['controlledWaterChange']['meshCount'] > 0
            result['dynamicContracts'][kind] = {'relativeL2': relative(u, v), 'maxAbs': float(abs(u-v).max()),
                                                 'passed': relative(u, v) < 1e-4,
                                                 'scope': 'Changed second frame equals a fresh render of the same state and reset sample index; float atomics may reorder.'}
        for variant, earlier in [('legacy', root/'sanity/legacy'), ('deterministic', root/'continuity/deterministic')]:
            u = read(root/'motion'/('unchanged-'+variant)/'finalOutput.exr')
            v = read(earlier/'finalOutput.exr')
            result['dynamicContracts']['postBuild-'+variant] = {'relativeL2': relative(u, v), 'maxAbs': float(abs(u-v).max()),
                                                                 'passed': relative(u, v) < 1e-6}
        motion_panels(root)
    save(destination, result)
    # Every parsed image has a checksum before disposable diagnostics are removed.
    captures = [{'path': str(x.relative_to(root)), 'bytes': x.stat().st_size, 'sha256': sha(x)}
                for x in root.rglob('*.exr')]
    existing = {x['path']: x for x in load(root/'capture-hashes.json')} if (root/'capture-hashes.json').exists() else {}
    existing.update({x['path']: x for x in captures})
    save(root/'capture-hashes.json', list(existing.values()))
    if a.section == 'contracts':
        assert result['contracts']['passed'], 'Camera/control contracts failed; inspect metrics.json.'
    if a.section == 'motion':
        assert all(x['passed'] for x in result['dynamicContracts'].values()), 'Dynamic replay failed; inspect metrics.json.'
    print(json.dumps({'section': a.section, 'output': str(destination),
                      'summary': result[a.section] if a.section == 'contracts' else 'recorded'}, indent=2))


if __name__ == '__main__':
    main()
