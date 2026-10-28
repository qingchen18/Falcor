"""Matched physical-scene comparisons, convergence curves and v6 preservation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from analyze_images import ROIS, read, metrics, srgb

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def report(case):
    return json.loads((case / 'result.json').read_text(encoding='utf-8'))


def sampling(case):
    r = report(case)
    q = r.get('qualitySspm', {})
    v = r.get('adaptiveSspm', {})
    return {'case': str(case.resolve()), 'seed': r['seed'], 'frames': r['frames'],
        'requestedPhotonsPerFrame': r['photonCount'], 'width': r['width'], 'height': r['height'],
        'nrd': r['denoise'], 'vr': r['vrEnabled'], 'camera': r['camera'],
        'photonEpoch': q.get('photonEpoch', v.get('generatedFrames')),
        'cumulativeEmitted': q.get('cumulativeEmitted', v.get('allocatedPhotons', 0) * v.get('generatedFrames', 0)),
        'totalPipelineGpuMsIncludingStartup': sum(x['pipelineGpuMs'] for x in r['performance'].get('timingFrames', [])),
        'ownedBytesEstimate': q.get('declaredOwnedBytesEstimate'),
        'sourceAllocationBuilds': q.get('sourceAllocationBuilds'),
        'settings': {k: q[k] for k in ['radiusC', 'radiusG', 'progressive', 'accumulate', 'splitCamera', 'nativeReceivers', 'worldFallback', 'fastQueries'] if k in q}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--independent-reference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    a.output.mkdir(parents=True)
    ref, ref2 = read(a.reference), read(a.independent_reference)
    results = []
    for seed in [1337, 2112, 4099]:
        old = a.evidence / ('stages/Q0-v6-aligned' if seed == 1337 else f'tuning-r16-retry/v6-aligned-{seed}')
        new = a.evidence / f'tuning-r16-retry/fine-{seed}'
        old_r, new_r = report(old), report(new)
        assert old_r['camera'] == new_r['camera'] and old_r['runtimeMaterials'] == new_r['runtimeMaterials']
        assert old_r['runtimeLights'] == new_r['runtimeLights'] and old_r['frames'] == new_r['frames'] == 128
        assert not old_r['denoise'] and not new_r['denoise'] and not new_r['vrEnabled']
        old_rgb, new_rgb = read(old / 'referenceMean.bin'), read(new / 'finalOutput.bin')
        variants = []
        for label, reference in [('seed1337-4096', ref), ('seed2112-2048', ref2)]:
            before, after = metrics(old_rgb, reference), metrics(new_rgb, reference)
            improvement = {roi: 1 - after[roi]['nrmse'] / max(before[roi]['nrmse'], 1e-20) for roi in ROIS}
            variants.append({'reference': label, 'v6': before, 'quality': after, 'nrmseReduction': improvement})
        results.append({'seed': seed, 'v6Sampling': sampling(old), 'qualitySampling': sampling(new), 'references': variants})
    stage_names = ['Q0-v6-aligned', 'Q1-camera', 'Q2-independent-fixed', 'Q3-continuous-progressive',
                   'Q4-own-reconstruction', 'Q5-world-coverage', 'Q6-fast-quality']
    stage_metrics = []
    sheet = Image.new('RGB', (1440, 4 * 820), '#161616')
    draw = ImageDraw.Draw(sheet)
    panels = [('PBRT SPPM 4096 (provisional)', ref)]
    for name in stage_names:
        case = a.evidence / 'stages' / name
        field = 'referenceMean' if name.startswith('Q0') else 'finalOutput'
        rgb = read(case / (field + '.bin'))
        stage_metrics.append({'stage': name, 'sampling': sampling(case), 'metrics': metrics(rgb, ref)})
        panels.append((name, rgb))
    for i, (name, rgb) in enumerate(panels):
        x, y = (i % 2) * 720, (i // 2) * 820
        draw.text((x + 12, y + 12), name, fill='white')
        room = Image.fromarray(srgb(rgb)).crop(tuple(ROIS['room'])).resize((720, 720))
        sheet.paste(room, (x, y + 40))
        if i:
            draw.text((x + 12, y + 775), f'128 batches | room nRMSE {stage_metrics[i - 1]["metrics"]["room"]["nrmse"]:.4f}', fill='white')
    sheet.save(a.output / 'Q0-Q6-stage-sheet.png')
    best = a.evidence / 'tuning-r16-retry/fine-512'
    best_rgb = read(best / 'finalOutput.bin')
    for count, candidate in [(128, read(a.evidence / 'tuning-r16-retry/fine-1337/finalOutput.bin')), (512, best_rgb)]:
        comparison = Image.new('RGB', (3 * 760, 820), '#161616')
        draw = ImageDraw.Draw(comparison)
        for i, (label, rgb) in enumerate([('v6 native, mean 128', panels[1][1]), (f'Quality {count}, fresh 200k/frame', candidate), ('PBRT SPPM 4096 (provisional)', ref)]):
            draw.text((i * 760 + 12, 12), label, fill='white')
            comparison.paste(Image.fromarray(srgb(rgb)).crop(tuple(ROIS['room'])).resize((760, 760)), (i * 760, 40))
        comparison.save(a.output / f'v6-quality-{count}-reference.png')
    curves = []
    for case, field in [(a.evidence / 'stages/Q0-v6-aligned', 'referenceMean'), (a.evidence / 'tuning-r16-retry/fine-1337', 'finalOutput'), (best, 'finalOutput')]:
        folders = sorted([*case.glob('frame-*'), case], key=lambda f: report(f)['frames'])
        for folder in folders:
            if not (folder / (field + '.bin')).exists():
                continue
            curves.append({'series': case.name, 'sampling': sampling(folder), 'metrics': metrics(read(folder / (field + '.bin')), ref)})
    frozen = ROOT / 'build/sspm-quality/v6-frozen-20261023'
    manifest = json.loads((frozen / 'manifest.json').read_text(encoding='utf-8'))
    preserved = []
    prefixes = ['source/Source/HRender/Shaders/SSPMAdaptiveV6/', 'source/Source/HRender/Shaders/VBufferPMV6/',
                'source/Source/HRender/Passes/AdaptiveSSPMV6.', 'source/Source/HRender/Passes/ReceiverPatches.',
                'source/Source/HRender/Passes/VBufferPM.']
    for entry in manifest['files']:
        if any(entry['path'].startswith(prefix) for prefix in prefixes):
            current = ROOT / entry['path'].removeprefix('source/')
            preserved.append({'path': str(current), 'originalSha256': entry['sha256'], 'currentSha256': sha(current),
                              'identical': sha(current) == entry['sha256']})
    original = ROOT / 'build/sspm-quality/Q0-v6-native'
    repeated = a.evidence / 'validation-r16/v6-preservation'
    preservation_metrics = metrics(read(repeated / 'finalOutput.bin'), read(original / 'finalOutput.bin'))
    preservation = {'frozenExecutableSha256': sha(frozen / 'runtime/HRenderNew.exe'),
        'frozenExecutableMatchesOriginal': sha(frozen / 'runtime/HRenderNew.exe') == manifest['executableSha256'],
        'coreFiles': preserved, 'allCoreFilesIdentical': bool(preserved) and all(x['identical'] for x in preserved),
        'native64FrameRepeat': preservation_metrics, 'repeatNrmseBelow1eMinus5': preservation_metrics['full']['nrmse'] < 1e-5,
        'scope': 'Original frozen runtime executable and v6 transport/query source; shared app/CMake intentionally extended; transient runtime logs/cache excluded'}
    gates = {roi: all(x['references'][0]['nrmseReduction'][roi] >= .3 for x in results) for roi in ROIS}
    output = {'reference': str(a.reference.resolve()), 'referenceSha256': sha(a.reference),
        'independentReference': str(a.independent_reference.resolve()), 'matched128BatchPairs': results,
        'nrmseAtLeast30PercentReductionAllThreeSeedsByRoi': gates,
        'best512': {'sampling': sampling(best), 'metrics': metrics(best_rgb, ref)},
        'stages': stage_metrics, 'qualityVersusMeasuredCumulativeGpuTime': curves, 'v6Preservation': preservation,
        'limitations': ['Reference remains provisional; local 1-2 percent disagreement is separately measured.',
            'Convergence curves expose sampling and GPU-time costs; sparse checkpoints are not interpolated into an exact equal-time comparison.',
            'Shared app extensions do not alter the preserved v6 core; original runnable snapshot remains available.']}
    (a.output / 'metrics.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'roomReductions': [x['references'][0]['nrmseReduction']['room'] for x in results],
        'roiGates': gates, 'preserved': preservation['allCoreFilesIdentical'], 'repeatNrmse': preservation_metrics['full']['nrmse']}))


if __name__ == '__main__':
    main()
