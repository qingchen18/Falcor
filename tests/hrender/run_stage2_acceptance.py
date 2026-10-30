"""Stage 2 正式验收：固定种子、交错计时、回归与动态。只留阶段最终图。"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from run_stage2 import ROOT, RUNTIME, run, save, sources, sha

sys.path.insert(0, str(ROOT / 'tools/quality'))
from analyze_images import read, ROIS


def difference(a, b):
    a, b = a.astype('f8'), b.astype('f8')
    zeros = (np.max(b, 2) > 1e-6) & (np.max(a, 2) == 0)
    y, x = np.nonzero(zeros)
    return {'relativeL2': float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)),
            'maxAbs': float(np.max(np.abs(a - b))),
            'newZeroPixels': len(x),
            'newZeroBoundsXYXY': [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1] if len(x) else None,
            'newZeroFirstCoordinatesXY': list(zip(x[:128].tolist(), y[:128].tolist()))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--variants', type=Path, required=True)
    p.add_argument('--phase', choices=['quality', 'performance', 'contracts', 'dynamic', 'app'], required=True)
    p.add_argument('--window-app', action='store_true')
    p.add_argument('--reference-root', type=Path)
    a = p.parse_args()
    out = a.output.resolve()
    references = a.reference_root.resolve() if a.reference_root else out
    variants = json.loads(a.variants.read_text(encoding='utf-8'))
    assert list(variants) == ['stage1', 'stage2']
    frozen, executable = sources(), sha(RUNTIME / 'HRenderNew.exe')
    provenance = out / f'acceptance-{a.phase}-provenance.json'
    assert not provenance.exists()
    save(provenance, {'sourceHashes': frozen, 'executableSha256': executable,
                      'variants': variants, 'windowApp': a.window_app})

    def cli(*arguments):
        subprocess.run([sys.executable, str(ROOT / 'tests/hrender/run_stage2.py'), '--output', str(out),
                        '--variants', str(a.variants), *arguments], cwd=ROOT, check=True)

    if a.phase == 'quality':
        cli('--label', 'final-quality', '--phase', 'quality', '--seeds', '8', '--sequence', '--keep-cold-proof',
            '--reference', str(references / 'reference-independent-512/captures/referenceMean.exr'),
            '--secondary-reference', str(references / 'reference-512/captures/referenceMean.exr'))
        same = {k: dict(v, photons=variants['stage2']['photons']) for k, v in variants.items()}
        save(out / 'same-photon-caustic.json', same)
        subprocess.run([sys.executable, str(ROOT / 'tests/hrender/run_stage2.py'), '--output', str(out),
                        '--variants', str(out / 'same-photon-caustic.json'), '--label', 'final-caustic',
                        '--phase', 'quality', '--seeds', '8', '--sequence', '--component', 'caustic'], cwd=ROOT, check=True)
        c0 = np.load(out / 'rolling/stage1-mean.npy')
        c1 = np.load(out / 'rolling/stage2-mean.npy')
        save(out / 'caustic-mean-parity.json', difference(c1, c0))
    elif a.phase == 'performance':
        fair = dict(variants)
        fair['stage1-nostats'] = dict(variants['stage1'], args=variants['stage1']['args'] + ['--game-statistics-mode', '0'])
        save(out / 'fair-performance.json', fair)
        subprocess.run([sys.executable, str(ROOT / 'tests/hrender/run_stage2.py'), '--output', str(out),
                        '--variants', str(out / 'fair-performance.json'), '--label', 'final',
                        '--phase', 'performance', '--repeats', '3', '--frames', '192'], cwd=ROOT, check=True)
    elif a.phase == 'contracts':
        results = {}
        plane_proof = out / 'emission-correction.json'
        if plane_proof.is_file():
            proof = json.loads(plane_proof.read_text(encoding='utf-8'))
            assert proof['sourceHashes'] == frozen and proof['executableSha256'] == executable
            results['plane'] = {'difference': proof['corrected'],
                                'reusedRuns': ['emission-plane-stage1', 'emission-plane-stage2'],
                                'scope': 'Identical frozen source, seed, photons and resolution; reuse the already passed plane verification.'}
        cases = [('main', None, None, []), ('near', None, None, ['--camera-offset-z', '-.25']),
                 ('far', None, None, ['--camera-offset-z', '.25']),
                 ('plane', 'QualityLambertPlane.pyscene', 2600000, []),
                 ('tessellated', 'RealtimeLambertTessellated.pyscene', 2600000, []),
                 ('thin', 'AdaptiveThinSheetBacklight.pyscene', 2600000, []),
                 ('occlusion', 'RealtimeLambertOcclusion.pyscene', 2600000, []),
                 ('split', 'AdaptiveSplitSurface.pyscene', 2600000, [])]
        for label, scene, photons, extra in cases:
            if label == 'plane' and plane_proof.is_file():
                continue
            images = {}
            for name, original in variants.items():
                config = dict(original)
                if scene:
                    config['scene'] = 'tests/hrender/fixtures/' + scene
                if photons:
                    config['photons'] = photons
                report = run(out, f'contract-{label}-{name}', config, capture=True, extra=extra)
                images[name] = read(out / 'rolling/finalOutput.exr')
                target = out / 'final' / (name + '-composite.png' if label == 'main' else f'contract-{label}-{name}.png')
                shutil.copy2(out / 'rolling/desktop-preview.png', target)
                if label == 'main':
                    shutil.copy2(out / 'rolling/finalOutput.exr', out / 'final' / (name + '-composite.exr'))
                results.setdefault(label, {})[name] = {'meanRGB': images[name].astype('f8').mean((0, 1)).tolist(),
                                                       'resourcePayload': report['sspmSurfaceResources']['payloadBytes']}
            results[label]['difference'] = difference(images['stage2'], images['stage1'])
            if results[label]['difference']['newZeroPixels']:
                mask = (images['stage1'].max(2) > 1e-6) & (images['stage2'].max(2) == 0)
                Image.fromarray(np.uint8(mask) * 255).save(out / 'final' / f'contract-{label}-new-zero-mask.png')
        for kind in ['camera', 'light', 'water']:
            images = {}
            for label, frames in [('step', 2), ('cold', 1)]:
                if kind == 'camera':
                    extra = ['--move-at-frame', '2'] if frames == 2 else ['--camera-offset-x', '.02']
                else:
                    extra = [f'--{kind}-change-at-frame', str(frames)]
                run(out, f'cold-{kind}-{label}', variants['stage2'], frames=frames, capture=True, extra=extra)
                images[label] = read(out / 'rolling/finalOutput.exr')
            results[kind + 'Cold'] = difference(images['step'], images['cold'])
        for name in variants:
            run(out, f'cold-seed-{name}', variants[name], seed=2112, capture=True, extra=['--global-only'])
            cold = read(out / 'rolling/finalOutput.exr')
            batch = read(out / 'final' / f'final-quality-{name}-cold-s2112.exr')
            results[name + 'SeedBatchParity'] = difference(batch, cold)
        run(out, 'lifecycle-stage2', variants['stage2'], frames=6, extra=['--exercise-lifecycle'])
        save(out / 'contracts.json', results)
    elif a.phase == 'dynamic':
        for kind, extra in [('water', ['--water-motion', '--water-change-at-frame', '1']),
                            ('light', ['--light-change-at-frame', '96', '--light-scale', '.7'])]:
            for name, config in variants.items():
                run(out, f'dynamic-{kind}-{name}', config, frames=192,
                    extra=extra + ['--profile-gpu', '--benchmark-warmup', '48'])
    else:
        for kind, extra in [('camera', ['--camera-step-z', '.001']),
                            ('water', ['--water-motion', '--water-change-at-frame', '1']),
                            ('light', ['--light-change-at-frame', '192', '--light-scale', '.7'])]:
            for name, config in variants.items():
                run(out, f'app-{kind}-{name}', config, frames=384, extra=extra, window=a.window_app)
    assert sources() == frozen and sha(RUNTIME / 'HRenderNew.exe') == executable


if __name__ == '__main__':
    main()
