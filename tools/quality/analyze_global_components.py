"""Fixed-camera single-frame Global/Caustic variance diagnostic; no renderer edits."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT/'build/windows-vs2022/bin/Release'
sys.path.insert(0, str(ROOT/'tools/quality'))
from analyze_images import read, srgb, ROIS

SEEDS = [1337, 2112, 4099]
SOURCES = ['Source/HRender/Passes/SSPM.h', 'Source/HRender/Passes/SSPM.cpp',
           'Source/HRender/Shaders/SSPM/Generate.rt.slang', 'Source/HRender/Shaders/SSPM/Splat.cs.slang',
           'Source/HRender/Shaders/SSPM/PostProcess.cs.slang', 'Source/HRender/Shaders/SSPM/GameCompose.cs.slang',
           'Source/HRender/Shaders/LegacySampling.slang', 'Source/HRender/Shaders/VBufferPM/VBufferPM.rt.slang']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def storage(out):
    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    assert size < 128*2**20, 'Analysis captures exceed 128 MiB.'
    assert shutil.disk_usage('D:/').free > 12*2**30 and shutil.disk_usage('E:/').free > 8*2**30
    return size


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--acquire', action='store_true')
    a = p.parse_args()
    out = a.output.resolve()
    if a.acquire:
        assert not out.exists(), 'Refuse to overwrite prior evidence.'
        out.mkdir(parents=True)
        source_hashes = {name: sha(ROOT/name) for name in SOURCES}
        for name, expected in source_hashes.items():
            snapshot = out/'source-snapshot'/name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            payload = (ROOT/name).read_bytes()
            assert hashlib.sha256(payload).hexdigest() == expected
            snapshot.write_bytes(payload)
        save(out/'provenance.json', {'executableSha256': sha(RUNTIME/'HRenderNew.exe'),
             'sources': source_hashes, 'sceneSha256': sha(ROOT/'data/HRender/scenes/water-caustic/waterCaustic.pyscene'),
             'meshSha256': {p.name: sha(p) for p in (ROOT/'data/HRender/scenes/water-caustic/models').glob('*.ply')},
             'scope': 'Current S2 built program; quality captures only. No GPU performance comparison.'})
        commands = []
        for seed in SEEDS:
            for kind in ['global', 'caustic']:
                case = out/f'{kind}-s{seed}'
                command = [str(RUNTIME/'HRenderNew.exe'), '--headless', '--renderer', 'sspm-game',
                    '--game-camera-policy', '2', '--sampling-mode', '1', '--no-nrd', '--regenerate-every-frame',
                    '--width', '1920', '--height', '1080', '--frames', '1', '--photon-count', '3000000',
                    '--seed', str(seed), '--scene', str(ROOT/'data/HRender/scenes/water-caustic/waterCaustic.pyscene'),
                    '--camera-focal-length', '66', '--camera-target-y', '.990944', '--camera-target-z', '0',
                    '--'+kind+'-only', '--capture-no-raw', '--capture-channels', 'finalOutput',
                    '--capture-dir', str(case), '--report', str(case/'result.json')]
                commands.append({'seed': seed, 'kind': kind, 'case': str(case), 'command': command})
        save(out/'commands.json', commands)
        for job in commands:
            storage(out)
            case = Path(job['case'])
            case.mkdir()
            print('START '+case.name, flush=True)
            with (case/'console.log').open('w', encoding='utf-8') as log:
                run = subprocess.run(job['command'], cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, timeout=180)
            assert run.returncode == 0, case
            r = load(case/'result.json')
            assert r['success'] and not r['denoise'] and not r['vrEnabled']
            assert (r['width'], r['height'], r['frames']) == (1920, 1080, 1)
            assert r['enableGlobal'] == (job['kind'] == 'global') and r['enableCaustic'] == (job['kind'] == 'caustic')
            assert r['sspm']['generatedFrames'] == 1
            assert not r['gameS2']['radianceHistory'] and not r['gameS2']['imageDenoising']
            print('DONE '+case.name+f' | {storage(out)/2**20:.1f} MiB', flush=True)
        assert {name: sha(ROOT/name) for name in SOURCES} == source_hashes

    jobs = load(out/'commands.json')
    provenance = load(out/'provenance.json')
    if a.acquire:
        assert sha(RUNTIME/'HRenderNew.exe') == provenance['executableSha256']
        assert {name: sha(ROOT/name) for name in SOURCES} == provenance['sources']
    assert {name: sha(out/'source-snapshot'/name) for name in SOURCES} == provenance['sources']
    images = {kind: np.stack([read(out/f'{kind}-s{seed}/finalOutput.exr') for seed in SEEDS]) for kind in ['global', 'caustic']}
    report = {'contract': 'Same fixed 1920x1080 camera, S2 policy 2, 3M emitted primary photons per frame, three independent photon seeds; no image denoising or history.',
              'seeds': SEEDS, 'cases': [], 'rois': {},
              'scope': 'Three-seed sample variance estimates stochastic noise, not reference bias or motion flicker. Global share below excludes covariance in the denominator; covariance is reported separately.'}
    for job in jobs:
        case = Path(job['case'])
        r = load(case/'result.json')
        assert r['camera'] == load(out/'global-s1337/result.json')['camera']
        report['cases'].append({'seed': job['seed'], 'kind': job['kind'], 'camera': r['camera'],
                                'sspm': r['sspm'], 'vbuffer': r['vbuffer'], 'imageSha256': sha(case/'finalOutput.exr')})
    for seed in SEEDS:
        g, c = load(out/f'global-s{seed}/result.json'), load(out/f'caustic-s{seed}/result.json')
        for key in ['launchedPhotons', 'globalHits', 'causticHits', 'invalidSample']:
            assert g['sspm'][key] == c['sspm'][key], ('Trace path changed across component switches', seed, key)
    for roi in ['room', 'causticWall', 'waterEdge', 'floorDetail']:
        x0, y0, x1, y1 = ROIS[roi]
        g = images['global'][:, y0:y1, x0:x1].astype('f8')
        c = images['caustic'][:, y0:y1, x0:x1].astype('f8')
        dg, dc = g-g.mean(0), c-c.mean(0)
        vg, vc = float(g.var(0, ddof=1).mean()), float(c.var(0, ddof=1).mean())
        covariance = float((dg*dc).sum(0).mean()/(len(SEEDS)-1))
        report['rois'][roi] = {'rectangle': ROIS[roi], 'globalVariance': vg, 'causticVariance': vc,
             'covariance': covariance, 'combinedVariance': float((g+c).var(0, ddof=1).mean()),
             'globalShareOfComponentVariance': vg/(vg+vc),
             'globalRmsNoise': float(np.sqrt(vg)), 'causticRmsNoise': float(np.sqrt(vc)),
             'globalRelativeRmsNoise': float(np.sqrt(vg/max(np.mean(g.mean(0)**2), 1e-20))),
             'causticRelativeRmsNoise': float(np.sqrt(vc/max(np.mean(c.mean(0)**2), 1e-20))),
             'globalMeanRGB': g.mean(axis=(0, 1, 2)).tolist(), 'causticMeanRGB': c.mean(axis=(0, 1, 2)).tolist()}
        assert np.isclose(report['rois'][roi]['combinedVariance'], vg+vc+2*covariance)
    retained = Path('E:/HRenderResults/SSPM-Game-S2-20261028/continuity/deterministic/finalOutput.exr')
    if retained.exists():
        rgb = images['global'][0]+images['caustic'][0]
        old = read(retained)
        report['componentSumReplay'] = {'maxAbs': float(abs(rgb-old).max()),
            'relativeL2': float(np.sqrt(np.sum((rgb.astype('f8')-old)**2)/np.sum(old.astype('f8')**2))),
            'scope': 'Current historical scene has no emissive material contribution; allow float-CAS ordering differences.'}
        assert report['componentSumReplay']['relativeL2'] < 1e-5
    final = out/'final'
    final.mkdir(exist_ok=True)
    panel = Image.new('RGB', (1360, 736), '#111827')
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 23)
    for i, (kind, label) in enumerate([('global', 'Global only'), ('caustic', 'Caustic only')]):
        im = Image.fromarray(srgb(images[kind][0])).crop(tuple(ROIS['room']))
        panel.paste(im.resize((680, 680), Image.Resampling.LANCZOS), (i*680, 56))
        draw.text((i*680+14, 8), label+' | same camera / seed 1337', font=font, fill='white')
    panel.save(final/'Global-Caustic-same-camera.png')
    save(out/'analysis.json', report)
    save(out/'capture-hashes.json', [{'path': p.relative_to(out).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)}
                                    for p in out.rglob('*') if p.suffix in ['.exr', '.png']])
    print(json.dumps({'output': str(out), 'rois': report['rois'], 'storageMiB': storage(out)/2**20}, indent=2))


if __name__ == '__main__':
    main()
