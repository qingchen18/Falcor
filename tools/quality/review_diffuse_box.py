"""固定报告中的近景机位，保存单帧 SSPM 分量和独立 PBRT 对照。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests/hrender'))
from run_caustic_footprint_d import box, settings, verify, REGIONS
from run_surface_flux_c1 import run, rgba, save, sha, RUNTIME
from run_surface_boundary_c2 import clear_rolling
from analyze_images import read, srgb

Y = np.array([.2126, .7152, .0722])


def capture(out):
    original = ROOT / 'docs/delivery/sspm-caustic-surface-d/measurements.json'
    previous = json.loads(original.read_text(encoding='utf-8'))
    assert sha(RUNTIME / 'HRenderNew.exe') == previous['executableSha256']
    for path, digest in previous['sources'].items():
        assert sha(ROOT / path) == digest, path
    pose = box(out)
    provenance = {'sourceReport': str(original), 'reportSha256': sha(original),
                  'executableSha256': previous['executableSha256'],
                  'sourceHashes': previous['sources'], 'regions': REGIONS}
    save(out / 'provenance.json', provenance)
    metrics = {}
    for name, flags in [('full', []), ('caustic', ['--caustic-only']),
                        ('global', ['--global-only']),
                        ('indirect', ['--global-only', '--game-global-component', '2'])]:
        channels = ['finalOutput']
        if name == 'full':
            channels += ['gDiffuseRadianceHitDist', 'sspmTerminalNormal',
                         'sspmTerminalSurface', 'gThp', 'gPathInfo']
        report, temp = run(out, 'D-' + name, scene=pose, channels=channels,
                           extra=settings('D') + flags)
        verify(report, 'D')
        image = read(temp / 'finalOutput.exr')
        shutil.copy2(temp / 'finalOutput.exr', out / ('D-' + name + '.exr'))
        Image.fromarray(srgb(image)).save(out / ('D-' + name + '.jpg'), quality=95, subsampling=0)
        metrics[name] = {}
        for region, (x, y, r, b) in REGIONS.items():
            roi = image[y:b, x:r].astype('f8')
            metrics[name][region] = {'meanRGB': roi.mean(axis=(0, 1)).tolist(),
                                    'meanY': float((roi @ Y).mean())}
        if name == 'full':
            albedo = rgba(temp / 'gDiffuseRadianceHitDist.exr')[..., :3]
            normal = rgba(temp / 'sspmTerminalNormal.exr')[..., :3]
            throughput = rgba(temp / 'gThp.exr')[..., :3]
            events = rgba(temp / 'gPathInfo.exr')[..., 0]
            ids = np.fromfile(temp / 'sspmTerminalSurface.bin', '<u4').reshape(1080, 1920, 2)[..., 0]
            diagnostics = {}
            for region, (x, y, r, b) in REGIONS.items():
                a, n, t = albedo[y:b, x:r], normal[y:b, x:r], throughput[y:b, x:r]
                diagnostics[region] = {'instances': np.unique(ids[y:b, x:r]).tolist(),
                    'cameraEvents': np.unique(events[y:b, x:r]).tolist(),
                    'albedoMean': a.mean(axis=(0, 1), dtype='f8').tolist(),
                    'albedoRange': np.ptp(a, axis=(0, 1)).tolist(),
                    'normalRange': np.ptp(n, axis=(0, 1)).tolist(),
                    'throughputMean': t.mean(axis=(0, 1), dtype='f8').tolist()}
            save(out / 'material-diagnostics.json', diagnostics)
            Image.fromarray(srgb(albedo)).save(out / 'albedo.jpg', quality=95, subsampling=0)
        clear_rolling(out)
    full, glob, caustic = [read(out / ('D-' + n + '.exr')) for n in ['full', 'global', 'caustic']]
    metrics['componentSumMaxError'] = float(np.max(np.abs(full - glob - caustic)))
    save(out / 'components.json', metrics)


def compare(out):
    camera = json.loads((out/'D-full/result.json').read_text(encoding='utf-8'))['camera']
    for case in ['pbrt-bdpt-128', 'pbrt-sppm-256']:
        execution = json.loads((out/case/'execution.json').read_text(encoding='utf-8'))
        scene = json.loads((out/case/'box.json').read_text(encoding='utf-8'))
        assert execution['status'] == 'completed' and execution['passedExecution']
        assert scene['camera'] == camera
    images = {name: read(out / path) for name, path in {
        'D': 'D-full.exr', 'bdpt128': 'pbrt-bdpt-128/box.exr',
        'sppm128': 'pbrt-sppm-256/box.iter-128.exr',
        'sppm256': 'pbrt-sppm-256/box.exr'}.items()}
    result = {}
    ref = images['sppm256']
    albedo = np.array([.72509765625, .7099609375, .68017578125])
    def block_mean(a, size=16):
        h, w = a.shape[:2]
        a = a[:h//size*size, :w//size*size]
        return a.reshape(h//size, size, w//size, size, -1).mean(axis=(1, 3))
    for name, image in images.items():
        Image.fromarray(srgb(image)).save(out / (name + '.jpg'), quality=95, subsampling=0)
        result[name] = {}
        for region, (x, y, r, b) in REGIONS.items():
            a, truth = image[y:b, x:r].astype('f8'), ref[y:b, x:r].astype('f8')
            ay, ty = a @ Y, truth @ Y
            ac, tc = a / albedo, truth / albedo
            # 白光焦散乘同一 Lambert 底色，除以底色后做通道差可消去该项。
            a_rg = (ac[..., 0] - ac[..., 1])[..., None]
            t_rg = (tc[..., 0] - tc[..., 1])[..., None]
            result[name][region] = {'meanRGB': a.mean(axis=(0, 1)).tolist(),
                'meanY': float(ay.mean()), 'meanYRelativeDifference': float(ay.mean() / ty.mean() - 1),
                'relativeRmsY': float(np.sqrt(np.mean((ay - ty)**2) / np.mean(ty**2))),
                'block16RelativeRmsY': float(np.sqrt(np.mean((block_mean(ay[..., None]) - block_mean(ty[..., None]))**2) / np.mean(block_mean(ty[..., None])**2))),
                'albedoNormalizedRgRms': float(np.sqrt(np.mean((a_rg-t_rg)**2))),
                'block16AlbedoNormalizedRgRms': float(np.sqrt(np.mean((block_mean(a_rg)-block_mean(t_rg))**2))),
                'displayClippedFraction': float(np.any(a > 1, axis=-1).mean())}
    result['scope'] = 'No exposure fitting. D is one frame. Independent PBRT BDPT and SPPM use matching camera, runtime materials and light. Check finite-sample convergence separately.'
    save(out / 'comparison.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=['capture', 'compare'], required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {'capture': capture, 'compare': compare}[args.phase](args.output.resolve())
