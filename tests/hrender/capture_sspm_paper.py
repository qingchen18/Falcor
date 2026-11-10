"""Retain matched screenshots and linear-region metrics for the fixed-budget prototype."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from run_fps_gate_m import options_for
from run_surface_ab import command
from run_surface_flux_c1 import read, save
from run_density_s2 import offline
from run_fixed_budget_gpu import PROBES
from run_fixed_budget_density import DIMENSIONS, PHOTON_COUNT, ROOT, RUNTIME, case_scene, read_json


ESTIMATOR = ['--realtime-mode', '1', '--quality-no-jitter', '--realtime-camera-policy', '4',
             '--realtime-density-index', '1', '--realtime-density-samples', '16', '--realtime-density-pool',
             '--realtime-density-adaptive', '--photon-max-bounces', '24']
LUMA = np.array([.2126, .7152, .0722])
SEEDS = (1337, 58013)
NEAR_REGIONS = {'box': (832, 472, 32, 32), 'wall': (1380, 450, 190, 250), 'floor': (1460, 1010, 130, 60)}


def record(directory, scene, focal, mode, seed, keep, front=False):
    directory.mkdir()
    report = directory / 'result.json'
    captures = ['--capture-dir', str(directory), '--capture-no-raw', '--capture-channels', 'finalOutput']
    if mode == 'O256':
        options, _, _ = options_for('planar-global-grid256', 'front' if front else 'nearbox')
        options += ['--game-split-estimate', '--game-surface-flux', '--game-statistics-mode', '0']
        cmd = command(directory, scene=scene, photons=PHOTON_COUNT, seed=seed, extra=options+captures, capture=False)
    else:
        cmd = [str(RUNTIME/'HRenderNew.exe'), '--headless', '--renderer', 'sspm-realtime', '--no-nrd',
               '--width', '1920', '--height', '1080', '--frames', '1', '--scene', str(scene), '--camera-focal-length', focal,
               '--seed', str(seed), '--photon-count', str(PHOTON_COUNT), '--report', str(report),
               '--realtime-density-gpu', '2' if mode == 'A' else '1', *ESTIMATOR, *captures]
        if front:
            cmd += ['--camera-target-y', '.990944', '--camera-target-z', '0']
    save(directory/'command.json', cmd)
    print(directory.name, flush=True)
    with (directory/'console.log').open('wb') as log:
        subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    result = read_json(report)
    assert result['success'] and (result['width'], result['height']) == DIMENSIONS
    assert result['photonCount'] == PHOTON_COUNT
    assert not result['denoise'] and not result['vrEnabled'] and not result['referenceFilmMean']['enabled']
    if mode == 'O256':
        assert result['gameS2']['fluxField'] == 256 and not result['photonNoiseReduction']['radianceHistory']
        assert result['photonMaxBounces'] == 24
    else:
        gpu = result['realtimeSspm']
        assert gpu['maxBounces'] == 24 and gpu['emitted'] == PHOTON_COUNT and gpu['photonRecordStride'] == 48
        assert not gpu['stickyFailureBits'] and not gpu['radianceHistoryRead'] and not gpu['imageDenoisingExecuted']
    exr = directory/'finalOutput.exr'
    image = read(exr)
    exr.unlink()
    if not keep:
        (directory/'desktop-preview.png').unlink()
    return result, image


def crop(image, bounds):
    x, y, w, h = bounds
    return image[y:y+h, x:x+w]


def noise(pair):
    average = (pair[0] + pair[1]) * .5
    luminance = average @ LUMA
    delta = (pair[0] - pair[1]) / np.sqrt(2)
    chroma = delta - (delta @ LUMA)[..., None]
    y_mean = float(luminance.mean())
    return {'linearMeanY': y_mean, 'lumaNoiseOverMeanY': float(np.sqrt(np.mean((delta @ LUMA)**2))/y_mean),
            'chromaNoiseOverMeanY': float(np.sqrt(np.mean(chroma**2))/y_mean),
            'nearBlackPixels': [int(np.count_nonzero((image @ LUMA) <= 1e-5)) for image in pair]}


def match_camera(a, b):
    for key in ('position', 'target', 'focalLength', 'viewProjectionIndexedRows'):
        np.testing.assert_allclose(a[key], b[key], rtol=1e-6, atol=1e-6)


def offline_panels(file, candidate, reference):
    exposure = .75 / float(np.percentile(reference @ LUMA, 95))
    panels = []
    for rgb in (reference, candidate):
        rgb = np.clip(rgb * exposure, 0, 1)
        srgb = np.where(rgb <= .0031308, rgb * 12.92, 1.055 * rgb**(1 / 2.4) - .055)
        panels.append(np.uint8(srgb * 255 + .5))
    Image.fromarray(np.concatenate(panels, axis=1)).resize((384, 192), Image.Resampling.NEAREST).save(file)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--references', type=Path, required=True)
    p.add_argument('--cases', nargs='+', choices=('front', 'near', 'lens', 'sms', 'plane'),
                   default=('front', 'near', 'lens', 'sms', 'plane'))
    a = p.parse_args()
    out = a.output.resolve()
    if not out.is_relative_to(ROOT/'output') or out.exists():
        p.error('--output must be a new project output folder')
    out.mkdir()
    result = {}
    water = ROOT/'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'
    plane = ROOT/'output/SSPM-Paper-Scenes/PSMS-2025-Plane/plane_falcor9.pyscene'
    for case in a.cases:
        if case == 'near':
            scene, focal = case_scene('cornell', out)
            paired = {}
            camera = None
            for mode in ('O256', 'A', 'B'):
                samples = []
                for i, seed in enumerate(SEEDS):
                    report, image = record(out/f'near-{mode}-{seed}', scene, focal, mode, seed, i == 0)
                    if camera is None:
                        camera = report['camera']
                    match_camera(camera, report['camera'])
                    samples.append({name: crop(image, box).copy() for name, box in NEAR_REGIONS.items()})
                paired[mode] = {name: noise([s[name] for s in samples]) for name in NEAR_REGIONS}
            result[case] = {'regionsXYWH': NEAR_REGIONS, 'seeds': SEEDS, 'modes': paired}
        else:
            scene, focal = (water, '66') if case == 'front' else (plane, '50') if case == 'plane' else case_scene(case, out)
            directory = out/f'{case}-A-1337'
            report, image = record(directory, scene, focal, 'A', 1337, True, front=case == 'front')
            result[case] = {'image': str(directory/'desktop-preview.png'), 'maxLinearY': float(np.max(image @ LUMA))}
            if case in ('lens', 'sms'):
                x, y, w, h = PROBES[case]
                ref, _ = offline(case, a.references, report, (x, y, x+w, y+h))
                candidate = crop(image, (x, y, w, h))
                result[case]['linearRelativeL2'] = float(np.linalg.norm(candidate-ref) / np.linalg.norm(ref))
                offline_panels(directory/'offline-comparison.png', candidate, ref)
        save(out/'summary.json', result)


if __name__ == '__main__':
    main()
