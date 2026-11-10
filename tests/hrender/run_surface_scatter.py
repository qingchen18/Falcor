"""Compare matched SSPM launch modes and measure the surface scatter bottleneck."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from run_fps_gate_m import options_for
from run_fixed_budget_density import PHOTON_COUNT, ROOT, RUNTIME, case_scene, read_json, save_json, sha256


FIELD_MODES = {'classic': None, 'o256': 8, 'native': 11, 'wave': 12, 'wave-native': 13, 'visible': 14,
               'native-hybrid': 15, 'all-native': 11, 'visible-global': 14, 'hybrid-global': 15}
CASES = ('front', 'near', 'lens', 'ring')
WARMUP = 12
SEED = 1337
NATIVE_GLOBAL = ('all-native', 'visible-global', 'hybrid-global')


def scene_for(case, directory):
    if case == 'front':
        return ROOT/'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene', '66'
    if case == 'ring':
        return ROOT/'data/HRender/scenes/caustic-benchmarks/glass-ring.pyscene', '66'
    return case_scene('cornell' if case == 'near' else case, directory)


def render_args(case, scene, focal, variant):
    mode = FIELD_MODES[variant]
    common = ['--renderer', 'sspm' if mode is None else 'sspm-game', '--width', '1920', '--height', '1080',
              '--scene', str(scene), '--camera-focal-length', focal, '--photon-count', str(PHOTON_COUNT),
              '--seed', str(SEED), '--no-nrd', '--regenerate-every-frame']
    if mode is None:
        common += ['--sampling-mode', '1', '--photon-max-bounces', '24']
        if case == 'front':
            common += ['--camera-target-y', '.990944', '--camera-target-z', '0']
        return common
    settings, _, _ = options_for('planar-global-grid256', 'front' if case == 'front' else 'nearbox')
    settings[settings.index('--game-flux-field-mode')+1] = str(mode)
    if variant in NATIVE_GLOBAL:
        idx = settings.index('--game-photon-work-mode')+1
        settings[idx] = str(int(settings[idx]) | 2048)
    settings[settings.index('--benchmark-warmup')+1] = str(WARMUP)
    return common + settings + ['--game-global-retention', '1', '--game-emission-strata', '1',
                                '--game-split-estimate', '--game-surface-flux', '--game-statistics-mode', '0']


def percentiles(values):
    if not values or not np.isfinite(values).all() or min(values) < 0:
        raise ValueError('Missing or invalid timing sample')
    return dict(zip(('p50', 'p95', 'p99'), np.percentile(values, (50, 95, 99)).tolist()))


def verify_game_settings(report, variant):
    game = report['gameS2']
    work_mode = 3376 if variant in NATIVE_GLOBAL else 1328
    if (game['fluxFieldMode'] != FIELD_MODES[variant] or game['photonWorkMode'] != work_mode or
            not game['freshPhotonsEveryFrame'] or game['imageDenoising'] or game['radianceHistory'] or
            report['sspmNearGuiding']['actualTotalRays'] != PHOTON_COUNT):
        raise ValueError(f'Incorrect photon or field configuration for {variant}')


def measure(directory, case, scene, focal, variant, phase, frames):
    directory.mkdir()
    executable = RUNTIME/'HRenderNew.exe'
    cmd = [str(executable), *render_args(case, scene, focal, variant), '--frames', str(frames),
           '--report', str(directory/'result.json')]
    if phase == 'gpu':
        cmd += ['--headless', '--profile-gpu']
    save_json(directory/'command.json', cmd)
    with (directory/'console.log').open('wb') as log:
        subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=220)
    report = read_json(directory/'result.json')
    if (not report['success'] or (report['width'], report['height']) != (1920, 1080) or
            report['frames'] != frames or report['photonCount'] != PHOTON_COUNT or report['photonMaxBounces'] != 24 or
            report['denoise'] or report['vrEnabled']):
        raise ValueError(f'Incorrect run configuration: {directory}')
    data = report['performance']
    result = {'camera': report['camera'], 'gpuProfiled': phase == 'gpu'}
    if phase == 'window':
        values = [row['appFrameMs'] for row in data['appFrameIntervals'] if row['completedFrame'] > WARMUP]
        if len(values) != frames - WARMUP - 1:
            raise ValueError('Incomplete window intervals')
        result['frameMs'] = percentiles(values)
        result['medianFps'] = 1000/result['frameMs']['p50']
    else:
        values = [row['pipelineGpuMs'] for row in data['timingFrames'] if row['frame'] > WARMUP]
        if len(values) != frames-WARMUP:
            raise ValueError('Incomplete GPU timings')
        result['pipelineGpuMs'] = percentiles(values)
        stages = [row for row in data['sspmStages'] if row['frame'] > WARMUP]
        for key in ('clearMs', 'traceDepositMs', 'densityMs', 'receiverCoverageMs'):
            result[key] = percentiles([row[key] for row in stages])
        if 'fluxFieldSubstages' in stages[-1]:
            for key in ('scatterMs', 'prefixMs', 'sampleMs'):
                result[key] = percentiles([row['fluxFieldSubstages'][key] for row in stages])
    result['sampleCount'] = len(values)
    if variant != 'classic':
        verify_game_settings(report, variant)
        result['field'] = report['surfaceBoundary']['fluxField']
        result['nativeGlobalAtomic'] = report['surfaceBoundary'].get('planarGlobalNativeAtomic', False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('window', 'gpu'), required=True)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=('front', 'near'))
    parser.add_argument('--variants', nargs='+', choices=FIELD_MODES, default=('classic', 'o256'))
    parser.add_argument('--frames', type=int, default=64)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'output') or not WARMUP+2 <= args.frames <= 600:
        parser.error('Use a fresh project output directory and a valid frame count.')
    out.mkdir(parents=True)
    results = {'executableSha256': sha256(RUNTIME/'HRenderNew.exe'), 'resolution': [1920, 1080],
               'emittedPaths': PHOTON_COUNT, 'maxSegments': 24, 'warmupFrames': WARMUP, 'cases': {}}
    for case in args.cases:
        scene, focal = scene_for(case, out)
        samples = results['cases'][case] = {}
        for variant in args.variants:
            label = f'{case}-{variant}'
            print(label, flush=True)
            run = measure(out/label, case, scene, focal, variant, args.phase, args.frames)
            if samples and not all(np.allclose(run['camera'][key], next(iter(samples.values()))['camera'][key],
                                               rtol=0, atol=1e-5) for key in ('position', 'target', 'focalLength')):
                raise ValueError(f'Unmatched camera: {label}')
            samples[variant] = run
            save_json(out/'summary.json', results)
            print(json.dumps({k: v for k, v in run.items() if k not in ('camera', 'field')}), flush=True)


if __name__ == '__main__':
    main()
