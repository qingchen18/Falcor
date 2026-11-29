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
TRANSPORT_OPTIONS = {
    'unsplit': (0, 0, .5),
    'first-diffuse': (1, 0, .5),
    'uniform-tail': (6, 1, .5),
    'uniform-tail-62': (6, 1, .62),
    'receiver-tail': (6, 2, .5),
    'trace-only': (6, 0, .5),
}
FIELD_MODES.update(dict.fromkeys(TRANSPORT_OPTIONS, 11))
FIELD_MODES['partial-caustics'] = 16
FIELD_MODES['rgb-caustics'] = 17
CASES = ('front', 'near', 'lens', 'ring', 'ring-mixed', 'pool', 'pool-motion')
WARMUP = 12
SEED = 1337
NATIVE_GLOBAL = ('all-native', 'visible-global', 'hybrid-global', 'partial-caustics', 'rgb-caustics', *TRANSPORT_OPTIONS)


def scene_for(case, directory):
    if case == 'front':
        return ROOT/'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene', '66'
    benchmark = {'ring': 'glass-ring', 'ring-mixed': 'glass-ring-mixed',
                 'pool': 'courtyard-pool', 'pool-motion': 'courtyard-pool'}.get(case)
    if benchmark:
        return ROOT/'data/HRender/scenes/caustic-benchmarks'/f'{benchmark}.pyscene', '66'
    return case_scene('cornell' if case == 'near' else case, directory)


def render_args(case, scene, focal, variant, max_bounces=24):
    mode = FIELD_MODES[variant]
    common = ['--renderer', 'sspm' if mode is None else 'sspm-game', '--width', '1920', '--height', '1080',
              '--scene', str(scene), '--camera-focal-length', focal, '--photon-count', str(PHOTON_COUNT),
              '--seed', str(SEED), '--no-nrd', '--regenerate-every-frame']
    if case == 'pool-motion':
        common += ['--water-change-at-frame', '9', '--water-deformation', '.025', '--water-motion']
    if mode is None:
        common += ['--sampling-mode', '1', '--photon-max-bounces', str(max_bounces)]
        if case == 'front':
            common += ['--camera-target-y', '.990944', '--camera-target-z', '0']
        return common
    settings, _, _ = options_for('planar-global-grid256', 'front' if case == 'front' else 'nearbox')
    settings[settings.index('--photon-max-bounces')+1] = str(max_bounces)
    settings[settings.index('--game-flux-field-mode')+1] = str(mode)
    if variant in NATIVE_GLOBAL:
        idx = settings.index('--game-photon-work-mode')+1
        settings[idx] = str(int(settings[idx]) | 2048)
    if variant in TRANSPORT_OPTIONS:
        split, policy, retention = TRANSPORT_OPTIONS[variant]
        settings[settings.index('--game-photon-split-depth')+1] = str(split)
        settings += ['--game-photon-tail-policy', str(policy), '--game-photon-tail-retention', str(retention)]
        if variant == 'trace-only':
            settings += ['--game-photon-trace-only']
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
    if variant in TRANSPORT_OPTIONS:
        split, policy, retention = TRANSPORT_OPTIONS[variant]
        if (game['photonSplitDepth'] != split or game['photonTailPolicy'] != policy or
                not np.isclose(game['photonTailRetention'], retention) or game['photonTraceOnly'] != (variant == 'trace-only')):
            raise ValueError(f'Incorrect transport settings for {variant}')


def measure(directory, case, scene, focal, variant, phase, frames, max_bounces=24, field_resolution=None):
    directory.mkdir()
    executable = RUNTIME/'HRenderNew.exe'
    settings = render_args(case, scene, focal, variant, max_bounces)
    if field_resolution is not None:
        settings[settings.index('--game-flux-field')+1] = str(field_resolution)
    cmd = [str(executable), *settings, '--frames', str(frames),
           '--report', str(directory/'result.json')]
    if phase == 'gpu':
        cmd += ['--headless', '--profile-gpu']
    if phase == 'stats':
        cmd += ['--headless', '--game-photon-path-stats']
    save_json(directory/'command.json', cmd)
    with (directory/'console.log').open('wb') as log:
        subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=220)
    report = read_json(directory/'result.json')
    if (not report['success'] or (report['width'], report['height']) != (1920, 1080) or
            report['frames'] != frames or report['photonCount'] != PHOTON_COUNT or report['photonMaxBounces'] != max_bounces or
            report['denoise'] or report['vrEnabled']):
        raise ValueError(f'Incorrect run configuration: {directory}')
    data = report['performance']
    result = {'camera': report['camera'], 'gpuProfiled': phase == 'gpu'}
    if phase == 'stats':
        rows = report['surfaceBoundary']['photonPathStats']
        result['pathStats'] = rows
        result['pathTotals'] = {key: sum(row[key] for row in rows) for key in rows[0] if key != 'bounce'}
    elif phase == 'window':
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
        if 'photonSubstages' in stages[-1]:
            for key in stages[-1]['photonSubstages']:
                result[key] = percentiles([row['photonSubstages'][key] for row in stages])
        if 'fluxFieldSubstages' in stages[-1]:
            for key in ('scatterMs', 'prefixMs', 'sampleMs'):
                result[key] = percentiles([row['fluxFieldSubstages'][key] for row in stages])
        if 'terminalReplayMs' in stages[-1].get('worldBeamSubstages', {}):
            result['terminalReplayMs'] = percentiles([row['worldBeamSubstages']['terminalReplayMs'] for row in stages])
    result['sampleCount'] = frames if phase == 'stats' else len(values)
    if variant != 'classic':
        verify_game_settings(report, variant)
        result['field'] = report['surfaceBoundary']['fluxField']
        field = result['field']
        if field_resolution is not None and field['resolution'] != field_resolution:
            raise ValueError(f'Unexpected field resolution: {field["resolution"]}')
        if variant in ('partial-caustics', 'rgb-caustics') and field['acceptedBeams'] + field['replayBeamCount'] != field['recordedBeams']:
            raise ValueError(f'Incomplete caustic beam partition for {variant}')
        result['nativeGlobalAtomic'] = report['surfaceBoundary'].get('planarGlobalNativeAtomic', False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('window', 'gpu', 'stats'), required=True)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=('front', 'near'))
    parser.add_argument('--variants', nargs='+', choices=FIELD_MODES, default=('classic', 'o256'))
    parser.add_argument('--max-bounces', nargs='+', type=int, choices=range(1, 65), default=(24,))
    parser.add_argument('--frames', type=int, default=64)
    args = parser.parse_args()
    out = args.output.resolve()
    valid_frames = args.frames == 1 if args.phase == 'stats' else WARMUP+2 <= args.frames <= 600
    if out.exists() or not out.is_relative_to(ROOT/'output') or not valid_frames:
        parser.error('Use a fresh project output directory and a valid frame count.')
    out.mkdir(parents=True)
    results = {'executableSha256': sha256(RUNTIME/'HRenderNew.exe'), 'resolution': [1920, 1080],
               'emittedPaths': PHOTON_COUNT, 'maxSegments': args.max_bounces[0] if len(args.max_bounces) == 1 else args.max_bounces,
               'warmupFrames': WARMUP, 'cases': {}}
    for case in args.cases:
        scene, focal = scene_for(case, out)
        samples = results['cases'][case] = {}
        for depth in args.max_bounces:
            for variant in args.variants:
                variant_label = variant if len(args.max_bounces) == 1 and depth == 24 else f'{variant}-{depth}'
                label = f'{case}-{variant_label}'
                print(label, flush=True)
                run = measure(out/label, case, scene, focal, variant, args.phase, args.frames, depth)
                if samples and not all(np.allclose(run['camera'][key], next(iter(samples.values()))['camera'][key],
                                                   rtol=0, atol=1e-5) for key in ('position', 'target', 'focalLength')):
                    raise ValueError(f'Unmatched camera: {label}')
                samples[variant_label] = run
                save_json(out/'summary.json', results)
                print(json.dumps({k: v for k, v in run.items() if k not in ('camera', 'field', 'pathStats')}), flush=True)


if __name__ == '__main__':
    main()
