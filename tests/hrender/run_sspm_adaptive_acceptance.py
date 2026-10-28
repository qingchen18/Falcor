"""Plan or run bounded SSPM experiments; every failure and command is preserved.

The default only writes a reviewable plan. Pass --execute after the build has
finished. GPU cases run serially so concurrent workloads do not skew timings.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from validate_sspm_adaptive import audit_capture, compare_reports, read_captures, require, write_json


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def case(name, suite, renderer, fixture='water', photons=200000, frames=2,
         width=320, height=200, seed=1337, flags=(), baseline=False):
    return dict(name=name, suite=suite, renderer=renderer, fixture=fixture,
                photons=photons, frames=frames, width=width, height=height,
                seed=seed, flags=list(flags), baseline=baseline)


def make_cases():
    cases = [
        case('functional-water', 'functional', 'sspm-adaptive'),
        case('functional-no-lights', 'functional', 'sspm-adaptive', 'no-lights'),
        case('functional-lifecycle', 'functional', 'sspm-adaptive', frames=8, flags=['--exercise-lifecycle']),
        case('functional-split', 'functional', 'sspm-adaptive', 'split'),
        case('functional-emission', 'functional', 'sspm-adaptive', 'emission'),
        case('functional-tinted-glass', 'functional', 'sspm-adaptive', 'tinted-glass'),
        case('functional-thin-sheet-backlight', 'functional', 'sspm-adaptive', 'thin-sheet-backlight'),
        case('legacy-frozen', 'legacy', 'sspm', frames=32, baseline=True),
        case('legacy-current', 'legacy', 'sspm', frames=32),
    ]
    for budget in (16384, 16385, 65536, 65537, 200000, 3000000):
        for seed in (1337, 2112, 2917):
            cases.append(case(f'budget-{budget}-s{seed}', 'budget', 'sspm-adaptive', 'lambert',
                              photons=budget, width=256, height=256, seed=seed))
    for resolution in (256, 512, 1024):
        for seed in (1337, 2112, 2917):
            cases.append(case(f'resolution-{resolution}-s{seed}', 'resolution', 'sspm-adaptive', 'lambert',
                              photons=3000000, width=resolution, height=resolution, seed=seed))
    for seed in (1337, 2112, 2917):
        cases.append(case(f'resolution-fixed2-1024-s{seed}', 'resolution', 'sspm-adaptive', 'lambert',
                          photons=3000000, width=1024, height=1024, seed=seed,
                          flags=['--kernel-min-radius', '2', '--kernel-max-radius', '2']))
    for budget in (200000, 1000000, 3000000):
        for seed in (1337, 2112, 2917):
            cases.append(case(f'quality-adaptive-{budget}-s{seed}', 'quality', 'sspm-adaptive',
                              photons=budget, width=640, height=640, seed=seed))
        for nrd in (False, True):
            cases.append(case(f'quality-legacy-{budget}-nrd{int(nrd)}', 'quality', 'sspm', photons=budget,
                              width=640, height=640, frames=32, flags=[] if nrd else ['--no-nrd']))
        if budget in (200000, 3000000):
            for radius in (3, 7):
                cases.append(case(f'quality-adaptive-fixed{radius}-{budget}-s1337', 'quality', 'sspm-adaptive',
                                  photons=budget, width=640, height=640,
                                  flags=['--kernel-min-radius', str(radius), '--kernel-max-radius', str(radius)]))
    for motion in ('cached', 'regenerate', 'moving'):
        for renderer, nrd in (('sspm', False), ('sspm', True), ('sspm-adaptive', False)):
            flags = ['--profile-gpu', '--benchmark-warmup', '16']
            if not nrd:
                flags += ['--no-nrd']
            if motion == 'regenerate':
                flags += ['--regenerate-every-frame']
            if motion == 'moving':
                flags += ['--camera-step-x', '.002']
            cases.append(case(f'performance-{motion}-{renderer}-nrd{int(nrd)}', 'performance', renderer,
                              photons=200000, width=640, height=640, frames=96, flags=flags))
    for renderer, label, nrd in (('sspm', 'sspm', False), ('sspm', 'sspm', True), ('sspm-adaptive', 'adaptive', False)):
        flags = ['--profile-gpu', '--benchmark-warmup', '8', '--camera-step-x', '.002']
        if not nrd:
            flags.append('--no-nrd')
        cases.append(case(f'full-performance-moving-{label}-nrd{int(nrd)}', 'performance', renderer,
                          photons=3000000, width=1322, height=1362, frames=48, flags=flags))
    return cases


def timing_summary(report, images=None):
    perf = report.get('performance', {})
    warmup = perf.get('warmupFrames', 0)
    samples = [row for row in perf.get('timingFrames', []) if row['frame'] > warmup]
    if not samples:
        return None
    times = np.array([row['pipelineGpuMs'] for row in samples])
    per_pass = {}
    for row in samples:
        for item in row['passes']:
            per_pass.setdefault(item['name'], []).append(item['gpuMs'])
    result = {'scope': 'Renderer pipeline GPU timestamps only; UI/present and scene-update work outside these passes are excluded. Synchronous profiling mode perturbs CPU FPS.',
            'samples': len(times), 'warmupFrames': warmup,
            'scene': report.get('scene'), 'renderer': report.get('renderer'), 'photonCount': report.get('photonCount'),
            'width': report.get('width'), 'height': report.get('height'),
            'focalLength': report.get('camera', {}).get('focalLength'),
            'cameraStepX': perf.get('cameraStepX'),
            'pipelineGpuMsP50': float(np.quantile(times, .5)),
            'pipelineGpuMsP95': float(np.quantile(times, .95)),
            'passes': {name: {'p50': float(np.quantile(values, .5)), 'p95': float(np.quantile(values, .95))}
                       for name, values in per_pass.items()}}
    if images is not None and 'gPosW' in images:
        valid = images['gPosW'][..., 3] > .5
        result['finalFrameTerminalPixels'] = int(valid.sum())
        result['finalFrameTerminalFillFraction'] = float(valid.mean())
        if 'sspmReceiverPosition' in images:
            receiver_valid = ((images['sspmReceiverPosition'][..., 3] > .5) &
                              (images['sspmReceiverNormalArea'][..., 3] > 0))
            result['finalFrameAtlasPixels'] = int(receiver_valid.sum())
            result['finalFrameAtlasFillFraction'] = float(receiver_valid.mean())
        result['coverageScope'] = 'Last captured frame only, not an average over all camera-motion frames; low filling does not represent arbitrary scenes'
    return result


def validate_case(spec, report_path):
    report, images = read_captures(report_path)
    require(report.get('success') is True, 'Application did not finish')
    output = {'report': str(report_path), 'timing': timing_summary(report, images)}
    if spec['renderer'] != 'sspm-adaptive':
        return output
    output['audit'] = audit_capture(report_path, samples=256, analytic=spec['fixture'] == 'lambert')
    stats = report['adaptiveSspm']
    require(stats['launchedPhotons'] == stats['allocatedPhotons'], 'Dispatch padding affected launch count')
    require(stats['screenDeposits'] == int(images['sspmCausticFlux'][..., 3].sum() + images['sspmGlobalFlux'][..., 3].sum()), 'Class count textures do not close against screen deposit counter')
    if spec['fixture'] == 'no-lights':
        require(stats['allocatedPhotons'] == stats['launchedPhotons'] == stats['screenDeposits'] == 0, 'No-light photon generation')
        require(np.count_nonzero(images['finalOutput'][..., :3]) == 0, 'No-light fixture is not black')
    if spec['fixture'] == 'thin-sheet-backlight':
        require(stats['allocatedPhotons'] > 0 and stats['launchedPhotons'] > 0, 'Backlight fixture did not launch photons')
        require(stats['eligiblePhotons'] > 0 and stats['geometryRejected'] > 0, 'Back-facing diffuse sheet was not exercised')
        require(stats['screenDeposits'] == 0, 'Back-side photons deposited into the front-side receiver atlas')
        require(np.count_nonzero(images['sspmCausticFlux']) == 0 and np.count_nonzero(images['sspmGlobalFlux']) == 0,
                'Thin sheet has front-side power despite exclusively back-side illumination')
        require(np.count_nonzero(images['finalOutput'][..., :3]) == 0, 'Opaque sheet leaked backlight to its visible front side')
        output['orientedThinSheetIsolation'] = True
    if spec['fixture'] == 'emission':
        emission = images['gEmissive'][..., :3]
        mask = np.any(emission > 0, axis=-1)
        require(mask.sum() > 32, 'Visible emitter was lost before final composition')
        require(np.allclose(emission[mask], [2, 1, .5], atol=1e-5), 'Visible emitter physical radiance changed')
        require(np.allclose(images['finalOutput'][mask, :3], [2, 1, .5], atol=1e-5), 'Emission is missing or double weighted')
        output['visibleEmitterPixels'] = int(mask.sum())
    if spec['fixture'] == 'tinted-glass':
        valid = images['gPosW'][..., 3] > .5
        throughput = images['gThp'][..., :3]
        nonunit = valid & (np.max(abs(throughput - 1), axis=-1) > 1e-3)
        require(nonunit.sum() > 16, 'Fixture did not exercise camera throughput')
        output['nonunitThroughputPixels'] = int(nonunit.sum())
    if '--exercise-lifecycle' in spec['flags']:
        require(report.get('lifecycleCompleted') is True, 'Lifecycle sequence did not complete')
        require(report.get('resizeEvents', 0) > 0 and report.get('sceneLoads', 0) > 1, 'Resize/reload not observed')
        require(report['nrdHistoryResets'] == 0, 'Adaptive lifecycle created an NRD graph')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', action='append', choices=['functional', 'legacy', 'budget', 'resolution', 'quality', 'performance'])
    parser.add_argument('--case', action='append', help='Exact case names; select only a bounded subset')
    parser.add_argument('--prefix', default='adaptive-acceptance')
    parser.add_argument('--configuration', choices=['Release', 'Debug'], default='Release')
    parser.add_argument('--performance-frames', type=int, help='Override only performance case frame counts')
    parser.add_argument('--performance-warmup', type=int, help='Override only performance case warmup frames')
    parser.add_argument('--reverse-order', action='store_true', help='Reverse the selected cases for an order check')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--timeout', type=int, default=600)
    args = parser.parse_args()
    require(args.prefix and all(c.isalnum() or c in '-_' for c in args.prefix), 'Use a simple unique prefix')
    root = Path(__file__).resolve().parents[2]
    output = root / 'build/sspm-optimization' / args.prefix
    output.mkdir(parents=True, exist_ok=True)
    runtime = root / 'build/windows-vs2022/bin' / args.configuration
    executable = runtime / 'HRenderNew.exe'
    frozen = root / 'build/sspm-optimization/baseline/runtime/Release/HRenderNew.exe'
    fixture_root = root / 'tests/hrender/fixtures'
    fixtures = {'water': root / 'data/HRender/scenes/water-caustic/waterCaustic.pyscene',
                'lambert': fixture_root / 'AdaptiveLambertPlane.pyscene',
                'split': fixture_root / 'AdaptiveSplitSurface.pyscene',
                'emission': fixture_root / 'AdaptiveVisibleEmitter.pyscene',
                'tinted-glass': fixture_root / 'AdaptiveTintedGlass.pyscene',
                'thin-sheet-backlight': fixture_root / 'AdaptiveThinSheetBacklight.pyscene',
                'no-lights': fixture_root / 'PhotonNoLights.pyscene'}
    selected = [entry for entry in make_cases() if (not args.suite or entry['suite'] in args.suite)
                and (not args.case or entry['name'] in args.case)]
    require(bool(selected), 'No selected cases')
    if args.performance_frames is not None:
        require(args.performance_frames > 0, 'Performance frames must be positive')
    if args.performance_warmup is not None:
        require(args.performance_warmup >= 0, 'Performance warmup must be nonnegative')
    for entry in selected:
        if entry['suite'] == 'performance':
            if args.performance_frames is not None:
                entry['frames'] = args.performance_frames
            warmup_index = entry['flags'].index('--benchmark-warmup') + 1
            if args.performance_warmup is not None:
                entry['flags'][warmup_index] = str(args.performance_warmup)
            require(int(entry['flags'][warmup_index]) < entry['frames'], 'Warmup must leave measured frames')
    if args.reverse_order:
        selected.reverse()
    plan = {'root': str(root), 'configuration': args.configuration, 'cases': [],
            'rules': ['Never overwrite evidence; failed process and validation results are preserved',
                      'FALCOR_DEVMODE=0 for both isolated old runtime and current deployed shaders',
                      'No concurrent GPU workloads during timing',
                      'Legacy images and high-budget adaptive images are comparisons, not physical ground truth']}
    for spec in selected:
        folder = output / spec['name']
        exe = frozen if spec['baseline'] else executable
        command = [str(exe), '--headless', '--renderer', spec['renderer'], '--width', str(spec['width']),
                   '--height', str(spec['height']), '--photon-count', str(spec['photons']), '--frames', str(spec['frames']),
                   '--seed', str(spec['seed']), '--sampling-mode', '0' if spec['renderer'] == 'sspm-adaptive' else '1',
                   '--scene', str(fixtures[spec['fixture']]), '--report', str(folder / 'result.json'),
                   '--capture-dir', str(folder), *spec['flags']]
        if not spec['baseline']:
            command += ['--camera-focal-length', '18'] # Preserve this historical suite's original framing.
        if spec['renderer'] == 'sspm-adaptive' and '--no-nrd' not in command:
            command.append('--no-nrd')
        plan['cases'].append({**spec, 'command': command, 'folder': str(folder)})
    plan_path = output / ('executed-plan.json' if args.execute else 'plan.json')
    if args.execute:
        require(not plan_path.exists() and not (output / 'summary.json').exists(),
                'Keep prior execution evidence; use a fresh --prefix')
    write_json(plan_path, plan)
    if not args.execute:
        print(json.dumps({'plan': str(output / 'plan.json'), 'cases': len(selected), 'gpuStarted': False}))
        return
    summary_path = output / 'summary.json'
    require(not summary_path.exists(), 'Keep previous summary; use a fresh --prefix')
    summary = {'passed': False, 'cases': {}, 'plan': str(output / 'executed-plan.json')}
    for entry in plan['cases']:
        folder = Path(entry['folder'])
        folder.mkdir(exist_ok=False)
        invocation = {'command': entry['command'], 'executableSha256': sha256(entry['command'][0]),
                      'fixtureSha256': sha256(fixtures[entry['fixture']]), 'passed': False}
        write_json(folder / 'invocation.json', invocation)
        env = os.environ.copy()
        env.update({'PYTHONIOENCODING': 'utf-8', 'FALCOR_DEVMODE': '0'})
        started = time.monotonic()
        print('ADAPTIVE_START', entry['name'], flush=True)
        try:
            with (folder / 'console.log').open('wb') as log:
                result = subprocess.run(entry['command'], cwd=Path(entry['command'][0]).parent, env=env,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            invocation['processExitCode'] = result.returncode
            require(result.returncode == 0, f'Application exited {result.returncode}')
            require(sha256(entry['command'][0]) == invocation['executableSha256'], 'Executable changed during capture')
            invocation['validation'] = validate_case(entry, folder / 'result.json')
            invocation['passed'] = True
        except Exception as error:
            invocation['error'] = f'{type(error).__name__}: {error}'
        invocation['wallSecondsIncludingStartupAndCapture'] = time.monotonic() - started
        write_json(folder / 'validation.json', invocation)
        summary['cases'][entry['name']] = invocation
        write_json(summary_path, summary)
        print('ADAPTIVE_RESULT', entry['name'], invocation['passed'], invocation.get('error', ''), flush=True)
    names = summary['cases']
    if 'legacy-frozen' in names and 'legacy-current' in names and names['legacy-frozen']['passed'] and names['legacy-current']['passed']:
        comparison = compare_reports(output / 'legacy-frozen/result.json', output / 'legacy-current/result.json')
        comparison['gatePassed'] = all(comparison['textures'][key]['bitIdentical'] for key in ('gPosW', 'gThp', 'gDiffuseRadianceHitDist'))
        comparison['gatePassed'] &= all(comparison['textures'][key]['relativeRMSE'] <= 1e-5 for key in ('gPhotonRadiance', 'finalOutput'))
        summary['legacyPreserved'] = comparison
    summary['passed'] = all(entry['passed'] for entry in names.values()) and summary.get('legacyPreserved', {}).get('gatePassed', True)
    write_json(summary_path, summary)
    print(json.dumps({'summary': str(summary_path), 'passed': summary['passed']}), flush=True)
    raise SystemExit(0 if summary['passed'] else 1)


if __name__ == '__main__':
    main()
