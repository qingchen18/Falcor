"""Preserve separate v6, frozen-v5 and legacy SSPM acceptance evidence.

Plan-only unless --execute is provided. Renderer processes always run serially.
The original v5 runner and result directories are never modified by this tool.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from run_sspm_adaptive_acceptance import (case, make_cases as v5_cases, sha256,
                                          timing_summary, validate_case as validate_existing_case)
from validate_sspm_adaptive import compare_reports, estimator_version, read_captures, require, write_json
from compare_sspm_v6_camera import compare as compare_camera, validate_camera_policy
from compare_sspm_v6_aux import compare as compare_aux
from sspm_v6_variants import MAX_BINS, variant_from_command, variant_label


def make_cases(performance_camera_step_x=None):
    require(performance_camera_step_x is None or
            (math.isfinite(performance_camera_step_x) and performance_camera_step_x != 0),
            'Performance camera step must be finite and nonzero')
    selected = []
    for original in v5_cases():
        entry = copy.deepcopy(original)
        entry['runtime'] = 'legacy' if entry.pop('baseline') else 'current'
        if entry['renderer'] == 'sspm-adaptive':
            entry['renderer'] = 'sspm-v6'
            entry['name'] = entry['name'].replace('sspm-adaptive', 'sspm-v6')
        selected.append(entry)
        if original['renderer'] == 'sspm-adaptive' and (
                original['suite'] == 'performance' or original['name'] in (
                    'quality-adaptive-200000-s1337', 'quality-adaptive-3000000-s1337')):
            frozen = copy.deepcopy(original)
            frozen.pop('baseline')
            frozen['name'] = 'v5-' + frozen['name']
            # The current executable's untouched v5 pass understands the new
            # camera CLI. The old executable is used separately below at its
            # original camera, with no unsupported camera arguments.
            frozen['runtime'] = 'current'
            frozen['comparisonVersion'] = 'v5'
            selected.append(frozen)
    for photons in (200000, 3000000):
        entry = case(f'coverage-water-{photons}', 'coverage', 'sspm-v6', photons=photons,
                     width=640, height=640)
        entry.pop('baseline')
        entry['runtime'] = 'current'
        selected.append(entry)
        for policy in ('native', 'legacy'):
            entry = case(f'camera-{policy}-{photons}', 'camera', 'sspm-v6', photons=photons,
                         width=1920, height=1080,
                         flags=['--legacy-camera-sampling'] if policy == 'legacy' else [])
            entry.pop('baseline')
            entry['runtime'] = 'current'
            selected.append(entry)
    lifecycle = case('camera-legacy-lifecycle', 'camera', 'sspm-v6', photons=200000, frames=8,
                     width=1920, height=1080, flags=['--legacy-camera-sampling', '--exercise-lifecycle'])
    lifecycle.pop('baseline')
    lifecycle['runtime'] = 'current'
    selected.append(lifecycle)
    for photons in (200000, 3000000):
        variants = [('reference', []), ('aggregate', ['--v6-aux-cell-bins'])]
        if photons == 200000:
            variants += [(f'cap{capacity}', ['--v6-aux-cell-bins', '--v6-aux-bin-capacity', str(capacity)])
                         for capacity in (1, 3)]
        for label, flags in variants:
            entry = case(f'aux-{label}-{photons}', 'aux', 'sspm-v6', photons=photons,
                         width=1920, height=1080, flags=flags)
            entry.pop('baseline')
            entry['runtime'] = 'current'
            selected.append(entry)
    alpha = case('functional-alpha-mask', 'functional', 'sspm-v6', 'alpha-mask')
    alpha.pop('baseline')
    alpha['runtime'] = 'current'
    selected.append(alpha)
    alpha_reference = copy.deepcopy(alpha)
    alpha_reference['name'] = 'functional-alpha-mask-reference'
    alpha_reference['flags'] += ['--reference-photon-traversal']
    selected.append(alpha_reference)
    for label, runtime in (('frozen', 'v5'), ('current', 'current')):
        entry = case(f'v5-preservation-{label}', 'preservation', 'sspm-adaptive',
                     photons=200000, width=640, height=640)
        entry.pop('baseline')
        entry.update(runtime=runtime, preservation=True)
        selected.append(entry)
    for entry in selected:
        if entry['fixture'] == 'water' and not entry.get('preservation'):
            entry['width'], entry['height'] = 1920, 1080
        if entry['suite'] == 'performance':
            cached = '--camera-step-x' not in entry['flags'] and '--regenerate-every-frame' not in entry['flags']
            entry['frames'] = 4096 if cached else 512
            warmup = entry['flags'].index('--benchmark-warmup') + 1
            entry['flags'][warmup] = '1024' if cached else '256'
            if performance_camera_step_x is not None and '--camera-step-x' in entry['flags']:
                step = entry['flags'].index('--camera-step-x') + 1
                entry['flags'][step] = str(performance_camera_step_x)
    for seed in (1337, 2112, 2917):
        for width, height in ((1080, 1080), (1920, 1080)):
            entry = case(f'resolution-{width}x{height}-s{seed}', 'resolution', 'sspm-v6', 'lambert',
                         photons=3000000, width=width, height=height, seed=seed)
            entry.pop('baseline')
            entry['runtime'] = 'current'
            selected.append(entry)
    return selected


def validate_case(spec, report_path, coverage_reference=None):
    # Reuse the frozen functional obligations, while the version-aware oracle
    # reads the real report renderer/version and independently checks v6 math.
    audit_spec = copy.deepcopy(spec)
    if audit_spec['renderer'] == 'sspm-v6':
        audit_spec['renderer'] = 'sspm-adaptive'
    result = validate_existing_case(audit_spec, report_path)
    report = json.loads(Path(report_path).read_text(encoding='utf-8'))
    require(report['renderer'] == spec['renderer'], 'Renderer report does not match command')
    if spec['renderer'] == 'sspm-v6':
        require(estimator_version(report) == 2, 'v6 renderer must report its new estimator contract')
        composition = result['audit']['finalComposition']
        if spec['suite'] in ('camera', 'aux'):
            policy = validate_camera_policy(report, '--legacy-camera-sampling' in spec['flags'])
            terminals = composition['queryPixels'] + composition['queryMissTerminalPixels']
            require(terminals == report['vbuffer']['terminalHits'], 'Camera query audit dropped terminal pixels')
            require(composition['queryMissTerminalPixels'] == 0, 'Camera policy has unsupported terminal illumination queries')
            result['cameraPolicyAcceptance'] = {'cameraSampling': policy, 'terminalPixels': terminals,
                'queryMissTerminalPixels': composition['queryMissTerminalPixels'],
                'nativeV5TerminalGeometryEqualityRequired': False,
                'scope': 'Camera policies may choose different optical paths; independent coverage and composition remain required'}
        if spec['fixture'] == 'water' and spec['suite'] in ('quality', 'coverage'):
            terminals = composition['queryPixels'] + composition['queryMissTerminalPixels']
            require(coverage_reference is not None, 'Provide --coverage-reference with the preserved-v5-algorithm result.json at the same resolution and camera')
            before, baseline = read_captures(coverage_reference, ('gPosW',))
            _, current = read_captures(report_path, ('gPosW',))
            require(before['renderer'] == 'sspm-adaptive' and before['width'] == spec['width'] and before['height'] == spec['height'], 'Coverage reference must be preserved-v5 at the same main resolution')
            require(before['scene'] == report['scene'] and before['camera'] == report['camera'], 'Coverage reference changed scene or camera')
            reference_mask = baseline['gPosW'][..., 3] > .5
            require(np.array_equal(reference_mask, current['gPosW'][..., 3] > .5), 'Coverage comparison changed the original terminal mask')
            require(np.array_equal(baseline['gPosW'], current['gPosW']), 'Coverage comparison changed terminal geometry')
            require(terminals == int(reference_mask.sum()), 'Query audit dropped original terminal pixels')
            result['coverageAcceptance'] = {'terminalPixels': terminals,
                'queryMissTerminalPixels': composition['queryMissTerminalPixels'],
                'preservedV5AlgorithmReference': str(Path(coverage_reference).resolve()),
                'referenceReportSha256': sha256(coverage_reference), 'requiredMissingPixels': 0,
                'terminalMaskAndGeometryBitIdentical': True}
            require(composition['queryMissTerminalPixels'] == 0, 'Visible water-scene receiver coverage still has holes')
        if spec['fixture'] == 'alpha-mask':
            _, images = read_captures(report_path, ('gPosW',))
            position = images['gPosW']
            valid = position[..., 3] > .5
            rejected = valid & (position[..., 0] < -.5) & (position[..., 0] > -3.5) & (abs(position[..., 2]) < 3.5)
            accepted = valid & (position[..., 0] > .5) & (position[..., 0] < 3.5) & (abs(position[..., 2]) < 3.5)
            require(rejected.sum() > 32 and accepted.sum() > 32, 'Alpha fixture does not exercise both accepted and rejected geometry')
            require((abs(position[rejected, 1]) < 1e-5).all(), 'Alpha-rejected upper quad occluded the lower receiver')
            require((abs(position[accepted, 1] - 1) < 1e-5).all(), 'Alpha-accepted upper quad disappeared')
            result['alphaMaskTraversal'] = {'passed': True, 'rejectedQuadFloorPixels': int(rejected.sum()),
                                             'acceptedUpperQuadPixels': int(accepted.sum())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', action='append', choices=('functional', 'legacy', 'preservation', 'budget', 'resolution', 'quality', 'coverage', 'camera', 'aux', 'performance'))
    parser.add_argument('--case', action='append')
    parser.add_argument('--prefix', required=True)
    parser.add_argument('--configuration', choices=('Release', 'Debug'), default='Release')
    parser.add_argument('--v5-runtime', type=Path)
    parser.add_argument('--current-runtime', type=Path,
                        help='Explicit current/frozen trial5 runtime directory; omitted new aux flags are never forwarded to old executables')
    parser.add_argument('--output-root', type=Path,
                        help='Parent for new evidence folders, e.g. E:/BuildTmp/HRenderNew-SSPM-v6; prior evidence is never moved or deleted')
    parser.add_argument('--water-focal-length', type=float, default=66.)
    parser.add_argument('--water-width', type=int, default=1920)
    parser.add_argument('--water-height', type=int, default=1080)
    parser.add_argument('--water-target-y', type=float, default=.990944)
    parser.add_argument('--water-target-z', type=float, default=0.)
    parser.add_argument('--reference-photon-traversal', action='store_true')
    parser.add_argument('--v6-coupled-bandwidth', action='store_true')
    parser.add_argument('--v6-disable-coverage', action='store_true')
    parser.add_argument('--legacy-camera-sampling', action='store_true')
    parser.add_argument('--v6-aux-cell-bins', action='store_true')
    parser.add_argument('--v6-aux-bin-capacity', type=int, default=None,
                        help='Active bin capacity 1..1048576; defaults to 1048576 without forwarding a new flag')
    parser.add_argument('--variant-label', help='Optional human-readable performance variant label; full inferred identity is always retained')
    parser.add_argument('--coverage-reference', type=Path,
                        help='Actual preserved-v5-algorithm result.json at the same resolution/camera, preserving the full terminal population')
    parser.add_argument('--performance-frames', type=int)
    parser.add_argument('--performance-warmup', type=int)
    parser.add_argument('--performance-photons', type=int,
                        help='Override only performance photon budgets, preserving workload names and frame/warmup policy')
    parser.add_argument('--performance-camera-step-x', type=float,
                        help='Override only moving performance cases; omitted keeps the original .002 step')
    parser.add_argument('--reverse-order', action='store_true')
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    require(args.prefix and all(c.isalnum() or c in '-_' for c in args.prefix), 'Use a simple fresh prefix')
    require(args.water_width > 0 and args.water_height > 0, 'Water-scene dimensions must be positive')
    require(args.v6_aux_bin_capacity is None or 1 <= args.v6_aux_bin_capacity <= MAX_BINS, 'Auxiliary bin capacity must be 1..1048576')
    require(args.performance_photons is None or args.performance_photons > 0, 'Performance photon budget must be positive')
    root = Path(__file__).resolve().parents[2]
    output = (args.output_root or root / 'build/sspm-optimization') / args.prefix
    runtime = {'current': args.current_runtime or root / 'build/windows-vs2022/bin' / args.configuration,
               'legacy': root / 'build/sspm-optimization/baseline/runtime/Release',
               'v5': args.v5_runtime or root / 'build/sspm-optimization/v5-frozen-20261023/runtime/Release'}
    fixtures = {'water': root / 'data/HRender/scenes/water-caustic/waterCaustic.pyscene',
                'lambert': root / 'tests/hrender/fixtures/AdaptiveLambertPlane.pyscene',
                'split': root / 'tests/hrender/fixtures/AdaptiveSplitSurface.pyscene',
                'emission': root / 'tests/hrender/fixtures/AdaptiveVisibleEmitter.pyscene',
                'tinted-glass': root / 'tests/hrender/fixtures/AdaptiveTintedGlass.pyscene',
                'thin-sheet-backlight': root / 'tests/hrender/fixtures/AdaptiveThinSheetBacklight.pyscene',
                'alpha-mask': root / 'tests/hrender/fixtures/AdaptiveAlphaMask.pyscene',
                'no-lights': root / 'tests/hrender/fixtures/PhotonNoLights.pyscene'}
    selected = [entry for entry in make_cases(args.performance_camera_step_x) if (not args.suite or entry['suite'] in args.suite)
                and (not args.case or entry['name'] in args.case)]
    require(bool(selected), 'No selected cases')
    if args.case:
        require(set(args.case) <= {entry['name'] for entry in selected}, 'Some requested case names do not exist')
    for entry in selected:
        if entry['fixture'] == 'water' and not entry.get('preservation'):
            entry['width'], entry['height'] = args.water_width, args.water_height
        if entry['renderer'] == 'sspm-v6':
            for requested, flag in ((args.reference_photon_traversal, '--reference-photon-traversal'),
                                    (args.v6_coupled_bandwidth, '--v6-coupled-bandwidth'),
                                    (args.v6_disable_coverage, '--v6-disable-coverage'),
                                    (args.legacy_camera_sampling, '--legacy-camera-sampling')):
                if requested and flag not in entry['flags']:
                    entry['flags'].append(flag)
            # Suite aux owns its reference/capacity presets. Global opt-ins
            # must not silently turn its private reference into aggregation.
            if entry['suite'] != 'aux':
                if args.v6_aux_cell_bins:
                    entry['flags'].append('--v6-aux-cell-bins')
                if args.v6_aux_bin_capacity is not None and args.v6_aux_bin_capacity != MAX_BINS:
                    entry['flags'] += ['--v6-aux-bin-capacity', str(args.v6_aux_bin_capacity)]
        if entry['runtime'] not in ('v5', 'legacy'):
            if entry.get('preservation') or entry['name'] == 'legacy-current':
                entry['flags'] += ['--camera-focal-length', '18']
            elif entry['fixture'] == 'water':
                entry['flags'] += ['--camera-focal-length', str(args.water_focal_length),
                                   '--camera-target-y', str(args.water_target_y), '--camera-target-z', str(args.water_target_z)]
            else:
                entry['flags'] += ['--camera-focal-length', '18']
        if entry['suite'] == 'performance':
            if args.performance_photons is not None:
                entry['photons'] = args.performance_photons
            if args.performance_frames is not None:
                entry['frames'] = args.performance_frames
            warmup_index = entry['flags'].index('--benchmark-warmup') + 1
            if args.performance_warmup is not None:
                entry['flags'][warmup_index] = str(args.performance_warmup)
            require(0 <= int(entry['flags'][warmup_index]) < entry['frames'], 'Warmup must leave measured frames')
    if args.reverse_order:
        selected.reverse()
    plan = {'root': str(root), 'configuration': args.configuration, 'cases': [],
            'mainResolution': {'width': args.water_width, 'height': args.water_height},
            'mainWaterCamera': {'focalLength': args.water_focal_length, 'targetY': args.water_target_y, 'targetZ': args.water_target_z},
            'coverageReference': str(args.coverage_reference.resolve()) if args.coverage_reference else None,
            'rules': ['No overwrite of prior execution evidence', 'FALCOR_DEVMODE=0 for all runtimes',
                      'Frozen v5 and original legacy remain independent controls',
                      'GPU cases run serially; idle/load telemetry is an additional external requirement',
                      'Implementation, coverage, analytic calibration and timing acceptance remain separate']}
    for entry in selected:
        folder = output / entry['name']
        executable = runtime[entry['runtime']] / 'HRenderNew.exe'
        command = [str(executable), '--headless', '--renderer', entry['renderer'], '--width', str(entry['width']),
                   '--height', str(entry['height']), '--photon-count', str(entry['photons']), '--frames', str(entry['frames']),
                   '--seed', str(entry['seed']), '--sampling-mode', '1' if entry['renderer'] == 'sspm' else '0',
                   '--scene', str(fixtures[entry['fixture']]), '--report', str(folder / 'result.json'),
                   '--capture-dir', str(folder), *entry['flags']]
        if entry['renderer'] != 'sspm' and '--no-nrd' not in command:
            command.append('--no-nrd')
        dependencies = []
        if entry['fixture'] == 'alpha-mask':
            for name in ('alpha-rejected.png', 'alpha-accepted.png'):
                asset = root / 'tests/hrender/fixtures/textures' / name
                dependencies.append({'path': str(asset), 'sha256': sha256(asset)})
        variant = variant_from_command(command)
        plan['cases'].append({**entry, 'folder': str(folder), 'command': command,
                              'variant': variant, 'variantLabel': args.variant_label or variant_label(variant),
                              'fixtureSha256': sha256(fixtures[entry['fixture']]), 'fixtureDependencies': dependencies})
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / ('executed-plan.json' if args.execute else 'plan.json')
    require(not plan_path.exists() and not (output / 'summary.json').exists(), 'Use a fresh prefix; existing plan/results are preserved')
    write_json(plan_path, plan)
    if not args.execute:
        print(json.dumps({'plan': str(plan_path), 'cases': len(selected), 'gpuStarted': False}))
        return
    summary = {'passed': False, 'cases': {}, 'plan': str(plan_path), 'scope': 'Bounded implementation/coverage checks; analytic and speed conclusions require summary review'}
    for entry in plan['cases']:
        folder = Path(entry['folder'])
        folder.mkdir(exist_ok=False)
        invocation = {'command': entry['command'], 'executableSha256': sha256(entry['command'][0]),
                      'fixtureSha256': entry['fixtureSha256'], 'fixtureDependencies': entry['fixtureDependencies'],
                      'variant': entry['variant'], 'variantLabel': entry['variantLabel'],
                      'runtime': entry['runtime'], 'passed': False}
        write_json(folder / 'invocation.json', invocation)
        env = os.environ.copy()
        env.update({'PYTHONIOENCODING': 'utf-8', 'FALCOR_DEVMODE': '0'})
        started = time.monotonic()
        print('SSPM_V6_START', entry['name'], flush=True)
        try:
            require(sha256(fixtures[entry['fixture']]) == invocation['fixtureSha256'] and
                    all(sha256(asset['path']) == asset['sha256'] for asset in invocation['fixtureDependencies']),
                    'Fixture or dependent texture changed after plan creation')
            with (folder / 'console.log').open('wb') as log:
                process = subprocess.run(entry['command'], cwd=Path(entry['command'][0]).parent, env=env,
                                         stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            invocation['processExitCode'] = process.returncode
            require(process.returncode == 0, f'Application exited {process.returncode}')
            require(sha256(entry['command'][0]) == invocation['executableSha256'], 'Executable changed during capture')
            require(sha256(fixtures[entry['fixture']]) == invocation['fixtureSha256'] and
                    all(sha256(asset['path']) == asset['sha256'] for asset in invocation['fixtureDependencies']),
                    'Fixture or dependent texture changed during capture')
            invocation['validation'] = validate_case(entry, folder / 'result.json', args.coverage_reference)
            invocation['passed'] = True
        except Exception as error:
            invocation['error'] = f'{type(error).__name__}: {error}'
            if entry['renderer'] == 'sspm-adaptive' and invocation.get('processExitCode') == 0 and str(error).startswith('Independent final composition mismatch:'):
                invocation['baselineKnownFailure'] = {'type': 'strict-composition-oracle-failure',
                    'rawValidationRetained': True, 'countsAsImplementationPass': False,
                    'scope': 'Preserved v5 baseline failed the strict composition oracle. Per-pixel diagnostics are required to attribute a particular failure to projection rounding.'}
                baseline_report = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
                invocation['validation'] = {'timing': timing_summary(baseline_report),
                    'implementationContractPassed': False}
        invocation['wallSecondsIncludingStartupAndCapture'] = time.monotonic() - started
        write_json(folder / 'validation.json', invocation)
        summary['cases'][entry['name']] = invocation
        write_json(output / 'summary.json', summary)
        print('SSPM_V6_RESULT', entry['name'], invocation['passed'], invocation.get('error', ''), flush=True)
    names = summary['cases']
    if all(name in names and names[name]['passed'] for name in ('legacy-frozen', 'legacy-current')):
        comparison = compare_reports(output / 'legacy-frozen/result.json', output / 'legacy-current/result.json')
        comparison['gatePassed'] = all(comparison['textures'][key]['bitIdentical'] for key in ('gPosW', 'gThp', 'gDiffuseRadianceHitDist'))
        comparison['gatePassed'] &= all(comparison['textures'][key]['relativeRMSE'] <= 1e-5 for key in ('gPhotonRadiance', 'finalOutput'))
        summary['legacyPreserved'] = comparison
    if all(name in names and names[name]['passed'] for name in ('v5-preservation-frozen', 'v5-preservation-current')):
        comparison = compare_reports(output / 'v5-preservation-frozen/result.json', output / 'v5-preservation-current/result.json')
        comparison['gatePassed'] = all(comparison['textures'][key]['bitIdentical'] for key in ('gPosW', 'gThp', 'gDiffuseRadianceHitDist'))
        comparison['gatePassed'] &= comparison['textures']['finalOutput']['relativeRMSE'] <= 1e-5
        summary['v5Preserved'] = comparison
    camera_comparisons = {}
    for photons in (200000, 3000000):
        native, legacy = f'camera-native-{photons}', f'camera-legacy-{photons}'
        if all(name in names and names[name]['passed'] for name in (native, legacy)):
            try:
                camera_comparisons[str(photons)] = compare_camera(output / native / 'result.json', output / legacy / 'result.json')
            except (AssertionError, KeyError, ValueError, OSError) as error:
                camera_comparisons[str(photons)] = {'passed': False, 'error': f'{type(error).__name__}: {error}'}
    if camera_comparisons:
        summary['cameraPolicyComparisons'] = camera_comparisons
    aux_comparisons = {}
    for photons in (200000, 3000000):
        reference = f'aux-reference-{photons}'
        for variant in ('aggregate', 'cap1', 'cap3'):
            candidate = f'aux-{variant}-{photons}'
            if all(name in names and names[name]['passed'] for name in (reference, candidate)):
                try:
                    aux_comparisons[candidate] = compare_aux(output / reference / 'result.json', output / candidate / 'result.json')
                except (AssertionError, KeyError, ValueError, OSError) as error:
                    aux_comparisons[candidate] = {'passed': False, 'error': f'{type(error).__name__}: {error}'}
    if aux_comparisons:
        summary['auxiliaryAggregationComparisons'] = aux_comparisons
    summary['passed'] = (all(entry['passed'] for entry in names.values())
                         and summary.get('legacyPreserved', {}).get('gatePassed', True)
                         and summary.get('v5Preserved', {}).get('gatePassed', True)
                         and all(entry['passed'] for entry in camera_comparisons.values())
                         and all(entry['passed'] for entry in aux_comparisons.values()))
    write_json(output / 'summary.json', summary)
    print(json.dumps({'summary': str(output / 'summary.json'), 'passed': summary['passed']}), flush=True)
    raise SystemExit(0 if summary['passed'] else 1)


if __name__ == '__main__':
    main()
