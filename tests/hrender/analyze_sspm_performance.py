"""Audit completed SSPM timing evidence using JSON only; never start GPU work.

Examples:
  python tests/hrender/analyze_sspm_performance.py build/sspm-optimization/RUN --output audit.json
  python tests/hrender/analyze_sspm_performance.py CASE_A CASE_B --expected-exe-sha256 SHA

Passing this audit establishes timing/provenance consistency, not an idle GPU,
equal image quality, actual application FPS, or formal performance acceptance.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from sspm_v6_variants import auxiliary_diagnostics, close_float, variant_from_command, variant_label


SCOPE = (
    'Sum of renderer-pass GPU timestamps; excludes scene updates outside the '
    'pipeline, output blit, UI and present. Synchronous readback changes CPU '
    'pacing. Enabled diagnostics and adaptive internal timer resolve/copies '
    'remain part of the measured implementation.'
)
LIMITATIONS = [
    'A single short run per configuration is not an independent repeated benchmark.',
    'Idle/background load, GPU clocks, temperature and power require external telemetry and reviewer judgment.',
    'P50/P95 and half-run drift are descriptive; they do not establish statistical significance.',
    'Cached, regenerate and moving cases have different work and must be interpreted separately.',
    'Legacy and adaptive use different sampling/lighting contracts; these are implementation-cost comparisons, not equal-quality speedups.',
    'Fill fractions describe only the last captured frame and this scene/camera.',
    'Do not convert pipeline milliseconds directly into measured application FPS.',
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def positive_finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def distribution(values):
    if not values:
        return None
    split = len(values) // 2
    first = statistics.median(values[:split]) if split else values[0]
    second = statistics.median(values[split:])
    quarters = [values[len(values) * i // 4:len(values) * (i + 1) // 4] for i in range(4)]
    quarter_medians = [statistics.median(part) if part else None for part in quarters]
    last_quarter = quarters[-1]
    return {
        'samples': len(values), 'p50Ms': percentile(values, .5),
        'p95Ms': percentile(values, .95), 'minMs': min(values), 'maxMs': max(values),
        'firstHalfMedianMs': first, 'secondHalfMedianMs': second,
        'secondHalfVsFirstHalfPercent': (second / first - 1) * 100,
        'quarterMedianMs': quarter_medians,
        'lastQuarterSamples': len(last_quarter),
        'lastQuarterP50Ms': percentile(last_quarter, .5),
        'lastQuarterP95Ms': percentile(last_quarter, .95),
    }


def command_value(command, flag, converter=str, default=None):
    if flag not in command:
        return default
    index = command.index(flag)
    if index + 1 >= len(command):
        raise ValueError(f'Missing value after {flag}')
    return converter(command[index + 1])


def audit_case_data(report, validation, invocation=None, summary_entry=None, allow_baseline_failure=False):
    """Pure in-memory checks; the CLI wrapper only reads evidence files."""
    checks = []

    def check(name, passed, details=None):
        row = {'name': name, 'passed': bool(passed)}
        if details is not None:
            row['details'] = details
        checks.append(row)

    command = validation.get('command', [])
    check('commandRecorded', isinstance(command, list) and bool(command))
    if not isinstance(command, list):
        command = []
    frames = report.get('frames')
    perf = report.get('performance', {})
    warmup = perf.get('warmupFrames')
    known_baseline_failure = (allow_baseline_failure and report.get('renderer') == 'sspm-adaptive' and
        validation.get('baselineKnownFailure', {}).get('type') == 'strict-composition-oracle-failure' and
        validation.get('baselineKnownFailure', {}).get('countsAsImplementationPass') is False and
        str(validation.get('error', '')).startswith('AssertionError: Independent final composition mismatch:') and
        validation.get('passed') is False)
    check('completedSuccessfully', report.get('success') is True and
          (validation.get('passed') is True or known_baseline_failure) and validation.get('processExitCode') == 0,
          {'implementationValidationPassed': validation.get('passed'), 'explicitRetainedBaselineFailure': known_baseline_failure})
    check('gpuProfilingEnabled', perf.get('gpuProfiling') is True and '--profile-gpu' in command)
    check('synchronousReadbackRecorded', perf.get('synchronousBenchmarkReadback') is True)
    check('integerFrameBudget', integer(frames) and integer(warmup) and frames > warmup >= 0)
    standard_budget = (frames, warmup) in ((96, 16), (48, 8))
    expected_samples = frames - warmup if integer(frames) and integer(warmup) else None
    expected_command = {'--frames': frames, '--benchmark-warmup': warmup,
                        '--width': report.get('width'), '--height': report.get('height'),
                        '--photon-count': report.get('photonCount'), '--seed': report.get('seed'),
                        '--sampling-mode': report.get('samplingMode')}
    for flag, expected in expected_command.items():
        actual = command_value(command, flag, int)
        check(f'commandMatchesReport:{flag}', actual == expected, {'command': actual, 'report': expected})
    check('rendererMatchesCommand', command_value(command, '--renderer') == report.get('renderer'))
    variant = variant_from_command(command)
    label = validation.get('variantLabel', variant_label(variant))
    if 'variant' in validation:
        check('recordedVariantMatchesCommand', validation['variant'] == variant)
    for record_name, record in (('invocation', invocation), ('summary', summary_entry)):
        if record is not None and 'variant' in record:
            check(record_name + 'VariantMatchesCommand', record['variant'] == variant)
            check(record_name + 'VariantLabelMatches', record.get('variantLabel') == label)
    for flag, key in (('--camera-focal-length', 'focalLength'),):
        if flag in command:
            check('cameraMatchesCommand:' + flag, close_float(report.get('camera', {}).get(key), command_value(command, flag, float)))
    for flag, index in (('--camera-target-y', 1), ('--camera-target-z', 2)):
        if flag in command:
            target = report.get('camera', {}).get('target', [])
            check('cameraMatchesCommand:' + flag, len(target) == 3 and close_float(target[index], command_value(command, flag, float)))
    auxiliary_metadata = 'not-applicable'
    aux_diagnostics = None
    if report.get('renderer') == 'sspm-v6':
        settings = report.get('adaptiveSettings', {})
        policy = report.get('cameraSampling')
        # Historical native captures may predate explicit policy metadata.
        # Never admit an explicitly requested legacy policy without its proof.
        if isinstance(policy, dict):
            legacy = '--legacy-camera-sampling' in command
            check('cameraPolicyMatchesCommand', policy.get('policy') == variant['cameraPolicy'] and
                  policy.get('mode') == int(legacy) and policy.get('biasedCompatibilityPolicy') is legacy and
                  policy.get('invalidSamplesTerminate') is True and policy.get('photonSamplingMode') == 0 and
                  close_float(policy.get('legacyDielectricSelector'), .1) and close_float(policy.get('legacyMixtureSelector'), .2))
        else:
            check('historicalNativeCameraWithoutPolicy', '--legacy-camera-sampling' not in command and
                  'auxiliaryCellAggregation' not in settings)
        check('photonSamplingModeRemainsNative', report.get('samplingMode') == 0)
        check('opaqueTraversalMatchesCommand', settings.get('opaqueFastPath') is ('--reference-photon-traversal' not in command))
        check('crossfitMatchesCommand', settings.get('crossfitBandwidth') is ('--v6-coupled-bandwidth' not in command) and
              settings.get('bandwidthSelection') == variant['bandwidth'])
        check('coverageMatchesCommand', settings.get('coverageEnabled') is variant['coverageEnabled'])
        has_aux = 'auxiliaryCellAggregation' in settings
        requested_aux = '--v6-aux-cell-bins' in command or '--v6-aux-bin-capacity' in command
        if has_aux:
            auxiliary_metadata = 'reported-v1'
            check('auxiliaryModeMatchesCommand', settings['auxiliaryCellAggregation'] is variant['auxiliaryCellAggregation'])
            capacity = settings.get('auxiliaryCapacity', {})
            check('auxiliaryCapacityMatchesCommand', capacity.get('activeBinCapacity') == variant['activeBinCapacity'] and
                  integer(capacity.get('activeBinCapacity')) and capacity.get('maxBins') == 1048576 and
                  integer(capacity.get('maxBins')) and 1 <= variant['activeBinCapacity'] <= 1048576)
            aux_diagnostics = auxiliary_diagnostics(report.get('adaptiveSspm', {}).get('auxiliaryReceiver', {}),
                                                    variant['auxiliaryCellAggregation'], variant['activeBinCapacity'])
            check('auxiliaryDiagnosticContract', aux_diagnostics['passed'], aux_diagnostics)
        else:
            auxiliary_metadata = 'historical-private: no auxiliary metadata reported'
            check('historicalPrivateRequiresNoNewAuxFlags', not requested_aux)
    camera_step = perf.get('cameraStepX', 0)
    command_step = command_value(command, '--camera-step-x', float, 0.)
    check('cameraStepMatchesCommand', isinstance(camera_step, (int, float)) and
          math.isfinite(camera_step) and math.isclose(camera_step, command_step, rel_tol=1e-6, abs_tol=1e-9))
    rows = perf.get('timingFrames', [])
    check('timingRowsPresent', isinstance(rows, list) and bool(rows))
    if not isinstance(rows, list):
        rows = []
    frame_ids = [row.get('frame') for row in rows]
    check('frameSequenceComplete', integer(frames) and frame_ids == list(range(1, frames + 1)),
          {'rows': len(rows), 'expectedFrames': frames})
    selected = [row for row in rows if integer(row.get('frame')) and integer(warmup) and row['frame'] > warmup]
    check('postWarmupSampleCount', len(selected) == expected_samples and len(selected) > 0,
          {'observed': len(selected), 'expected': expected_samples})
    bad_totals, bad_passes, bad_sums, bad_names = [], [], [], []
    reference_names = None
    for row in rows:
        frame = row.get('frame')
        total = row.get('pipelineGpuMs')
        passes = row.get('passes', [])
        if not positive_finite(total):
            bad_totals.append(frame)
        valid_passes = isinstance(passes, list) and bool(passes) and all(
            isinstance(item, dict) and isinstance(item.get('name'), str) and item['name'] and
            positive_finite(item.get('gpuMs')) for item in passes)
        if not valid_passes:
            bad_passes.append(frame)
            continue
        names = [item['name'] for item in passes]
        if reference_names is None:
            reference_names = names
        if names != reference_names or len(names) != len(set(names)):
            bad_names.append(frame)
        if not positive_finite(total) or not math.isclose(total, sum(item['gpuMs'] for item in passes),
                                                        rel_tol=1e-9, abs_tol=1e-7):
            bad_sums.append(frame)
    check('allPipelineTimesPositiveFinite', not bad_totals, {'badFrames': bad_totals})
    check('allPassTimesPositiveFinite', not bad_passes, {'badFrames': bad_passes})
    check('passNamesUniqueAndStable', not bad_names and bool(reference_names), {'badFrames': bad_names})
    check('passSumMatchesPipeline', not bad_sums, {'badFrames': bad_sums})
    moving = isinstance(camera_step, (int, float)) and camera_step != 0
    regenerate = '--regenerate-every-frame' in command
    motion = 'moving' if moving else 'regenerate' if regenerate else 'cached'
    stats_key = 'adaptiveSspm' if report.get('renderer') in ('sspm-adaptive', 'sspm-v6') else 'sspm'
    stats = report.get(stats_key, {})
    expected_generations = frames if moving or regenerate else 1
    check('generationCountMatchesWorkload', stats.get('generatedFrames') == expected_generations,
          {'motion': motion, 'observed': stats.get('generatedFrames'), 'expected': expected_generations})
    if stats_key == 'adaptiveSspm':
        check('kernelExecutionCountMatchesWorkload', stats.get('kernelExecutions') == expected_generations)
        check('kernelCacheFlagMatchesWorkload', stats.get('cachedKernel') is (motion == 'cached'))
        check('adaptiveDoesNotRunNRD', report.get('denoise') is False and report.get('nrdHistoryResets') == 0 and
              report.get('composition', {}).get('nrdExecuted') is False)
        check('regenerationSettingMatchesCommand', report.get('adaptiveSettings', {}).get('regenerateEveryFrame') is regenerate)
    else:
        check('legacyNRDSettingMatchesCommand', report.get('denoise') is ('--no-nrd' not in command))
    hashes = {'validation': validation.get('executableSha256')}
    if invocation is not None:
        hashes['invocation'] = invocation.get('executableSha256')
        check('invocationCommandUnchanged', invocation.get('command') == command)
        check('invocationFixtureProvenanceUnchanged', all(invocation.get(key) == validation.get(key)
              for key in ('fixtureSha256', 'fixtureDependencies')))
    if summary_entry is not None:
        hashes['summary'] = summary_entry.get('executableSha256')
        check('summaryCommandUnchanged', summary_entry.get('command') == command)
        check('summaryFixtureProvenanceUnchanged', all(summary_entry.get(key) == validation.get(key)
              for key in ('fixtureSha256', 'fixtureDependencies')))
        check('summaryCasePassed', summary_entry.get('passed') is True or
              (known_baseline_failure and summary_entry.get('baselineKnownFailure') == validation.get('baselineKnownFailure')))
    hash_values = list(hashes.values())
    valid_hashes = all(isinstance(value, str) and len(value) == 64 and
                       all(c in '0123456789abcdefABCDEF' for c in value) for value in hash_values)
    check('recordedExecutableHashesAgree', valid_hashes and len({str(value).lower() for value in hash_values}) == 1,
          hashes)
    timing_validation = validation.get('validation', {}).get('timing') or {}
    coverage_keys = ('finalFrameTerminalPixels', 'finalFrameTerminalFillFraction',
                     'finalFrameAtlasPixels', 'finalFrameAtlasFillFraction', 'coverageScope')
    coverage = {key: timing_validation[key] for key in coverage_keys if key in timing_validation}
    for key in ('finalFrameTerminalFillFraction', 'finalFrameAtlasFillFraction'):
        if key in coverage:
            check(f'coverageInRange:{key}', isinstance(coverage[key], (int, float)) and
                  math.isfinite(coverage[key]) and 0 <= coverage[key] <= 1)
    all_valid_timing = not (bad_totals or bad_passes or bad_names or bad_sums)
    totals = [row['pipelineGpuMs'] for row in selected] if all_valid_timing else []
    passes = {name: distribution([next(item['gpuMs'] for item in row['passes'] if item['name'] == name)
                                  for row in selected]) for name in reference_names or []} if all_valid_timing else {}
    return {
        'passed': all(item['passed'] for item in checks), 'checks': checks,
        'configuration': {'renderer': report.get('renderer'), 'motion': motion,
                          'regenerateEveryFrame': regenerate, 'denoise': report.get('denoise'),
                          'width': report.get('width'), 'height': report.get('height'),
                          'photonCount': report.get('photonCount'), 'seed': report.get('seed'),
                          'allocatedPhotons': stats.get('allocatedPhotons'),
                          'dispatchedPhotons': stats.get('dispatchedPhotons'),
                          'launchedPhotons': stats.get('launchedPhotons'),
                          'samplingMode': report.get('samplingMode'), 'scene': report.get('scene'),
                          'adapter': report.get('adapter'),
                          'camera': report.get('camera'), 'cameraSampling': report.get('cameraSampling'),
                          'adaptiveSettings': report.get('adaptiveSettings'),
                          'variant': variant, 'variantLabel': label,
                          'auxiliaryMetadata': auxiliary_metadata,
                          'fixtureSha256': validation.get('fixtureSha256'),
                          'fixtureDependencies': validation.get('fixtureDependencies'),
                          'focalLength': report.get('camera', {}).get('focalLength'),
                          'cameraStepX': camera_step, 'frames': frames, 'warmupFrames': warmup,
                          'expectedSamples': expected_samples,
                          'samplingContract': 'default 80/40 samples' if standard_budget else
                          'extended: expected frames and warmup verified against recorded command flags'},
        'executableSha256': validation.get('executableSha256'),
        'implementationValidationPassed': validation.get('passed'),
        'baselineKnownFailure': validation.get('baselineKnownFailure'),
        'pipeline': distribution(totals), 'passes': passes, 'lastFrameCoverage': coverage,
        'generatedFrames': stats.get('generatedFrames'), 'kernelExecutions': stats.get('kernelExecutions'),
        'eligiblePhotons': stats.get('eligiblePhotons'), 'screenDeposits': stats.get('screenDeposits'),
        'lastFrameAuxiliaryReceiver': stats.get('auxiliaryReceiver'),
        'lastFrameCellAggregationAudit': aux_diagnostics,
        'lastExecutedInternalStageGpuMs': stats.get('lastExecutedStageGpuMs'),
        'internalStageTimingsValid': stats.get('stageTimingsValid'),
        'internalStageTimingScope': stats.get('stageTimingScope'),
        'internalStageStatisticsPolicy': 'Last execution observations only; not per-frame samples, P50 or P95. Cached generation may describe an earlier frame.',
        'displayFpsObservation': perf.get('displayFps'),
        'displayFpsScope': 'UI pacing observation; distinct from renderer pipeline GPU timestamp throughput.',
    }


def discover_cases(inputs):
    found = {}
    for item in inputs:
        path = Path(item).resolve()
        if not path.exists():
            raise ValueError(f'Input does not exist: {path}')
        if path.is_file():
            if path.name == 'summary.json':
                path = path.parent
            elif path.name in ('result.json', 'validation.json', 'invocation.json'):
                found[path.parent] = None
                continue
            else:
                raise ValueError(f'Expected an evidence folder or result/validation/summary JSON: {path}')
        if (path / 'result.json').exists():
            found[path] = None
            continue
        summary_path = path / 'summary.json'
        if summary_path.exists():
            summary = read_json(summary_path)
            for name, entry in summary.get('cases', {}).items():
                folder = path / name
                if folder.resolve().parent != path:
                    raise ValueError(f'Unexpected case path in summary: {name}')
                found[folder] = {'path': str(summary_path), 'entry': entry}
        else:
            for folder in sorted(path.iterdir()):
                if folder.is_dir() and (folder / 'result.json').exists():
                    found[folder] = None
    if not found:
        raise ValueError('No completed evidence cases found')
    return found


def audit_folders(inputs, expected_hash=None, verify_current=False, allow_multiple=False, allow_baseline_failure=False):
    cases = []
    for folder, summary in discover_cases(inputs).items():
        try:
            report = read_json(folder / 'result.json')
            validation = read_json(folder / 'validation.json')
            # A mixed functional/performance folder is allowed; only profiled cases are selected.
            if (report.get('performance', {}).get('gpuProfiling') is not True and
                    '--profile-gpu' not in validation.get('command', [])):
                continue
            invocation_path = folder / 'invocation.json'
            invocation = read_json(invocation_path) if invocation_path.exists() else None
            audit = audit_case_data(report, validation, invocation, summary['entry'] if summary else None, allow_baseline_failure)
            audit.update({'name': folder.name, 'folder': str(folder),
                          'executablePath': validation['command'][0],
                          'result': str(folder / 'result.json'),
                          'summary': summary['path'] if summary else None})
            if verify_current:
                executable = Path(validation['command'][0])
                actual_hash = hashlib.sha256(executable.read_bytes()).hexdigest()
                matches = actual_hash == audit['executableSha256']
                audit['checks'].append({'name': 'currentExecutableMatchesRecorded', 'passed': matches,
                                        'details': {'path': str(executable), 'currentSha256': actual_hash}})
                audit['passed'] &= matches
            cases.append(audit)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            cases.append({'name': folder.name, 'folder': str(folder), 'passed': False,
                          'error': f'{type(error).__name__}: {error}'})
    hashes = sorted({entry['executableSha256'].lower() for entry in cases
                     if isinstance(entry.get('executableSha256'), str)})
    path_hashes = {}
    for entry in cases:
        if entry.get('executablePath') and entry.get('executableSha256'):
            path_hashes.setdefault(entry['executablePath'], set()).add(entry['executableSha256'].lower())
    stable_per_runtime = bool(path_hashes) and all(len(values) == 1 for values in path_hashes.values())
    checks = {
        'profiledCasesFound': bool(cases),
        'allCaseChecksPassed': bool(cases) and all(entry['passed'] for entry in cases),
        'recordedExecutablePolicySatisfied': stable_per_runtime if allow_multiple else len(hashes) == 1,
        'expectedExecutableHashMatches': expected_hash is None or hashes == [expected_hash.lower()],
    }
    groups = {}
    for entry in cases:
        if 'configuration' not in entry:
            continue
        identity = {**entry['configuration'], 'executableSha256': entry.get('executableSha256')}
        key = json.dumps(identity, sort_keys=True, separators=(',', ':'))
        groups.setdefault(key, {'identity': identity, 'cases': []})['cases'].append(entry['folder'])
    return {
        'schemaVersion': 1, 'recordedUtc': datetime.now(timezone.utc).isoformat(),
        'scope': SCOPE, 'limitations': LIMITATIONS,
        'benchmarkValidity': 'Not decided by this tool; requires external load evidence and reviewer judgment.',
        'inputs': [str(Path(item).resolve()) for item in inputs],
        'expectedExecutableSha256': expected_hash, 'currentExecutableVerification': verify_current,
        'allowMultipleExecutables': allow_multiple,
        'allowRetainedBaselineCompositionFailure': allow_baseline_failure,
        'oneRecordedExecutableAcrossCases': len(hashes) == 1,
        'recordedExecutableHashesByPath': {path: sorted(values) for path, values in path_hashes.items()},
        'recordedExecutableSha256': hashes, 'checks': checks, 'passed': all(checks.values()),
        'profiledCases': len(cases), 'cases': cases,
        'configurationGroups': list(groups.values()),
        'groupStatisticsPolicy': 'No pooled medians across cases, variants, camera policies, executable hashes or workloads.',
    }


def self_test():
    sha = 'a' * 64
    command = ['example.exe', '--renderer', 'sspm-adaptive', '--frames', '48', '--benchmark-warmup', '8',
               '--width', '1322', '--height', '1362', '--photon-count', '3000000', '--seed', '1337',
               '--sampling-mode', '0', '--profile-gpu', '--camera-step-x', '.002', '--no-nrd']
    report = {'success': True, 'renderer': 'sspm-adaptive', 'frames': 48, 'width': 1322, 'height': 1362,
              'photonCount': 3000000, 'seed': 1337, 'samplingMode': 0, 'denoise': False,
              'nrdHistoryResets': 0, 'composition': {'nrdExecuted': False},
              'adaptiveSettings': {'regenerateEveryFrame': False},
              'adaptiveSspm': {'generatedFrames': 48, 'kernelExecutions': 48, 'cachedKernel': False},
              'performance': {'gpuProfiling': True, 'synchronousBenchmarkReadback': True,
                              'warmupFrames': 8, 'cameraStepX': .002,
                              'timingFrames': [{'frame': n, 'pipelineGpuMs': 3., 'passes':
                                               [{'name': 'VBufferPM', 'gpuMs': 1.},
                                                {'name': 'AdaptiveSSPM', 'gpuMs': 2.}]} for n in range(1, 49)]}}
    validation = {'passed': True, 'processExitCode': 0, 'command': command, 'executableSha256': sha}
    if not audit_case_data(report, validation)['passed']:
        raise AssertionError('Valid synthetic moving case rejected')
    extended_report, extended_validation = json.loads(json.dumps(report)), json.loads(json.dumps(validation))
    extended_report['frames'] = 160
    extended_report['performance']['warmupFrames'] = 64
    extended_report['performance']['timingFrames'] = [
        {'frame': n, 'pipelineGpuMs': 3., 'passes': [{'name': 'VBufferPM', 'gpuMs': 1.},
                                                  {'name': 'AdaptiveSSPM', 'gpuMs': 2.}]}
        for n in range(1, 161)]
    extended_report['adaptiveSspm'].update(generatedFrames=160, kernelExecutions=160)
    extended_validation['command'][extended_validation['command'].index('--frames') + 1] = '160'
    extended_validation['command'][extended_validation['command'].index('--benchmark-warmup') + 1] = '64'
    if not audit_case_data(extended_report, extended_validation)['passed']:
        raise AssertionError('Explicit extended sampling budget rejected')
    mutations = [
        ('missing frame', lambda r, v: r['performance']['timingFrames'].pop()),
        ('nonfinite total', lambda r, v: r['performance']['timingFrames'][10].update(pipelineGpuMs=float('nan'))),
        ('zero pass', lambda r, v: r['performance']['timingFrames'][10]['passes'][0].update(gpuMs=0.)),
        ('incorrect sum', lambda r, v: r['performance']['timingFrames'][10].update(pipelineGpuMs=4.)),
        ('cached despite moving', lambda r, v: r['adaptiveSspm'].update(generatedFrames=1)),
        ('wrong warmup', lambda r, v: r['performance'].update(warmupFrames=16)),
    ]
    for name, mutate in mutations:
        r, v = json.loads(json.dumps(report)), json.loads(json.dumps(validation))
        mutate(r, v)
        if audit_case_data(r, v)['passed']:
            raise AssertionError(f'Invalid evidence accepted: {name}')
    wrong_invocation = {'command': command, 'executableSha256': 'b' * 64}
    if audit_case_data(report, validation, wrong_invocation)['passed']:
        raise AssertionError('Conflicting executable hashes accepted')
    baseline_failed = json.loads(json.dumps(validation))
    baseline_failed.update(passed=False, error='AssertionError: Independent final composition mismatch: preserved diagnostic')
    baseline_failed['baselineKnownFailure'] = {'type': 'strict-composition-oracle-failure', 'countsAsImplementationPass': False}
    if audit_case_data(report, baseline_failed)['passed']:
        raise AssertionError('Baseline numeric failure was silently accepted without explicit timing-only opt-in')
    admitted = audit_case_data(report, baseline_failed, allow_baseline_failure=True)
    if not admitted['passed'] or admitted['implementationValidationPassed'] is not False:
        raise AssertionError('Timing-only baseline admission lost the original numeric failure')
    v6_report, v6_validation = json.loads(json.dumps(report)), json.loads(json.dumps(baseline_failed))
    v6_report['renderer'] = 'sspm-v6'
    v6_validation['command'][v6_validation['command'].index('--renderer') + 1] = 'sspm-v6'
    if audit_case_data(v6_report, v6_validation, allow_baseline_failure=True)['passed']:
        raise AssertionError('New v6 numeric failure was mislabeled as an admissible retained baseline')
    v6_report, v6_validation = json.loads(json.dumps(report)), json.loads(json.dumps(validation))
    v6_report['renderer'] = 'sspm-v6'
    v6_validation['command'][v6_validation['command'].index('--renderer') + 1] = 'sspm-v6'
    v6_report['camera'] = {'focalLength': 66., 'target': [0., .990944, 0.]}
    v6_report['cameraSampling'] = {'mode': 0, 'policy': 'native-importance', 'biasedCompatibilityPolicy': False,
        'invalidSamplesTerminate': True, 'photonSamplingMode': 0, 'legacyDielectricSelector': .1, 'legacyMixtureSelector': .2}
    v6_report['adaptiveSettings'].update(opaqueFastPath=True, crossfitBandwidth=True,
        bandwidthSelection='two-fold-crossfit', coverageEnabled=True)
    historical = audit_case_data(v6_report, v6_validation)
    if not historical['passed'] or not historical['configuration']['auxiliaryMetadata'].startswith('historical-private'):
        raise AssertionError('Explicit historical private metadata absence rejected or hidden')
    v6_validation['command'] += ['--v6-aux-cell-bins', '--v6-aux-bin-capacity', '1', '--camera-focal-length', '66',
                                  '--camera-target-y', '.990944', '--camera-target-z', '0']
    v6_report['adaptiveSettings'].update(auxiliaryCellAggregation=True,
        auxiliaryCapacity={'maxBins': 1048576, 'activeBinCapacity': 1})
    v6_report['adaptiveSspm']['auxiliaryReceiver'] = {'auxDeposits': 7, 'cellAggregation': {
        'enabled': True, 'version': 1, 'membership': 'all-members-original-plane-test',
        'physicalDeposits': 4, 'allPassEvents': 1, 'mixedEvents': 1,
        'uniqueBins': 1, 'fallbackCells': 3, 'fallbackPhotonEvents': 4, 'binReservations': 9,
        'binOverflow': 8, 'allFailEvents': 2}}
    v6_validation['variant'] = variant_from_command(v6_validation['command'])
    v6_validation['variantLabel'] = 'capacity-one-test'
    if not audit_case_data(v6_report, v6_validation)['passed']:
        raise AssertionError('Valid capacity fallback benchmark rejected')
    new_mutations = [
        ('camera policy', lambda r, v: r['cameraSampling'].update(mode=1)),
        ('photon policy', lambda r, v: r.update(samplingMode=1)),
        ('opaque traversal', lambda r, v: r['adaptiveSettings'].update(opaqueFastPath=False)),
        ('crossfit', lambda r, v: r['adaptiveSettings'].update(crossfitBandwidth=False)),
        ('coverage', lambda r, v: r['adaptiveSettings'].update(coverageEnabled=False)),
        ('auxiliary mode', lambda r, v: r['adaptiveSettings'].update(auxiliaryCellAggregation=False)),
        ('capacity', lambda r, v: r['adaptiveSettings']['auxiliaryCapacity'].update(activeBinCapacity=3)),
        ('diagnostic bound', lambda r, v: r['adaptiveSspm']['auxiliaryReceiver']['cellAggregation'].update(uniqueBins=2)),
        ('historical metadata with new flags', lambda r, v: r['adaptiveSettings'].pop('auxiliaryCellAggregation')),
        ('variant identity', lambda r, v: v['variant'].update(photonTraversal='reference-anyhit')),
        ('view', lambda r, v: r['camera'].update(target=[0., .5, 0.])),
    ]
    for name, mutate in new_mutations:
        r, v = json.loads(json.dumps(v6_report)), json.loads(json.dumps(v6_validation))
        mutate(r, v)
        if audit_case_data(r, v)['passed']:
            raise AssertionError('Invalid v6 benchmark identity accepted: ' + name)
    return {'selfTestPassed': True, 'validCases': 5, 'invalidCasesRejected': len(mutations) + 3 + len(new_mutations),
            'baselineTimingOptInPreservesNumericFailure': True, 'newV6FailureCannotUseBaselineException': True,
            'cameraVariantAndCapacityContractsVerified': True, 'historicalPrivateExplicitlyLabeled': True,
            'gpuStarted': False, 'rawImagesRead': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='*', help='Completed suite/case folders or their evidence JSON files')
    parser.add_argument('--output', type=Path, help='New JSON audit file; existing evidence is never overwritten')
    parser.add_argument('--expected-exe-sha256', help='Require the same recorded executable hash for all cases')
    parser.add_argument('--verify-current-executable', action='store_true',
                        help='Also hash the current executable; omit for historical runs whose executable changed')
    parser.add_argument('--allow-multiple-executables', action='store_true',
                        help='For explicit frozen-version comparisons, require one stable hash per executable path instead of one hash across all paths')
    parser.add_argument('--allow-baseline-known-failures', action='store_true',
                        help='Audit timing of explicitly recorded preserved-v5 composition failures; numeric failure remains visible and never becomes implementation acceptance')
    parser.add_argument('--self-test', action='store_true', help='CPU-only synthetic consistency and rejection checks')
    args = parser.parse_args()
    if args.expected_exe_sha256 and (len(args.expected_exe_sha256) != 64 or
            any(c not in '0123456789abcdefABCDEF' for c in args.expected_exe_sha256)):
        parser.error('--expected-exe-sha256 must be 64 hexadecimal characters')
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False))
        if not args.folders:
            return 0
    if not args.folders:
        parser.error('Supply completed evidence folders, or use --self-test')
    result = audit_folders(args.folders, args.expected_exe_sha256, args.verify_current_executable,
                          args.allow_multiple_executables, args.allow_baseline_known_failures)
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8', newline='\n') as output:
            output.write(encoded)
        print(json.dumps({'audit': str(args.output.resolve()), 'passed': result['passed'],
                          'profiledCases': result['profiledCases'], 'gpuStarted': False, 'rawImagesRead': False}))
    else:
        print(encoded, end='')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
