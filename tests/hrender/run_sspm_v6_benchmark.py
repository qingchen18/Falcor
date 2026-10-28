"""Acquire serial SSPM timings after precision and strict 3M acceptance.

Plan-only by default. Device telemetry covers startup/captures/idle gaps;
renderer timestamps supply timings. Acquisition consistency does not establish
thermal stability, equal image quality to V5, or measured application FPS.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from analyze_sspm_performance import audit_case_data, audit_folders
from sspm_v6_variants import command_value


GPU_FIELDS = 'timestamp,uuid,index,name,pstate,utilization.gpu,memory.used,power.draw,clocks.gr,clocks.mem,temperature.gpu'
COMPETING = re.compile(r'DeltaForce|delta_force|HRenderNew|Mogwai|FalcorTest|3DMark|FurMark', re.I)
MAX_TELEMETRY_GAP = 5.
FROZEN_STAGE2_SHA = 'd18b9fbdad30ce6bf7d10b0677e09df7ae922dba65660179c090f6cd3fb7cb3f'


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                          encoding='utf-8', newline='\n')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pin(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256(path)}


def unchanged(files):
    return all(Path(item['path']).is_file() and sha256(item['path']) == item['sha256'] for item in files)


def processes():
    command = ['C:/Program Files/PowerShell/7/pwsh.exe', '-NoProfile', '-Command',
               'Get-Process | Select-Object ProcessName,Id,CPU,WorkingSet64 | ConvertTo-Json -Compress']
    result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', check=True, timeout=30)
    rows = json.loads(result.stdout)
    if isinstance(rows, dict):
        rows = [rows]
    require(isinstance(rows, list) and all('ProcessName' in row for row in rows), 'Invalid process inventory')
    return {'recordedUtc': stamp(), 'processes': rows,
            'competing': [row for row in rows if COMPETING.search(row['ProcessName'])]}


def telemetry_time(value):
    # nvidia-smi uses host local time. Convert to UTC for job interval checks.
    return datetime.strptime(value, '%Y/%m/%d %H:%M:%S.%f').astimezone(timezone.utc).timestamp()


def audit_telemetry(text, intervals=(), minimum_samples=2):
    devices, errors = {}, []
    for line, fields in enumerate(csv.reader(io.StringIO(text)), 1):
        fields = [value.strip() for value in fields]
        if not fields or fields == [''] or fields[0].lower() == 'timestamp':
            continue
        try:
            require(len(fields) == 11, 'Expected 11 telemetry columns')
            recorded = telemetry_time(fields[0])
            require(fields[1].startswith('GPU-') and fields[2].isdigit() and fields[3], 'Missing device identity')
            require(re.fullmatch(r'P\d+', fields[4]) is not None, 'Missing P-state')
            values = [float(value) for value in fields[5:]]
            require(all(math.isfinite(value) and value >= 0 for value in values), 'Unavailable/nonfinite device metric')
            require(values[0] <= 100 and values[-1] <= 150, 'Out-of-range utilization or temperature')
            device = devices.setdefault(fields[1], {'index': fields[2], 'name': fields[3], 'times': [], 'utilization': []})
            require(device['index'] == fields[2] and device['name'] == fields[3], 'Device identity changed')
            device['times'].append(recorded)
            device['utilization'].append(values[0])
        except (AssertionError, ValueError, OverflowError) as error:
            errors.append({'line': line, 'error': str(error), 'raw': fields})
    summaries = {}
    for identity, device in devices.items():
        times = device['times']
        gaps = [b - a for a, b in zip(times, times[1:])]
        coverage = []
        for interval in intervals:
            start = datetime.fromisoformat(interval['startedUtc']).timestamp()
            end = datetime.fromisoformat(interval['endedUtc']).timestamp()
            coverage.append({'name': interval['name'], 'passed': times[0] <= start + MAX_TELEMETRY_GAP and
                times[-1] >= end - MAX_TELEMETRY_GAP and
                any(start - MAX_TELEMETRY_GAP <= value <= end + MAX_TELEMETRY_GAP for value in times)})
        passed = (len(times) >= minimum_samples and all(0 < gap <= MAX_TELEMETRY_GAP for gap in gaps) and
                  all(item['passed'] for item in coverage))
        summaries[identity] = {'name': device['name'], 'index': device['index'], 'samples': len(times),
            'maxGapSeconds': max(gaps, default=0), 'maximumUtilizationPercent': max(device['utilization']),
            'jobCoverage': coverage, 'passed': passed}
    return {'passed': bool(devices) and not errors and all(item['passed'] for item in summaries.values()),
            'devices': summaries, 'errors': errors, 'maximumAllowedGapSeconds': MAX_TELEMETRY_GAP,
            'scope': 'Whole-device telemetry; named competing processes are checked in snapshots. Review clocks, temperature and timing drift separately.'}


def idle_samples(nvidia):
    rows = []
    for _ in range(5):
        result = subprocess.run([nvidia, '--query-gpu=' + GPU_FIELDS, '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, check=True, timeout=15)
        require(not result.stderr.strip(), 'Idle telemetry wrote stderr: ' + result.stderr)
        rows.append(result.stdout.strip())
        time.sleep(1)
    audit = audit_telemetry('\n'.join(rows), minimum_samples=5)
    require(audit['passed'], 'Invalid idle telemetry')
    return {'raw': rows, 'audit': audit}


def make_jobs(only_moving=False):
    jobs = []
    order = {'cached': ('v5', 'reference', 'optimized'),
             'regenerate': ('reference', 'optimized', 'v5'),
             'moving': ('optimized', 'v5', 'reference')}
    for motion, variants in order.items():
        for variant in variants:
            jobs.append((f'3m-{motion}-{variant}', motion, variant, 3000000, False))
    jobs.append(('3m-moving-opaque-private', 'moving', 'opaque-private', 3000000, False))
    jobs.append(('3m-moving-historical-reference', 'moving', 'historical-reference', 3000000, False))
    for variant in ('optimized', 'reference', 'v5'):
        jobs.append((f'200k-moving-{variant}', 'moving', variant, 200000, False))
    jobs.append(('3m-moving-original-camera', 'moving', 'optimized', 3000000, True))
    return [job for job in jobs if not only_moving or job[1] == 'moving']


def motion_configuration(motion, moving_step_x):
    require(math.isfinite(moving_step_x) and moving_step_x != 0, 'Moving step must be finite and nonzero')
    step = moving_step_x if motion == 'moving' else 0.
    return {'cameraStepX': step,
            'nominalFinalCameraOffsetX': step * 511 if motion == 'moving' else 0.,
            'trajectoryIdentity': 'linear-x-step=' + format(step, '.9g') if motion == 'moving' else 'static'}


def shader_files(runtime, probe_only=False):
    shader_root = runtime / 'shaders/HRender/Shaders'
    # Probe provenance retains its published SSPMAdaptiveV6-only contract.
    # Acquisition also runs V5, so pin every local HRender shader/helper.
    selected_root = shader_root / 'SSPMAdaptiveV6' if probe_only else shader_root
    return sorted(path for path in selected_root.rglob('*') if path.is_file())


def build_plan(root, current, frozen, output, acceptance, moving_step_x=.002, only_moving=False):
    motion_configuration('moving', moving_step_x)
    source_root = root / 'Source/HRender/Shaders'
    sources = []
    for folder in ('SSPMAdaptiveV6', 'VBufferPMV6'):
        sources += sorted(path for path in (source_root / folder).rglob('*') if path.is_file())
    sources.append(source_root / 'LegacySampling.slang')
    deployment = []
    for source in sources:
        deployed = current / 'shaders/HRender/Shaders' / source.relative_to(source_root)
        actual = sha256(deployed) if deployed.is_file() else None
        deployment.append({'source': pin(source), 'deployed': str(deployed), 'deployedSha256': actual,
                           'matched': actual == sha256(source)})
    files = [pin(runtime / 'HRenderNew.exe') for runtime in (current, frozen)]
    files += [pin(path) for runtime in (current, frozen) for path in shader_files(runtime)]
    files += [pin(path) for runtime in (current, frozen) for path in sorted(runtime.glob('*.dll')) if path.is_file()]
    files += [pin(path) for path in sources]
    scene_root = root / 'data/HRender/scenes/water-caustic'
    scene_files = [pin(path) for path in sorted(scene_root.rglob('*')) if path.is_file()]
    require(scene_files, 'Missing fixed main scene inputs')
    files += scene_files
    for name in ('run_sspm_v6_benchmark.py', 'run_sspm_v6_acceptance.py', 'analyze_sspm_performance.py',
                 'sspm_v6_variants.py', 'compare_sspm_v6_aux.py', 'validate_sspm_adaptive.py', 'validate_sspm_aux_precision.py'):
        files.append(pin(root / 'tests/hrender' / name))
    plan = {'recordedUtc': stamp(), 'mainResolution': [1920, 1080],
            'camera': {'focalLength': 66., 'targetY': .990944, 'targetZ': 0.},
            'onlyMoving': only_moving, 'trajectoryStepX': moving_step_x,
            'motionProtocol': {'subset': 'moving-only' if only_moving else 'all',
                               **motion_configuration('moving', moving_step_x),
                               'frames': 512, 'warmupFrames': 256,
                               'measuredStartCameraOffsetX': moving_step_x * 256,
                               'measuredEndCameraOffsetX': moving_step_x * 511,
                               'offsetScope': 'Nominal 511 translations; renderer uses FP32 camera positions. Distinct steps are separate trajectories.'},
            'runtimeHashes': {str(runtime / 'HRenderNew.exe'): sha256(runtime / 'HRenderNew.exe') for runtime in (current, frozen)},
            'runtimeHashScope': 'Both executables, full HRender shader/helper subtrees and top-level DLLs; PDB/cache/log files excluded',
            'pinnedFiles': files, 'mainSceneInputs': scene_files,
            'currentShaderDeployment': deployment, 'acceptance': acceptance, 'jobs': [],
            'scope': 'Renderer-pass GPU timestamps; no UI FPS or equal-quality V5 speedup inference',
            'order': ('CAB moving primary order; historical and legacy-camera jobs are separate; static jobs omitted' if only_moving else
                      'ABC/BCA/CAB across primary scenarios; historical and legacy-camera jobs are separate'),
            'warmupPolicy': {'cached': [4096, 1024], 'regenerate': [512, 256], 'moving': [512, 256]}}
    runner = root / 'tests/hrender/run_sspm_v6_acceptance.py'
    for name, motion, variant, photons, legacy_camera in make_jobs(only_moving):
        trajectory = motion_configuration(motion, moving_step_x)
        variant_label = name + '/' + trajectory['trajectoryIdentity'] if motion == 'moving' else name
        case = (f'v5-performance-{motion}-sspm-adaptive-nrd0' if variant == 'v5' else f'performance-{motion}-sspm-v6-nrd0')
        runtime = frozen if variant in ('v5', 'historical-reference') else current
        command = [sys.executable, '-B', str(runner), '--suite', 'performance', '--case', case,
                   '--prefix', name, '--output-root', str(output), '--current-runtime', str(runtime),
                   '--performance-photons', str(photons), '--variant-label', variant_label,
                   '--water-width', '1920', '--water-height', '1080', '--water-focal-length', '66',
                   '--water-target-y', '.990944', '--water-target-z', '0', '--timeout', '1500', '--execute']
        if motion == 'moving':
            command += ['--performance-camera-step-x', str(trajectory['cameraStepX'])]
        if variant in ('reference', 'historical-reference'):
            command.append('--reference-photon-traversal')
        if variant == 'optimized':
            command.append('--v6-aux-cell-bins')
        if legacy_camera:
            command.append('--legacy-camera-sampling')
        plan['jobs'].append({'name': name, 'case': case, 'motion': motion, 'variant': variant,
            **trajectory, 'variantLabel': variant_label,
            'photonCount': photons, 'legacyCamera': legacy_camera, 'runtime': str(runtime), 'command': command,
            'scene': str(scene_root / 'waterCaustic.pyscene'), 'fixtureSha256': sha256(scene_root / 'waterCaustic.pyscene'),
            'expectedExecutableSha256': plan['runtimeHashes'][str(runtime / 'HRenderNew.exe')],
            'caseFolder': str(output / name / case)})
    plan['selectedJobCount'] = len(plan['jobs'])
    return plan


def acceptance_inputs(precision, auxiliary, current, declared_probe_sha=None):
    """Recompute the raw probe and bind image acceptance to this executable."""
    from validate_sspm_aux_precision import inspect
    digest = sha256(current / 'HRenderNew.exe')
    probe_report = read(precision)
    require(probe_report.get('renderer') == 'aux-precision-probe', 'Precision prerequisite is not a GPU probe report')
    probe_audit = inspect(probe_report)
    files = [pin(precision), pin(auxiliary)]
    sidecar = Path(precision).parent / 'invocation.json'
    if sidecar.is_file():
        record = read(sidecar)
        command = record.get('command', [])
        require(isinstance(command, list) and all(flag in command for flag in ('--aux-precision-probe', '--headless', '--clear-only')),
                'Precision invocation does not name the GPU probe')
        require(Path(command_value(command, '--report', default='')).resolve() == Path(precision).resolve(), 'Precision invocation names another report')
        require(record.get('passed') is True and record.get('executableSha256') == digest and record.get('processExitCode') == 0,
                'Precision invocation has another EXE or failed exit')
        require(record.get('validation') == probe_audit, 'Precision invocation independent audit changed')
        start, end = record['startedAtUnixSeconds'], record['completedAtUnixSeconds']
        require(isinstance(start, (int, float)) and isinstance(end, (int, float)) and math.isfinite(start) and math.isfinite(end) and end >= start > 0,
                'Precision invocation timestamps are invalid')
        helpers = record.get('deployedShaderHashes', {})
        paths = shader_files(current, probe_only=True)
        expected = {str(path.relative_to(current)).replace('\\', '/'): sha256(path) for path in paths}
        actual = {str(path).replace('\\', '/'): value for path, value in helpers.items()}
        require(expected and actual == expected, 'Precision invocation deployed v6 shader/helper hashes changed')
        require(read(sidecar.parent / 'validation.json') == record, 'Precision validation and invocation disagree')
        source = 'invocation.json: command/exit/timestamps/EXE/deployedShaderHashes/independent audit verified'
        files += [pin(sidecar), pin(sidecar.parent / 'validation.json')]
    else:
        require(declared_probe_sha is not None and declared_probe_sha.lower() == digest,
                'Provide matching precision invocation.json or explicit --precision-exe-sha256')
        source = 'explicit --precision-exe-sha256 fallback; no invocation/deployment provenance sidecar available'
    if declared_probe_sha is not None:
        require(declared_probe_sha.lower() == digest, 'Declared precision EXE SHA conflicts with current runtime')
    comparison = read(auxiliary)
    comparison_entry = None
    if 'auxiliaryAggregationComparisons' in comparison:
        require(comparison.get('passed') is True, 'Auxiliary acceptance suite has unresolved failures')
        comparison_entry = 'auxiliaryAggregationComparisons.aux-aggregate-3000000'
        comparison = comparison['auxiliaryAggregationComparisons']['aux-aggregate-3000000']
    require(comparison.get('passed') is True and comparison.get('sameRecordedExecutableSha256') == digest,
            'Strict auxiliary prerequisite failed or uses another executable')
    require(comparison.get('textures') and all(item.get('passed') is True for item in comparison['textures'].values()), 'Failed auxiliary prerequisite texture')
    for name in ('sspmV6AuxCausticFlux', 'sspmV6AuxGlobalFlux'):
        texture = comparison['textures'][name]
        require(texture.get('alphaBitIdentical') is True and texture.get('pointwiseFloatTolerancePassed') is True and
                math.isfinite(texture['rgbRelativeRMSE']) and texture['rgbRelativeRMSE'] <= 1e-5, 'Auxiliary RGB/count gate weakened')
    modes = []
    for key in ('first', 'second'):
        path = Path(comparison[key])
        report, validation, invocation = read(path), read(path.parent / 'validation.json'), read(path.parent / 'invocation.json')
        require(report.get('success') is True and report.get('renderer') == 'sspm-v6' and
                report.get('photonCount') == 3000000 and report.get('width') == 1920 and report.get('height') == 1080,
                'Auxiliary prerequisite must cover the main view at 3M')
        settings, camera = report['adaptiveSettings'], report['camera']
        require(settings.get('numericalReductionVersion') == 2 and settings.get('privatePowerShards') == 8, 'Auxiliary prerequisite predates 8-shard version')
        require(settings.get('crossfitBandwidth') is True and settings.get('coverageEnabled') is True and
                settings.get('auxiliaryCapacity', {}).get('activeBinCapacity') == 1048576, 'Auxiliary prerequisite changed estimator/capacity')
        require(camera.get('focalLength') == 66. and abs(camera['target'][1] - .990944) <= 1e-6 and camera['target'][2] == 0 and
                report.get('cameraSampling', {}).get('policy') == 'native-importance', 'Auxiliary prerequisite changed main view/camera policy')
        require(validation.get('passed') is True and validation.get('processExitCode') == 0 and
                validation.get('executableSha256') == invocation.get('executableSha256') == digest, 'Auxiliary prerequisite implementation validation failed')
        require(validation['validation']['audit']['finalComposition']['queryMissTerminalPixels'] == 0, 'Unsupported prerequisite terminal queries')
        modes.append(settings.get('auxiliaryCellAggregation'))
        files += [pin(path), pin(path.parent / 'validation.json'), pin(path.parent / 'invocation.json')]
    require(sorted(modes) == [False, True], 'Auxiliary prerequisite is not private versus aggregate')
    return {'passed': True, 'precisionReport': str(Path(precision).resolve()), 'precisionAudit': probe_audit,
            'precisionExecutableSha256': digest, 'precisionProvenance': source,
            'strict3MAuxiliaryComparison': str(Path(auxiliary).resolve()),
            'strict3MComparisonEntry': comparison_entry, 'pinnedFiles': files}


def monitor_check(monitor, error_path):
    require(monitor.poll() is None, 'Device telemetry exited early: ' + str(monitor.returncode))
    require(not error_path.read_text(encoding='utf-8', errors='replace').strip(), 'Device telemetry wrote stderr')


def stop_owned(process):
    if process is None or process.poll() is not None:
        return
    if os.name == 'nt':
        # Kill only the runner tree created here, including its renderer child.
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, timeout=15)
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def job_audit(job, returncode):
    folder = Path(job['caseFolder'])
    report, validation, invocation = read(folder / 'result.json'), read(folder / 'validation.json'), read(folder / 'invocation.json')
    audit = audit_case_data(report, validation, invocation, allow_baseline_failure=True)
    require(audit['passed'], 'CPU timing audit failed: ' + json.dumps([item for item in audit['checks'] if not item['passed']]))
    require(validation['executableSha256'] == job['expectedExecutableSha256'], 'Case EXE differs from fixed plan SHA')
    require(Path(validation['command'][0]).resolve() == (Path(job['runtime']) / 'HRenderNew.exe').resolve(), 'Case runtime path differs from plan')
    require(Path(report['scene']).resolve() == Path(job['scene']).resolve() and validation.get('fixtureSha256') == job['fixtureSha256'],
            'Case scene/fixture differs from fixed plan')
    configuration = audit['configuration']
    cached = job['motion'] == 'cached'
    require(configuration['motion'] == job['motion'] and configuration['photonCount'] == job['photonCount'] and
            configuration['width'] == 1920 and configuration['height'] == 1080 and configuration['seed'] == 1337 and
            configuration['frames'] == (4096 if cached else 512) and configuration['warmupFrames'] == (1024 if cached else 256),
            'Case workload differs from fixed plan')
    require(report['camera']['focalLength'] == 66. and abs(report['camera']['target'][1] - .990944) <= 1e-6 and
            report['camera']['target'][2] == 0 and report['denoise'] is False and
            math.isclose(configuration['cameraStepX'], job['cameraStepX'], rel_tol=1e-6, abs_tol=1e-9) and
            configuration['variantLabel'] == job['variantLabel'],
            'Case view/motion/NRD differs from fixed plan')
    known_baseline = validation.get('passed') is False and job['variant'] == 'v5' and audit['baselineKnownFailure'] is not None
    require((returncode == 0 and validation.get('passed') is True) or (returncode == 1 and known_baseline), 'Runner exit/result violates strict baseline exception')
    query_miss = None
    if report['renderer'] == 'sspm-v6':
        variant = configuration['variant']
        expected_traversal = 'reference-anyhit' if job['variant'] in ('reference', 'historical-reference') else 'opaque-fast'
        require(variant['photonTraversal'] == expected_traversal and
                variant['cameraPolicy'] == ('legacy-fixed-lobe' if job['legacyCamera'] else 'native-importance') and
                variant['auxiliaryCellAggregation'] is (job['variant'] == 'optimized') and
                variant['activeBinCapacity'] == 1048576 and variant['bandwidth'] == 'two-fold-crossfit' and variant['coverageEnabled'] is True,
                'Case estimator variant differs from fixed plan')
        query_miss = validation['validation']['audit']['finalComposition']['queryMissTerminalPixels']
        require(type(query_miss) is int and query_miss == 0, 'Performance final frame has unsupported v6 terminal queries')
        if job['variant'] != 'historical-reference':
            require(report['adaptiveSettings'].get('numericalReductionVersion') == 2 and
                    report['adaptiveSettings'].get('privatePowerShards') == 8, 'Current v6 benchmark has another numerical version')
    require(report['renderer'] == ('sspm-adaptive' if job['variant'] == 'v5' else 'sspm-v6'), 'Case renderer differs from planned variant')
    return {'passed': True, 'implementationPassed': validation.get('passed') is True,
            'retainedKnownBaselineFailure': known_baseline, 'queryMissTerminalPixels': query_miss,
            'executableSha256': validation['executableSha256'], 'cpuAudit': audit}


def completion_checks(results, expected_jobs):
    return {'allExpectedJobsAcquired': results.get('acquiredAllJobs') is True and expected_jobs > 0 and
                len(results['jobs']) == expected_jobs,
            'allJobAuditsPassed': bool(results['jobs']) and all(row.get('passed') is True for row in results['jobs']),
            'noAcquisitionErrors': not results['errors'],
            'postflightNoCompetingProcesses': results.get('postflightNoCompetingProcesses') is True,
            'pinnedFilesUnchanged': results.get('pinnedFilesUnchanged') is True,
            'runtimeHashesUnchanged': results.get('runtimeHashesUnchanged') is True,
            'cpuPerformanceAuditPassed': results.get('cpuPerformanceAuditPassed') is True,
            'telemetryValid': results.get('telemetryAudit', {}).get('passed') is True}


def acquire(root, output, plan, acceptance):
    nvidia = shutil.which('nvidia-smi')
    require(nvidia is not None, 'nvidia-smi required for controlled acquisition')
    require(all(item['matched'] for item in plan['currentShaderDeployment']), 'Build/deploy current v6 shaders before acquisition')
    pinned = plan['pinnedFiles'] + acceptance['pinnedFiles']
    require(unchanged(pinned), 'Pinned runtime/tool/acceptance input changed before acquisition')
    environment = os.environ.copy()
    environment.update(PYTHONIOENCODING='utf-8', FALCOR_DEVMODE='0')
    results = {'recordedStartUtc': stamp(), 'jobs': [], 'completed': False, 'acquiredAllJobs': False,
        'telemetryStopped': False, 'errors': [], 'plan': str(output / 'plan.json'),
        'benchmarkValidity': 'Acquisition consistency only; review clocks/temperature/quarter drift before performance conclusions.'}
    monitor, child = None, None
    telemetry_path, error_path = output / 'gpu-telemetry.csv', output / 'gpu-telemetry-errors.log'
    try:
        preflight = processes()
        preflight['idleDeviceSamples'] = idle_samples(nvidia)
        write(output / 'preflight.json', preflight)
        require(not preflight['competing'], 'Competing renderer/game in preflight')
        with telemetry_path.open('x', encoding='utf-8', newline='') as gpu_log, error_path.open('x', encoding='utf-8') as gpu_errors:
            try:
                monitor = subprocess.Popen([nvidia, '--query-gpu=' + GPU_FIELDS, '--format=csv,nounits', '-lms', '1000'],
                    stdout=gpu_log, stderr=gpu_errors, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                for job in plan['jobs']:
                    monitor_check(monitor, error_path)
                    require(unchanged(pinned), 'Pinned runtime/tool/acceptance input changed between jobs')
                    before = processes()
                    write(output / (job['name'] + '-processes-before.json'), before)
                    require(not before['competing'], 'Competing process before ' + job['name'])
                    print('SSPM_BENCHMARK_START', job['name'], flush=True)
                    started, clock_start = stamp(), time.monotonic()
                    with (output / (job['name'] + '-runner.log')).open('xb') as console:
                        child = subprocess.Popen(job['command'], cwd=root, env=environment, stdout=console, stderr=subprocess.STDOUT,
                                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                        while child.poll() is None:
                            monitor_check(monitor, error_path)
                            require(time.monotonic() - clock_start <= 1800, 'Runner exceeded acquisition time limit')
                            time.sleep(1)
                    monitor_check(monitor, error_path)
                    after = processes()
                    write(output / (job['name'] + '-processes-after.json'), after)
                    row = {'name': job['name'], 'startedUtc': started, 'endedUtc': stamp(),
                        'cameraStepX': job['cameraStepX'], 'trajectoryIdentity': job['trajectoryIdentity'],
                        'processExitCode': child.returncode, 'competingAfter': after['competing'],
                        'caseFolder': job['caseFolder'], 'passed': False}
                    results['jobs'].append(row)
                    write(output / 'acquisition.json', results)
                    require(not after['competing'], 'Competing process after ' + job['name'])
                    row.update(job_audit(job, child.returncode))
                    write(output / 'acquisition.json', results)
                results['acquiredAllJobs'] = True
                monitor_check(monitor, error_path)
            finally:
                try:
                    stop_owned(child)
                except Exception as error:
                    results['errors'].append('Owned runner cleanup: ' + str(error))
                if monitor is not None:
                    results['telemetryExitedBeforeStop'] = monitor.poll() is not None
                    try:
                        stop_owned(monitor)
                    except Exception as error:
                        results['errors'].append('Owned telemetry cleanup: ' + str(error))
                        if monitor.poll() is None:
                            monitor.kill()
                            monitor.wait(timeout=5)
                    results['telemetryExitCodeAfterOwnedStop'] = monitor.returncode
                    results['telemetryStopped'] = monitor.poll() is not None
    except (Exception, KeyboardInterrupt) as error:
        results['errors'].append(f'{type(error).__name__}: {error}')
    finally:
        try:
            postflight = processes()
            postflight['idleDeviceSamples'] = idle_samples(nvidia)
            write(output / 'postflight.json', postflight)
            results['postflightNoCompetingProcesses'] = not postflight['competing']
        except Exception as error:
            results['postflightNoCompetingProcesses'] = False
            results['errors'].append('Postflight: ' + str(error))
        results['pinnedFilesUnchanged'] = unchanged(pinned)
        results['runtimeHashesUnchanged'] = all(Path(path).is_file() and sha256(path) == expected for path, expected in plan['runtimeHashes'].items())
        telemetry = audit_telemetry(telemetry_path.read_text(encoding='utf-8') if telemetry_path.exists() else '', results['jobs'])
        telemetry['stderrEmpty'] = error_path.exists() and not error_path.read_text(encoding='utf-8', errors='replace').strip()
        telemetry['processAliveUntilOwnedStop'] = results.get('telemetryExitedBeforeStop') is False
        telemetry['passed'] &= telemetry['stderrEmpty'] and telemetry['processAliveUntilOwnedStop'] and results['telemetryStopped']
        results['telemetryAudit'] = telemetry
        write(output / 'telemetry-audit.json', telemetry)
        folders = [job['caseFolder'] for job in plan['jobs'] if (Path(job['caseFolder']) / 'result.json').exists()]
        try:
            # Explicit paths: results are nested at job/case, not one level.
            audit = audit_folders(folders, allow_multiple=True, allow_baseline_failure=True)
            write(output / 'performance-audit.json', audit)
            results['cpuPerformanceAuditPassed'] = audit['passed'] and len(audit['cases']) == len(plan['jobs'])
            results['cpuPerformanceAudit'] = str(output / 'performance-audit.json')
        except Exception as error:
            results['cpuPerformanceAuditPassed'] = False
            results['errors'].append('CPU performance audit: ' + str(error))
        results['completionChecks'] = completion_checks(results, len(plan['jobs']))
        results['completed'] = all(results['completionChecks'].values())
        results['recordedEndUtc'] = stamp()
        write(output / 'acquisition.json', results)
    return results


def self_test():
    import copy
    from unittest.mock import Mock
    jobs = make_jobs()
    require(len(jobs) == 15 and len({item[0] for item in jobs}) == 15, 'Benchmark identity collision')
    primary = {('3m-' + motion + '-' + variant, motion, variant, 3000000, False)
               for motion in ('cached', 'regenerate', 'moving') for variant in ('v5', 'reference', 'optimized')}
    require(primary <= set(jobs), 'Incomplete primary matrix')
    require(sum(item[4] for item in jobs) == 1 and any(item[2] == 'historical-reference' for item in jobs), 'Mixed historical/camera groups')
    moving_jobs = make_jobs(only_moving=True)
    require(len(moving_jobs) == 9 and moving_jobs == [job for job in jobs if job[1] == 'moving'],
            'Moving-only subset changed identities or includes static workloads')
    require(motion_configuration('moving', .002)['cameraStepX'] == .002 and
            motion_configuration('moving', .0002)['cameraStepX'] == .0002 and
            motion_configuration('moving', .0002)['nominalFinalCameraOffsetX'] == .0002 * 511 and
            motion_configuration('cached', .0002)['cameraStepX'] == 0 and
            motion_configuration('regenerate', .0002)['cameraStepX'] == 0 and
            motion_configuration('moving', -.0002)['cameraStepX'] == -.0002 and
            motion_configuration('moving', .002)['trajectoryIdentity'] !=
            motion_configuration('moving', .0002)['trajectoryIdentity'], 'Motion protocol changed or merged trajectories')
    from run_sspm_v6_acceptance import make_cases
    original_cases, bounded_cases = make_cases(), make_cases(.0002)
    require(len(original_cases) == len(bounded_cases), 'Camera step changed case population')
    changed_steps = 0
    for original, bounded in zip(original_cases, bounded_cases):
        expected = copy.deepcopy(original)
        if original['suite'] == 'performance' and '--camera-step-x' in original['flags']:
            step = expected['flags'].index('--camera-step-x') + 1
            require(float(original['flags'][step]) == .002, 'Original moving default changed')
            expected['flags'][step] = str(.0002)
            changed_steps += 1
        require(expected == bounded, 'Camera step changed another case field: ' + original['name'])
    require(changed_steps > 0, 'No moving performance step was overridden')
    require(any('--camera-step-x' in entry['flags'] and
                float(entry['flags'][entry['flags'].index('--camera-step-x') + 1]) == -.0002
                for entry in make_cases(-.0002)), 'Negative moving step rejected')
    rejected_steps = 0
    for step in (0., float('inf'), float('nan')):
        for constructor in (lambda value: motion_configuration('moving', value), make_cases):
            try:
                constructor(step)
            except AssertionError:
                rejected_steps += 1
            else:
                raise AssertionError('Invalid moving step admitted')
    header = GPU_FIELDS + '\n'
    def row(second):
        return f'2026/10/23 12:00:{second:02d}.000, GPU-test, 0, Device, P0, 70, 2000, 50, 1000, 7000, 65\n'
    valid = header + ''.join(row(second) for second in range(4))
    require(audit_telemetry(valid)['passed'], 'Valid telemetry rejected')
    for text in (header, valid.replace('70, 2000', 'N/A, 2000'), header + row(0) + row(9), valid + 'bad row\n'):
        require(not audit_telemetry(text)['passed'], 'Invalid telemetry admitted')
    distant = datetime.fromtimestamp(telemetry_time('2026/10/23 12:02:00.000'), timezone.utc).isoformat()
    require(not audit_telemetry(valid, [{'name': 'uncovered', 'startedUtc': distant, 'endedUtc': distant}])['passed'],
            'Telemetry missing the job interval admitted')
    monitor, error_file = Mock(), Mock()
    monitor.poll.return_value, error_file.read_text.return_value = None, ''
    monitor_check(monitor, error_file)
    for exit_code, stderr in ((1, ''), (None, 'NVML failed')):
        monitor.poll.return_value, error_file.read_text.return_value = exit_code, stderr
        try:
            monitor_check(monitor, error_file)
        except AssertionError:
            continue
        raise AssertionError('Dead/error telemetry process admitted')
    complete = {'acquiredAllJobs': True, 'jobs': [{'passed': True}], 'errors': [],
        'postflightNoCompetingProcesses': True, 'pinnedFilesUnchanged': True, 'runtimeHashesUnchanged': True,
        'cpuPerformanceAuditPassed': True, 'telemetryAudit': {'passed': True}}
    require(all(completion_checks(complete, 1).values()), 'Valid acquisition gate rejected')
    mutations = [('runtimeHashesUnchanged', False), ('pinnedFilesUnchanged', False),
        ('postflightNoCompetingProcesses', False), ('cpuPerformanceAuditPassed', False),
        ('telemetryAudit', {'passed': False}), ('acquiredAllJobs', False), ('jobs', []), ('errors', ['failure'])]
    for key, value in mutations:
        changed = copy.deepcopy(complete)
        changed[key] = value
        require(not all(completion_checks(changed, 1).values()), 'Invalid final acquisition gate admitted: ' + key)
    return {'passed': True, 'plannedJobs': 15, 'movingOnlyJobs': 9, 'primaryJobs': 9,
            'movingStepOverrideCases': changed_steps, 'nonMovingCasesUnchanged': True,
            'distinctMotionProtocolsVerified': True, 'invalidMovingStepsRejected': rejected_steps,
            'negativeMovingStepAccepted': True, 'invalidTelemetryCasesRejected': 4,
            'uncoveredJobIntervalRejected': True, 'deadOrErrorMonitorCasesRejected': 2,
            'invalidFinalAcquisitionCasesRejected': len(mutations),
            'gpuStarted': False, 'scope': 'CPU-only job/telemetry self-test; plan parsing is separate'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--reference-runtime', type=Path, help='Frozen Stage2 runtime for V5/historical; primary reference uses current-runtime')
    parser.add_argument('--current-runtime', type=Path)
    parser.add_argument('--precision-report', type=Path, help='Raw GPU probe result independently recomputed before execution')
    parser.add_argument('--precision-exe-sha256', help='Explicit probe EXE provenance fallback when invocation.json is absent')
    parser.add_argument('--aux-acceptance', type=Path, help='Passed same-EXE private/aggregate 3M comparison at numerical version 2')
    parser.add_argument('--moving-step-x', type=float, default=.002,
                        help='Per-frame moving workload translation; default .002 preserves the original trajectory')
    parser.add_argument('--only-moving', action='store_true', help='Acquire the nine moving jobs only; no cached/regenerate jobs')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    motion_configuration('moving', args.moving_step_x)
    if args.self_test:
        print(json.dumps(self_test()))
        if args.prefix is None:
            return 0
    if not args.prefix or not all(c.isalnum() or c in '-_' for c in args.prefix) or args.output_root is None or args.reference_runtime is None:
        parser.error('Supply --prefix, --output-root and --reference-runtime; use a fresh simple prefix')
    if args.execute and (args.precision_report is None or args.aux_acceptance is None):
        parser.error('--execute requires --precision-report and --aux-acceptance')
    if args.precision_exe_sha256 is not None:
        require(re.fullmatch('[0-9a-fA-F]{64}', args.precision_exe_sha256) is not None, 'Probe EXE SHA must be 64 hexadecimal characters')
    root = Path(__file__).resolve().parents[2]
    current = (args.current_runtime or root / 'build/windows-vs2022/bin/Release').resolve()
    frozen = args.reference_runtime.resolve()
    require(current != frozen and sha256(frozen / 'HRenderNew.exe') == FROZEN_STAGE2_SHA,
            '--reference-runtime must be the distinct frozen Stage2 runtime with its original executable SHA')
    output = args.output_root.resolve() / args.prefix
    output.mkdir(parents=True, exist_ok=False)
    acceptance = ({'passed': False, 'status': 'prerequisite paths not supplied; plan only'} if
                  args.precision_report is None or args.aux_acceptance is None else
                  acceptance_inputs(args.precision_report, args.aux_acceptance, current, args.precision_exe_sha256))
    plan = build_plan(root, current, frozen, output, acceptance, args.moving_step_x, args.only_moving)
    write(output / 'plan.json', plan)
    if not args.execute:
        print(json.dumps({'plan': str(output / 'plan.json'), 'jobs': len(plan['jobs']), 'gpuStarted': False,
            'currentShaderDeploymentMatched': all(item['matched'] for item in plan['currentShaderDeployment'])}))
        return 0
    require(acceptance.get('passed') is True, 'Rendering prerequisites failed')
    results = acquire(root, output, plan, acceptance)
    print(json.dumps({'acquisition': str(output / 'acquisition.json'), 'completed': results['completed'],
                      'telemetryStopped': results['telemetryStopped']}), flush=True)
    return 0 if results['completed'] else 1


if __name__ == '__main__':
    sys.exit(main())
