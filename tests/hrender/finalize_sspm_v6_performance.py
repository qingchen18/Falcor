"""Finalize recorded SSPM timing evidence and a standard matplotlib figure.

Reads JSON and telemetry provenance, never image buffers or GPU APIs. The six
accepted static jobs remain part of an explicitly failed original campaign;
the nine bounded-motion jobs belong to a distinct, completed campaign. Use
--execute to write fresh outputs after both strict last-frame A/B checks pass.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


STATIC_JOBS = ('3m-cached-v5', '3m-cached-reference', '3m-cached-optimized',
               '3m-regenerate-reference', '3m-regenerate-optimized', '3m-regenerate-v5')
MOVING_JOBS = ('3m-moving-optimized', '3m-moving-v5', '3m-moving-reference',
               '3m-moving-opaque-private', '3m-moving-historical-reference',
               '200k-moving-optimized', '200k-moving-reference', '200k-moving-v5',
               '3m-moving-original-camera')
REDUCTIONS = {'finalOutput', 'sspmIrradiance', 'sspmCausticFlux', 'sspmGlobalFlux',
              'sspmCausticFluxFold0', 'sspmCausticFluxFold1',
              'sspmGlobalFluxFold0', 'sspmGlobalFluxFold1',
              'sspmV6AuxCausticFlux', 'sspmV6AuxGlobalFlux'}
EXACT_CHANNELS = {'gPosW', 'gPathInfo', 'gThp', 'gDiffuseRadianceHitDist', 'gEmissive',
                  'sspmReceiverPosition', 'sspmReceiverNormalArea', 'sspmReceiverSurface',
                  'sspmTerminalSurface', 'sspmTerminalNormal', 'sspmV6AuxInfo',
                  'sspmV6QueryInfo', 'sspmV6QueryCoordinates', 'sspmV6TerminalTriangle0',
                  'sspmV6TerminalTriangle1', 'sspmV6TerminalTriangle2', 'sspmV6TerminalPrimitive'}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def same_path(first, second):
    return Path(first).resolve() == Path(second).resolve()


def near(first, second):
    return finite(first) and math.isclose(first, second, rel_tol=1e-6, abs_tol=1e-9)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class Evidence:
    def __init__(self):
        self.documents = {}
        self.sources = {}

    def read(self, path):
        path = Path(path).resolve()
        if path not in self.documents:
            raw = path.read_bytes()
            self.documents[path] = json.loads(raw.decode('utf-8-sig'))
            self.sources[str(path)] = hashlib.sha256(raw).hexdigest()
        return self.documents[path]

    def pin(self, path):
        path = Path(path).resolve()
        self.sources[str(path)] = sha256(path)
        return {'path': str(path), 'sha256': self.sources[str(path)]}


def campaign(evidence, path, bounded):
    path = Path(path).resolve()
    acquisition = evidence.read(path / 'acquisition.json')
    plan = evidence.read(path / 'plan.json')
    audit = evidence.read(path / 'performance-audit.json')
    for key in ('pinnedFilesUnchanged', 'runtimeHashesUnchanged', 'postflightNoCompetingProcesses', 'telemetryStopped'):
        require(acquisition.get(key) is True, f'{path.name}: {key} failed')
    telemetry = acquisition.get('telemetryAudit', {})
    require(telemetry.get('passed') is True and telemetry.get('stderrEmpty') is True and
            telemetry.get('processAliveUntilOwnedStop') is True and not telemetry.get('errors'),
            f'{path.name}: invalid or incomplete telemetry')
    evidence.pin(path / 'gpu-telemetry.csv')
    evidence.read(path / 'preflight.json')
    evidence.read(path / 'postflight.json')
    rows = acquisition['jobs']
    if bounded:
        require(acquisition.get('completed') is True and acquisition.get('acquiredAllJobs') is True and
                acquisition.get('cpuPerformanceAuditPassed') is True and not acquisition.get('errors') and
                acquisition.get('completionChecks') and all(acquisition['completionChecks'].values()),
                'Bounded-motion campaign did not complete every acceptance gate')
        require(tuple(row['name'] for row in rows) == MOVING_JOBS and all(row.get('passed') is True for row in rows),
                'Bounded-motion campaign must contain exactly nine accepted moving jobs')
        require(tuple(job['name'] for job in plan['jobs']) == MOVING_JOBS and plan.get('onlyMoving') is True and
                plan.get('selectedJobCount') == 9 and near(plan.get('trajectoryStepX'), .0002),
                'Bounded-motion job selection or trajectory changed')
        require(audit.get('passed') is True and audit.get('profiledCases') == 9,
                'Bounded-motion independent timing audit failed')
    else:
        require(acquisition.get('completed') is False and acquisition.get('acquiredAllJobs') is False and
                tuple(row['name'] for row in rows[:6]) == STATIC_JOBS and len(rows) == 7 and
                rows[6]['name'] == '3m-moving-optimized' and rows[6].get('passed') is False,
                'Preserve the original six accepted static jobs and failed wide-motion job')
        # The seven recorded cases can pass the timing/provenance analyzer;
        # only acquisition enforces the 15-job count and zero-query-miss gate.
        require(all(row.get('passed') is True for row in rows[:6]) and
                acquisition.get('cpuPerformanceAuditPassed') is False and
                any('unsupported v6 terminal queries' in error for error in acquisition.get('errors', [])),
                'Original campaign failure was removed or its static rows did not pass')
    return {'folder': path, 'acquisition': acquisition, 'plan': plan, 'audit': audit,
            'rows': rows if bounded else rows[:6]}


def distribution(value, samples, name):
    require(isinstance(value, dict) and value.get('samples') == samples, name + ': wrong sample count')
    for key in ('p50Ms', 'p95Ms', 'minMs', 'maxMs', 'firstHalfMedianMs', 'secondHalfMedianMs',
                'lastQuarterP50Ms', 'lastQuarterP95Ms'):
        require(finite(value.get(key)) and value[key] > 0, name + ': invalid ' + key)
    require(value['p95Ms'] >= value['p50Ms'] and finite(value.get('secondHalfVsFirstHalfPercent')) and
            len(value.get('quarterMedianMs', [])) == 4 and all(finite(x) and x > 0 for x in value['quarterMedianMs']) and
            value.get('lastQuarterSamples') == samples // 4, name + ': incomplete drift/percentile evidence')
    return value


def compact_case(evidence, source, row):
    name = row['name']
    jobs = [job for job in source['plan']['jobs'] if job['name'] == name]
    require(len(jobs) == 1, 'Missing or duplicate planned job: ' + name)
    job = jobs[0]
    folder = Path(row['caseFolder']).resolve()
    require(same_path(folder, job['caseFolder']) and folder.is_relative_to(source['folder']),
            name + ': evidence folder changed')
    report = evidence.read(folder / 'result.json')
    validation = evidence.read(folder / 'validation.json')
    invocation = evidence.read(folder / 'invocation.json')
    audit = row.get('cpuAudit', {})
    stored = [item for item in source['audit']['cases'] if same_path(item['folder'], folder)]
    require(audit.get('passed') is True and audit.get('checks') and all(check['passed'] for check in audit['checks']) and
            len(stored) == 1 and stored[0].get('passed') is True and
            all(stored[0].get(key) == audit.get(key) for key in ('configuration', 'pipeline', 'passes', 'executableSha256')),
            name + ': independent row/file timing audits disagree')
    config = audit['configuration']
    expected_step = .0002 if job['motion'] == 'moving' else 0.
    frames, warmup = (4096, 1024) if job['motion'] == 'cached' else (512, 256)
    require(report.get('success') is True and config.get('width') == report.get('width') == 1920 and
            config.get('height') == report.get('height') == 1080 and config.get('frames') == report.get('frames') == frames and
            config.get('warmupFrames') == warmup and config.get('expectedSamples') == frames - warmup and
            config.get('photonCount') == report.get('photonCount') == job['photonCount'] and
            config.get('seed') == report.get('seed') == 1337 and config.get('denoise') is False and
            config.get('motion') == job['motion'] and near(config.get('cameraStepX'), expected_step) and
            near(report.get('performance', {}).get('cameraStepX'), expected_step), name + ': workload changed')
    if job['motion'] == 'moving':
        require(near(job.get('cameraStepX'), expected_step) and
                config.get('variantLabel') == job.get('variantLabel') and
                job.get('trajectoryIdentity') == 'linear-x-step=0.0002', name + ': trajectory identity changed')
    require(validation.get('command') == invocation.get('command') and validation.get('processExitCode') == 0 and
            validation.get('executableSha256') == invocation.get('executableSha256') ==
            audit.get('executableSha256') == job['expectedExecutableSha256'] == row.get('executableSha256'),
            name + ': command/EXE provenance changed')
    camera = report.get('camera', {})
    require(camera.get('focalLength') == 66. and len(camera.get('target', [])) == 3 and
            near(camera['target'][1], .990944) and camera['target'][2] == 0 and
            config.get('camera') == camera and config.get('variantLabel') == validation.get('variantLabel') ==
            invocation.get('variantLabel'), name + ': main-view/camera provenance changed')
    known = audit.get('baselineKnownFailure')
    implementation = validation.get('passed') is True
    if not implementation:
        require(job['variant'] == 'v5' and row.get('retainedKnownBaselineFailure') is True and
                isinstance(known, dict) and known.get('type') == 'strict-composition-oracle-failure' and
                known.get('countsAsImplementationPass') is False and
                validation.get('error', '').startswith('AssertionError: Independent final composition mismatch:'),
                name + ': inadmissible implementation failure')
    require(row.get('implementationPassed') is implementation, name + ': implementation status changed')
    variant = config.get('variant', {})
    if job['variant'] == 'v5':
        require(report.get('renderer') == 'sspm-adaptive', name + ': wrong preserved baseline renderer')
    else:
        expected_traversal = 'reference-anyhit' if job['variant'] in ('reference', 'historical-reference') else 'opaque-fast'
        require(report.get('renderer') == 'sspm-v6' and implementation and row.get('queryMissTerminalPixels') == 0 and
                validation['validation']['audit']['finalComposition']['queryMissTerminalPixels'] == 0 and
                variant.get('cameraPolicy') == ('legacy-fixed-lobe' if job['legacyCamera'] else 'native-importance') and
                variant.get('photonTraversal') == expected_traversal and variant.get('bandwidth') == 'two-fold-crossfit' and
                variant.get('coverageEnabled') is True and
                variant.get('auxiliaryCellAggregation') is (job['variant'] == 'optimized'), name + ': v6 variant/coverage changed')
        if job['variant'] != 'historical-reference':
            require(report['adaptiveSettings'].get('numericalReductionVersion') == 2 and
                    report['adaptiveSettings'].get('privatePowerShards') == 8, name + ': wrong reduction version')
    samples = frames - warmup
    pipeline = distribution(audit.get('pipeline'), samples, name)
    passes = {key: distribution(value, samples, name + '/' + key) for key, value in audit['passes'].items()}
    coverage = audit.get('lastFrameCoverage', {})
    require(all(finite(coverage.get(key)) and 0 <= coverage[key] <= 1 for key in
                ('finalFrameTerminalFillFraction', 'finalFrameAtlasFillFraction')), name + ': invalid last-frame fill')
    auxiliary = audit.get('lastFrameAuxiliaryReceiver')
    logical = auxiliary.get('auxDeposits') if isinstance(auxiliary, dict) else None
    physical = auxiliary.get('cellAggregation', {}).get('physicalDeposits') if isinstance(auxiliary, dict) else None
    return {'id': name, 'sourceCampaign': str(source['folder']), 'caseFolder': str(folder),
            'sourceResult': str(folder / 'result.json'), 'timingAccepted': True,
            'implementationPassed': implementation, 'baselineKnownFailure': known,
            'plannedVariant': job['variant'], 'variant': variant, 'variantLabel': config.get('variantLabel'),
            'configuration': config, 'executableSha256': audit['executableSha256'],
            'frames': frames, 'warmupFrames': warmup, 'samples': samples,
            'cameraStepX': expected_step, 'pipeline': pipeline, 'passes': passes, 'lastFrameCoverage': coverage,
            'generatedFrames': audit.get('generatedFrames'), 'kernelExecutions': audit.get('kernelExecutions'),
            'lastGeneratedFrameAuxiliaryReceiver': auxiliary,
            'lastGeneratedFrameLogicalDeposits': logical, 'lastGeneratedFramePhysicalDeposits': physical,
            'lastGeneratedFramePhysicalToLogicalRatio': physical / logical if finite(physical) and finite(logical) and logical > 0 else None,
            'lastExecutedInternalStageGpuMs': audit.get('lastExecutedInternalStageGpuMs'),
            'internalStageScope': audit.get('internalStageStatisticsPolicy'),
            'queryMissTerminalPixels': row.get('queryMissTerminalPixels')}


def wide_motion_failure(evidence, source):
    diagnosis_path = source['folder'] / 'moving-coverage-diagnosis.json'
    diagnosis = evidence.read(diagnosis_path)
    require(diagnosis.get('diagnosisComplete') is True and diagnosis.get('originalCampaignCompleted') is False and
            diagnosis.get('originalZeroMissingAcceptancePassed') is False and diagnosis.get('missingTerminalPixels') == 234 and
            diagnosis.get('missingClassification', {}).get('left') == 234 and
            diagnosis['missingClassification'].get('strictlyInsideFrustum') == 0 and
            diagnosis.get('conclusion', {}).get('all234ConfirmedKnownOffscreenTerminalScopeLimit') is True,
            'Missing or changed independent diagnosis of the 234 excluded wide-motion endpoints')
    result = Path(diagnosis['sourceResult'])
    report = evidence.read(result)
    require(near(report.get('performance', {}).get('cameraStepX'), .002), 'Original failed trajectory changed')
    for path in (result, result.parent / 'validation.json', result.parent / 'invocation.json', source['folder'] / 'acquisition.json'):
        evidence.read(path)
        require(diagnosis['sourceSha256'].get(str(path)) == evidence.sources[str(path.resolve())],
                'Original failure source SHA changed: ' + str(path))
    preserved = evidence.read(source['folder'] / 'preserved-harness-sources.json')
    for item in preserved:
        require(evidence.pin(item['preserved'])['sha256'] == item['sha256'] and
                any(pin['path'] == item['source'] and pin['sha256'] == item['sha256']
                    for pin in source['plan']['pinnedFiles']), 'Original captured harness SHA changed')
    require(len(preserved) == 2, 'Both original harness source files must be retained')
    return {'excludedFromAcceptedTimings': True, 'originalCampaignCompleted': False,
            'originalGateStillFailed': True, 'cameraStepX': .002, 'queryMissTerminalPixels': 234,
            'sourceResult': str(result), 'sourceDiagnosis': str(diagnosis_path),
            'classification': diagnosis['missingClassification'], 'projection': diagnosis['projection'],
            'conclusion': diagnosis['conclusion'], 'originalSourceSha256': diagnosis['sourceSha256'],
            'preservedOriginalHarness': preserved}


def strict_comparison(evidence, path, cases, auxiliary):
    result = evidence.read(path)
    names = ('3m-moving-opaque-private', '3m-moving-optimized') if auxiliary else ('3m-moving-reference', '3m-moving-opaque-private')
    require(result.get('passed') is True and all(same_path(result[key], cases[name]['sourceResult'])
            for key, name in zip(('first', 'second'), names)), 'Strict A/B does not bind the required performance chain')
    textures = result.get('textures', {})
    required = REDUCTIONS | EXACT_CHANNELS | ({'gDiffuseDepth'} if auxiliary else set())
    require(required <= set(textures) and all(item.get('passed') is True for item in textures.values()),
            'Strict A/B has failed or missing semantic channels')
    error_key = 'rgbRelativeRMSE' if auxiliary else 'relativeRMSE'
    for name in REDUCTIONS:
        item = textures[name]
        require(item.get('alphaBitIdentical') is True and item.get('pointwiseFloatTolerancePassed') is True and
                finite(item.get(error_key)) and 0 <= item[error_key] <= 1e-5 and
                (not auxiliary or item.get('finite') is True), 'Strict A/B weakened the original RGB/count gate')
    hashes = {cases[name]['executableSha256'] for name in names}
    require(len(hashes) == 1, 'Strict A/B changed executable')
    if auxiliary:
        require(result.get('sameRecordedExecutableSha256') in hashes and
                all(result.get(key) and all(item.get('equal') is True for item in result[key].values())
                    for key in ('photonStatistics', 'coreAuxiliaryStatistics')) and
                len(result.get('independentValidation', [])) == 2 and
                all(item.get('passed') is True for item in result['independentValidation']) and
                result.get('cellAggregationDiagnostics') and all(item.get('passed') is True for item in result['cellAggregationDiagnostics']),
                'Auxiliary strict A/B event or provenance gate failed')
    else:
        require(sorted(result.get('opaqueFastPath', [])) == [False, True] and result.get('statistics') and
                all(item.get('equal') is True for item in result['statistics'].values()), 'Traversal strict A/B event gate failed')
    return {'path': str(Path(path).resolve()), 'passed': True, 'firstCase': names[0], 'secondCase': names[1],
            'executableSha256': next(iter(hashes)), 'textures': textures,
            'scope': 'Same-trajectory 3M native-camera final-frame sampled equivalence, not an all-frame or arbitrary-scene proof.'}


def collect(static_path, moving_path, traversal_path, auxiliary_path):
    evidence = Evidence()
    static = campaign(evidence, static_path, False)
    moving = campaign(evidence, moving_path, True)
    require(static['plan']['runtimeHashes'] == moving['plan']['runtimeHashes'], 'Campaigns changed recorded executable versions')
    rows = [compact_case(evidence, source, row) for source in (static, moving) for row in source['rows']]
    cases = {row['id']: row for row in rows}
    require(len(rows) == len(cases) == 15, 'Accepted timing set must contain six static and nine bounded-motion jobs')
    failed = wide_motion_failure(evidence, static)
    strict = [strict_comparison(evidence, traversal_path, cases, False),
              strict_comparison(evidence, auxiliary_path, cases, True)]
    main = {motion: {variant: cases[f'3m-{motion}-{variant}'] for variant in ('v5', 'reference', 'optimized')}
            for motion in ('cached', 'regenerate', 'moving')}
    supplementary = [row for row in rows if row['id'] not in {value['id'] for panel in main.values() for value in panel.values()}]
    reductions = {motion: {'referenceP50Ms': panel['reference']['pipeline']['p50Ms'],
                          'optimizedP50Ms': panel['optimized']['pipeline']['p50Ms'],
                          'observedP50ReductionPercent': (1 - panel['optimized']['pipeline']['p50Ms'] /
                                                        panel['reference']['pipeline']['p50Ms']) * 100}
                  for motion, panel in main.items()}
    evidence.pin(Path(__file__))
    return {'schemaVersion': 1, 'recordedUtc': datetime.now(timezone.utc).isoformat(),
            'acceptedTimingCases': 15, 'acceptedStaticCases': 6, 'acceptedBoundedMotionCases': 9,
            'comparisonStatus': 'strict-final-frame-reference-to-opaque-private-to-optimized-chain-passed',
            'originalCampaignCompleted': False, 'boundedMotionCampaignCompleted': True,
            'scope': 'Recorded renderer-pass GPU timestamp distributions. No UI FPS conversion, formal repeated-run significance, or V5 equal-quality speedup claim.',
            'qualityScope': 'Two strict A/B comparisons bind the native-camera moving final frame. V5 has a different sampling/lighting contract. Preferred-camera data is an absolute timing observation only.',
            'motionScope': 'Static cached/regenerate step=0 and fresh bounded moving step=.0002 are separate panels. Failed .002 motion is excluded, retained, and remains failed.',
            'statisticalScope': 'One acquisition per configuration; P50/P95 and half/quarter drift describe these samples, not independent repeated experiments.',
            'telemetryScope': 'Whole-device telemetry and named-process snapshots require reviewer interpretation of clock/temperature/power drift; acquisition completion alone is not thermal-stability certification.',
            'lastFrameScope': 'Fill and logical/physical deposit counts describe the final captured or last generated frame; internal stage observations are not per-frame P50/P95.',
            'campaigns': [{'folder': str(source['folder']), 'completed': source['acquisition']['completed'],
                           'recordedCaseTimingAuditPassed': source['audit']['passed'],
                           'fullCampaignPerformanceAuditPassed': source['acquisition']['cpuPerformanceAuditPassed'],
                           'telemetryAudit': source['acquisition']['telemetryAudit'],
                           'runtimeHashes': source['plan']['runtimeHashes'],
                           'pinnedFilesUnchanged': True, 'runtimeHashesUnchanged': True,
                           'recordedStartUtc': source['acquisition']['recordedStartUtc'],
                           'recordedEndUtc': source['acquisition']['recordedEndUtc']}
                          for source in (static, moving)],
            'acceptedCases': rows, 'mainCaseIds': {motion: {key: value['id'] for key, value in panel.items()} for motion, panel in main.items()},
            'supplementaryCaseIds': [row['id'] for row in supplementary],
            'currentReferenceVsOptimized': reductions, 'strictFinalFrameComparisons': strict,
            'excludedWideMotion': failed, 'sourceSha256': evidence.sources}


def draw_figure(data, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cases = {row['id']: row for row in data['acceptedCases']}
    colors = ('#8b95a5', '#d69032', '#168785')
    titles = ('Cached photons | static, step 0', 'Regenerate photons | static, step 0',
              'Bounded camera motion | step 0.0002')
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.8), sharey=False)
    plot_data = []
    for axis, (motion, ids), title in zip(axes, data['mainCaseIds'].items(), titles):
        values = [cases[ids[variant]] for variant in ('v5', 'reference', 'optimized')]
        p50 = [row['pipeline']['p50Ms'] for row in values]
        p95 = [row['pipeline']['p95Ms'] for row in values]
        maximum = max(p95)
        axis.bar(range(3), p50, color=colors, width=.62, zorder=3)
        axis.vlines(range(3), p50, p95, color='#263443', lw=1.7, zorder=4)
        for index, (low, high) in enumerate(zip(p50, p95)):
            axis.hlines(high, index - .12, index + .12, color='#263443', lw=1.7, zorder=4)
            axis.text(index, high + maximum * .045, f'{low:.2f} / {high:.2f}', ha='center', va='bottom', fontsize=9)
        axis.set_ylim(0, maximum * 1.30)
        axis.set_xticks(range(3), ('V5*', 'V6 reference', 'V6 optimized'))
        axis.set_title(title, fontsize=11, pad=14)
        axis.set_ylabel('Renderer GPU time (ms)')
        axis.set_xlabel(f"{values[0]['samples']:,} measured frames; {values[0]['warmupFrames']:,} warmup", labelpad=12)
        axis.grid(axis='y', color='#dce2e8', alpha=.8, zorder=0)
        axis.spines[['top', 'right']].set_visible(False)
        plot_data.append({'motion': motion, 'independentZeroBasedYAxis': True,
                          'cases': [{'id': row['id'], 'p50Ms': lo, 'p95Ms': hi, 'samples': row['samples'],
                                     'cameraStepX': row['cameraStepX']} for row, lo, hi in zip(values, p50, p95)]})
    fig.suptitle('SSPM v6 | recorded renderer GPU time at 3M photons', fontsize=16, y=.98)
    adapter = cases['3m-cached-reference']['configuration']['adapter']
    fig.text(.5, .905, f'1920 x 1080 | {adapter} | V6 native camera | NRD off', ha='center', fontsize=10)
    fig.legend(handles=[Patch(facecolor='#788b9a', label='Bar: P50'),
                        Line2D([0], [0], color='#263443', marker='_', label='Cap: P95')],
               loc='lower center', bbox_to_anchor=(.5, .155), ncol=2, frameon=False, fontsize=10)
    fig.text(.5, .12, 'Value labels: P50 / P95 (ms). Each panel uses its own scale starting at zero.', ha='center', fontsize=9)
    fig.text(.5, .073, '* V5 uses a different sampling/lighting contract; these bars do not establish equal-quality speedup.', ha='center', fontsize=9)
    fig.text(.5, .033, 'Bounded motion is a separate trajectory. The wider step 0.002 campaign remains failed and is excluded.', ha='center', fontsize=9)
    fig.subplots_adjust(left=.055, right=.985, bottom=.31, top=.80, wspace=.30)
    fig.savefig(path, dpi=160, facecolor='white')
    plt.close(fig)
    return plot_data


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--static-campaign', type=Path, required=True)
    parser.add_argument('--moving-campaign', type=Path, required=True)
    parser.add_argument('--traversal-ab', type=Path, required=True)
    parser.add_argument('--auxiliary-ab', type=Path, required=True)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--figure', type=Path)
    parser.add_argument('--figure-json', type=Path)
    parser.add_argument('--execute', action='store_true', help='Write fresh JSON/PNG outputs after all evidence gates pass')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output_json or root / 'docs/optimization/SSPM-v6-Performance.json'
    figure = args.figure or root / 'docs/optimization/v6-stages/04-performance-3m.png'
    sidecar = args.figure_json or figure.with_suffix('.json')
    paths = [path.resolve() for path in (output, figure, sidecar)]
    require(len(set(paths)) == 3 and all(not path.exists() for path in paths), 'Preserve prior outputs; choose fresh JSON/PNG paths')
    data = collect(args.static_campaign, args.moving_campaign, args.traversal_ab, args.auxiliary_ab)
    if not args.execute:
        print(json.dumps({'passed': True, 'acceptedTimingCases': len(data['acceptedCases']), 'outputsWritten': False,
                          'gpuStarted': False, 'figureWouldBeScientificTimingPlot': True}))
        return
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    plot_data = draw_figure(data, figure)
    image_sha = sha256(figure)
    data['figure'] = {'path': str(figure.resolve()), 'sha256': image_sha, 'sidecar': str(sidecar.resolve())}
    write_json(output, data)
    write_json(sidecar, {'schemaVersion': 1, 'type': 'scientific-performance-figure', 'renderedScreenshot': False,
                        'image': str(figure.resolve()), 'imageSha256': image_sha,
                        'evidence': str(output.resolve()), 'evidenceSha256': sha256(output),
                        'sourceSha256': data['sourceSha256'], 'plotData': plot_data,
                        'scope': data['scope'], 'qualityScope': data['qualityScope'],
                        'motionScope': data['motionScope'], 'statisticalScope': data['statisticalScope']})
    print(json.dumps({'passed': True, 'gpuStarted': False, 'acceptedTimingCases': 15,
                      'output': str(output.resolve()), 'figure': str(figure.resolve()), 'imageSha256': image_sha}))


if __name__ == '__main__':
    main()
