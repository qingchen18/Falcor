"""Index accepted evidence and retained failures without replacing raw results."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def record(path):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': digest}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    e = a.evidence
    sources = {
        'static': e / 'static-acceptance-final/metrics.json',
        'dynamic': e / 'dynamic-acceptance-audited/metrics.json',
        'performance': e / 'performance-acceptance/metrics.json',
        'focalProfiles': e / 'focal-profiles-reference-sensitivity/metrics.json',
        'referenceConvergence': e / 'reference-convergence-4096/metrics.json',
        'lambert': e / 'lambert-analytic-r16.json',
        'cameraOptics': e / 'camera-optics-r16.json',
        'kernelQuadrature': ROOT / 'build/sspm-quality/kernel-independent-quadrature.json',
        'qualityRegression': e / 'quality-regression-r20/metrics.json',
        'hardware': e / 'preflight/hardware-r20.json',
        'candidate': a.candidate / 'manifest.json',
        'offlineReproducibility': e / 'reference-reproducibility/manifest.json',
        'ui': e / 'ui-verification/metadata.json',
    }
    data = {name: read(path) for name, path in sources.items()}
    doc = ROOT / 'docs/optimization/SSPM-Quality-Q0-Q6-Acceptance.md'
    assert 'PERFORMANCE_PENDING' not in doc.read_text(encoding='utf-8')
    exe = record(ROOT / 'build/windows-vs2022/bin/Release/HRenderNew.exe')
    assert data['candidate']['executableSha256'] == exe['sha256']
    assert data['lambert']['passed'] and data['cameraOptics']['passed'] and data['kernelQuadrature']['passed']
    assert data['qualityRegression']['results'][0]['metrics']['full']['nrmse'] < 1e-4
    assert data['ui']['renderResolution'] == [1920, 1080] and data['ui']['fpsVisible']
    assert data['ui']['executableSha256'] == exe['sha256']
    static = data['static']
    dynamic = data['dynamic']
    performance = data['performance']
    profiles = data['focalProfiles']['results']
    stable = [i for i, (x, y) in enumerate(zip(profiles[4]['features'], profiles[5]['features'])) if x['passed'] and y['passed']]
    focal = {'source': str(sources['focalProfiles'].resolve()), 'selectionUsesReferencesOnly': True,
        'referenceStableIndices': stable, 'referenceStableCount': len(stable),
        'allReferenceSelectedFeatures': len(profiles[0]['features']),
        'candidates': [{'image': r['image'], 'passedAllSelected': r['passedFeatures'],
            'passedReferenceStable': sum(r['features'][i]['passed'] for i in stable),
            'allReferenceStablePassed': bool(stable) and all(r['features'][i]['passed'] for i in stable)} for r in profiles[:4]]}
    gates = {
        'radiometricLambertAndOptics': True,
        'independentKernelQuadrature': True,
        'nrmseReductionAllRoisThreeSeeds': all(static['nrmseAtLeast30PercentReductionAllThreeSeedsByRoi'].values()),
        **dynamic['gates'],
        'strictAllRoiReferenceConvergence': data['referenceConvergence']['referenceConverged'],
        'fine512AllReferenceStablePeaks': focal['candidates'][2]['allReferenceStablePassed'],
        'staticWindowed30FpsMeanAndP95AllThreeRuns':
            performance['groups']['quality-unprofiled']['allThreeMeanFpsAtLeast30'] and
            performance['groups']['quality-unprofiled']['allThreeApplicationP95Within33_33Ms'],
        'dynamicWindowed30FpsMeanAndP95AllThreeRuns':
            performance['groups']['dynamic-unprofiled']['allThreeMeanFpsAtLeast30'] and
            performance['groups']['dynamic-unprofiled']['allThreeApplicationP95Within33_33Ms'],
    }
    roots = ['stages', 'tuning-r16', 'tuning-r16-retry', 'validation-r16', 'preview-validation-r17',
             'dynamic-r18', 'water-validation-r19', 'water-validation-r20', 'performance-r20']
    cases = []
    invalid_geometry = {'dynamic-r18/water-step', 'dynamic-r18/water-continuous'}
    for group in roots:
        directory = e / group
        if not directory.exists():
            continue
        for case in sorted(p for p in directory.iterdir() if p.is_dir()):
            validation = case / 'validation.json'
            report = case / 'result.json'
            if not validation.exists() and not report.exists():
                continue
            key = f'{group}/{case.name}'
            v = read(validation) if validation.exists() else {}
            role = 'retained_evidence'
            if key in invalid_geometry:
                role = 'excluded_stale_static_acceleration_structure'
            elif group == 'water-validation-r19':
                role = 'excluded_device_removed_during_geometry_update'
            elif group == 'tuning-r16' and case.name == 'default-128':
                role = 'excluded_monitor_timeout_no_complete_acquisition_validation'
            elif 'preview' in group:
                role = 'experimental_approximation_not_recommended'
            elif case.name == 'Q0-v6-legacy':
                role = 'biased_compatibility_control_not_ground_truth'
            cases.append({'case': str(case.resolve()), 'role': role,
                'acquisitionPassed': v.get('passed'), 'errors': v.get('errors', []),
                'steadyPerformanceAcquisitionEligible': v.get('performance', {}).get('eligibleForSteadyRanking', False),
                'validation': record(validation) if validation.exists() else None,
                'report': record(report) if report.exists() else None,
                'screenshots': v.get('screenshots', [])})
    code = [ROOT / name for name in ['Source/HRender/App/HRenderApp.cpp', 'Source/HRender/App/HRenderApp.h',
        'Source/HRender/CMakeLists.txt', 'Source/HRender/Passes/QualitySSPM.cpp', 'Source/HRender/Passes/QualitySSPM.h',
        'tools/run-sspm-quality.ps1', 'tests/hrender/run_quality_case.py', 'tests/hrender/run_quality_suite.py',
        'docs/review/SSPM-Offline-Quality-Plan.md', 'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene']]
    code += list((ROOT / 'Source/HRender/Shaders/SSPMQuality').glob('*'))
    code += list((ROOT / 'tools/quality').glob('*.py'))
    code += list((ROOT / 'tests/hrender').glob('quality-*.json'))
    code_records = []
    for path in sorted(code):
        blob = path.read_bytes()
        blob.decode('utf-8-sig')
        code_records.append({**record(path), 'utf8Bom': blob.startswith(b'\xef\xbb\xbf'),
                             'crlfCount': blob.count(b'\r\n'), 'lineCount': len(blob.splitlines())})
    index = {'schemaVersion': 1, 'status': 'implementation_and_comparison_complete_with_unmet_acceptance_targets',
        'resolution': [1920, 1080], 'vr': False, 'nrd': False, 'executable': exe,
        'document': record(doc), 'sources': {name: record(path) for name, path in sources.items()},
        'sourceFiles': code_records, 'gates': gates, 'allCandidateTargetsPassed': all(gates.values()),
        'focalReferenceSensitivity': focal, 'cases': cases,
        'v6Preservation': static['v6Preservation'],
        'verifiedContinuousFloatFields': dynamic['verifiedFloatFields'],
        'scope': 'Runtime and data acquisition success is separate from physical quality and target acceptance; failed and superseded evidence remains preserved.',
        'build': record(ROOT / 'build/sspm-quality/build-quality-release-20.log')}
    a.output.write_text(json.dumps(index, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(a.output.resolve()), 'caseCount': len(cases),
        'verifiedFloatFields': len(dynamic['verifiedFloatFields']), 'allCandidateTargetsPassed': index['allCandidateTargetsPassed'], 'gates': gates}))


if __name__ == '__main__':
    main()
