"""Archive a validated actual desktop PNG and its provenance without overwriting."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile

from PIL import Image


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    data = path.read_bytes()
    return json.loads(data.decode('utf-8')), sha256(data)


def passed_comparisons(comparison_path, report_path):
    comparison_path, report_path = comparison_path.resolve(), report_path.resolve()
    evidence, comparison_hash = read_json(comparison_path)
    require(evidence.get('passed') is True, 'Comparison evidence did not pass')
    groups = [(name, evidence[name]) for name in ('auxiliaryAggregationComparisons', 'cameraPolicyComparisons')
              if name in evidence]
    if not groups:
        groups = [('direct', {'direct': evidence})]
    results = []
    for group, candidates in groups:
        for name, item in candidates.items():
            keys = ('first', 'second') if all(key in item for key in ('first', 'second')) else ('native', 'legacy')
            if all(key in item for key in keys) and report_path in [Path(item[key]).resolve() for key in keys]:
                require(item.get('passed') is True, 'Source comparison failed')
                results.append({'name': group + '/' + str(name), 'comparison': str(comparison_path),
                                'comparisonSha256': comparison_hash, 'result': item})
    require(bool(results), 'Comparison does not contain this source report')
    return results


def save_stage(report_path, output, stage, comparison_path=None, pending_comparison=None):
    report_path = report_path.resolve()
    if report_path.is_dir():
        report_path /= 'result.json'
    require(report_path.name == 'result.json', 'Supply a source case directory or result.json')
    output = output.resolve()
    sidecar = output.with_suffix('.json')
    require(output.suffix.lower() == '.png', 'Output must be a PNG path')
    require(output.parent.is_dir(), 'Output directory must already exist')
    require(not output.exists() and not sidecar.exists(), 'Preserve existing stage PNG/JSON; use a fresh output')
    require(bool(stage.strip()), 'A stage label is required')
    require(not (comparison_path is not None and pending_comparison), 'Comparison cannot be both passed and pending')
    case = report_path.parent
    report, report_hash = read_json(report_path)
    validation_path, invocation_path = case / 'validation.json', case / 'invocation.json'
    validation, validation_hash = read_json(validation_path)
    invocation, invocation_hash = read_json(invocation_path)
    require(report.get('success') is True and report.get('renderer') == 'sspm-v6', 'Source is not a completed SSPM v6 case')
    require(validation.get('passed') is True and validation.get('processExitCode') == 0,
            'Source case validation did not pass')
    audit = validation['validation']['audit']
    require(audit.get('passed') is True and Path(audit['report']).resolve() == report_path,
            'Independent audit does not identify this passed source case')
    coverage = audit['finalComposition']
    require(coverage.get('passed') is True, 'Source composition did not pass')
    executable_hash = validation['executableSha256']
    require(len(executable_hash) == 64 and all(c in '0123456789abcdef' for c in executable_hash),
            'Missing or malformed capture-time executable SHA256')
    require(invocation.get('executableSha256') == executable_hash and
            invocation.get('command') == validation.get('command'), 'Invocation/validation identity mismatch')
    command = validation['command']
    require(isinstance(command, list) and command, 'Missing captured executable command')
    executable = Path(command[0]).resolve()
    observed_hash = sha256(executable.read_bytes()) if executable.is_file() else None
    width, height = report['width'], report['height']
    require(type(width) is int and type(height) is int and width > 0 and height > 0, 'Invalid report dimensions')
    source = case / 'desktop-preview.png'
    pixels = source.read_bytes()
    with Image.open(BytesIO(pixels)) as image:
        require(image.format == 'PNG' and image.size == (width, height), 'PNG/report dimensions or format mismatch')
        image.verify()
    require(isinstance(report.get('adaptiveSettings'), dict) and isinstance(report.get('camera'), dict),
            'Missing source settings or camera')
    comparisons = passed_comparisons(comparison_path, report_path) if comparison_path is not None else []
    metadata = {'schemaVersion': 1, 'stage': stage, 'status': 'passed-source-implementation-checks',
                'report': str(report_path), 'reportSha256': report_hash,
                'validation': str(validation_path), 'validationSha256': validation_hash, 'validationPassed': True,
                'invocation': str(invocation_path), 'invocationSha256': invocation_hash,
                'executable': str(executable), 'executableSha256': executable_hash,
                'executableHashScope': 'Capture-time hash agreed by invocation and completed validation',
                'observedExecutableSha256AtSave': observed_hash,
                'observedExecutableMatchesCapture': observed_hash == executable_hash if observed_hash is not None else None,
                'command': command, 'sourceImage': str(source), 'imageSha256': sha256(pixels),
                'imageSavedByteIdentical': True, 'resolution': [width, height],
                'photonCount': report.get('photonCount'), 'seed': report.get('seed'),
                'samplingMode': report.get('samplingMode'), 'cameraSampling': report.get('cameraSampling'),
                'camera': report['camera'], 'settings': report['adaptiveSettings'],
                'composition': report.get('composition'), 'coverage': coverage,
                'adaptiveSspm': report.get('adaptiveSspm'), 'comparisons': comparisons,
                'comparisonChecksStatus': 'passed' if comparisons else 'pending' if pending_comparison else 'not-recorded',
                'pendingComparison': pending_comparison,
                'scope': 'Actual desktop PNG and passed source implementation audit; physical quality and performance require separate evidence',
                'gpuStarted': False}
    encoded = (json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    # Exclusive creation also rejects a file appearing after the preflight.
    # Complete all input validation before creating either output artifact.
    with sidecar.open('xb') as json_file:
        with output.open('xb') as png_file:
            png_file.write(pixels)
        json_file.write(encoded)
    require(output.read_bytes() == pixels and sidecar.read_bytes() == encoded, 'Saved stage readback mismatch')
    return {'png': str(output), 'metadata': str(sidecar), 'imageSha256': metadata['imageSha256'],
            'passed': True, 'gpuStarted': False}


def self_test():
    # Synthetic fixtures exercise the archive guard only, never renderer/GPU acceptance.
    with tempfile.TemporaryDirectory(prefix='sspm-stage-selftest-', dir='E:/BuildTmp') as temporary:
        root = Path(temporary).resolve()
        require(root.parent == Path('E:/BuildTmp').resolve(), 'Unexpected temporary test directory')
        case = root / 'case'
        case.mkdir()
        executable = root / 'synthetic.exe'
        executable.write_bytes(b'non-executable archive fixture')
        report_path = case / 'result.json'
        command = [str(executable), '--report', str(report_path)]
        invocation = {'command': command, 'executableSha256': sha256(executable.read_bytes())}
        report = {'success': True, 'renderer': 'sspm-v6', 'width': 3, 'height': 2,
                  'adaptiveSettings': {}, 'camera': {}}
        validation = dict(invocation, passed=True, processExitCode=0,
                          validation={'audit': {'passed': True, 'report': str(report_path),
                                               'finalComposition': {'passed': True}}})
        def put(name, value):
            (case / name).write_text(json.dumps(value), encoding='utf-8')
        put('result.json', report)
        put('validation.json', validation)
        put('invocation.json', invocation)
        Image.new('RGB', (3, 2)).save(case / 'desktop-preview.png')
        target = root / 'saved.png'
        save_stage(report_path, target, 'synthetic', pending_comparison='synthetic-A/B')
        archived = json.loads(target.with_suffix('.json').read_text(encoding='utf-8'))
        require(archived['comparisonChecksStatus'] == 'pending' and archived['pendingComparison'] == 'synthetic-A/B',
                'Pending comparison was marked passed')
        before = target.read_bytes(), target.with_suffix('.json').read_bytes()
        try:
            save_stage(report_path, target, 'synthetic')
            raise RuntimeError('Existing output was accepted')
        except AssertionError:
            require(before == (target.read_bytes(), target.with_suffix('.json').read_bytes()), 'Existing evidence changed')
        for fault in ('dimensions', 'validation'):
            if fault == 'dimensions':
                Image.new('RGB', (2, 2)).save(case / 'desktop-preview.png')
            else:
                validation['passed'] = False
                put('validation.json', validation)
            destination = root / (fault + '.png')
            try:
                save_stage(report_path, destination, 'synthetic')
                raise RuntimeError('Invalid source accepted: ' + fault)
            except AssertionError:
                require(not destination.exists() and not destination.with_suffix('.json').exists(), 'Rejected source created output')
    return {'passed': True, 'negativeCasesRejected': 3, 'syntheticSelfTestOnly': True, 'gpuStarted': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path, nargs='?')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--stage')
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument('--comparison', type=Path)
    comparisons.add_argument('--pending-comparison')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
    if args.report is not None:
        require(args.output is not None and args.stage is not None, 'Supply --output and --stage')
        print(json.dumps(save_stage(args.report, args.output, args.stage, args.comparison, args.pending_comparison)))
    require(args.self_test or args.report is not None, 'Supply a source report or --self-test')


if __name__ == '__main__':
    main()
