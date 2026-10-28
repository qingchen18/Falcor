"""Strict CPU-only same-executable auxiliary cell aggregation/capacity A/B.

All receiver geometry, query decisions and counts are exact. Floating atomic
reduction order may change even in the main atlas, so RGB uses the established
pointwise bound and relative RMSE limit. Compaction indices are temporary.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from compare_sspm_v6_camera import mapped_captures, compare_power, validate_camera_policy
from sspm_v6_variants import auxiliary_diagnostics, variant_from_command
from validate_sspm_adaptive import require, write_json


CORE_STATS = ('activePatches', 'nodes', 'patchOverflow', 'nodeOverflow', 'auxDeposits', 'invalidPatches')
REDUCTIONS = {'finalOutput', 'sspmIrradiance', 'sspmCausticFlux', 'sspmGlobalFlux',
              'sspmCausticFluxFold0', 'sspmCausticFluxFold1', 'sspmGlobalFluxFold0', 'sspmGlobalFluxFold1',
              'sspmV6AuxCausticFlux', 'sspmV6AuxGlobalFlux'}
EXACT = {'gPosW', 'gPathInfo', 'gThp', 'gDiffuseRadianceHitDist', 'gEmissive', 'gDiffuseDepth',
         'sspmReceiverPosition', 'sspmReceiverNormalArea', 'sspmReceiverSurface', 'sspmTerminalSurface',
         'sspmTerminalNormal', 'sspmV6AuxInfo', 'sspmV6QueryInfo', 'sspmV6QueryCoordinates',
         'sspmV6TerminalTriangle0', 'sspmV6TerminalTriangle1', 'sspmV6TerminalTriangle2', 'sspmV6TerminalPrimitive'}


def same_bits(first, second):
    return (first.shape == second.shape and first.dtype == second.dtype and
            bool(np.array_equal(np.ascontiguousarray(first).view(np.uint8),
                                np.ascontiguousarray(second).view(np.uint8))))


def compare_context(reports):
    a, b = reports
    require(a['renderer'] == b['renderer'] == 'sspm-v6', 'Auxiliary A/B requires v6 reports')
    context = ('scene', 'width', 'height', 'frames', 'photonCount', 'seed', 'samplingMode', 'camera',
               'cameraSampling', 'composition', 'enableGlobal', 'enableCaustic', 'denoise', 'performance', 'adapter')
    # Timing samples and displayed FPS are observations, not renderer inputs.
    for key in context:
        if key == 'performance':
            keys = ('gpuProfiling', 'synchronousBenchmarkReadback', 'warmupFrames', 'cameraStepX')
            require(all(a.get(key, {}).get(k) == b.get(key, {}).get(k) for k in keys), 'Auxiliary A/B changed benchmark sequence')
        else:
            require(a.get(key) == b.get(key), 'Auxiliary A/B changed context: ' + key)
    require(a.get('vbuffer') == b.get('vbuffer'), 'Auxiliary A/B changed camera path events')
    settings = [copy.deepcopy(report['adaptiveSettings']) for report in reports]
    variants = []
    for setting in settings:
        variants.append({'enabled': setting.pop('auxiliaryCellAggregation'),
                         'activeBinCapacity': setting['auxiliaryCapacity'].pop('activeBinCapacity')})
    require(settings[0] == settings[1], 'Only auxiliaryCellAggregation/activeBinCapacity may change')
    require(variants[0] != variants[1], 'Auxiliary A/B has identical auxiliary settings')
    require(all(isinstance(item['enabled'], bool) and type(item['activeBinCapacity']) is int and
                1 <= item['activeBinCapacity'] <= settings[0]['auxiliaryCapacity']['maxBins'] for item in variants),
            'Invalid auxiliary aggregation setting/capacity')
    return variants


def input_command(command):
    """Remove only evidence destinations, executable path and allowed aux knobs."""
    result, index = [], 1
    while index < len(command):
        flag = command[index]
        if flag in ('--report', '--capture-dir', '--v6-aux-bin-capacity'):
            require(index + 1 < len(command), 'Missing command value after ' + flag)
            index += 2
        elif flag == '--v6-aux-cell-bins':
            index += 1
        else:
            result.append(flag)
            index += 1
    return result


def compare(first, second):
    paths = (Path(first), Path(second))
    reports = [json.loads(path.read_text(encoding='utf-8')) for path in paths]
    variants = compare_context(reports)
    validation, hashes, records = [], [], []
    for path, report, variant in zip(paths, reports, variants):
        validate_camera_policy(report)
        require(report.get('success') is True, 'Auxiliary capture did not finish successfully')
        record = json.loads((path.parent / 'validation.json').read_text(encoding='utf-8'))
        invocation = json.loads((path.parent / 'invocation.json').read_text(encoding='utf-8'))
        require(record.get('passed') is True and record.get('processExitCode') == 0, 'Independent capture validation failed')
        require(record.get('command') == invocation.get('command'), 'Invocation command changed')
        digest = record.get('executableSha256')
        require(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest.lower()) and
                digest == invocation.get('executableSha256'), 'Missing or inconsistent recorded executable SHA')
        hashes.append(digest.lower())
        records.append(record)
        actual = variant_from_command(record['command'])
        require(actual['auxiliaryCellAggregation'] is variant['enabled'] and
                actual['activeBinCapacity'] == variant['activeBinCapacity'], 'Auxiliary setting disagrees with CLI')
        validation.append({'passed': True, 'path': str(path.parent / 'validation.json')})
    require(hashes[0] == hashes[1], 'Auxiliary A/B must use the same recorded executable SHA')
    require(input_command(records[0]['command']) == input_command(records[1]['command']), 'Auxiliary A/B changed another command input')
    require(all(records[0].get(key) == records[1].get(key) for key in ('fixtureSha256', 'fixtureDependencies')),
            'Auxiliary A/B changed fixture or texture provenance')
    statistics = {}
    a, b = reports
    for key in sorted(set(a['adaptiveSspm']) | set(b['adaptiveSspm'])):
        values = [report['adaptiveSspm'].get(key) for report in reports]
        if (isinstance(values[0], int) and not isinstance(values[0], bool)) or key == 'sourceAllocations':
            statistics[key] = {'first': values[0], 'second': values[1], 'equal': values[0] == values[1]}
    core = {}
    diagnostics = []
    for report, variant in zip(reports, variants):
        receiver = report['adaptiveSspm']['auxiliaryReceiver']
        diagnostics.append(auxiliary_diagnostics(receiver, variant['enabled'], variant['activeBinCapacity']))
    for key in CORE_STATS:
        values = [report['adaptiveSspm']['auxiliaryReceiver'][key] for report in reports]
        core[key] = {'first': values[0], 'second': values[1], 'equal': values[0] == values[1]}
    images = [mapped_captures(path, report) for path, report in zip(paths, reports)]
    require(all(REDUCTIONS | EXACT <= set(image) for image in images), 'Missing semantic capture channels')
    textures = {}
    for name in sorted(REDUCTIONS | EXACT):
        x, y = [image[name] for image in images]
        if name == 'sspmV6AuxInfo':
            x, y = x[..., (0, 2, 3)], y[..., (0, 2, 3)]
        exact = same_bits(x, y)
        entry = {'bitIdentical': exact, 'shape': list(x.shape)}
        if name in REDUCTIONS:
            entry.update(compare_power(x, y))
            require(entry.get('finite') is True, 'Nonfinite RGB capture: ' + name)
            entry['alphaBitIdentical'] = same_bits(x[..., 3], y[..., 3])
            entry['passed'] &= entry['alphaBitIdentical']
            if name == 'sspmIrradiance':
                entry['selectedRadiusBitIdentical'] = entry['alphaBitIdentical']
        else:
            entry['passed'] = exact
        textures[name] = entry
    passed = (all(item['equal'] for item in statistics.values()) and all(item['equal'] for item in core.values()) and
              all(item['passed'] for item in diagnostics) and all(item['passed'] for item in textures.values()))
    return {'first': str(paths[0].resolve()), 'second': str(paths[1].resolve()), 'passed': passed,
            'sameRecordedExecutableSha256': hashes[0], 'variants': variants,
            'independentValidation': validation, 'photonStatistics': statistics, 'coreAuxiliaryStatistics': core,
            'cellAggregationDiagnostics': diagnostics, 'textures': textures,
            'sparsePatchIndexPolicy': 'AuxInfo.y is ignored; area/radius/active and all query/count channels are exact',
            'scope': 'Sampled event/geometry/power equivalence for these inputs; conservative capacity fallback is allowed. Timing and general correctness require separate evidence.',
            'gpuStarted': False}


def self_test():
    receiver = {'auxDeposits': 7, 'cellAggregation': {'enabled': True, 'version': 1, 'membership': 'test',
        'physicalDeposits': 4, 'allPassEvents': 1, 'mixedEvents': 1, 'uniqueBins': 1, 'fallbackCells': 3,
        'fallbackPhotonEvents': 4, 'binReservations': 9, 'binOverflow': 8, 'allFailEvents': 2}}
    require(auxiliary_diagnostics(receiver, True, 1)['passed'], 'Conservative capacity-1 fallback rejected')
    for key, value in (('uniqueBins', 2), ('physicalDeposits', 8), ('mixedEvents', -1), ('version', 2)):
        bad = copy.deepcopy(receiver)
        bad['cellAggregation'][key] = value
        require(not auxiliary_diagnostics(bad, True, 1)['passed'], 'Invalid counter accepted: ' + key)
    private = copy.deepcopy(receiver)
    private['cellAggregation'].update(enabled=False)
    for key in private['cellAggregation']:
        if key not in ('enabled', 'version', 'membership'):
            private['cellAggregation'][key] = 7 if key == 'physicalDeposits' else 0
    require(auxiliary_diagnostics(private, False, 1)['passed'], 'Private counter identity rejected')
    pixels = np.ones((1, 2, 4), dtype=np.float32)
    changed = pixels.copy()
    changed[..., :3] += 1e-6
    require(compare_power(pixels, changed)['passed'], 'Existing small floating reduction difference rejected')
    changed[..., 3] += 1
    require(not compare_power(pixels, changed)['passed'], 'Changed logical deposit count accepted')
    changed = pixels.copy()
    changed[..., :3] += 5e-5
    require(not compare_power(pixels, changed)['passed'], 'nRMSE gate silently relaxed')
    base = {'renderer': 'sspm-v6', 'adaptiveSettings': {'planeTolerance': .25, 'auxiliaryCellAggregation': False,
        'auxiliaryCapacity': {'maxBins': 1048576, 'activeBinCapacity': 1048576}}}
    altered = copy.deepcopy(base)
    altered['adaptiveSettings'].update(auxiliaryCellAggregation=True)
    altered['adaptiveSettings']['auxiliaryCapacity']['activeBinCapacity'] = 3
    compare_context((base, altered))
    altered['adaptiveSettings']['planeTolerance'] = .5
    rejected = False
    try:
        compare_context((base, altered))
    except AssertionError:
        rejected = True
    require(rejected, 'Non-auxiliary setting drift accepted')
    require(input_command(['a.exe', '--seed', '1337', '--report', 'a.json']) ==
            input_command(['b.exe', '--seed', '1337', '--v6-aux-cell-bins', '--v6-aux-bin-capacity', '1', '--report', 'b.json']),
            'Allowed auxiliary CLI/destination difference rejected')
    return {'passed': True, 'capacityOneFallbackAccepted': True, 'reservationOverflowAccepted': True,
            'invalidCounterCasesRejected': 4, 'countAndRmseGatesPreserved': True,
            'nonAuxiliaryContextDriftRejected': True, 'gpuStarted': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path, nargs='?')
    parser.add_argument('second', type=Path, nargs='?')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        if args.first is None and args.second is None:
            return
    require(args.first is not None and args.second is not None and args.output is not None, 'Supply two result.json paths and a fresh --output')
    require(not args.output.exists(), 'Preserve prior A/B evidence; use a fresh output')
    try:
        result = compare(args.first, args.second)
    except (AssertionError, KeyError, ValueError, OSError) as error:
        result = {'passed': False, 'error': f'{type(error).__name__}: {error}', 'gpuStarted': False}
    write_json(args.output, result)
    print(json.dumps({'output': str(args.output), 'passed': result['passed'], 'gpuStarted': False}))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
