"""CPU-only strict A/B check of v6 reference versus opaque fast traversal.

Geometry, exact event counts and fold quotas must be preserved. Photon power
and final shading allow only the existing bounded float-atomic reduction error.
Sparse patch compaction indices may differ without changing receiver geometry.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from validate_sspm_adaptive import read_captures, require, write_json


def compare(first, second):
    reports = [json.loads(Path(path).read_text(encoding='utf-8')) for path in (first, second)]
    a, b = reports
    require(a['renderer'] == b['renderer'] == 'sspm-v6', 'Traversal A/B requires two v6 reports')
    context_keys = ('scene', 'width', 'height', 'frames', 'photonCount', 'seed', 'samplingMode', 'camera', 'cameraSampling')
    require(all(a.get(key) == b.get(key) for key in context_keys), 'Traversal comparison changed scene, camera, budget or sequence')
    left_settings, right_settings = [dict(report['adaptiveSettings']) for report in reports]
    toggles = [left_settings.pop('opaqueFastPath'), right_settings.pop('opaqueFastPath')]
    require(sorted(toggles) == [False, True] and left_settings == right_settings, 'Only opaqueFastPath may change between variants')
    statistics = {}
    for key in sorted(set(a['adaptiveSspm']) | set(b['adaptiveSspm'])):
        values = [report['adaptiveSspm'].get(key) for report in reports]
        if (isinstance(values[0], int) and not isinstance(values[0], bool)) or key in ('sourceAllocations', 'auxiliaryReceiver'):
            statistics[key] = {'reference': values[0], 'optimized': values[1], 'equal': values[0] == values[1]}
    left_names = {capture['name'] for capture in a['captures']}
    right_names = {capture['name'] for capture in b['captures']}
    reductions = {'finalOutput', 'sspmIrradiance', 'sspmCausticFlux', 'sspmGlobalFlux',
                  'sspmCausticFluxFold0', 'sspmCausticFluxFold1', 'sspmGlobalFluxFold0', 'sspmGlobalFluxFold1',
                  'sspmV6AuxCausticFlux', 'sspmV6AuxGlobalFlux'}
    required_names = reductions | {'gPosW', 'gPathInfo', 'gThp', 'gDiffuseRadianceHitDist', 'gEmissive',
        'sspmReceiverPosition', 'sspmReceiverNormalArea', 'sspmReceiverSurface', 'sspmTerminalSurface', 'sspmTerminalNormal',
        'sspmV6AuxInfo', 'sspmV6QueryInfo', 'sspmV6QueryCoordinates', 'sspmV6TerminalTriangle0', 'sspmV6TerminalTriangle1',
        'sspmV6TerminalTriangle2', 'sspmV6TerminalPrimitive'}
    require(required_names <= left_names and required_names <= right_names, 'Traversal variants lack required semantic capture channels')
    textures = {}
    for name in sorted(required_names):
        _, left = read_captures(first, (name,))
        _, right = read_captures(second, (name,))
        x, y = left[name], right[name]
        if name == 'sspmV6AuxInfo':
            x, y = x[..., (0, 2, 3)], y[..., (0, 2, 3)]
        entry = {'shape': list(x.shape), 'bitIdentical': bool(np.array_equal(x, y))}
        if x.shape != y.shape:
            entry['passed'] = False
        elif name in reductions:
            require(x.shape[-1] == 4, 'Expected RGBA floating reduction channel')
            error = abs(x[..., :3] - y[..., :3])
            relative_rmse = float(np.sqrt(np.mean(error ** 2) / max(1e-30, float(np.mean(x[..., :3] ** 2)))))
            alpha_exact = bool(np.array_equal(x[..., 3], y[..., 3]))
            bounded = bool(np.all(error <= 3e-5 + 1e-4 * abs(x[..., :3])))
            entry.update(maxAbsoluteError=float(error.max()), relativeRMSE=relative_rmse,
                         alphaBitIdentical=alpha_exact, pointwiseFloatTolerancePassed=bounded,
                         passed=alpha_exact and bounded and relative_rmse <= 1e-5)
        else:
            entry['passed'] = entry['bitIdentical']
        textures[name] = entry
    return {'first': str(Path(first).resolve()), 'second': str(Path(second).resolve()),
            'opaqueFastPath': toggles, 'statistics': statistics, 'textures': textures,
            'passed': all(item['equal'] for item in statistics.values()) and all(item['passed'] for item in textures.values()),
            'scope': 'Preserves sampled geometry/events/powers for this fixture and seed; does not prove correctness for all alpha/procedural geometry or measure speed.',
            'sparsePatchIndexPolicy': 'sspmV6AuxInfo.y is temporary parallel compaction identity; world area, radius and active state are compared exactly',
            'gpuStarted': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('optimized', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Preserve previous A/B evidence; use a new output name')
    result = compare(args.reference, args.optimized)
    write_json(args.output, result)
    print(json.dumps({'output': str(args.output), 'passed': result['passed'], 'gpuStarted': False}))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
