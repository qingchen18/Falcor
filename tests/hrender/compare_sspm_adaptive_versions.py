"""Compare transport/kernel data across query-only and diagnostic optimizations.

Final shading is intentionally excluded when query semantics change. Reads only
the requested raw channel pair at a time and never starts the renderer.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from validate_sspm_adaptive import read_captures, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    a = json.loads(args.before.read_text(encoding='utf-8'))
    b = json.loads(args.after.read_text(encoding='utf-8'))
    context_keys = ('renderer', 'scene', 'width', 'height', 'frames', 'photonCount', 'seed', 'samplingMode', 'adaptiveSettings', 'camera')
    # Camera metadata in v5 can grow; numeric camera values remain comparable.
    context_keys = context_keys[:-1]
    context = {key: {'before': a.get(key), 'after': b.get(key), 'equal': a.get(key) == b.get(key)} for key in context_keys}
    for key in ('position', 'focalLength', 'viewProjectionIndexedRows'):
        context['camera.' + key] = {'before': a['camera'].get(key), 'after': b['camera'].get(key),
                                    'equal': a['camera'].get(key) == b['camera'].get(key)}
    integers = {}
    all_integer_keys = sorted({key for report in (a, b) for key, value in report['adaptiveSspm'].items()
                               if isinstance(value, int) and not isinstance(value, bool)})
    for key in all_integer_keys:
        left, right = a['adaptiveSspm'].get(key), b['adaptiveSspm'].get(key)
        integers[key] = {'before': left, 'after': right, 'equal': left == right}
    result = {'before': str(args.before), 'after': str(args.after), 'context': context,
              'integerStatistics': integers, 'textures': {},
              'beforeComposition': a.get('composition'), 'afterComposition': b.get('composition'),
              'beforeCounterReduction': a['adaptiveSspm'].get('counterReduction', 'per-event global atomic'),
              'afterCounterReduction': b['adaptiveSspm'].get('counterReduction'),
              'scope': 'Exact integer counters/geometry/counts and bounded float transport/kernel equality. finalOutput is not compared because its query contract changed.',
              'performanceConclusion': 'None: concurrent GPU workload makes these captures unsuitable for a speedup claim',
              'gpuStarted': False}
    channels = ('gPosW', 'gThp', 'gPathInfo', 'gDiffuseRadianceHitDist', 'gEmissive',
                'sspmReceiverPosition', 'sspmReceiverNormalArea', 'sspmReceiverSurface',
                'sspmTerminalSurface', 'sspmTerminalNormal',
                'sspmCausticFlux', 'sspmGlobalFlux', 'sspmIrradiance')
    floating_reduction = {'sspmCausticFlux', 'sspmGlobalFlux', 'sspmIrradiance'}
    for name in channels:
        _, left_images = read_captures(args.before, (name,))
        _, right_images = read_captures(args.after, (name,))
        left, right = left_images[name], right_images[name]
        same_shape = left.shape == right.shape
        bit_same = same_shape and np.array_equal(left, right)
        entry = {'shape': list(left.shape), 'sameShape': same_shape, 'bitIdentical': bit_same}
        if same_shape:
            difference = right.astype(float) - left.astype(float)
            entry['maxAbsoluteDifference'] = float(abs(difference).max())
            entry['rmse'] = float(np.sqrt(np.mean(difference ** 2)))
            if name in floating_reduction:
                rgb_difference = difference[..., :3]
                denominator = max(float(np.mean(left[..., :3] ** 2)), 1e-30)
                entry['rgbRelativeRMSE'] = float(np.sqrt(np.mean(rgb_difference ** 2) / denominator))
                entry['alphaBitIdentical'] = bool(np.array_equal(left[..., 3], right[..., 3]))
                entry['floatReductionWithinTolerance'] = bool(np.all(abs(rgb_difference) <= 2e-6 + 3e-6 * abs(left[..., :3])))
                entry['passed'] = entry['alphaBitIdentical'] and entry['rgbRelativeRMSE'] <= 1e-6 and entry['floatReductionWithinTolerance']
            else:
                entry['passed'] = bit_same
        else:
            entry['passed'] = False
        result['textures'][name] = entry
    result['allIntegerStatisticsExact'] = all(item['equal'] for item in integers.values())
    result['passed'] = (all(item['equal'] for item in context.values()) and result['allIntegerStatisticsExact']
                        and all(item['passed'] for item in result['textures'].values()))
    write_json(args.output, result)
    print(json.dumps({'output': str(args.output), 'passed': result['passed'], 'integerStatistics': integers,
                      'textures': result['textures']}, indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
