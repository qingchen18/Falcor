"""Independently validate raw GPU constant-power auxiliary precision captures."""
import argparse
import copy
import json
import math
from pathlib import Path
import struct


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def from_bits(value):
    return struct.unpack('<f', struct.pack('<I', value))[0]


def to_bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def f32(value):
    return from_bits(to_bits(value))


def pairwise8(values):
    require(len(values) == 8, 'Eight shard values required')
    pairs = [f32(values[i] + values[i + 1]) for i in range(0, 8, 2)]
    return f32(f32(pairs[0] + pairs[1]) + f32(pairs[2] + pairs[3]))


def inspect(report):
    require(report.get('success') is True, 'Application did not complete the probe')
    probe = report['auxiliaryPrecisionProbe']
    require(probe.get('gpuExecuted') is True, 'GPU execution not recorded')
    require(probe['numericalReductionVersion'] == 2 and probe['privatePowerShards'] == 8,
            'Unexpected auxiliary reduction contract')
    require(probe['eventCount'] == 4096 and probe['inputPowerBitsR'] == 0x378c89f9,
            'Unexpected constant-power experiment')
    p = from_bits(probe['inputPowerBitsR'])
    power = [p, p * .5, p * .25]
    expected = [4096 * value for value in power]
    require(probe['inputPowerRGB'] == power, 'Recorded input differs from raw float input')
    require(probe['cpuDoubleReferenceRGB'] == expected, 'Recorded reference differs from independent double reference')
    buckets = probe['gpuRawBuckets']
    require(len(buckets) == 9, 'Nine GPU buckets required')
    decoded = []
    for index, bucket in enumerate(buckets):
        require(bucket['bucket'] == index, 'Missing or repeated GPU bucket')
        require(bucket['count'] == (4096 if index == 0 else 512), 'GPU bucket count mismatch')
        values = [from_bits(bits) for bits in bucket['rgbBits']]
        require(len(values) == 3 and all(math.isfinite(x) for x in values), 'Nonfinite or malformed GPU bucket')
        require(bucket['powerRGB'] == values, 'Decoded bucket differs from raw GPU bits')
        decoded.append(values)
    reduced = probe['gpuReduced']
    require(reduced['count'] == 4096, 'GPU reduced uint count mismatch')
    actual = [from_bits(bits) for bits in reduced['rgbBits']]
    require(reduced['powerRGB'] == actual and len(actual) == 3, 'GPU reduced RGB layout mismatch')
    require(all(math.isfinite(x) for x in actual), 'Nonfinite reduced GPU power')
    # This checks the GPU shared tree independently; it is not the energy
    # reference, which remains exact integer multiplication in CPU double.
    tree = [pairwise8([decoded[i][c] for i in range(1, 9)]) for c in range(3)]
    require([to_bits(x) for x in actual] == [to_bits(x) for x in tree], 'GPU pairwise tree differs from raw-shard reduction')
    old_error = [(decoded[0][c] - expected[c]) / expected[c] for c in range(3)]
    new_error = [(actual[c] - expected[c]) / expected[c] for c in range(3)]
    require(all(abs(e) <= 1e-5 for e in new_error), 'Eight-shard GPU power exceeds 1e-5 relative error')
    require(all(abs(e) > 1e-5 for e in old_error), 'Experiment did not reveal old-chain error')
    require(all(abs(new_error[c]) < abs(old_error[c]) for c in range(3)), 'Eight shards did not improve every channel')
    require(probe['legacyRelativeErrorRGB'] == old_error and probe['shardedRelativeErrorRGB'] == new_error,
            'Reported errors differ from independent computation')
    require(probe['acceptance']['relativeTolerance'] == 1e-5, 'Precision gate changed')
    require(probe.get('passed') is True, 'Probe self-check failed')
    return {'passed': True, 'gpuStarted': False, 'gpuEventsRead': 4096,
            'legacyRelativeErrorRGB': old_error, 'shardedRelativeErrorRGB': new_error,
            'relativeTolerance': 1e-5,
            'scope': 'CPU double reference and raw-bucket/tree audit of captured GPU experiment; not image acceptance'}


def self_test():
    power = [from_bits(0x378c89f9), from_bits(0x370c89f9), from_bits(0x368c89f9)]
    reference = [4096 * p for p in power]
    raw = []
    for i in range(9):
        n = 4096 if i == 0 else 512
        values = []
        for p in power:
            value = 0.
            for _ in range(n):
                value = f32(value + p)
            values.append(value)
        raw.append({'bucket': i, 'count': n, 'rgbBits': [to_bits(x) for x in values], 'powerRGB': values})
    reduced = [pairwise8([raw[i]['powerRGB'][c] for i in range(1, 9)]) for c in range(3)]
    probe = {'gpuExecuted': True, 'numericalReductionVersion': 2, 'privatePowerShards': 8,
             'eventCount': 4096, 'inputPowerBitsR': 0x378c89f9, 'inputPowerRGB': power,
             'cpuDoubleReferenceRGB': reference, 'gpuRawBuckets': raw,
             'gpuReduced': {'count': 4096, 'rgbBits': [to_bits(x) for x in reduced], 'powerRGB': reduced},
             'legacyRelativeErrorRGB': [(raw[0]['powerRGB'][c] - reference[c]) / reference[c] for c in range(3)],
             'shardedRelativeErrorRGB': [(reduced[c] - reference[c]) / reference[c] for c in range(3)],
             'acceptance': {'relativeTolerance': 1e-5}, 'passed': True}
    report = {'success': True, 'auxiliaryPrecisionProbe': probe}
    inspect(report)
    for mutation in ('count', 'bits', 'threshold', 'input', 'not_gpu'):
        changed = copy.deepcopy(report)
        p = changed['auxiliaryPrecisionProbe']
        if mutation == 'count':
            p['gpuRawBuckets'][1]['count'] -= 1
        elif mutation == 'bits':
            p['gpuReduced']['rgbBits'][0] += 1
        elif mutation == 'threshold':
            p['acceptance']['relativeTolerance'] = 1e-4
        elif mutation == 'input':
            p['inputPowerBitsR'] += 1
        else:
            p['gpuExecuted'] = False
        try:
            inspect(changed)
        except AssertionError:
            continue
        raise AssertionError('Invalid probe accepted: ' + mutation)
    return {'passed': True, 'gpuStarted': False, 'negativeCasesRejected': 5,
            'scope': 'Synthetic CPU validator self-test only; no GPU evidence generated'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path, nargs='?')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
    if args.report is not None:
        print(json.dumps(inspect(json.loads(args.report.read_text(encoding='utf-8')))))
    require(args.self_test or args.report is not None, 'Supply a captured report or --self-test')


if __name__ == '__main__':
    main()
