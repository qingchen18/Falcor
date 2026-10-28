"""Inspect one preserved SSPM projection/query boundary using tiny raw reads.

Float-operation variants illustrate branch sensitivity, not proof of a GPU's
compiler schedule. Original failed validation and raw captures are untouched.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from validate_sspm_adaptive import query_minimum_weight, require, write_json


def raw_pixel(report, report_path, name, x, y):
    capture = next(item for item in report['captures'] if item['name'] == name)
    fmt = capture['format']
    channels = 4 if fmt.startswith('RGBA') else 2 if fmt.startswith('RG') else 1
    dtype = '<u4' if 'Uint' in fmt else '<f4'
    data = np.memmap(Path(report_path).parent / (name + '.bin'), dtype=dtype, mode='r',
                     shape=(capture['height'], capture['width'], channels))
    return np.array(data[y, x])


def diagnose(report_path, x, y):
    report = json.loads(Path(report_path).read_text(encoding='utf-8'))
    width, height = report['width'], report['height']
    matrix = np.array(report['camera']['viewProjectionIndexedRows'], dtype=np.float32)
    position = raw_pixel(report, report_path, 'gPosW', x, y)
    normal = raw_pixel(report, report_path, 'sspmTerminalNormal', x, y)
    surface = raw_pixel(report, report_path, 'sspmTerminalSurface', x, y)
    homogeneous = np.r_[position[:3], np.float32(1)].astype(np.float32)
    reference_clip = matrix.astype(float) @ homogeneous.astype(float)
    reference_uv = reference_clip[:2] / reference_clip[3] * [.5, -.5] + .5
    reference_texel = reference_uv * [width, height] - .5
    threshold = query_minimum_weight(width, height, report['composition'].get('queryStabilityVersion', 1))
    settings = report['adaptiveSettings']
    rows = []
    for order in itertools.permutations(range(3)):
        for use_fma in (False, True):
            clip = matrix[:, 3].copy()
            for index in order:
                if use_fma:
                    clip = np.array([np.float32(float(matrix[row, index]) * float(homogeneous[index]) + float(clip[row])) for row in range(4)])
                else:
                    clip = np.float32(clip + np.float32(matrix[:, index] * homogeneous[index]))
            ndc = np.float32(clip[:3] / clip[3])
            for fused_texel in (False, True):
                uv = np.float32(np.float32(ndc[:2] * np.array([.5, -.5], dtype=np.float32)) + np.float32(.5))
                texel = np.array([np.float32(float(uv[index]) * dimension - .5) for index, dimension in enumerate((width, height))]) if fused_texel else np.float32(np.float32(uv * np.array([width, height], dtype=np.float32)) - np.float32(.5))
                if raw_pixel(report, report_path, 'gPathInfo', x, y)[0] == 1:
                    texel = np.array([x, y], dtype=np.float32)
                base = np.floor(texel).astype(int)
                fraction = np.float32(texel - np.floor(texel))
                weights, taps = [], []
                weighted = np.zeros(3)
                for dy in range(2):
                    for dx in range(2):
                        qx, qy = base + [dx, dy]
                        if not (0 <= qx < width and 0 <= qy < height):
                            continue
                        p = raw_pixel(report, report_path, 'sspmReceiverPosition', qx, qy)
                        n = raw_pixel(report, report_path, 'sspmReceiverNormalArea', qx, qy)
                        ids = raw_pixel(report, report_path, 'sspmReceiverSurface', qx, qy)
                        accepted = (p[3] > .5 and n[3] > 0 and np.array_equal(ids, surface) and
                            float(normal[:3] @ n[:3]) >= settings['normalThreshold'] and
                            abs(float(n[:3] @ (position[:3] - p[:3]))) <= max(1e-6, settings['planeTolerance'] * np.sqrt(max(0, float(n[3])))))
                        weight = np.float32((fraction[0] if dx else np.float32(1) - fraction[0]) * (fraction[1] if dy else np.float32(1) - fraction[1])) if accepted else np.float32(0)
                        weights.append(weight)
                        weighted += raw_pixel(report, report_path, 'sspmIrradiance', qx, qy)[:3] * float(weight)
                        taps.append({'pixel': [int(qx), int(qy)], 'accepted': bool(accepted), 'weight': float(weight)})
                float_sum = np.float32(0)
                for weight in weights:
                    float_sum = np.float32(float_sum + weight)
                double_sum = float(np.sum(np.array(weights, dtype=float)))
                rows.append({'dotOrder': list(order), 'dotFma': use_fma, 'texelFma': fused_texel,
                    'clip': clip.tolist(), 'texel': texel.tolist(), 'float32WeightSum': float(float_sum),
                    'float64WeightSum': double_sum, 'float32Accepted': bool(float_sum > threshold),
                    'float64Accepted': double_sum > threshold,
                    'acceptedIrradiance': (weighted / double_sum).tolist() if double_sum else [0, 0, 0], 'taps': taps})
    return {'report': str(Path(report_path).resolve()), 'pixel': [x, y], 'minimumQueryWeight': threshold,
            'float64ProjectionReference': {'clip': reference_clip.tolist(), 'texel': reference_texel.tolist()},
            'actualOutput': raw_pixel(report, report_path, 'finalOutput', x, y).tolist(),
            'variants': rows, 'distinctFloat32Acceptance': sorted({row['float32Accepted'] for row in rows}),
            'distinctTexelX': sorted({row['texel'][0] for row in rows}),
            'scope': 'CPU operation-order sensitivity only; no variant is asserted to be the actual compiled GPU schedule. A failed baseline remains failed.',
            'gpuStarted': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--pixel', type=int, nargs=2, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Preserve previous diagnostics; use a fresh output')
    result = diagnose(args.report, *args.pixel)
    write_json(args.output, result)
    print(json.dumps({key: result[key] for key in ('pixel', 'minimumQueryWeight', 'float64ProjectionReference', 'distinctFloat32Acceptance', 'distinctTexelX', 'gpuStarted')}))


if __name__ == '__main__':
    main()
