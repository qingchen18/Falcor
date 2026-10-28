"""Audit linear render data and the retained final-shading formula.

The optional PNG uses one fixed Reinhard + sRGB transform for all captures.
Raw .bin data, rather than EXR export or screenshots, is authoritative.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def read_captures(report_path):
    report_path = Path(report_path)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    images = {}
    for item in report['captures']:
        name = item['name']
        fmt = item['format']
        channels = 4 if fmt.startswith('RGBA') else 3 if fmt.startswith('RGB') else 2 if fmt.startswith('RG') else 1
        dtype = '<f2' if '16Float' in fmt else '<f4'
        assert 'Float' in fmt, (name, fmt)
        data = np.fromfile(report_path.parent / (name + '.bin'), dtype=dtype)
        assert data.nbytes == item['bytes'], (name, 'byte count')
        data = data.reshape(item['height'], item['width'], channels).astype(np.float64)
        assert np.isfinite(data).all(), (name, 'NaN/Inf')
        images[name] = data
    return report, images


def make_preview(rgb, path):
    from PIL import Image
    linear = np.maximum(rgb[..., :3], 0)
    mapped = linear / (1 + linear)
    srgb = np.where(mapped <= .0031308, mapped * 12.92, 1.055 * mapped ** (1 / 2.4) - .055)
    Image.fromarray(np.uint8(np.round(np.clip(srgb, 0, 1) * 255))).save(path)


def analyze(report_path, preview=False):
    report_path = Path(report_path)
    report, images = read_captures(report_path)
    summary = {'report': str(report_path), 'renderer': report['renderer'], 'frames': report['frames'], 'textures': {}}
    for name, data in images.items():
        color = data[..., :min(3, data.shape[-1])]
        summary['textures'][name] = {
            'finite': True, 'min': float(data.min()), 'max': float(data.max()),
            'mean': color.mean(axis=(0, 1)).tolist(),
            'nonzeroPixels': int(np.count_nonzero(np.any(color != 0, axis=-1))),
        }
    if report['renderer'] in ('sspm', 'rtpm'):
        albedo = images['filteredDiffuseRadianceHitDist'][..., :3]
        flux = images['filteredSpecularRadianceHitDist'][..., :3]
        if report['renderer'] == 'rtpm' and report.get('composition', {}).get('mode') == 'radiance':
            source = report['composition']['fluxSource']
            expected = images[source][..., :3].copy()
        else:
            expected = albedo * flux * (.05 / (np.pi ** 2 * .08 ** 2))
        expected[images['gPosW'][..., 3] <= .5] = 0
        depth = images['gLinDepth'][..., 0]
        expected[(depth <= 0) | (depth >= 10000)] = 0
        actual = images['finalOutput'][..., :3]
        error = np.abs(expected - actual)
        tolerance = 2e-6 + np.abs(expected) * 3e-6
        assert np.all(error <= tolerance), ('final formula', float(error.max()))
        assert np.all(actual >= 0), 'negative final radiance'
        summary['finalFormula'] = {'passed': True, 'maxAbsoluteError': float(error.max())}
        if preview:
            make_preview(actual, report_path.parent / 'finalOutput-linear-reinhard-srgb.png')
    path = report_path.parent / 'numeric-audit.json'
    path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('report', type=Path)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    print(json.dumps(analyze(args.report, args.preview), indent=2))
