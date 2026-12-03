"""Measure a receiver-aware coarse reconstruction of the sum of the current frame's optical footprints."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from compare_surface_scatter import LUMA, read, rgba
from run_caustic_scanline import SIZE, command, fixture, run
from run_fixed_budget_density import save_json


def sample_grid(field, owners, stride):
    """Bilinear samples of the exact field; all four taps must lie on the receiving sheet."""
    height, width = owners.shape
    y, x = np.ogrid[:height, :width]
    y0, x0 = y // stride * stride, x // stride * stride
    y1, x1 = np.minimum(y0 + stride, height - 1), np.minimum(x0 + stride, width - 1)
    fy = ((y - y0) / np.maximum(1, y1 - y0)).astype('f4')
    fx = ((x - x0) / np.maximum(1, x1 - x0)).astype('f4')
    estimate = np.zeros_like(field)
    valid = np.ones_like(owners, dtype=bool)
    for iy, wy in ((y0, 1 - fy), (y1, fy)):
        for ix, wx in ((x0, 1 - fx), (x1, fx)):
            weight = wy * wx
            valid &= (owners[iy, ix] == owners) | (weight == 0)
            estimate += field[iy, ix] * weight[..., None]
    return estimate, valid


def measure(field, owners, stride, tile_size=8):
    estimate, compatible = sample_grid(field, owners, stride)
    lit = np.max(field, axis=2) > 1e-8
    height, width = owners.shape
    assert height % tile_size == width % tile_size == 0
    def tiles(a):
        return a.reshape(height // tile_size, tile_size, width // tile_size, tile_size)
    power = tiles(np.sum(field * field, axis=2)).sum(axis=(1, 3))
    error = tiles(np.sum((estimate - field)**2, axis=2)).sum(axis=(1, 3))
    allowed = tiles(compatible).all(axis=(1, 3)) & (power > 0)
    active = tiles(lit).sum(axis=(1, 3))
    result = {}
    for tolerance in (.02, .05, .10):
        keep = allowed & (error <= tolerance**2 * power)
        result[str(tolerance)] = dict(litPixelsFraction=float(active[keep].sum() / max(1, active.sum())),
            wholeFieldRelativeL2=float(np.sqrt(error[keep].sum() / max(1e-30, power.sum()))))
    return result


def study(out, cases):
    out.mkdir(parents=True, exist_ok=False)
    result = {}
    for case in cases:
        scene, focal = fixture(case, out)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            scratch = Path(tmp)
            _, report = run(out/case, command(scene, focal, 'held-out-hits', 1., 1337), 'held-out-hits', 1,
                            'quality', scratch, ('sspmReceiverNormalArea', 'sspmReceiverSurface'))
            raw = np.fromfile(scratch/'sspmReceiverSurface.bin','<u4').reshape(*SIZE[::-1],2)
            normal = rgba(scratch/'sspmReceiverNormalArea.exr')
            # Include the oriented geometric normal in the sheet key. Curved and mixed pixels
            # consequently have conservative coverage. The oracle is for directly visible surfaces.
            keys = np.concatenate([raw[...,:1], np.round(normal[...,:3]*4096).astype('i4').view('u4')],axis=2)
            _, labels = np.unique(np.ascontiguousarray(keys).reshape(-1,4).view('V16'),return_inverse=True)
            field = read(scratch/'sspmGameIndirectHorizontal.exr').astype('f4')
            field[normal[...,3] <= 0] = 0
            values = {str(k):measure(field, labels.reshape(*SIZE[::-1]), k) for k in (2,4,8)}
            result[case] = dict(grids=values, receivers=int((normal[...,3]>0).sum()),
                lit=int((field@LUMA>1e-8).sum()),fingerprint=report['surfaceBoundary']['causticScanline']['inputFingerprint'])
            save_json(out/'oracle.json', result)
            print(case, values['4'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cases', nargs='+', default=['front','ring-mixed','near','lens','curved','tilt'])
    args = p.parse_args()
    study(args.output.resolve(), args.cases)
