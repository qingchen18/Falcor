"""Factorial Lens replay: kernel shape and sampled surface field on one frozen beam set."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from analyze_surface_replay import beam_multiset_hash, exr, read_beams, reference_data, relative_l2, srgb
from run_fixed_budget_density import DIMENSIONS, OUTPUT, RUNTIME, read_json, save_json
from run_surface_scatter import measure, render_args, scene_for, verify_game_settings
from surface_replay_kernel import footprint_corners, kernel_average, verify_kernel


RECT_WIDTH = .7174906762
PREVIOUS = OUTPUT / 'SSPM-Surface-Replay-20261112'


def atlas_axes(normal):
    axis = [0., 0., 1.] if abs(normal[2]) < .9 else [0., 1., 0.]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    angles = np.arange(8) * (np.pi / 8.)
    cosine, sine = np.cos(angles)[:, None], np.sin(angles)[:, None]
    return np.stack((cosine*u + sine*v, -sine*u + cosine*v), axis=-1)


def axis_differences(lo, hi, clipped_lo, clipped_hi):
    i, j = np.floor(clipped_lo).astype('i8'), np.floor(clipped_hi).astype('i8')
    a, b = clipped_lo - i, clipped_hi - j
    indices = np.column_stack((i, i+1, j, j+1))
    values = np.column_stack((1.-a, a, b-1., -b))
    single = i == j
    width = clipped_hi[single] - clipped_lo[single]
    values[single] = np.column_stack((width, -width, np.zeros_like(width), np.zeros_like(width)))
    indices[single, 2:] = 0
    return indices, values / (hi-lo)[:, None]


def rectangle_grid(center, half_size, energy, lo, hi, cell_area):
    box_lo, box_hi = center - half_size, center + half_size
    low, high = np.maximum(box_lo, lo), np.minimum(box_hi, hi)
    intersects = np.all(high > low, axis=1)
    box_lo, box_hi, low, high, energy = (x[intersects] for x in (box_lo, box_hi, low, high, energy))
    offsets, weights = [], []
    w, h = hi - lo
    for a in range(2):
        idx, val = axis_differences(box_lo[:, a], box_hi[:, a], low[:, a], high[:, a])
        offsets.append(np.clip(idx - lo[a], 0, (w, h)[a]))
        weights.append(val)
    diff = np.zeros((h+1)*(w+1))
    for j in range(4):
        for i in range(4):
            addresses = offsets[1][:, j]*(w+1)+offsets[0][:, i]
            diff += np.bincount(addresses, weights=weights[1][:, j]*weights[0][:, i]*energy/cell_area, minlength=diff.size)
    return diff.reshape(h+1, w+1).cumsum(axis=0).cumsum(axis=1)[:h, :w]


def ellipse_grid(center, axis_a, axis_b, energy, lo, hi, cell_area):
    radius = np.sqrt(axis_a**2 + axis_b**2)
    start = np.maximum(np.floor(center-radius).astype('i8'), lo)
    end = np.minimum(np.ceil(center+radius).astype('i8'), hi)
    active = np.all(start < end, axis=1)
    center, axis_a, axis_b, energy, start, end = (x[active] for x in (center, axis_a, axis_b, energy, start, end))
    w, h = hi-lo
    grid = np.zeros(w*h)
    counts = np.prod(end-start, axis=1)
    corners = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    for base in range(0, len(center), 8192):
        local = slice(base, base+8192)
        tally = counts[local]
        idx = np.repeat(np.arange(base, base+len(tally)), tally)
        offsets = np.arange(len(idx)) - np.repeat(np.cumsum(tally)-tally, tally)
        width = end[idx, 0]-start[idx, 0]
        cell = start[idx] + np.column_stack((offsets % width, offsets // width))
        delta = cell[:, None, :] + corners - center[idx, None, :]
        a, b = axis_a[idx], axis_b[idx]
        det = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
        u = (delta[..., 0]*b[:, 1, None] - delta[..., 1]*b[:, 0, None]) / det[:, None]
        v = (a[:, 0, None]*delta[..., 1] - a[:, 1, None]*delta[..., 0]) / det[:, None]
        density = 2.*energy[idx]/(np.pi*np.abs(det)*cell_area)
        addr = (cell[:, 1]-lo[1])*w + cell[:, 0]-lo[0]
        grid += np.bincount(addr, weights=density*kernel_average(np.stack((u, v), axis=-1)), minlength=w*h)
    return grid.reshape(h, w)


def bilinear(grid, xy):
    xy = xy - .5
    lower = np.floor(xy).astype('i8')
    weight = xy - lower
    result = np.zeros(xy.shape[:-1])
    for j in (0, 1):
        for i in (0, 1):
            x, y = lower[..., 0] + i, lower[..., 1] + j
            valid = (x >= 0) & (x < grid.shape[1]) & (y >= 0) & (y < grid.shape[0])
            wx = weight[..., 0] if i else 1.-weight[..., 0]
            wy = weight[..., 1] if j else 1.-weight[..., 1]
            result[valid] += grid[y[valid], x[valid]] * wx[valid] * wy[valid]
    return result


def film_quadrature(poly, order):
    node, weight = np.polynomial.legendre.leggauss(order)
    u, v = [x.ravel()[None, :, None] for x in np.meshgrid((node+1.)*.5, (node+1.)*.5)]
    a, b, c, d = (poly[:, i, None, :] for i in range(4))
    dx = (1.-v)*(b-a)+v*(c-d)
    dy = (1.-u)*(d-a)+u*(c-b)
    quad_weight = np.outer(weight, weight).ravel()[None, :] * np.linalg.norm(np.cross(dx, dy), axis=-1)
    quad_weight /= quad_weight.sum(axis=1, keepdims=True)
    return a + v*(d-a) + u*dx, quad_weight


def sample_atlas(beams, axes, bounds_center, extent, positions, side, ellipse):
    result = np.zeros(positions.shape[:-1])
    major_angle = np.arctan2(beams['major'] @ axes[0, :, 1], beams['major'] @ axes[0, :, 0])
    orientations = np.rint(major_angle * 8. / np.pi).astype('i8') & 7
    for index, basis in enumerate(axes):
        group = beams[orientations == index]
        world_side = np.abs(basis).T @ extent * side / (side-4.)
        scale = side / world_side
        xy = ((positions-bounds_center) @ basis)*scale + .5*side
        lo = np.maximum(0, np.floor(xy.reshape(-1, 2).min(axis=0)-.5).astype('i8'))
        hi = np.minimum(side, np.floor(xy.reshape(-1, 2).max(axis=0)-.5).astype('i8')+2)
        if np.any(hi <= lo):
            continue
        cell_area = np.prod(1./scale)
        center = ((group['center']-bounds_center) @ basis)*scale + .5*side
        energy = group['flux'][:, 0].astype('f8')
        if ellipse:
            a, b = (group[name] @ basis * scale for name in ('major', 'minor'))
            grid = ellipse_grid(center, a, b, energy, lo, hi, cell_area)
        else:
            radii = np.column_stack([np.linalg.norm(group[key].astype('f8'), axis=1) for key in ('major', 'minor')])
            grid = rectangle_grid(center, radii*scale*RECT_WIDTH, energy, lo, hi, cell_area)
        result += bilinear(grid, xy-lo)
    return np.maximum(result, 0.)


def analyze(capture, output):
    verify_kernel()
    report = read_json(capture / 'runtime.json')
    previous = read_json(PREVIOUS / 'lens.json')
    beams = read_beams(capture, report)
    digest = beam_multiset_hash(beams)
    if digest != previous['beamMultisetSha256'] or report['camera'] != previous['camera']:
        raise ValueError('Reacquired beams or camera differ from the exact continuous-ellipse control')
    if not report['surfaceBoundary']['fluxField']['terminalComplete'] or np.any(beams['flux'][:, 1:] != beams['flux'][:, :1]):
        raise ValueError('Lens ablation requires complete monochrome field coverage')
    reference_path, regions, metadata = reference_data('lens', output, report)
    x0, y0, x1, y1 = regions['focus']
    roi = np.s_[y0:y1, x0:x1]
    shape = (y1-y0, x1-x0)
    p = exr(capture / 'gPosW.exr', region=roi).reshape(-1, 3)
    n = exr(capture / 'sspmTerminalNormal.exr', region=roi).reshape(-1, 3)
    px = np.column_stack([a.ravel() for a in np.meshgrid(np.arange(x0, x1)+.5, np.arange(y0, y1)+.5)])
    corners = footprint_corners(p, n, px, report['camera'], DIMENSIONS)
    albedo = exr(capture / 'gDiffuseRadianceHitDist.exr', region=roi)
    throughput = exr(capture / 'gThp.exr', region=roi)
    weight = albedo * throughput / np.pi
    actual = exr(capture / 'finalOutput.exr', region=roi)
    actual_flux = np.memmap(capture / 'surface-replay-terminal.bin', dtype='<f4', mode='r', shape=DIMENSIONS[::-1])[roi].copy()
    base = actual - weight * actual_flux[..., None]
    reference = exr(reference_path)
    source = Path(metadata['metadata']).with_name('lens-inputs.json')
    floor, = (m for m in read_json(source)['meshes'] if m['name'] == 'Focal plane')
    vertices = np.array(floor['positions']) + floor['translation']
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    if not np.allclose(n, [0, 1, 0], atol=1e-6) or not np.allclose(beams['normal'], [0, 1, 0], atol=1e-6):
        raise ValueError('Lens receiver or beam plane differs from the frozen focal plane')
    axes = atlas_axes(n[0])
    film, film_weight = film_quadrature(corners, 6)
    modes = (('rectangle256', 256, False, False), ('ellipse256', 256, True, False),
             ('rectangle512', 512, False, False), ('ellipse512', 512, True, False),
             ('rectangle2048', 2048, False, True), ('rectangle4096', 4096, False, True),
             ('rectangle8192', 8192, False, True), ('rectangle16384', 16384, False, True))
    scores = {'o256': {'rgbNRMSE': relative_l2(actual, reference)},
              'continuousEllipse': {'rgbNRMSE': previous['regions']['focus']['relativeL2']['replay'],
                                    'imageSource': str(PREVIOUS / 'lens-focus-replay.png')}}
    fluxes = {}
    exposure = previous['regions']['focus']['displayExposureScale']
    for label, side, ellipse, area_average in modes:
        start = time.perf_counter()
        field = sample_atlas(beams, axes, (high+low)*.5, high-low, film if area_average else p, side, ellipse)
        flux = np.sum(field*film_weight, axis=1) if area_average else field
        fluxes[label] = flux.reshape(shape)
        radiance = base + weight * fluxes[label][..., None]
        score = relative_l2(radiance, reference)
        scores[label] = {'rgbNRMSE': score, 'meanFlux': float(flux.mean()), 'secondsCPU': time.perf_counter()-start}
        Image.fromarray(srgb(radiance*exposure)).save(output / f'{label}.png')
        print(f'{label}: RGB nRMSE {score:.5f}; {scores[label]["secondsCPU"]:.1f}s', flush=True)
    result = {'beamMultisetSha256': digest, 'beamCount': len(beams), 'camera': report['camera'], 'roi': regions['focus'],
              'reference': metadata, 'bounds': [low.tolist(), high.tolist()], 'scores': scores,
              'fp64GridVsActualFluxL2': relative_l2(fluxes['rectangle256'], actual_flux),
              'rectangleConvergenceL2': [relative_l2(fluxes[f'rectangle{n}'], fluxes[f'rectangle{n*2}'])
                                         for n in (2048, 4096, 8192)]}
    save_json(output / 'lens-ablation.json', result)
    np.savez_compressed(output / 'lens-linear-fields.npz', o256Flux=actual_flux, unchangedRadiance=base,
                        radianceWeight=weight, reference=reference, **fluxes)
    Image.fromarray(srgb(actual*exposure)).save(output / 'o256.png')
    Image.fromarray(srgb(reference*exposure)).save(output / 'reference.png')
    shutil.copyfile(PREVIOUS / 'lens-focus-replay.png', output / 'continuousEllipse.png')
    return result


def profile(output):
    timing = output / 'gpu'
    timing.mkdir()
    result = {}
    for case, sizes in (('lens', (256, 384, 512)), ('near', (256, 512))):
        scene, focal = scene_for(case, timing)
        result[case] = {}
        for size in sizes:
            print(f'{case} GPU field {size}', flush=True)
            result[case][size] = measure(timing/f'{case}-{size}', case, scene, focal, 'all-native', 'gpu', 37,
                                         field_resolution=size)
            save_json(output / 'gpu-field-resolution.json', result)

    scene, focal = scene_for('lens', timing)
    flags = render_args('lens', scene, focal, 'all-native')
    flags[flags.index('--game-flux-field')+1] = '512'
    with tempfile.TemporaryDirectory(prefix='lens512-', dir=output) as scratch:
        path = Path(scratch)
        cmd = [str(RUNTIME/'HRenderNew.exe'), *flags, '--headless', '--frames', '1', '--report', str(path/'runtime.json'),
               '--capture-dir', str(path), '--capture-channels', 'finalOutput', '--capture-no-raw', '--surface-replay-inputs']
        with (timing/'lens-512-image.log').open('wb') as log:
            subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=220)
        report = read_json(path/'runtime.json')
        verify_game_settings(report, 'all-native')
        source = read_json(output/'lens-ablation.json')
        field = report['surfaceBoundary']['fluxField']
        if (field['resolution'] != 512 or not field['terminalComplete'] or report['camera'] != source['camera'] or
                beam_multiset_hash(read_beams(path, report)) != source['beamMultisetSha256']):
            raise ValueError('The GPU 512 image did not use the frozen Lens beam set')
        x0, y0, x1, y1 = source['roi']
        region = np.s_[y0:y1, x0:x1]
        actual = exr(path/'finalOutput.exr', region=region)
        raw = np.memmap(path/'surface-replay-terminal.bin', dtype='<f4', mode='r', shape=DIMENSIONS[::-1])[region].copy()
        data = np.load(output/'lens-linear-fields.npz')
        scale = read_json(PREVIOUS/'lens.json')['regions']['focus']['displayExposureScale']
        Image.fromarray(srgb(actual*scale)).save(output/'gpu-rectangle512.png')
        result['actualLens512'] = {'rgbNRMSE': relative_l2(actual, data['reference']),
                                   'fp64GridVsActualFluxL2': relative_l2(data['rectangle512'], raw),
                                   'beamMultisetSha256': source['beamMultisetSha256']}
        save_json(output/'gpu-field-resolution.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    if args.capture is None and not args.profile:
        parser.error('Supply --capture or --profile')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.capture is not None:
        analyze(args.capture, output)
    if args.profile:
        profile(output)


if __name__ == '__main__':
    main()
