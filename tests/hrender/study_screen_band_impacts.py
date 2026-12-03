"""Measure raw Lens photon hit positions against the matched offline film and frozen footprints."""

import argparse
from pathlib import Path

import numpy as np

from analyze_surface_replay import exr, reference_data, relative_l2
from run_fixed_budget_density import DIMENSIONS, read_json, save_json
from surface_replay_kernel import BEAM, TILE_SIDE, evaluate, footprint_corners


def block_average(image, side):
    h, w, c = image.shape
    return image.reshape(h // side, side, w // side, side, c).mean(axis=(1, 3))


def measure(directory):
    directory = directory.resolve()
    data = directory / 'combined'
    report = read_json(data / 'runtime.json')
    source, rois, metadata = reference_data('lens', directory, report)
    x0, y0, x1, y1 = rois['focus']
    region = np.s_[y0:y1, x0:x1]
    h, w = y1 - y0, x1 - x0
    width, height = DIMENSIONS
    owner = np.memmap(data / 'sspmTerminalSurface.bin', mode='r', dtype='<u4', shape=(height, width, 2))[region][..., 0]
    if np.unique(owner).size != 1:
        raise ValueError('The impact comparison requires a continuous directly visible receiver.')
    p = exr(data / 'gPosW.exr', region=region).reshape(-1, 3)
    n = exr(data / 'sspmTerminalNormal.exr', region=region).reshape(-1, 3)
    yy, xx = np.indices((h, w))
    pixels = np.stack((xx + x0 + .5, yy + y0 + .5), axis=-1).reshape(-1, 2)
    corners = footprint_corners(p, n, pixels, report['camera'], DIMENSIONS)
    cross = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    area = (.5 * np.linalg.norm(cross, axis=1)).reshape(h, w, 1)
    records = np.memmap(data / 'surface-replay-beams.bin', mode='r', dtype=BEAM)
    captured = report['surfaceReplayInputs']
    if not (captured['recordCount'] == captured['requestedRecords'] == len(records) and report['photonCount'] == 2600000):
        raise ValueError('Incomplete photon capture')
    projection = np.asarray(report['camera']['viewProjectionIndexedRows'])
    flux_sum = np.zeros((h*w, 3))
    hits = 0
    for begin in range(0, len(records), 65536):
        batch = records[begin:begin+65536]
        clip = batch['center'] @ projection[:, :3].T + projection[:, 3]
        xy = np.floor((clip[:, :2] / clip[:, 3, None] * [.5, -.5] + .5) * DIMENSIONS).astype(int)
        valid = (clip[:, 3] > 0) & (batch['owner'] == owner[0, 0]) & (xy >= [x0,y0]).all(1) & (xy < [x1,y1]).all(1)
        index = (xy[valid, 1] - y0) * w + xy[valid, 0] - x0
        for channel in range(3):
            flux_sum[:, channel] += np.bincount(index, weights=batch['flux'][valid,channel], minlength=h*w)
        hits += int(valid.sum())
    base = exr(data / 'finalOutput.exr', region=region)
    brdf = exr(data / 'gDiffuseRadianceHitDist.exr', region=region) * exr(data / 'gThp.exr', region=region) / np.pi
    stored = np.memmap(data / 'surface-replay-terminal.bin', mode='r', dtype='<f4', shape=(height,width))[region]
    if np.min(stored) < 0:
        raise ValueError('Missing O256 caustic field on the audited receiver')
    background = base - brdf * stored[...,None]
    reference = exr(source)
    raw = background + brdf * flux_sum.reshape(h,w,3) / area
    tiles = (yy // TILE_SIDE) * ((w+TILE_SIDE-1)//TILE_SIDE) + xx // TILE_SIDE
    kernel, _ = evaluate(records, p, n, owner.ravel(), np.full(len(p), 2e-5), corners, tiles.ravel())
    finite = background + brdf * kernel.reshape(h,w,3)
    results = {}
    for name, image in [('rawHits',raw),('finitePixelEllipse',finite),('o256',base)]:
        results[name] = {str(side): relative_l2(block_average(image,side),block_average(reference,side))
                         for side in (1,2,4,8)}
    return {'roi': rois['focus'], 'spp': metadata['spp'], 'capturedBeams':len(records), 'hitsInCrop':hits,
            'seed':report['seed'], 'relativeL2AtBlockSize':results}


def measure_motion(directory, lens_inputs, output):
    from render_density_reference import mi, lens_scene, render_roi, sensor_for
    from run_caustic_scanline import LAST_MOVING_FRAME

    mi.set_variant('cuda_ad_rgb')
    scene = lens_scene(read_json(lens_inputs))
    integrator = mi.load_dict({'type':'ptracer', 'max_depth':-1, 'rr_depth':5, 'samples_per_pass':2})
    frames = (LAST_MOVING_FRAME-1, LAST_MOVING_FRAME)
    methods = ('pixel', 'density-filtered')
    samples, results = {}, {}
    for frame in frames:
        images = {}
        for method in methods:
            prefix = directory/method/f'moving-focus-{frame}'
            camera = read_json(prefix.with_suffix('.json'))
            with np.load(prefix.with_suffix('.npz')) as source:
                roi = source['roi'].tolist()
                if images and (camera != images['camera'] or roi != images['roi']):
                    raise ValueError('The moving reference requires matched cameras and crop bounds')
                if not images:
                    images.update(world=source['world'], camera=camera, roi=roi)
                images[method] = source['image'].astype(float)
        sensor, ray_error = sensor_for(camera, roi, 256)
        reference, meta = render_roi(scene, integrator, sensor, roi, 8192, 256, 60391+101*frame)
        mi.Bitmap(reference).write(str(output.with_name(f'traced-{frame}.exr')))
        images['reference'] = reference.astype(float)
        results[frame] = dict(meta, roi=roi, cameraRayMaxError=ray_error, spp=8192,
                              relativeL2={m: relative_l2(images[m],reference) for m in methods})
        samples[frame] = images

    previous, current = (samples[frame] for frame in frames)
    results['reprojected'] = reprojected_motion(previous,current,methods,frames[0])
    return results


def reprojected_motion(previous,current,methods,first_frame):
    from run_caustic_scanline import film_positions

    world = previous['world']
    uv = film_positions(world[..., :3], current['camera']) - current['roi'][:2] - .5
    xy = np.floor(uv).astype(int)
    x, y = xy[..., 0], xy[..., 1]
    height, width = current['reference'].shape[:2]
    visible = (world[...,3] > .5) & (x >= 0) & (y >= 0) & (x+1 < width) & (y+1 < height)
    x, y = x[visible], y[visible]
    u, v = (uv-xy)[visible].T

    def interpolate(image):
        return sum(image[y+dy,x+dx] * ((u if dx else 1-u)*(v if dy else 1-v))[:, None]
                   for dy in (0,1) for dx in (0,1))

    same_surface = np.linalg.norm(interpolate(current['world'][...,:3])-world[visible,:3], axis=1) < .002
    if same_surface.sum() < 24:
        raise ValueError('Too few common visible world points in moving focus')
    delta = {m:(interpolate(current[m])-previous[m][visible])[same_surface] for m in (*methods, 'reference')}
    scale = np.linalg.norm(previous['reference'][visible][same_surface])
    return {
        'matched':int(same_surface.sum()), 'normalizedBy':f'reference frame-{first_frame} RGB L2',
        'referenceChange':float(np.linalg.norm(delta['reference'])/scale),
        'relativeTemporalError':{m:float(np.linalg.norm(delta[m]-delta['reference'])/scale) for m in methods},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--moving-lens-inputs', type=Path,
                        help='Render independent crops for a motion benchmark using its exported lens-inputs.json.')
    args = parser.parse_args()
    result = (measure_motion(args.capture, args.moving_lens_inputs, args.output) if args.moving_lens_inputs
              else measure(args.capture))
    save_json(args.output, result)
    print(result)
