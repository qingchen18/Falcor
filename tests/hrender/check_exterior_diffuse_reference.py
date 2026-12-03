"""Check an exterior Cornell view with a refracted camera and diffuse light tracing."""

import argparse
import math
from pathlib import Path

import numpy as np

from run_fixed_budget_density import read_json, save_json
from study_paper_motion import REGIONS, check_camera
from render_mitsuba_reference import mi, scene
from study_slab_camera_paths import reference_paths


def diffuse_sensor(loaded, xyz, camera_position, batch):
    # Outgoing Lambertian radiance is independent of the look direction. Put
    # an auxiliary film parallel to this face so particle tracing can connect
    # to the camera without having to sample a delta event on the camera side.
    points = xyz.reshape(-1, 3)
    center = points.mean(axis=0)
    normal = np.linalg.svd(points-center, full_matrices=False)[2][-1]
    if np.dot(normal, camera_position-center) < 0:
        normal = -normal
    axis = (xyz[:, -1] - xyz[:, 0]).mean(axis=0)
    axis -= np.dot(normal, axis)*normal
    axis /= np.linalg.norm(axis)
    up = np.cross(normal, axis)
    basis = np.column_stack((axis, up))
    coord = (points-center) @ basis
    lo, hi = coord.min(axis=0), coord.max(axis=0)
    center += basis @ ((lo+hi)/2)
    step = min((hi-lo)/np.array(xyz.shape[1::-1])) / 1.5
    size = np.ceil((hi-lo)/step).astype(int)+8
    distance = max(hi-lo)*.25
    sensor = mi.load_dict({'type':'perspective', 'fov_axis':'x',
        'fov':math.degrees(2*math.atan(size[0]*step/(2*distance))),
        'to_world':mi.ScalarTransform4f().look_at(origin=center+normal*distance,target=center,up=up),
        'near_clip':1e-5, 'far_clip':1000., 'sampler':{'type':'independent','sample_count':batch},
        'film':{'type':'hdrfilm','width':int(size[0]),'height':int(size[1]),'rfilter':{'type':'box'}}})

    def film_point(uv):
        ray, _ = sensor.sample_ray(0., .5, mi.Point2f(uv), mi.Point2f(.5))
        origin, direction = np.asarray(ray.o).reshape(3), np.asarray(ray.d).reshape(3)
        return origin + np.dot(center-origin,normal)/np.dot(direction,normal)*direction

    corner = film_point([0, 0])
    axes = np.stack((film_point([1, 0])-corner, film_point([0, 1])-corner))
    uv = (points-corner) @ np.linalg.pinv(axes)
    ray, _ = sensor.sample_ray(0., .5, mi.Point2f(*uv.astype('f4').T), mi.Point2f(.5))
    hit = loaded.ray_intersect(ray)
    world_error = np.linalg.norm(np.asarray(hit.p).T-points, axis=1)
    if not np.all(np.asarray(hit.is_valid())) or world_error.max() > 5e-5:
        raise ValueError(f'Auxiliary camera does not see the receiver, maximum distance {world_error.max()}')
    pixels = uv * size - .5
    ij = np.floor(pixels).astype(int)
    if not np.all((ij >= 0) & (ij+1 < size)):
        raise ValueError('Incomplete interpolation footprint')
    return sensor, tuple(size), ij.T, (pixels-ij).T, float(world_error.max())


def render(manifest_path, motion_root, spp, batch):
    manifest = read_json(manifest_path)
    motion = read_json(motion_root/'receiver-field-active-combined'/'motion.json')
    check_camera(manifest['camera'], motion['cameras'][0])
    out = manifest_path.parent
    if batch < 1 or spp < 2 * batch or spp % (2 * batch):
        raise ValueError('Provide two equal independent sample groups')
    mi.set_log_level(mi.LogLevel.Error)
    loaded, ray_errors = scene(manifest, out, 'ptracer', 24, True, batch)
    batches = spp // batch
    seed = 170141
    halves = {}
    summary = {'sppPerAuxiliaryPixel': spp, 'batchSpp': batch, 'seed': seed, 'renderer': 'Mitsuba '+mi.__version__,
               'exteriorCameraRayMaxErrors': ray_errors, 'regions': {}}
    for name, roi in REGIONS.items():
        paths, _ = reference_paths(loaded, manifest['camera'], roi)
        if not (paths['valid'].all() and (paths['transmissions'] == 1).all()):
            raise ValueError(f'Expected one transmission followed by a diffuse hit on {name}')
        xyz, weight = paths['position'], paths['throughput']
        with np.load(motion_root/'receiver-field-active-combined'/'first-frame-crops.npz') as native:
            position_error = np.linalg.norm(xyz-native[name+'World'],axis=2).max()
            weight_error = np.abs(weight-native[name+'CameraWeight']).max()
            if position_error > .001 or weight_error > .0002:
                raise ValueError(f'Unmatched camera path on {name}: {position_error}, {weight_error}')
        sensor, size, (x, y), (fx, fy), position_check = diffuse_sensor(loaded, xyz, manifest['camera']['position'], batch)
        print(name, size, 'camera matched', flush=True)
        sums = np.zeros((2, size[1], size[0], 3), dtype='f8')
        for i in range(batches):
            image = np.asarray(mi.render(loaded, sensor=sensor, seed=seed+i*1009, spp=batch))
            if not np.all(np.isfinite(image)) or image.min() < -1e-7:
                raise ValueError(f'Invalid radiance in {name}')
            sums[i%2] += image
        fx, fy = fx[:, None], fy[:, None]
        sampled = ((1-fy)*((1-fx)*sums[:, y,x]+fx*sums[:, y,x+1]) +
                   fy*((1-fx)*sums[:, y+1,x]+fx*sums[:, y+1,x+1]))
        halves[name] = (sampled.reshape((2,*weight.shape)) * weight / (batches//2)).astype('f4')
        summary['regions'][name] = {'auxiliarySize': list(map(int,size)), 'pixels': int(xyz.size//3),
            'cameraMaxPositionError': float(position_error), 'cameraMaxWeightError': float(weight_error),
            'auxiliaryMaxPositionError': position_check}
    np.savez_compressed(out/'diffuse-crops.npz', **halves)
    for name, (a, b) in halves.items():
        ref = .5*(a+b).astype('f8')
        entry = summary['regions'][name]
        entry['halfVsFullL2'] = float(np.linalg.norm(a-b)/np.linalg.norm(a+b))
        for mode in ('receiver-field-active', 'o256'):
            folder = motion_root/f'{mode}-combined'
            check_camera(read_json(folder/'motion.json')['cameras'][0], manifest['camera'])
            with np.load(folder/'first-frame-crops.npz') as samples:
                image = samples[name+'Color']
            entry[mode] = float(np.linalg.norm(image-ref) / np.linalg.norm(ref))
    save_json(out/'reference-comparison.json', summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--motion-root', required=True, type=Path)
    p.add_argument('--spp', type=int, default=8192)
    p.add_argument('--batch-spp', type=int, default=32)
    args = p.parse_args()
    render(args.manifest, args.motion_root, args.spp, args.batch_spp)
