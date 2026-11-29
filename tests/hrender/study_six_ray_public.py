"""Test the six-node maps on the published Plane & Slab white-light mirror branch."""

import argparse
from collections import Counter
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from study_six_ray_beams import (
    Crop, DIMENSIONS, MASS, METHODS, PHOTON_COUNT, bases, check_interpolation, dr, field_metrics, integrate,
    mi, quadrature, rel, save_json, sha256, triangle_nodes,
)
from fetch_psms_plane import REVISION, UPSTREAM, stage


SHAPES = ('plane', 'floor', 'light', 'light2', 'plane1', 'plane2', 'planes_border')
MANIFEST_SHA256 = '7a1927c52c58d214f22e10dfd0a6863a0c1a7f1bdfcab98589897054b0685b03'


def public_assets(directory):
    manifest = directory/'source.json'
    files = ('LICENSE.md', 'SlabAndPlane.pyscene', *(f'models/{s}.obj' for s in SHAPES),
             'textures/normalmap_gaussian.exr')
    records = {}
    pending = {}
    for name in files:
        url = UPSTREAM + ('' if name == 'LICENSE.md' else 'scenes/SlabAndPlane/') + name
        path = directory/name
        if path.is_file():
            size, digest = path.stat().st_size, sha256(path)
        else:
            with urlopen(url, timeout=45) as stream:
                content = stream.read()
            pending[path] = content
            size, digest = len(content), hashlib.sha256(content).hexdigest()
        records[name] = {'url':url,'bytes':size,'sha256':digest}
    data = {'revision':REVISION,'case':'SlabAndPlane','files':records}
    payload = (json.dumps(data,indent=2)+'\n').encode('utf-8')
    if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA256:
        raise ValueError('Public files differ from the pinned scene manifest.')
    for path, content in pending.items():
        stage(path,content)
    stage(manifest,payload)


def unit(a):
    return a / np.linalg.norm(a)


def rectangle(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    vertices = np.array([list(map(float, s.split()[1:4])) for s in lines if s.startswith('v ')])
    face, = [s for s in lines if s.startswith('f ')]
    indices = [int(token.split('/')[0]) - 1 for token in face.split()[1:]]
    a, b, c, d = vertices[indices]
    np.testing.assert_allclose(c, b+d-a, atol=4e-6)
    return a, b-a, d-a


def camera_for(source, scene, floor, yaw):
    def vector(key):
        match = re.search(r'^camera\.' + key + r' = float3\(([^)]+)\)', source, re.MULTILINE)
        return np.fromstring(match[1], sep=',')

    eye = vector('position')
    forward = unit(vector('target') - eye)
    angle = np.deg2rad(yaw)
    cosine, sine = np.cos(angle), np.sin(angle)
    forward = np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]) @ forward
    right = unit(np.cross(forward, vector('up')))
    up = np.cross(right, forward)
    focal = float(re.search(r'^camera\.focalLength = (\d+)', source, re.MULTILINE)[1])
    width, height = DIMENSIONS
    scale_y = 2 * focal / 24.   # Falcor default film height in millimeters.
    scale_x = scale_y * height / width
    basis = np.array([scale_x*right, scale_y*up, forward, forward])
    matrix = np.column_stack((basis, -basis @ eye))
    crop = Crop({'camera': {'viewProjectionIndexedRows': matrix},
                 'reference': {'roi': [0, 0, width, height]}})
    mask = np.zeros((height, width), dtype=bool)
    for start in range(0, height, 80):
        y, x = np.mgrid[start:min(start+80,height), :width] + .5
        d = (forward + (2*x[..., None]/width-1)*right/scale_x
             + (1-2*y[..., None]/height)*up/scale_y)
        ray = mi.Ray3f(mi.Point3f(eye), dr.normalize(mi.Vector3f(d.reshape(-1,3).T.copy())))
        hits = scene.ray_intersect(ray)
        mask[start:start+len(y)] = np.asarray(hits.is_valid() & (hits.shape == floor)).reshape(x.shape)
    # Keep directly visible diffuse interiors for the whole published view.
    padded = np.pad(mask, 1, constant_values=False)
    crop.mask = np.logical_and.reduce([padded[y:y+height, x:x+width] for y in range(3) for x in range(3)])
    return crop


class MirrorBranch:
    def __init__(self, source):
        public_assets(source)
        self.source = (source / 'SlabAndPlane.pyscene').read_text(encoding='utf-8')
        shapes = {'type': 'scene'}
        for name in ('floor', 'plane', 'plane1', 'plane2', 'planes_border', 'light', 'light2'):
            shape = {'type': 'obj', 'filename': str((source / 'models' / (name+'.obj')).resolve())}
            if name == 'plane':
                shape['bsdf'] = {'type': 'normalmap', 'normalmap': {
                    'type': 'bitmap', 'filename': str((source / 'textures/normalmap_gaussian.exr').resolve()),
                    'filter_type': 'bilinear', 'raw': True}, 'nested': {'type': 'conductor', 'material': 'none',
                    'specular_reflectance': {'type': 'rgb', 'value': [1., .766, .336]}}}
            shapes[name] = shape
        self.scene = mi.load_dict(shapes)
        ids = {shape.id(): shape for shape in self.scene.shapes()}
        self.floor, self.mirror = ids['floor'], ids['plane']
        self.light_quad = rectangle(source / 'models/light.obj')
        origin, du, dv = rectangle(source / 'models/plane.obj')
        self.mirror_origin = mi.Point3f(origin)
        self.du, self.dv = mi.Vector3f(du), mi.Vector3f(dv)
        self.mirror_normal = mi.Normal3f(unit(np.cross(du,dv)))
        self.light_normal = mi.Normal3f(unit(np.cross(*self.light_quad[1:])))
        self.area_product = float(np.linalg.norm(np.cross(*self.light_quad[1:])) * np.linalg.norm(np.cross(du,dv)))
        self.radiance = float(re.search(r'light\.emissiveColor = float3\((\d+),', self.source)[1])
        self.ctx = mi.BSDFContext(mi.TransportMode.Importance)
        self.ctx.type_mask = int(mi.BSDFFlags.DeltaReflection)
        self.chart_measure = 1 / 64

    def set_light_point(self, u, v):
        a, du, dv = self.light_quad
        self.emitter = dr.zeros(mi.SurfaceInteraction3f, 1)
        points = a[:, None] + du[:, None]*np.ravel(u) + dv[:, None]*np.ravel(v)
        self.emitter.p = mi.Point3f(np.ascontiguousarray(points, dtype='f4'))
        self.emitter.n = self.light_normal

    def trace(self, u, v):
        shape = u.shape
        u = mi.Float(np.ascontiguousarray(u.ravel(),dtype='f4'))
        v = mi.Float(np.ascontiguousarray(v.ravel(),dtype='f4'))
        target = self.mirror_origin + u*self.du + v*self.dv
        physical = target-self.emitter.p
        direction = dr.normalize(physical)
        cos_light = dr.maximum(dr.dot(self.light_normal, direction), 0)
        cos_mirror = dr.maximum(dr.dot(self.mirror_normal, -direction), 0)
        power = self.radiance * self.area_product * cos_light * cos_mirror / dr.squared_norm(physical)
        ray = self.emitter.spawn_ray_to(target)
        ray.maxt = 10000.
        hit = self.scene.ray_intersect(ray)
        valid = hit.is_valid() & (hit.shape == self.mirror) & (power > 0)
        bs, weight = hit.bsdf().sample(self.ctx, hit, .5, mi.Point2f(.5), active=valid)
        outgoing = hit.to_world(bs.wo)
        wi_g, wo_g = dr.dot(hit.n,-ray.d), dr.dot(hit.n,outgoing)
        valid &= (bs.pdf > 0) & (wi_g*hit.wi.z > 0) & (wo_g*bs.wo.z > 0)
        correction = dr.abs(hit.wi.z * wo_g / (bs.wo.z * wi_g))
        power *= (.2126*weight[0] + .7152*weight[1] + .0722*weight[2]) * correction
        floor = self.scene.ray_intersect(hit.spawn_ray(outgoing), active=valid)
        valid &= floor.is_valid() & (floor.shape == self.floor) & dr.isfinite(power) & (power >= 0)
        value = mi.Vector3f(dr.select(valid, floor.p.x, 0), dr.select(valid, floor.p.z, 0),
                            dr.select(valid, power, -1))
        return np.asarray(value).T.astype('f8').reshape(*shape, 3)


def independent_reference(mirror, source, destination, repeats, yaws):
    # Independently jitter each mirror stratum and both area-light coordinates.
    # These rays do not use any fitted map or any of the 64 discrete light samples.
    side = 4096
    cameras = [camera_for(mirror.source, mirror.scene, mirror.floor, yaw) for yaw in yaws]
    images = [np.zeros((2, *crop.shape)) for crop in cameras]
    seeds = [170321, 380411]
    per_half = side**2 * repeats
    for half, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        for rep in range(repeats):
            for row in range(0, side, 32):
                j, i = np.indices((32, side)).reshape(2, -1)
                samples = rng.random((4, i.size), dtype='f4')
                mirror.set_light_point(samples[2], samples[3])
                rays = mirror.trace((i+samples[0])/side, (row+j+samples[1])/side)
                for crop, pair in zip(cameras, images):
                    crop.deposit(pair[half], crop.project(rays[:, :2]), rays[:, 2]/per_half)
            print(f'Independent half {half+1}, replicate {rep+1}/{repeats}', flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    for yaw, crop, pair in zip(yaws, cameras, images):
        stem = f'public-reference-yaw{yaw:g}'
        full = pair.mean(axis=0)
        np.savez_compressed(destination / (stem+'.npz'), halfA=pair[0], halfB=pair[1], visible=crop.mask)
        save_json(destination / (stem+'.json'), {
            'yawDegrees':yaw, 'seeds':seeds, 'raysPerHalf':per_half, 'cameraMatrix':crop.mat.tolist(),
            'sceneManifestSha256':sha256(source/'source.json'),
            'halfDifferenceOverCombined':rel(pair[0], full),
            'scope':'continuous white area emitter and mirror, traced reflected floor power; directly visible interiors'})


def replay_incomplete(transport, crop, grid, cells, fields, orders):
    # Keep the same six rays. Compare the parent fallback, per-child fallback, and
    # redistribution between valid endpoints in a child containing two hits.
    radial, azimuth = (np.asarray(grid.shape[:2])-1)//2
    area = transport.chart_measure/(2*radial*azimuth)
    empty_count = 0
    for side in (0,1):
        origins, sign = cells+side, 1-2*side
        samples = triangle_nodes(grid,origins,sign)
        valid = samples[...,2] >= 0
        missed = origins[~valid.any(axis=1)]
        empty_count += len(missed)
        nodes = samples[valid.any(axis=1) & ~valid.all(axis=1)]
        crop.deposit(fields['mixedPoints'],crop.project(nodes[...,:2]),np.maximum(nodes[...,2],0)*MASS*area)
        for order in orders:
            uv = quadrature(order)
            basis, _ = bases(uv)
            step = area/len(uv)
            for start in range(0,len(nodes),512):
                current = nodes[start:start+512]
                power = np.maximum(current[...,2],0)
                energy = power @ basis.T
                supported = ((current[...,2]>=0).astype('f8') @ (basis>0).T) == 3
                geometry = current[...,:2]
                pixel = crop.project(basis @ geometry)
                completed_energy = np.where(supported,energy*step,0)
                for name in ('localChildren','massMoment'):
                    crop.deposit(fields[name+str(order)],pixel,completed_energy)
                fallback = ((~supported).astype('f8') @ basis)*power*step
                crop.deposit(fields['localChildren'+str(order)],crop.project(geometry),fallback)
                moment = basis @ (power[...,None]*geometry)
                positions = moment / np.where(energy>0,energy,1)[...,None]
                partial_energy = np.where(supported,0,energy*step)
                crop.deposit(fields['massMoment'+str(order)],crop.project(positions),partial_energy)
                np.testing.assert_allclose(fallback.sum(axis=1),partial_energy.sum(axis=1),rtol=2e-12,atol=1e-17)
            # Offline diagnostic only. Measure true received flux lost by all six nodes.
            for start in range(0,len(missed),512):
                coords = missed[start:start+512,None,:] + sign*uv
                rays = transport.trace(coords[...,0]/radial,coords[...,1]/azimuth)
                crop.deposit(fields['hiddenExact'+str(order)],crop.project(rays[...,:2]),np.maximum(rays[...,2],0)*step)
    return empty_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--orders', type=int, nargs='+', default=[4,8])
    parser.add_argument('--yaw', type=float, default=0.)
    parser.add_argument('--reference-repeats', type=int, default=0,
                        help='Full 4096-square strata replicates per independent half; reference only')
    parser.add_argument('--reference-yaws', nargs='+', type=float, default=[0., .35])
    parser.add_argument('--replay-mixed',action='store_true',help='Compare reconstructions of partly visible photon cells')
    args = parser.parse_args()
    orders = sorted(set(args.orders))
    if any(n < 2 or n % 2 for n in orders):
        parser.error('Quadrature orders must be positive and even.')
    mi.set_variant('cuda_ad_rgb')
    check_interpolation()
    mirror = MirrorBranch(args.source)
    if args.reference_repeats > 0:
        independent_reference(mirror, args.source, args.output, args.reference_repeats, args.reference_yaws)
        return
    crop = camera_for(mirror.source, mirror.scene, mirror.floor, args.yaw)
    # Same 64 uniformly stratified points on the actual area emitter for every method.
    # Alternate the two chart axes so both mirror directions receive the finer sampling.
    if args.replay_mixed:
        boundary_orders = orders
        boundary = {k+str(n):np.zeros(crop.shape) for k in ('localChildren','massMoment','hiddenExact') for n in orders}
        boundary['mixedPoints'] = np.zeros(crop.shape)
        empty_count = 0
        orders = []
    fields = {n: {k: np.zeros(crop.shape) for k in METHODS} for n in orders}
    metrics = {n: Counter() for n in orders}
    nodes_hash = hashlib.sha256()
    used = 0
    for light_idx in range(64):
        i,j = divmod(light_idx,8)
        mirror.set_light_point((i+.5)/8, (j+.5)/8)
        radial, azimuth = (62,162) if (i+j)%2 == 0 else (162,62)
        u,v = np.indices((2*radial+1,2*azimuth+1))
        grid = mirror.trace(u/(2*radial), v/(2*azimuth))
        nodes_hash.update(grid.tobytes())
        used += u.size
        cells = np.indices((radial,azimuth)).reshape(2,-1).T
        if args.replay_mixed:
            empty_count += replay_incomplete(mirror,crop,grid,cells,boundary,boundary_orders)
        for n in orders:
            metrics[n].update(integrate(mirror,crop,grid,cells,0,n,fields[n]))
        if (light_idx+1) % 8 == 0:
            print(f'{light_idx+1}/64 emitter positions',flush=True)
    assert used == PHOTON_COUNT
    if args.replay_mixed:
        stem = f'public-mixed-yaw{args.yaw:g}'
        args.output.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(args.output/(stem+'.npz'),**boundary)
        save_json(args.output/(stem+'.json'),{'nodeHash':nodes_hash.hexdigest(),'rays':used,'yawDegrees':args.yaw,
                  'orders':boundary_orders,'extraReferenceRays':{str(n):int(empty_count)*n*n for n in boundary_orders}})
        return
    report = {'case':'SlabAndPlane', 'scope':'white area light -> normal-mapped mirror -> visible floor, incident luminance flux',
              'sceneManifestSha256':sha256(args.source/'source.json'), 'emitted':used, 'lightPositions':64,
              'pointsPerEmitter':125*325, 'nodeHash':nodes_hash.hexdigest(), 'yawDegrees':args.yaw,
              'cameraMatrix':crop.mat.tolist(), 'dimensions':list(DIMENSIONS),
              'visibleFloorPixels':int(crop.mask.sum()), 'orders':{}}
    saved = {'visible':crop.mask}
    for n in orders:
        report['orders'][str(n)] = field_metrics(fields[n],metrics[n],crop)
        report['orders'][str(n)]['verifierRays'] = 64*2*62*162*n**2
        saved.update({f'{k}{n}':v.astype('f4') for k,v in fields[n].items()})
    finest = fields[orders[-1]]['exact']
    report['referenceChangeToFinest'] = {str(n):rel(fields[n]['exact'],finest) for n in orders[:-1]}
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f'public-yaw{args.yaw:g}-q{orders[-1]}'
    np.savez_compressed(args.output / (stem+'.npz'), **saved)
    save_json(args.output / (stem+'.json'),report)
    print({n:r['relativeL2'] for n,r in report['orders'].items()})


if __name__ == '__main__':
    main()
