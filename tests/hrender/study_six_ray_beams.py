"""Paired six-node transport-map ablation on the Lens light's double transmission branch."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

from run_fixed_budget_density import DIMENSIONS, OUTPUT, PHOTON_COUNT, ROOT, read_json, save_json, sha256

LOCAL_MITSUBA = ROOT / 'build/sspm-quality/mitsuba-replay-deps'
if LOCAL_MITSUBA.is_dir():
    sys.path.insert(0, str(LOCAL_MITSUBA))
import drjit as dr
import mitsuba as mi
from render_density_reference import lens_scene


RADIAL, AZIMUTH = 812, 800
NODES = np.array([[0, 0], [1, 0], [0, 1], [.5, 0], [.5, .5], [0, .5]])
MASS = np.array([1, 1, 1, 3, 3, 3]) / 12
METHODS = ('point', 'linear', 'quadratic', 'exact', 'mixedExact', 'exactShared')
INPUT = OUTPUT / 'SSPM-Fixed-Budget-S2-20261110/reference-lens-final/lens-inputs.json'
CAMERA = OUTPUT / 'SSPM-Surface-Replay-20261112/lens.json'


def bases(uv):
    a, b, c = np.column_stack((1 - uv.sum(axis=1), uv)).T
    bary = np.column_stack((a, b, c))
    quad = np.column_stack((bary * (2 * bary - 1), 4*a*b, 4*b*c, 4*c*a))
    # Piecewise linear interpolation on all four equal-area children.
    linear = np.zeros_like(quad)
    linear[:, 3:] = np.column_stack((1 - 2*c, 1 - 2*a, 1 - 2*b))
    for i in range(3):
        inside = bary[:, i] >= .5
        linear[inside] = 0
        linear[inside, i] = 2 * bary[inside, i] - 1
        linear[inside, 3+i] = 2 * bary[inside, (i+1) % 3]
        linear[inside, 3+(i+2) % 3] = 2 * bary[inside, (i+2) % 3]
    return linear, quad


def quadrature(order):
    # Centroids of the order**2 equal-area subtriangles in source coordinates.
    entries = [(i + 1/3, j + 1/3) for i in range(order) for j in range(order-i)]
    entries += [(i + 2/3, j + 2/3) for i in range(order) for j in range(order-i-1)]
    return np.asarray(entries) / order


def check_interpolation():
    for basis in bases(NODES):
        np.testing.assert_allclose(basis, np.eye(6))
    uv = quadrature(6)
    linear, quad = bases(uv)
    for basis in (linear, quad):
        np.testing.assert_allclose(basis.sum(axis=1), 1)
        np.testing.assert_allclose(basis @ NODES, uv, atol=1e-14)
    np.testing.assert_allclose(linear.mean(axis=0), MASS)
    poly = lambda a: (2*a[:, 0] - 1)**2 + a[:, 0]*a[:, 1]
    np.testing.assert_allclose(quad @ poly(NODES), poly(uv), atol=1e-14)
    assert (linear >= -1e-14).all() and len(uv) == 36


class Lens:
    def __init__(self, data, geometry):
        light = data['light']
        glass, = [mesh for mesh in data['meshes'] if mesh['ior'] is not None]
        floor, = [mesh for mesh in data['meshes'] if mesh['ior'] is None]
        self.center = np.asarray(glass['translation'])
        self.radius = np.linalg.norm(glass['positions'], axis=1).max()
        self.lamp = np.asarray(light['position'])
        axis = np.array(light['target']) - self.lamp
        self.axis = axis / np.linalg.norm(axis)
        tangent = np.cross(self.axis, [1., 0., 0.])
        tangent /= np.linalg.norm(tangent)
        self.frame = [mi.Vector3f(v) for v in (self.axis, tangent, np.cross(self.axis, tangent))]
        self.angle = light['angle']
        self.chart_measure = self.angle * 2 * np.pi
        self.intensity, = set(light['intensity'])
        floor_vertices = np.asarray(floor['positions']) + floor['translation']
        self.bounds = np.stack((floor_vertices.min(axis=0), floor_vertices.max(axis=0)))
        assert np.all(self.bounds[:, 1] == 0)
        if geometry == 'mesh':
            self.scene = lens_scene(dict(data, meshes=[glass]))
        else:
            self.scene = mi.load_dict({'type': 'scene', 'glass': {
                'type': 'sphere', 'center': self.center.tolist(), 'radius': float(self.radius),
                'bsdf': {'type': 'dielectric', 'int_ior': glass['ior'], 'ext_ior': 1.}}})
        self.ctx = mi.BSDFContext(mi.TransportMode.Importance)
        self.ctx.type_mask = int(mi.BSDFFlags.DeltaTransmission)

    def trace(self, u, v):
        shape = u.shape
        theta = mi.Float(np.ascontiguousarray(u.ravel(), dtype='f4')) * self.angle
        phi = mi.Float(np.ascontiguousarray(v.ravel() % 1, dtype='f4')) * (2 * np.pi)
        st, ct = dr.sincos(theta)
        sp, cp = dr.sincos(phi)
        axis, tangent, bitangent = self.frame
        direction = ct*axis + st*(cp*tangent + sp*bitangent)
        ray = mi.Ray3f(mi.Point3f(self.lamp), direction)
        valid = mi.Bool(True)
        power = st * self.intensity  # dOmega = sin(theta) dtheta dphi.
        for _ in range(2):
            hit = self.scene.ray_intersect(ray, active=valid)
            valid &= hit.is_valid()
            bs, weight = hit.bsdf().sample(self.ctx, hit, .5, mi.Point2f(.5), active=valid)
            outgoing = hit.to_world(bs.wo)
            wi_g, wo_g = dr.dot(hit.n, -ray.d), dr.dot(hit.n, outgoing)
            valid &= (bs.pdf > 0) & (wi_g * hit.wi.z > 0) & (wo_g * bs.wo.z > 0)
            correction = dr.abs((hit.wi.z * wo_g) / (bs.wo.z * wi_g))
            power *= weight[0] * correction
            ray = hit.spawn_ray(outgoing)
        # Extend the physical outgoing ray from the hit, independent of the float32 tracing offset.
        pos = hit.p - (hit.p.y / outgoing.y) * outgoing
        valid &= (outgoing.y < 0) & dr.isfinite(power) & (power >= 0)
        for dim in (0, 2):
            valid &= (pos[dim] >= self.bounds[0, dim]) & (pos[dim] <= self.bounds[1, dim])
        # Negative power encodes a missing branch. A valid ray at the emitter pole has zero weight.
        vec = mi.Vector3f(dr.select(valid, pos.x, 0), dr.select(valid, pos.z, 0), dr.select(valid, power, -1))
        return np.asarray(vec).T.astype('f8').reshape(*shape, 3)

    def nodes(self, phase):
        count = (2*RADIAL + 1) * (2*AZIMUTH)
        assert count == PHOTON_COUNT
        rays = np.empty((count, 3))
        for start in range(0, count, 150_000):
            a = np.arange(start, min(start+150_000, count))
            r, p = np.divmod(a, 2*AZIMUTH)
            rays[a] = self.trace(r / (2*RADIAL), (p/2 + phase) / AZIMUTH)
        return rays.reshape(2*RADIAL+1, 2*AZIMUTH, 3)

    def candidate_cells(self, phase):
        # Only verifier rays are culled. The enclosing sphere and the angular
        # diameter of a source cell bound the entire cell, including its interior.
        r, p = np.indices((RADIAL, AZIMUTH))
        theta = (r + .5) * self.angle / RADIAL
        phi = (p + phase + .5) * 2*np.pi / AZIMUTH
        center = self.center - self.lamp
        distance = np.linalg.norm(center)
        center /= distance
        tangent = np.cross(self.axis, [1., 0., 0.])
        tangent /= np.linalg.norm(tangent)
        cosine = (np.cos(theta) * np.dot(self.axis, center) +
                  np.sin(theta) * (np.cos(phi)*np.dot(tangent, center) +
                                   np.sin(phi)*np.dot(np.cross(self.axis, tangent), center)))
        tolerance = self.angle/(2*RADIAL) + np.pi/AZIMUTH + 1e-6
        keep = cosine >= np.cos(np.arcsin(self.radius/distance) + tolerance)
        return np.stack((r[keep], p[keep]), axis=1)


class Crop:
    def __init__(self, record):
        self.mat = np.asarray(record['camera']['viewProjectionIndexedRows'])
        self.lo = np.asarray(record['reference']['roi'][:2])
        self.size = np.asarray(record['reference']['roi'][2:]) - self.lo
        self.shape = tuple(self.size[::-1])
        self.mask = None

    def project(self, floor):
        # x,z are world coordinates on the horizontal receiver.
        clip = floor @ self.mat[[0, 1, 3]][:, [0, 2]].T + self.mat[[0, 1, 3], 3]
        valid_w = np.where(clip[..., 2:] > 0, clip[..., 2:], np.nan)
        return (clip[..., :2] / valid_w * [1, -1] + 1) * (np.asarray(DIMENSIONS) / 2) - self.lo

    def inside(self, pixels):
        valid = (pixels >= 0).all(axis=-1) & (pixels < self.size).all(axis=-1)
        if self.mask is not None:
            xy = pixels[valid].astype('i8')
            valid[valid] = self.mask[xy[:, 1], xy[:, 0]]
        return valid

    def deposit(self, field, pixels, energy):
        keep = self.inside(pixels) & (energy > 0)
        xy = pixels[keep].astype('i8')
        ids = xy[:, 1]*self.size[0] + xy[:, 0]
        if len(ids) < field.size:
            np.add.at(field.ravel(), ids, energy[keep])
        else:
            field += np.bincount(ids, weights=energy[keep], minlength=field.size).reshape(self.shape)


def triangle_nodes(grid, origins, sign):
    nodes = (2*origins[:, None, :] + sign*(2*NODES).astype(int)).astype(int)
    return grid[nodes[..., 0], nodes[..., 1] % grid.shape[1]]


def integrate(transport, crop, grid, cells, phase, order, fields):
    uv = quadrature(order)
    linear, quad = bases(uv)
    error2 = np.zeros(2)
    accepted_flux = 0.
    stats = {'fullTriangles': 0, 'mixedTriangles': 0, 'emptyTrianglesTested': 0}
    radial, azimuth = grid.shape[0] // 2, grid.shape[1] // 2
    area = transport.chart_measure / (2 * radial * azimuth)
    for start in range(0, len(cells), 2048):
        rc = cells[start:start+2048]
        for side in (0, 1):
            s = 1 - 2*side
            origins = rc + side
            samples = triangle_nodes(grid, origins, s)
            present = samples[..., 2] >= 0
            full = present.all(axis=1)
            stats['fullTriangles'] += int(full.sum())
            stats['mixedTriangles'] += int((~full & present.any(axis=1)).sum())
            stats['emptyTrianglesTested'] += int((~present.any(axis=1)).sum())

            node_power = np.maximum(samples[..., 2], 0) * MASS * area
            pixels = crop.project(samples[..., :2])
            crop.deposit(fields['point'], pixels, node_power)
            for name in ('linear', 'quadratic', 'exactShared'):
                crop.deposit(fields[name], pixels[~full], node_power[~full])

            coords = origins[:, None, :] + s*uv
            exact = transport.trace(coords[..., 0]/radial, (coords[..., 1]+phase)/azimuth)
            exact_pixels = crop.project(exact[..., :2])
            energy = np.maximum(exact[..., 2], 0) * area / len(uv)
            crop.deposit(fields['exact'], exact_pixels, energy)
            crop.deposit(fields['mixedExact'], exact_pixels[~full], energy[~full])
            if not np.any(full):
                continue
            nodes_full = samples[full]
            # The same nonnegative, linearly interpolated throughput weights both maps.
            shared_power = (nodes_full[..., 2] @ linear.T) * (area / len(uv))
            target = exact_pixels[full]
            crop.deposit(fields['exactShared'], target, np.where(exact[full, :, 2] >= 0, shared_power, 0))
            visible_energy = np.where(crop.inside(target), energy[full], 0)
            accepted_flux += visible_energy.sum()
            for idx, (name, basis) in enumerate((('linear', linear), ('quadratic', quad))):
                pixel = crop.project(basis @ nodes_full[..., :2])
                crop.deposit(fields[name], pixel, shared_power)
                use = visible_energy > 0
                error2[idx] += (visible_energy[use] * ((pixel[use]-target[use])**2).sum(axis=-1)).sum()
    stats.update(endpointFlux=float(accepted_flux), linearSSE=float(error2[0]), quadraticSSE=float(error2[1]))
    return stats


def field_metrics(fields, stats, crop):
    stats = dict(stats)
    stats['endpointRmsPixels'] = {k: float(np.sqrt(stats[k+'SSE'] / stats['endpointFlux']))
                                  for k in ('linear', 'quadratic')}
    stats['cropFluxFromNonFullFraction'] = float(fields['mixedExact'].sum() / fields['exact'].sum())
    stats['cropFlux'] = {k: float(f.sum()) for k, f in fields.items()}
    stats['relativeL2'] = {k: rel(f, fields['exact']) for k, f in fields.items() if k in ('point','linear','quadratic')}
    stats['peakOverExact'] = {k: float(f.max()/fields['exact'].max()) for k, f in fields.items() if k != 'mixedExact'}
    stats['exactPeakPixel'] = (np.asarray(np.unravel_index(fields['exact'].argmax(),crop.shape))[::-1] + crop.lo).tolist()
    return stats


def rel(a, b):
    return float(np.linalg.norm(a-b) / np.linalg.norm(b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', choices=['ideal','mesh'], required=True)
    parser.add_argument('--phase', type=float, default=0., help='Emitter lattice azimuth offset in coarse cells')
    parser.add_argument('--orders', nargs='+', type=int, default=[4, 8])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    orders = sorted(set(args.orders))
    if any(n < 2 or n % 2 for n in orders):
        parser.error('Use positive even orders to integrate all four linear children equally.')
    mi.set_variant('cuda_ad_rgb')
    check_interpolation()
    lens = Lens(read_json(INPUT), args.geometry)
    crop = Crop(read_json(CAMERA))
    grid = lens.nodes(args.phase)
    cells = lens.candidate_cells(args.phase)
    report = {'geometry': args.geometry, 'phase': args.phase, 'emitted': PHOTON_COUNT,
              'nodeShape': list(grid.shape[:2]), 'repeatedPoleDirections': 2*AZIMUTH - 1,
              'nodeHash': hashlib.sha256(grid.tobytes()).hexdigest(),
              'sceneHash': sha256(INPUT), 'cameraRecordHash': sha256(CAMERA),
              'coarseRectangles': RADIAL*AZIMUTH, 'rectanglesInConservativeBound': len(cells),
              'dimensions': list(DIMENSIONS), 'crop': [*crop.lo.tolist(), *(crop.lo+crop.size).tolist()],
              'fieldUnits': 'incident power per visible receiver pixel, double transmission only',
              'verifier': 'independent surface intersections at subtriangle centroids; outside estimator budget',
              'orders': {}}
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f'{args.geometry}-phase{args.phase:g}'
    saved = {}
    for n in orders:
        fields = {name: np.zeros(crop.shape) for name in METHODS}
        stats = integrate(lens, crop, grid, cells, args.phase, n, fields)
        result = field_metrics(fields, stats, crop)
        result['verifierRays'] = int(2*len(cells)*n**2)
        report['orders'][str(n)] = result
        saved.update({f'{name}{n}': im for name, im in fields.items()})
        print(stem, n, result['relativeL2'], result['endpointRmsPixels'], flush=True)
    finest = saved[f'exact{orders[-1]}']
    report['referenceChangeToFinest'] = {str(n): rel(saved[f'exact{n}'], finest) for n in orders[:-1]}
    np.savez_compressed(args.output / f'{stem}.npz', **saved)
    save_json(args.output / f'{stem}.json', report)


if __name__ == '__main__':
    main()
