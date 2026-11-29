"""Held-out noncoplanar receiver for the fixed-budget optical path study."""

import argparse

import numpy as np

from receiver_residual_transport import REGIONS, Transport, View, dr, mi, reference, rotation, save_views
from study_six_ray_beams import DIMENSIONS, OUTPUT, read_json, save_json
from study_six_ray_public import unit


DEST = OUTPUT / 'SSPM-Path-Allocation-20261128'
FOLD = 0.4  # y = -slope * abs(x), in the public floor's coordinates
CASES = ('mirror', 'slab', 'fold')


def make_scene(case):
    scene = Transport('slab' if case == 'fold' else case)
    if case != 'fold':
        return scene
    box = scene.floor.bbox()
    xs = (float(box.min.x), 0., float(box.max.x))
    zs = (float(box.min.z), float(box.max.z))
    vertices = np.array([(x, -FOLD * abs(x), z) for x in xs for z in zs], dtype='f4')
    faces = np.array([(0, 1, 2), (2, 1, 3), (2, 3, 4), (4, 3, 5)], dtype='u4')
    mesh = mi.Mesh('floor', len(vertices), len(faces))
    params = mi.traverse(mesh)
    params['vertex_positions'] = vertices.ravel()
    params['faces'] = faces.ravel()
    params.update()
    shapes = {s.id(): s for s in scene.scene.shapes()}
    shapes['floor'] = mesh
    scene.scene = mi.load_dict({'type': 'scene', **shapes}, optimize=False)
    objects = {s.id(): s for s in scene.scene.shapes()}
    scene.floor, scene.interfaces = objects['floor'], (objects['plane_2'], objects['plane_1'])
    scene.asset_id += '/two-facet-receiver-slope-0.4'
    scene.case = case
    return scene


def facet_matrix(matrix, slope):
    """Project a world point (x,slope*x,z) by the equivalent flat-chart matrix."""
    result = np.asarray(matrix, dtype='f8').copy()
    result[:, 0] += slope * result[:, 1]
    return result


class FoldView(View):
    def index(self, points):
        x, z = mi.Float64(points.x), mi.Float64(points.y)
        y = -FOLD * dr.abs(x)

        def coord(i):
            a, b, c, d = self.mat[i]
            return x * float(a) + y * float(b) + z * float(c) + float(d)

        w = coord(3)
        u = (1 + coord(0) / w) * (DIMENSIONS[0] / 2) - int(self.lo[0])
        v = (1 - coord(1) / w) * (DIMENSIONS[1] / 2) - int(self.lo[1])
        valid = (w > 0) & (u >= 0) & (v >= 0) & (u < int(self.size[0])) & (v < int(self.size[1]))
        return mi.UInt32(v) * int(self.size[0]) + mi.UInt32(u), valid


def heldout_views(scene):
    base = scene.matrix
    rows = [0, 1, 3]
    eye = np.linalg.solve(base[rows, :3], -base[rows, 3])
    forward = unit(base[3, :3])
    scale = -eye[1] / forward[1]
    views = []
    for frame in range(9):
        direction = rotation([0, 1, 0], -0.15 * min(frame, 4)) @ forward
        right = unit(np.cross(direction, scene.camera_up))
        up = np.cross(right, direction)
        shift = max(0, frame - 4) * scale * np.tan(np.deg2rad(0.15))
        origin = eye + shift * unit(right + forward)
        # Above both extended planes, every point on the roof is visible from its own side.
        assert origin[1] > FOLD * abs(origin[0])
        basis = np.array([right * np.linalg.norm(base[0, :3]), up * np.linalg.norm(base[1, :3]),
                          direction, direction])
        matrix = np.column_stack((basis, -basis @ origin)) if frame else base
        rect = REGIONS['slab'] if frame else (0, 0, *DIMENSIONS)
        views.append(FoldView(matrix, rect, scene.scene, scene.floor))
    return views


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixed-centers', action='store_true')
    args = parser.parse_args()
    mi.set_variant('cuda_ad_rgb')
    scene = make_scene('fold')
    views = heldout_views(scene)
    dest = DEST / 'fold'
    dest.mkdir(parents=True, exist_ok=True)
    if not args.fixed_centers:
        save_views(dest, views)
    reference(scene, views[:1] if args.fixed_centers else views, dest, 16, fixed_centers=args.fixed_centers)
    path = dest / ('conditional.json' if args.fixed_centers else 'reference.json')
    data = read_json(path)
    data['scope'] = 'Incident luminance from two transmissions onto the visible two-facet replacement receiver.'
    data['surface'] = 'y=-0.4*abs(x), original x/z bounds; physical intersections in the Mitsuba scene'
    save_json(path, data)
