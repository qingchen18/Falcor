"""Test first-interface parallax as an explanation for ranking transfer. All extra rays are offline."""

import argparse

import numpy as np

from curved_glass_transport import CONDITIONS, DEST, Glass, dr, mi, prepare_assets
from study_path_allocation import (
    GRIDS, I, LIGHTS, TIE_SEED, Reconstruction, cp, emitter_distances, grid_trace, interior_trace, launch,
    read_json, save_json,
)


class FirstHit:
    def __init__(self, scene):
        self.source = scene
        self.blocker = next((s for s in scene.scene.shapes() if s.id() == 'occluder'), None)

    def trace(self, lu, lv, u, v):
        scene = self.source
        ray, _ = scene.launch(lu, lv, u, v)
        si = scene.scene.ray_intersect(ray)
        depth = dr.dot(si.p - ray.o, scene.axis)
        result = dr.select(si.is_valid() & (si.shape == scene.glass), depth, 0.)
        if self.blocker is not None:
            result = dr.select(si.is_valid() & (si.shape == self.blocker), -depth, result)
        return mi.Vector3f(u, v, result)


def child_at(u, v, rows, cols):
    """Inverse of the oriented four-child subdivision used by interior_trace."""
    row = cp.clip(cp.floor(u * rows).astype('i4'), 0, rows - 1)
    col = cp.clip(cp.floor(v * cols).astype('i4'), 0, cols - 1)
    b, c = u * rows - row, v * cols - col
    flipped = b + c > 1
    b, c = cp.where(flipped, 1 - b, b), cp.where(flipped, 1 - c, c)
    child = cp.where(b + c <= .5, 0, cp.where(b >= .5, 1, cp.where(c >= .5, 2, 3))).astype('i4')
    return ((row * cols + col) * 2 + flipped) * 4 + child


def reference_losses(study, dims, indices):
    count = len(indices)
    uv = cp.random.RandomState(73191).random_sample((count, 2), dtype=cp.float32)
    uv = cp.ascontiguousarray(cp.where(uv.sum(axis=1)[:, None] > 1., 1 - uv, uv))
    actual = interior_trace(study.scene, dims, indices, uv)
    nodes = grid_trace(study.scene, dims)
    keys = study.rank_cells(nodes, dims, 'oracle', study.oracle_input()).reshape(LIGHTS, -1)
    unrefined = study.build(nodes, study.empty, dims, False)
    with np.load(study.reference_path / 'masks.npz') as masks:
        visible = cp.asarray(masks['v0'], dtype='u1')
    probe = cp.empty((count, 4), 'f4')
    launch(study.probe, count, (nodes, unrefined, actual, uv, study.matrices[0], visible,
                                *map(I, dims), I(count), I(1), probe))
    return keys, cp.ascontiguousarray(probe[:, 0].reshape(LIGHTS, -1))


def check_projection(scene, lamps, donor_shift):
    rng = np.random.default_rng(5723)
    donor, target = rng.integers(0, LIGHTS, size=(2, 256))
    chart_uv = rng.random((256, 2))
    distance = scene.configuration['nominalDistance']
    depth = rng.uniform(.45, 1.2, 256) * distance
    start = scene.light_quad[0] + lamps[target]
    end = scene.chart_np[0] + chart_uv @ np.array(scene.chart_np[1:])
    point = start + (end - start) * (depth / distance)[:, None]
    new_start = scene.light_quad[0] + lamps[donor]
    ray = point - new_start
    normal = np.array(scene.configuration['axis'])
    hit = new_start + ray * (distance / (ray @ normal))[:, None]
    truth = np.column_stack([(hit - scene.chart_np[0]) @ edge / (edge @ edge) for edge in scene.chart_np[1:]])
    predicted = chart_uv + (1 - distance / depth)[:, None] * donor_shift[donor, target]
    np.testing.assert_allclose(predicted, truth, atol=1e-12, rtol=0)


def diagnose(case):
    dest = DEST / case
    scene = Glass(case)
    study = Reconstruction(case, 64, TIE_SEED, scene=scene, reference_path=dest)
    dims = GRIDS['80']
    area = 8 * dims[0] * dims[1]
    quota = 8102
    all_ids = cp.arange(LIGHTS * area, dtype='u4')
    keys, loss = reference_losses(study, dims, all_ids)
    coordinates = interior_trace(FirstHit(scene), dims, all_ids).reshape(LIGHTS, area, 3)
    depth = coordinates[:, :, 2]
    statistics = dict(glass=int((depth > 0).sum()), blocker=int((depth < 0).sum()), other=int((depth == 0).sum()))
    assert sum(statistics.values()) == LIGHTS * area
    if case.endswith('-blocked') != (statistics['blocker'] > 0):
        raise ValueError((case, statistics))
    distance = scene.configuration['nominalDistance']
    factor = cp.where(depth != 0, 1 - distance / cp.maximum(cp.abs(depth), 1e-8), 0)
    # Moving the source parallel to the chart moves the ray's chart intersection by (1 - d/z) delta.
    a, b = np.divmod(np.arange(LIGHTS), 8)
    _, du, dv = scene.light_quad
    lamps = ((a[:, None] + .5) * du + (b[:, None] + .5) * dv) / 8
    offset = lamps[:, None] - lamps[None, :]  # donor minus target
    _, axis_u, axis_v = scene.chart_np
    donor_shift = np.stack((offset @ axis_u / (axis_u @ axis_u),
                            offset @ axis_v / (axis_v @ axis_v)), axis=-1)
    check_projection(scene, lamps, donor_shift)
    shift = cp.asarray(donor_shift, dtype='f4')
    dist = emitter_distances(scene.light_quad)
    compatible = (a[:, None] + b[:, None] - a - b) % 2 == 0
    bits = (keys >> np.uint64(32)).astype('u4')
    ties = keys & np.uint64(0xffffffff)
    top = cp.argsort(keys, axis=1)[:, -quota:]
    index = cp.arange(area, dtype='i4')
    raw, aligned = (np.zeros((LIGHTS, LIGHTS), 'f8') for _ in range(2))
    for target in range(LIGHTS):
        rows, cols = dims if (a[target] + b[target]) % 2 == 0 else dims[::-1]
        cu, cv = coordinates[target, :, 0], coordinates[target, :, 1]
        cp.testing.assert_array_equal(child_at(cu, cv, rows, cols), index)
        donors = np.flatnonzero(compatible[:, target] & (dist[:, target] > 0))
        source = cp.asarray(donors)
        u = cu + factor[target] * shift[source, target, 0, None]
        v = cv + factor[target] * shift[source, target, 1, None]
        valid = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        cell = child_at(u, v, rows, cols)
        rank = cp.where(valid, bits[source[:, None], cell], np.uint32(0))
        warped_keys = (rank.astype('u8') << np.uint64(32)) | ties[source]
        chosen = cp.argsort(warped_keys, axis=1)[:, -quota:]
        raw[donors, target] = loss[target, top[source]].sum(axis=1, dtype='f8').get()
        aligned[donors, target] = loss[target, chosen].sum(axis=1, dtype='f8').get()
    total = loss.sum(axis=1, dtype='f8').get()
    original = read_json(dest / 'audit.json')['allPairsTransfer']['bins']
    bins = []
    for previous in original:
        lo, hi = previous['lower'], previous['upper']
        donors, targets = np.nonzero(compatible & (dist > lo) & (dist <= hi))
        mass = total[targets].sum()
        before = raw[donors, targets].sum() / mass
        after = aligned[donors, targets].sum() / mass
        np.testing.assert_allclose(before, previous['independentInteriorLossCapture'], rtol=2e-6)
        assert len(donors) == previous['orderedPairs']
        bins.append(dict(lower=lo, upper=hi, orderedPairs=len(donors), raw=float(before), aligned=float(after)))
    assert [b['orderedPairs'] for b in bins] == [532, 932, 492, 28]
    save_json(dest / 'parallax.json', dict(bins=bins, firstHits=statistics, quota=quota, perLight=area,
              centerFirstHitExtraRays=len(all_ids), independentInteriorRays=len(all_ids),
              scope='Exact first hit at target; nearest child at donor. A miss keeps its unshifted coordinates.'))
    print(case, 'far-pair error coverage before/after first-hit parallax', bins[-1], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CONDITIONS, nargs='+', default=CONDITIONS)
    args = parser.parse_args()
    prepare_assets()
    mi.set_variant('cuda_ad_rgb')
    for name in args.case:
        diagnose(name)
