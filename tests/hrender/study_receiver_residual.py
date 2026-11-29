"""Compare pixel residuals and one positive child subdivision at identical path budgets."""

import argparse
from pathlib import Path

import numpy as np

from receiver_residual_transport import RESULTS, Transport, arrays, deposit, dr, empty_fields, mi, save_views, views_for
from study_six_ray_beams import NODES, PHOTON_COUNT, bases, quadrature, save_json


GRIDS = {'full': (62, 162), '80': (55, 146), '50': (44, 114)}
SEEDS = (101, 307, 719, 1021)
PER_LIGHT = PHOTON_COUNT // 64
CHILDREN = np.array([(0, 3, 5), (1, 4, 3), (2, 5, 4), (3, 4, 5)])
CENTERS = NODES[CHILDREN].mean(axis=1)


def nodes_at(grid, tid, cols):
    cell = tid // 2
    side = mi.Int32(tid % 2)
    stride = 2*cols + 1
    origin = 2*((mi.Int32(cell // cols) + side)*stride + mi.Int32(cell % cols) + side)
    sign = 1 - 2*side
    return [dr.gather(mi.Vector3f, grid, mi.UInt32(origin + sign*(int(2*b)*stride + int(2*c))))
            for b, c in NODES]


def source_coords(tid, b, c, rows, cols):
    cell = tid // 2
    side = mi.Float(tid % 2)
    sign = 1 - 2*side
    return ((mi.Float(cell // cols) + side + sign*mi.Float(b))/rows,
            (mi.Float(cell % cols) + side + sign*mi.Float(c))/cols)


def weights(b, c):
    a = 1-b-c
    qa, qb, qc = a >= .5, b >= .5, c >= .5
    l = [dr.maximum(2*x-1, 0) for x in (a, b, c)]
    l.extend((dr.select(qa, 2*b, dr.select(qb, 2*a, dr.select(qc, 0, 1-2*c))),
              dr.select(qb, 2*c, dr.select(qc, 2*b, dr.select(qa, 0, 1-2*a))),
              dr.select(qc, 2*a, dr.select(qa, 2*c, dr.select(qb, 0, 1-2*b)))))
    q = [x*(2*x-1) for x in (a, b, c)] + [4*a*b, 4*b*c, 4*c*a]
    return l, q


def estimate(nodes, linear, quadratic):
    valid = [p.z >= 0 for p in nodes]
    complete = valid[0] & valid[1] & valid[2] & valid[3] & valid[4] & valid[5]
    child = True
    w, pos, moment, curve = 0, 0, 0, 0
    for p, live, l, q in zip(nodes, valid, linear, quadratic):
        xy = mi.Vector2d(p.x, p.y)
        lw = l*dr.maximum(p.z, 0)
        child = child & (live | (l <= 0))
        w = w + lw
        pos = pos + l*xy
        curve = curve + q*xy
        moment = moment + lw*xy
    xy = dr.select(complete, curve, dr.select(child, pos, moment/dr.select(w > 0, w, 1)))
    return mi.Vector3d(xy.x, xy.y, w)


def chart(scene, light, rows, cols):
    idx = dr.arange(mi.UInt32, (2*rows+1)*(2*cols+1))
    # Round the exact rational node coordinates only once, like the original CPU grid.
    u = mi.Float(mi.Float64(idx // (2*cols+1))/(2*rows))
    v = mi.Float(mi.Float64(idx % (2*cols+1))/(2*cols))
    points = scene.trace(*light, u, v)
    dr.eval(points)
    return points


def quadrature_table(order):
    uv = quadrature(order)
    linear, quad = bases(uv)
    ids = np.array([next(i for i, child in enumerate(CHILDREN) if np.all(row[child] > 0)) for row in linear])
    return ([mi.Float64(np.ascontiguousarray(a)) for a in (*linear.T, *quad.T)],
            [np.flatnonzero(ids == i).astype('u4') for i in range(4)], linear)


def integrate(grid, rows, cols, table, order, views, fields):
    nq = order**2
    count = 2*rows*cols*nq
    for start in range(0, count, 2**19):
        idx = dr.arange(mi.UInt32, min(2**19, count-start)) + dr.opaque(mi.UInt32, start)
        shape = [dr.gather(mi.Float64, value, idx % nq) for value in table]
        pred = estimate(nodes_at(grid, idx // nq, cols), shape[:6], shape[6:])
        dr.eval(pred)
        deposit(views, fields, pred, pred.z/(64*count))
        dr.eval(*fields)


def topology(grid, rows, cols):
    # One byte per node on the host; selection reads visibility only.
    n = (2*rows+1)*(2*cols+1)
    live = np.broadcast_to(np.asarray(grid.z), (n,)).reshape(2*rows+1, 2*cols+1) >= 0
    tid = np.arange(2*rows*cols)
    i, j = np.divmod(tid // 2, cols)
    side = tid % 2
    values = np.array([live[2*(i+side)+(1-2*side)*int(2*b), 2*(j+side)+(1-2*side)*int(2*c)]
                       for b, c in NODES]).T
    return values


def sample_residual(scene, light, grid, rows, cols, selection, count, seed, light_id, mode, views, fields, mask):
    rng = np.random.default_rng([seed, light_id])
    total = 2*rows*cols
    choose = rng.random(count)
    tid = rng.integers(total, size=count)
    factor = np.full(count, 1/(64*count))
    if mode == 'mixed' and selection.any():
        mixed = np.flatnonzero(selection)
        pick = choose < .5
        tid[pick] = mixed[rng.integers(len(mixed), size=int(pick.sum()))]
        factor /= .5 + .5*total*selection[tid]/len(mixed)
    tid = mi.UInt32(tid.astype('u4'))
    b, c = rng.random((2, count))
    flip = b+c > 1
    b, c = (mi.Float64(np.where(flip, 1-x, x)) for x in (b, c))
    u, v = source_coords(tid, b, c, rows, cols)
    truth = scene.trace(*light, u, v)
    pred = estimate(nodes_at(grid, tid, cols), *weights(b, c))
    dr.eval(truth, pred)
    ray_weight = mi.Float64(factor)
    plus, minus = dr.maximum(truth.z, 0)*ray_weight, pred.z*ray_weight
    deposit(views, fields, truth, plus)
    deposit(views, fields, pred, -minus)
    dr.eval(*fields)
    if seed != SEEDS[0]:
        return None
    a, aok = views[0].index(truth)
    b, bok = views[0].index(pred)
    plus = dr.select(aok & dr.gather(mi.Bool, mask, a, aok), plus, 0)
    minus = dr.select(bok & dr.gather(mi.Bool, mask, b, bok), minus, 0)
    # Exact per-sample cancellation, before any sum from other rays/pixels.
    common = dr.select(a == b, dr.minimum(plus, minus), 0)
    square_terms = [dr.square(plus), dr.square(minus)]
    width = int(views[0].size[0])
    for size in (1, 4, 16):
        same = ((a % width)//size == (b % width)//size) & ((a//width)//size == (b//width)//size)
        square_terms.append(dr.select(same, plus*minus, 0))
    return np.array([float(dr.sum(v)[0]) for v in (plus, minus, common, *square_terms)])


def refine(scene, light, grid, rows, cols, values, count, light_id, table, child_q, host_linear, views, fields,
           prioritize=True, tie_seed=4099):
    # Spend exactly one ray on each selected centroid. Prioritize mixed children, then mixed parents.
    rng = np.random.default_rng([tie_seed, light_id])
    hit = values[:, CHILDREN].sum(axis=2)
    mixed_child = (hit > 0) & (hit < 3)
    mixed_parent = values.any(axis=1) & ~values.all(axis=1)
    rank = rng.random(hit.shape)
    if prioritize:
        rank += 2*mixed_child + mixed_parent[:, None]
    picked = np.argsort(-rank.ravel())[:count]
    nq = len(host_linear)
    total = 2*rows*cols
    for child, corners in enumerate(CHILDREN):
        tid = (picked[picked % 4 == child] // 4).astype('u4')
        if not len(tid):
            continue
        b, c = CENTERS[child]
        centers = scene.trace(*light, *source_coords(mi.UInt32(tid), float(b), float(c), rows, cols))
        dr.eval(centers)
        qs = child_q[child]
        target = mi.UInt32(tid)
        qs_device = mi.UInt32(qs)
        # The three resulting triangles form a positive partition. Their common hat is zero on the child boundary.
        hats = mi.Float64(3*host_linear[qs][:, corners].min(axis=1))
        center_l, center_q = bases(CENTERS[child:child+1])
        for start in range(0, len(tid)*len(qs), 2**18):
            idx = dr.arange(mi.UInt32, min(2**18, len(tid)*len(qs)-start))+start
            parent = dr.gather(mi.UInt32, target, idx // len(qs))
            mid = dr.gather(mi.Vector3f, centers, idx // len(qs))
            qidx = dr.gather(mi.UInt32, qs_device, idx % len(qs))
            h = dr.gather(mi.Float64, hats, idx % len(qs))
            ns = nodes_at(grid, parent, cols)
            shape = [dr.gather(mi.Float64, a, qidx) for a in table]
            old = estimate(ns, shape[:6], shape[6:])
            center = estimate(ns, center_l[0].tolist(), center_q[0].tolist())
            w = h*dr.maximum(mid.z, 0)
            xy = w*mi.Vector2d(mid.x, mid.y)
            complete = mid.z >= 0
            for k in corners:
                complete &= ns[k].z >= 0
                part = dr.maximum(shape[k]-h/3, 0)*dr.maximum(ns[k].z, 0)
                w += part
                xy += part*mi.Vector2d(ns[k].x, ns[k].y)
            # On a smooth, fully supported child preserve the previous map at its boundary.
            smooth = mi.Vector2d(old.x, old.y)+h*(mi.Vector2d(mid.x, mid.y)-mi.Vector2d(center.x, center.y))
            xy = dr.select(complete, smooth, xy/dr.select(w > 0, w, 1))
            new = mi.Vector3d(xy.x, xy.y, w)
            dr.eval(old, new)
            deposit(views, fields, old, -old.z/(64*total*nq))
            deposit(views, fields, new, new.z/(64*total*nq))
            dr.eval(*fields)
    return [int(mixed_child.ravel()[picked].sum()), int(np.broadcast_to(mixed_parent[:, None], hit.shape).ravel()[picked].sum())]


def save_field(destination, name, views, fields):
    np.savez_compressed(destination/(name+'.npz'),
                        **{f'v{i}':a.astype('f4') for i, a in enumerate(arrays(views, fields))})


def run(scene, views, destination, grid_name, order, seeds):
    dims = GRIDS[grid_name]
    node_count = (2*dims[0]+1)*(2*dims[1]+1)
    interior_count = PER_LIGHT-node_count
    assert 64*(node_count+interior_count) == PHOTON_COUNT and 0 <= interior_count <= 8*np.prod(dims)
    fields = {'base': empty_fields(views)}
    if interior_count:
        fields['refine'] = empty_fields(views)
        fields.update({f'{mode}-{s}':empty_fields(views) for mode in ('uniform', 'mixed') for s in seeds})
    mask = mi.Bool(views[0].mask.ravel().copy())
    overlap = {k:np.zeros(8) for k in ('uniform', 'mixed')}
    selected = np.zeros(2, dtype=int)
    nodes_per_class = np.zeros(3, dtype=int)
    table, child_q, host_linear = quadrature_table(order)
    for i in range(64):
        li, lj = divmod(i, 8)
        light = tuple(mi.Float64(np.array([(k+.5)/8])) for k in (li, lj))
        rows, cols = dims if (li+lj) % 2 == 0 else dims[::-1]
        grid = chart(scene, light, rows, cols)
        integrate(grid, rows, cols, table, order, views, fields['base'])
        present = topology(grid, rows, cols)
        mixed = present.any(axis=1) & ~present.all(axis=1)
        nodes_per_class += [np.sum(~present.any(axis=1)), np.sum(mixed), np.sum(present.all(axis=1))]
        if interior_count:
            selected += refine(scene, light, grid, rows, cols, present, interior_count, i,
                               table, child_q, host_linear, views, fields['refine'])
            for mode in ('uniform', 'mixed'):
                for s in seeds:
                    contribution = sample_residual(scene, light, grid, rows, cols, mixed, interior_count, s, i,
                                                   mode, views, fields[f'{mode}-{s}'], mask)
                    if contribution is not None:
                        overlap[mode] += contribution
        if (i+1) % 8 == 0:
            print(f'{scene.case} {grid_name}: {i+1}/64', flush=True)
    for name, field in fields.items():
        save_field(destination, grid_name+'-'+name, views, field)
    save_json(destination/(grid_name+'.json'), {'nodeRays':node_count*64, 'interiorRays':interior_count*64,
              'quadraturePerTriangle':order**2, 'emitterPositions':64, 'residualSeeds':list(seeds),
              'mixedProposal':'0.5 uniform + 0.5 uniform over mixed parents; uniform if none',
              'refinedChildren':interior_count*64, 'mixedChildrenAndParentsSelected':selected.tolist(),
              'parentsEmptyMixedFull':nodes_per_class.tolist(),
              'overlapSeed':SEEDS[0], 'fluxTruePredAndMatched':{k:v[:3].tolist() for k, v in overlap.items()},
              'trueSqPredSqCross1px4px16px':{k:v[3:].tolist() for k, v in overlap.items()}})


def direct(scene, views, destination, seeds):
    for seed in seeds:
        fields = empty_fields(views)
        for i in range(64):
            rng = np.random.default_rng([seed, i, 71])
            a, b = divmod(i, 8)
            # Stratified exact photons; same 64 light positions and 40,625 true rays per light.
            nx, ny = (125, 325) if (a+b) % 2 == 0 else (325, 125)
            x, y = np.indices((nx, ny))
            u = mi.Float(((x+rng.random(x.shape))/nx).ravel().astype('f4'))
            v = mi.Float(((y+rng.random(y.shape))/ny).ravel().astype('f4'))
            points = scene.trace((a+.5)/8, (b+.5)/8, u, v)
            deposit(views, fields, points, dr.maximum(points.z, 0)/PHOTON_COUNT)
            dr.eval(*fields)
        save_field(destination, f'direct-{seed}', views, fields)


def audit_support(scene, light, grid, rows, cols, present, i, view, mask):
    # Independent offline audit. None of these samples enter a candidate or select children.
    rng = np.random.default_rng([176239, i])
    ids = rng.integers(2*rows*cols, size=PER_LIGHT, dtype='u4')
    uv = rng.random((2,PER_LIGHT))
    b,c = (mi.Float64(a.copy()) for a in np.where(uv.sum(axis=0)>1, 1-uv, uv))
    tid = mi.UInt32(ids)
    true = scene.trace(*light, *source_coords(tid,b,c,rows,cols))
    pred = estimate(nodes_at(grid,tid,cols), *weights(b,c))
    dr.eval(true,pred)
    a,va = view.index(true)
    b,vb = view.index(pred)
    plus = dr.select(va & dr.gather(mi.Bool,mask,a,va), dr.maximum(true.z,0), 0)
    minus = dr.select(vb & dr.gather(mi.Bool,mask,b,vb), pred.z, 0)
    squared = dr.select(a==b,dr.square(plus-minus),dr.square(plus)+dr.square(minus))
    hits = present[ids].sum(axis=1)
    group = np.where(hits==0,0,np.where(hits==6,2,1))
    return np.array([np.bincount(group,weights=w,minlength=3) for w in
                     (None,np.asarray(plus>0),np.asarray(plus),np.asarray(squared))]).T


def integration_check(scene, views, destination, grid_name, order, movement=False):
    dims = GRIDS[grid_name]
    extra = PER_LIGHT-(2*dims[0]+1)*(2*dims[1]+1)
    table, child_q, host_linear = quadrature_table(order)
    fields = empty_fields(views)
    policies = [('',True,4099),('-uniform-children',False,4099),('-second-tie',True,19739)] if extra else []
    if movement:
        policies = policies[:1]
    deltas = {suffix:empty_fields(views) for suffix,_,_ in policies}
    audit = np.zeros((3,4))
    mask = mi.Bool(views[0].mask.ravel().copy())
    for i in range(64):
        a, b = divmod(i, 8)
        light = tuple(dr.opaque(mi.Float64, (k+.5)/8) for k in (a,b))
        rows, cols = dims if (a+b)%2 == 0 else dims[::-1]
        grid = chart(scene, light, rows, cols)
        integrate(grid, rows, cols, table, order, views, fields)
        if extra or not movement:
            values = topology(grid, rows, cols)
        if not movement:
            audit += audit_support(scene, light, grid, rows, cols, values, i, views[0], mask)
        if extra:
            for suffix,priority,seed in policies:
                refine(scene, light, grid, rows, cols, values, extra, i, table, child_q, host_linear, views,
                       deltas[suffix], prioritize=priority, tie_seed=seed)
    prefix = ('motion' if movement else 'order')+f'{order}-{grid_name}'
    if not policies:
        save_field(destination, prefix, views, fields)
    for suffix,_,_ in policies:
        save_field(destination, prefix+suffix, views, [a+b for a,b in zip(fields,deltas[suffix])])
    if not movement:
        assert audit[:,0].sum()==PHOTON_COUNT
        save_json(destination/(prefix+'-support.json'),{'offlineAuditPaths':PHOTON_COUNT, 'seed':176239,
                  'columns':['tested','trueVisibleHits','trueVisibleWeight','pairedPixelSquaredDifference'],
                  'emptyMixedFull':audit.tolist()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('mirror', 'slab'), required=True)
    parser.add_argument('--grids', nargs='+', choices=(*GRIDS, 'direct'), default=[*GRIDS, 'direct'])
    parser.add_argument('--order', type=int, default=16)
    check = parser.add_mutually_exclusive_group()
    check.add_argument('--static-integration-check',action='store_true',help='Static quadrature and support diagnostics.')
    check.add_argument('--motion-integration-check',action='store_true',help='Repeat the positive methods over camera motion.')
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--output', type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.order < 2 or args.order % 2:
        parser.error('Use an even integration order so the four child triangles have equal representation.')
    mi.set_variant('cuda_ad_rgb')
    scene = Transport(args.case)
    views = views_for(scene)
    destination = args.output/args.case
    destination.mkdir(parents=True, exist_ok=True)
    if not (args.static_integration_check or args.motion_integration_check):
        save_views(destination, views)
    for name in args.grids:
        if args.static_integration_check or args.motion_integration_check:
            if name != 'direct':
                integration_check(scene, views if args.motion_integration_check else views[:1],
                                  destination, name, args.order, movement=args.motion_integration_check)
        elif name == 'direct':
            direct(scene, views, destination, args.seeds)
        else:
            run(scene, views, destination, name, args.order, args.seeds)
