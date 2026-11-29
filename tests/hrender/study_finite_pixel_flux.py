"""Finite film-pixel flux on two pinned public caustic paths, without lighting history."""

import argparse
from copy import copy
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from receiver_residual_transport import RESULTS, Transport, dr, mi
from study_receiver_residual import CHILDREN
from study_six_ray_beams import DIMENSIONS, OUTPUT, PHOTON_COUNT, ROOT, bases, quadrature, read_json, save_json


LOCAL_CUDA = ROOT/'build/sspm-quality/pixel-flux-deps'
if LOCAL_CUDA.is_dir():
    sys.path.insert(0, str(LOCAL_CUDA))
os.environ.setdefault('CUPY_CACHE_DIR', str(LOCAL_CUDA/'cuda-cache'))
import cupy as cp


STUDY = OUTPUT/'SSPM-Finite-Pixel-Flux-20261128'
PARENTS_PER_LIGHT = 2*62*162
STAT_NAMES = ('visiblePatches', 'rows', 'explicitPixelTests', 'interiorPixels', 'interiorRuns', 'limitedChildren')


def compile_module(double):
    source = '\n'.join(Path(__file__).with_name(name).read_text(encoding='utf-8')
                       for name in ('finite_pixel_flux.cu', 'finite_pixel_lines.cu'))
    options = ('--std=c++14',) + (('-DUSE_DOUBLE',) if double else ())
    return cp.RawModule(code=source, options=options)


def trace_nodes(scene):
    # An opaque fresh identity forces a new optical trace even on a stationary benchmark frame.
    idx = dr.arange(mi.UInt32, PHOTON_COUNT) + dr.opaque(mi.UInt32, 0)
    light, local = idx//40625, idx%40625
    i, j = light//8, light%8
    odd = (i+j)%2 != 0
    rows, cols = dr.select(odd, 162, 62), dr.select(odd, 62, 162)
    stride = 2*cols + 1
    u = mi.Float(mi.Float64(local//stride)/(2*rows))
    v = mi.Float(mi.Float64(local%stride)/(2*cols))
    pts = scene.trace((mi.Float64(i)+.5)/8, (mi.Float64(j)+.5)/8, u, v)
    dr.eval(pts)
    dr.sync_thread()
    return tuple(cp.from_dlpack(a) for a in (pts.x, pts.y, pts.z))


def camera(record, origin=(0, 0)):
    width, height = DIMENSIONS
    rows = np.asarray(record['matrix'])[[0, 1, 3]][:, [0, 2, 3]]
    return np.array([width/2*rows[0] + (width/2-origin[0])*rows[2],
                    -height/2*rows[1] + (height/2-origin[1])*rows[2], rows[2]])


def quadrature_samples(order, dtype):
    weights = bases(quadrature(order))[0]
    table = np.empty((len(weights), 3), dtype=dtype)
    assigned = np.zeros(len(weights), dtype=int)
    for i, corners in enumerate(CHILDREN):
        covered = (weights[:, corners] > 0).all(axis=1)
        assigned += covered
        table[covered] = np.column_stack((np.full(sum(covered), i), weights[covered][:, corners[1:]]))
    assert (assigned == 1).all()
    return cp.asarray(table)


def source_lines(order):
    """Equal-weight edges on inset triangles reproduce all source moments through degree two."""
    n = order//2
    triangles = []
    for i in range(n):
        for j in range(n-i):
            triangles.append([(i,j), (i+1,j), (i,j+1)])
            if i+j+1<n:
                triangles.append([(i+1,j+1), (i,j+1), (i+1,j)])
    triangles = np.asarray(triangles, dtype='f8')/n
    centers = triangles.mean(axis=1, keepdims=True)
    inner = centers+(triangles-centers)/np.sqrt(2)
    return np.concatenate((inner,np.roll(inner,-1,axis=1)),axis=2).reshape(-1,4)


def transverse_bins(order):
    lo = np.arange(order, dtype='f8')/order
    hi = lo+1/order
    masses = hi*hi-lo*lo
    centers = (2/3)*(lo*lo+lo*hi+hi*hi)/(lo+hi)
    np.testing.assert_allclose([masses.sum(), masses@centers], [1.,2/3], atol=1e-14)
    return np.column_stack((centers,masses))


def launch(fn, n, args):
    fn(((int(n)+127)//128,), (128,), args)


def elapsed(start, end):
    return float(cp.cuda.get_elapsed_time(start, end))


class FluxRenderer:
    def __init__(self, cfg, size=DIMENSIONS):
        self.cfg = cfg
        self.width, self.height = map(int, size)
        self.dtype = np.float64 if cfg.double else np.float32
        m = compile_module(cfg.double)
        ranges = cfg.method == 'range'
        self.ranges = ranges
        self.line = cfg.method.startswith('line')
        self.slice = cfg.method.startswith('slice')
        self.sample = cfg.method.startswith(('q','tent'))
        self.project = m.get_function('projectNodes')
        if self.slice:
            self.kernel = m.get_function('sliceFlux')
            self.table = cp.asarray(transverse_bins(int(cfg.method[5:])), dtype=self.dtype)
        elif self.line:
            self.kernel = m.get_function('lineFlux')
            self.table = cp.asarray(source_lines(int(cfg.method[4:])), dtype=self.dtype)
        elif self.sample:
            self.kernel = m.get_function('tentSampled' if cfg.method.startswith('tent') else 'sampled')
            order = int(cfg.method.removeprefix('tent').removeprefix('q'))
            self.table = quadrature_samples(order, self.dtype)
        else:
            self.kernel = m.get_function('rowRanges' if ranges else 'clipPixels')
        self.diag = m.get_function('sliceStats' if self.slice else
                                   ('lineStats' if self.line else ('rowStats' if ranges else 'clipStats')))
        self.resolve = m.get_function('resolve')
        self.nodes = cp.empty((PHOTON_COUNT, 4), self.dtype)
        self.image = cp.empty((self.height, self.width), np.float64)
        self.delta = cp.empty((3, self.height, self.width) if ranges else (1,), np.float64)
        self.counters = cp.zeros(6, np.uint64)

    def render(self, points, matrix, stats=False):
        cfg = self.cfg
        width, height = np.int32(self.width), np.int32(self.height)
        lanes = np.int32(cfg.lanes)
        m = cp.asarray(matrix, dtype=self.dtype)
        inv = cp.asarray(np.linalg.inv(matrix), dtype=self.dtype)
        stamps = [cp.cuda.Event() for _ in range(4)]
        stamps[0].record()
        self.image.fill(0)
        self.delta.fill(0)
        self.counters.fill(0)
        launch(self.project, PHOTON_COUNT, (*points, m, self.nodes, np.int32(PHOTON_COUNT)))
        stamps[1].record()
        end = cfg.lights*PARENTS_PER_LIGHT
        for start in range(0, end, cfg.batch):
            count = min(cfg.batch, end-start)
            if self.slice:
                n = len(self.table)
                launch(self.diag if stats else self.kernel, 4*n*count,
                       (self.nodes, inv, self.table, np.int32(n), np.int32(start), np.int32(count),
                        self.dtype(cfg.tolerance), np.int32(cfg.subdiv), width, height, self.image, self.counters))
            elif self.line:
                n = len(self.table)
                launch(self.diag if stats else self.kernel, 4*n*count,
                       (self.nodes, self.table, np.int32(n), np.int32(start), np.int32(count),
                        width, height, self.image, self.counters))
            elif self.sample:
                n = len(self.table)
                launch(self.kernel, n*count, (self.nodes, self.table, np.int32(n), np.int32(start),
                                             np.int32(count), width, height, self.image))
            else:
                args = (self.nodes, inv, width, height, np.int32(4*start), np.int32(4*count), lanes,
                        self.dtype(cfg.tolerance), np.int32(cfg.subdiv), self.image, self.delta, self.counters)
                launch(self.diag if stats else self.kernel, 4*count*cfg.lanes, args)
        stamps[2].record()
        if self.ranges:
            scan = cp.cumsum(self.delta, axis=2)
            launch(self.resolve, self.image.size, (scan, self.image, inv, width, height))
        stamps[3].record()
        stamps[-1].synchronize()
        return {k: elapsed(a, b) for k, a, b in zip(('clearProject', 'integrate', 'resolve'), stamps, stamps[1:])}


def run(cfg):
    mi.set_variant('cuda_ad_rgb')
    scene = Transport(cfg.case)
    inputs = RESULTS/cfg.case
    records = read_json(inputs/'views.json')
    renderer = FluxRenderer(cfg)
    # Compile and warm up optical tracing and the exact same film kernel before timing.
    points = trace_nodes(scene)
    renderer.render(points, camera(records[0]))
    metadata = {'case': cfg.case, 'asset': scene.asset_id, 'settings': vars(cfg), 'dimensions': DIMENSIONS,
                'candidateRays': PHOTON_COUNT, 'reconstructedLights': cfg.lights,
                'gpu': cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                'transport': 'Mitsuba 3 cuda_ad_rgb, fresh full node trace; CUDA film passes, GPU timestamps',
                'scope': 'Visible diffuse floor incident luminance on the selected specular chain. Mask applied on export.',
                'fullFilmEveryFrame': True, 'frames': []}
    frames = []
    name = cfg.method + ('' if renderer.sample or renderer.line else f'-n{cfg.subdiv}-t{cfg.tolerance:g}')
    tag = name + ('-fp64' if cfg.double else '')
    destination = STUDY/cfg.case
    destination.mkdir(parents=True, exist_ok=True)
    with np.load(inputs/'masks.npz') as mask_file:
        for index in range(cfg.views):
            timings = []
            for _ in range(cfg.repeats if index == 0 else 1):
                cp.cuda.get_current_stream().synchronize()
                t0 = perf_counter()
                points = trace_nodes(scene)
                trace_ms = 1000*(perf_counter()-t0)
                costs = renderer.render(points, camera(records[index]))
                timings.append(dict(traceWall=trace_ms, **costs, endToEndWall=1000*(perf_counter()-t0)))
            row = dict(view=index, ms=timings)
            if index == 0 and cfg.stats and not renderer.sample:
                renderer.render(points, camera(records[index]), stats=True)
                names = ('segmentsOnFilm','pixelIntegrals') if renderer.line or renderer.slice else STAT_NAMES
                row['counts'] = dict(zip(names, map(int, renderer.counters.get())))
            r = records[index]
            x,y = r['lo']
            w,h = r['size']
            field = renderer.image[y:y+h, x:x+w].get()
            if not np.isfinite(field).all():
                raise ValueError(f'Nonfinite flux in view {index}')
            field *= mask_file[f'v{index}']
            frames.append(field.astype('f4'))
            row['visibleFlux'] = float(field.sum())
            metadata['frames'].append(row)
            print(f'{cfg.case} {tag} view {index} | {timings[-1]} | {row.get("counts", {})} | {field.sum():.8g}', flush=True)
    if cfg.lights == 64:
        # Keep short benchmarking runs apart from nine-view scientific recordings.
        stem = tag if cfg.views == 9 else f'{tag}-v{cfg.views}'
        np.savez_compressed(destination/f'{stem}.npz', **{f'v{i}': f for i, f in enumerate(frames)})
        save_json(destination/f'{stem}.json', metadata)


def benchmark(cfg):
    """Alternate algorithms within one warm device context, counting every optical trace."""
    mi.set_variant('cuda_ad_rgb')
    scene = Transport(cfg.case)
    m = camera(read_json(RESULTS/cfg.case/'views.json')[0])
    methods = ('q8','q16','q32','tent8','tent16','line2','line4','line8','slice2','slice4','slice8','slice16')
    results = {name:[] for name in methods}
    renders = {}
    for name in methods:
        variant = copy(cfg)
        variant.method = name
        variant.subdiv = 8
        renderer = FluxRenderer(variant)
        if renders:  # All evaluations are serial. The large scratch arrays can be shared.
            other = next(iter(renders.values()))
            renderer.nodes, renderer.image = other.nodes, other.image
        renders[name] = renderer
    for _ in range(3):
        for r in renders.values():
            r.render(trace_nodes(scene), m)
    rng = np.random.default_rng(128171)
    for _ in range(cfg.repeats):
        for name in rng.permutation(methods):
            t0 = perf_counter()
            points = trace_nodes(scene)
            trace_ms = 1000*(perf_counter()-t0)
            t = renders[name].render(points,m)
            results[name].append(dict(traceWall=trace_ms,**t,endToEndWall=1000*(perf_counter()-t0)))
    # Verify the JIT actually dispatched the 2.6-million-lane optical kernel.
    # Kernel history is enabled for this separate audit frame only.
    with dr.scoped_set_flag(dr.JitFlag.KernelHistory,True):
        trace_nodes(scene)
    history = [{'type':str(h['type']), 'lanes':int(h.get('size',0)), 'usesOptiX':bool(h.get('uses_optix',False)),
                'gpuMs':float(h['execution_time'])} for h in dr.kernel_history()]
    if not any(h['usesOptiX'] and h['lanes']==PHOTON_COUNT for h in history):
        raise RuntimeError(f'Optical kernel capture failed: {history}')
    dest = STUDY/cfg.case
    dest.mkdir(parents=True, exist_ok=True)
    save_json(dest/'paired-timing.json',{'gpu':cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
              'dimensions':DIMENSIONS,'candidateRays':PHOTON_COUNT,'warmupCycles':3,'orderSeed':128171,
              'traceAudit':history,'samples':results})
    print(cfg.case, 'interleaved benchmark', {k:round(np.median([v['integrate'] for v in rec]),2)
                                              for k,rec in results.items()}, flush=True)


def export_native(case):
    mi.set_variant('cuda_ad_rgb')
    points = trace_nodes(Transport(case))
    nodes = np.column_stack([*(p.get() for p in points),np.ones(PHOTON_COUNT,dtype='f4')])
    dest = STUDY/case
    dest.mkdir(parents=True,exist_ok=True)
    payload = {'nodes':nodes,'slice8':transverse_bins(8).astype('f4')}
    for order in (16,32):
        payload[f'q{order}'] = quadrature_samples(order,np.float32).get()
    np.savez(dest/'native-input.tmp.npz', **payload)
    (dest/'native-input.tmp.npz').replace(dest/'native-input.npz')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('mirror', 'slab'), required=True)
    parser.add_argument('--method', choices=('benchmark','export','clip','range','q4','q8','q16','q32','q64','q128',
                                            'tent4','tent8','tent16','line2','line4','line8',
                                            'slice2','slice4','slice8','slice16'), required=True)
    parser.add_argument('--tolerance', type=float, default=.25)
    parser.add_argument('--subdiv', type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument('--views', type=int, choices=range(1,10), default=9)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--lights', type=int, choices=range(1,65), default=64, help='Use 64 for any reported comparison.')
    parser.add_argument('--batch', type=int, default=PARENTS_PER_LIGHT)
    parser.add_argument('--lanes', type=int, choices=(1,4,8,16,32), default=8)
    parser.add_argument('--double', action='store_true')
    parser.add_argument('--stats', action='store_true')
    config = parser.parse_args()
    if config.repeats < 1 or config.batch < 1 or config.batch > PARENTS_PER_LIGHT or config.tolerance <= 0:
        parser.error('Expected positive repeats, tolerance, and at most one light per launch.')
    if config.method=='export':
        export_native(config.case)
    elif config.method=='benchmark':
        if config.lights!=64:
            parser.error('The interleaved benchmark requires all 64 light positions.')
        benchmark(config)
    else:
        run(config)
