"""Equal-path, single-frame bandwidth study on directly visible planar caustic receivers."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from curved_glass_transport import CONDITIONS, DEST, Glass
from curved_photon_density import PhotonDisk, camera, cp, dr, mi, sample_inputs
from receiver_residual_transport import RESULTS, Transport
from study_six_ray_beams import DIMENSIONS, OUTPUT, PHOTON_COUNT, read_json, save_json


CASES = ('mirror', 'slab', *CONDITIONS)
FIXED = ('pixel0', 'pixel1', 'pixel2', 'pixel3')
METHODS = (*FIXED, 'disk', 'diff16', 'diff64', 'adaptive')
SEEDS = (157231, 621817)
HOLDOUT = 986693
SQUARE = tuple('square-'+m for m in (*FIXED,'adaptive'))
OUT = OUTPUT / 'SSPM-Single-Frame-Bandwidth-20261128'
PAD = 2*(1+2+4)+8  # all filter taps plus the half-width of the risk neighborhood
W, H = DIMENSIONS


def source(case):
    return (RESULTS if case in ('mirror', 'slab') else DEST)/case


class Samples:
    def __init__(self, seed):
        shifts = np.random.SeedSequence(seed).generate_state(4)
        folds = [sample_inputs(int(s), PHOTON_COUNT//4, 4) for s in shifts]
        self.full = tuple(dr.concat(a) for a in zip(*folds))
        dr.eval(*self.full)
        # Bound AD graph memory on the laptop GPU. Slices are stable sampling inputs, never cached hits.
        group = PHOTON_COUNT//16
        self.chunks = [tuple(x[i:i+group] for x in self.full) for i in range(0, PHOTON_COUNT, group)]
        dr.eval(self.chunks)


def point_derivatives(scene, args):
    lu, lv, u, v = args
    u = dr.detach(u)+dr.opaque(mi.Float, 0.)
    v = mi.Float(dr.detach(v))
    dr.enable_grad(u, v)
    p = scene.trace(lu, lv, u, v)
    xz = mi.Point2f(p.x, p.y)
    dr.set_grad(u, 1.)
    du = dr.forward_to(xz, flags=dr.ADFlag.ClearVertices)
    dr.clear_grad((u, v, xz))
    dr.set_grad(v, 1.)
    dv = dr.forward_to(xz)
    return dr.detach(p), du, dv


def packed(values):
    return cp.stack([cp.from_dlpack(v) for v in values], axis=1)


def trace(scene, samples, differential):
    if not differential:
        lu, lv, u, v = samples.full
        p = scene.trace(lu, lv, u+dr.opaque(mi.Float, 0.), v)
        dr.eval(p)
        return packed((p.x, p.y, p.z)), None
    count = len(samples.full[0])
    hits = cp.empty((count,3), 'f4')
    tangents = cp.empty((count,4), 'f4')
    offset = 0
    for args in samples.chunks:
        p, du, dv = point_derivatives(scene, args)
        dr.eval(p, du, dv)
        end = offset+len(args[0])
        hits[offset:end] = packed((p.x, p.y, p.z))
        tangents[offset:end] = packed((du.x, du.y, dv.x, dv.y))
        offset = end
    return hits, tangents


def ellipse_nodes(count):
    # Antipodal equal-weight quadrature of 2(1-r²)/pi on the unit disk.
    i = np.arange(count//2)
    r = np.sqrt(1-np.sqrt(1-(i+.5)/len(i)))
    angle = i*np.pi*(3-np.sqrt(5))
    xy = np.column_stack((r*np.cos(angle), r*np.sin(angle)))
    return cp.asarray(np.vstack((xy, -xy)).astype('f4'))


class Film:
    def __init__(self, scene, views):
        obj = scene.interfaces[0] if isinstance(scene, Transport) else scene.glass
        extents = np.asarray(obj.bbox().extents()).flatten()
        radius = .01*float(max(extents[0], extents[2]))
        self.disk = PhotonDisk(scene, views, None, radius=radius)
        self.matrices = [cp.asarray(camera(v), dtype='f8') for v in views]
        shader = Path(__file__).with_name('receiver_bandwidth.cu').read_text(encoding='utf8')
        module = cp.RawModule(code=shader, options=('--std=c++14',))
        self.kernels = {name:module.get_function(name) for name in
                        ('binPhotons','binSquare','binDifferential','checkDifferential','smooth','pairedRisk','selectLevel')}
        self.nodes = {n:ellipse_nodes(n) for n in (64, 256)}

    def launch(self, name, threads, *args):
        args = tuple(np.int32(x) if type(x) is int else x for x in args)
        self.kernels[name](((threads+255)//256,), (256,), args)

    def histogram(self, p, view, layers, square=False):
        n = len(p)
        if n%layers:
            raise ValueError('Unequal photon groups.')
        image = cp.zeros((layers,H+2*PAD,W+2*PAD), 'f4')
        self.launch('binSquare' if square else 'binPhotons', n,
                    p,n,self.matrices[view],PAD,image.shape[2],image.shape[1],layers,image)
        return image

    def smooth(self, image, stride=1, box=False):
        layers, h, w = image.shape
        scratch = cp.empty_like(image)
        out = cp.empty_like(image)
        for axis, src, dst in ((0,image,scratch), (1,scratch,out)):
            self.launch('smooth', image.size, src,dst,w,h,layers,axis,stride,int(box))
        return out

    def differential(self, points, tangents, view, overlap, order=64):
        image = cp.zeros((H,W), 'f4')
        radius = np.float32(np.sqrt(overlap/(np.pi*len(points))))
        self.launch('binDifferential', len(points), points,tangents,len(points),self.matrices[view],
                    self.nodes[order],order,radius,W,H,image)
        return image

    def check_ellipse(self, points, tangents, view, overlap, order):
        if order not in self.nodes:
            self.nodes[order] = ellipse_nodes(order)
        n = len(points)
        radius = np.float32(np.sqrt(overlap/(np.pi*n)))
        image = cp.zeros((H,W),'f8')
        batch = 2**25//order
        for start in range(0,n,batch):
            end = min(n,start+batch)
            self.kernels['checkDifferential'](((end-start+255)//256,order//32),(256,),
                (points,tangents,np.int32(start),np.int32(end),np.int32(n),self.matrices[view],
                 self.nodes[order],np.int32(order),radius,np.int32(W),np.int32(H),image))
        return image

    def reconstruct(self, points, tangents, view, method):
        if method=='disk':
            self.disk.splat(points, view, 1.)
            return self.disk.image
        if method.startswith('diff'):
            return self.differential(points, tangents, view, int(method[4:]))
        square = method.startswith('square-')
        method = method.removeprefix('square-')
        adaptive = method=='adaptive'
        level = self.histogram(points, view, 4 if adaptive else 1, square=square)
        if adaptive:
            raw = self.histogram(points, view, 4) if square else level
            _, h, w = raw.shape
            risk = cp.empty((2,h,w), 'f4')
            best = cp.full_like(risk, cp.inf)
            selected = cp.empty_like(risk)
            for stride in (0,1,2,4):
                if stride:
                    level = self.smooth(level, stride)
                self.launch('pairedRisk', risk.size, level,raw,h*w,risk)
                local = self.smooth(risk, box=True)
                self.launch('selectLevel', risk.size, local,level,h*w,best,selected)
            image = .5*(selected[0]+selected[1])
        else:
            for stride in (1,2,4)[:FIXED.index(method)]:
                level = self.smooth(level, stride)
            image = level[0]
        return image[PAD:PAD+H,PAD:PAD+W]


def sync():
    dr.sync_thread()
    cp.cuda.get_current_stream().synchronize()


def frame(scene, samples, film, method):
    sync()
    start = perf_counter()
    p, j = trace(scene, samples, method.startswith('diff'))
    sync()
    split = perf_counter()
    image = film.reconstruct(p, j, 0, method)
    sync()
    end = perf_counter()
    return image, dict(trace=1000*(split-start), film=1000*(end-split), total=1000*(end-start))


def compare_hits(p, q, j):
    valid = p[:,2]>0
    changed = int(cp.count_nonzero(valid!=(q[:,2]>0)))
    valid &= q[:,2]>0
    err = cp.linalg.norm(p[valid,:2]-q[valid,:2], axis=1)
    diff = cp.abs(q[valid,2]-p[valid,2])
    return dict(changedHit=changed, landDeltaP99=float(cp.percentile(err,99)),
                movedLive=int(cp.count_nonzero(cp.any(p[valid,:2]!=q[valid,:2],axis=1))),
                relativeFluxL1=float(diff.sum()/p[valid,2].sum()), live=int(valid.sum()),
                nonfiniteLiveJ=int(cp.count_nonzero(~cp.isfinite(j[valid]).all(axis=1))))


def timings(scene, samples, film, methods, repeats):
    times = {m:[] for m in methods}
    rng = np.random.default_rng(7141)
    for run in range(3+repeats):
        for method in rng.permutation(methods).tolist():
            _, timing = frame(scene, samples, film, method)
            if run>=3:
                times[method].append(timing)
    return times


def capture(film, p, j, views, masks, method):
    images = {}
    for i, view in enumerate(views):
        image = film.reconstruct(p, j, i, method)
        x,y = view['lo']
        w,h = view['size']
        result = (image[y:y+h,x:x+w]*masks[i]).astype('f4').get()
        if not np.isfinite(result).all() or result.min()<0:
            raise ValueError((method, i, 'Invalid incident flux'))
        images[f'v{i}'] = result
    return images


def evaluate(case, samples, repeats, boundary=False, quadrature=False):
    input_dir, dest = source(case), OUT/case
    dest.mkdir(parents=True, exist_ok=True)
    scene = Transport(case) if case in ('mirror','slab') else Glass(case)
    views = read_json(input_dir/'views.json')
    film = Film(scene, views)
    meta = read_json(input_dir/'reference.json')
    if meta['raysPerHalf']!=2**28 or len(views)!=9 or tuple(views[0]['size'])!=DIMENSIONS:
        raise ValueError('Reference contract changed.')
    with np.load(input_dir/'masks.npz') as data:
        masks = [cp.asarray(data[f'v{i}']) for i in range(9)]
    if quadrature:
        p,j = trace(scene,samples[0],True)
        for overlap in (16,64):
            images = {}
            for order in (256,1024,4096):
                for i, view in enumerate(views if order==256 else views[:1]):
                    image = film.check_ellipse(p,j,i,overlap,order)
                    x,y = view['lo']
                    w,h = view['size']
                    images[f'q{order}v{i}'] = (image[y:y+h,x:x+w]*masks[i]).astype('f4').get()
            np.savez(dest/f'diff{overlap}-integration.npz',**images)
        print(case, 'differential integration checks finished',flush=True)
        return
    if boundary:
        controls = (*FIXED,'adaptive','disk')
        if not (dest/'run.json').is_file():
            raise ValueError('Run the primary experiment first.')
        for seed, realization in zip((SEEDS[0],HOLDOUT),samples):
            p, _ = trace(scene, realization, False)
            for method in (SQUARE if seed==SEEDS[0] else (*controls,*SQUARE)):
                images = capture(film,p,None,views,masks,method)
                np.savez(dest/f'{method}-{seed}.npz', **images)
        times = timings(scene,samples[0],film,(*controls,*SQUARE),repeats)
        save_json(dest/'pixel-boundary.json',dict(paths=PHOTON_COUNT,seeds=[SEEDS[0],HOLDOUT],
                  footprintWidthPx=1,exactPointBinsForRisk=True,warmups=3,repeats=repeats,timings=times))
        print(case, 'pixel boundary controls finished', flush=True)
        return
    checks = []
    for seed, realization in zip(SEEDS, samples):
        p, _ = trace(scene, realization, False)
        q, j = trace(scene, realization, True)
        check = compare_hits(p, q, j)
        print(case, seed, check, flush=True)
        checks.append(check)
        # Use identical primal flux/landing buffers; AD is only used to obtain an ellipse.
        del q
        for method in METHODS:
            images = capture(film,p,j,views if seed==SEEDS[0] else views[:1],masks,method)
            if method.startswith('diff') and seed==SEEDS[0]:
                image = film.differential(p, j, 0, int(method[4:]), 256)
                images['q256'] = (image*masks[0]).get()
            np.savez(dest/f'{method}-{seed}.npz', **images)
        del p, j
    times = timings(scene,samples[0],film,METHODS,repeats)
    batches = {}
    for method in ('adaptive','diff16'):
        dr.kernel_history_clear()
        with dr.scoped_set_flag(dr.JitFlag.KernelHistory, True):
            frame(scene, samples[0], film, method)
        batches[method] = [int(k['size']) for k in dr.kernel_history() if k.get('uses_optix')]
        if not batches[method]:
            raise ValueError('Missing fresh optical traversals.')
    save_json(dest/'run.json', dict(paths=PHOTON_COUNT, dimensions=DIMENSIONS, seeds=SEEDS,
              replicates=4, cameraViews=9, history=False, denoising=False, asset=meta['asset'],
              referenceHalf=meta['raysPerHalf'], radius=film.disk.radius, checks=checks,
              timings=times, warmups=3, repeats=repeats, optixBatchSizes=batches,
              gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()))
    print(case, 'timings', {m:round(np.median([t['total'] for t in ts]),2) for m,ts in times.items()},
          'OptiX sizes', {m:(len(v),sum(v)) for m,v in batches.items()}, flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, nargs='+', default=CASES)
    parser.add_argument('--repeats', type=int, default=11)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument('--pixel-boundary', action='store_true', help='Run the paired subpixel boundary experiment.')
    phase.add_argument('--check-quadrature', action='store_true', help='Refine the differential integration independently.')
    args = parser.parse_args()
    if args.repeats<1:
        parser.error('Use a positive repetition count.')
    mi.set_variant('cuda_ad_rgb')
    seeds = SEEDS
    if args.check_quadrature:
        seeds = SEEDS[:1]
    elif args.pixel_boundary:
        seeds = (SEEDS[0],HOLDOUT)
    samples = [Samples(s) for s in seeds]
    for case in args.case:
        evaluate(case,samples,args.repeats,args.pixel_boundary,args.check_quadrature)
