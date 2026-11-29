"""Independent CPU reconstruction, subpixel energy checks and numerical photon differentials."""

import numpy as np

from study_receiver_bandwidth import (CASES, SEEDS, Film, Glass, OUT, Samples, Transport, compare_hits,
                                      cp, mi, point_derivatives, read_json, save_json, source, trace)


def convolve(image, weights, stride=1):
    extent = stride*(len(weights)//2)
    for axis in (-1,-2):
        a = np.moveaxis(image,axis,-1)
        padding = [(0,0)]*(a.ndim-1)+[(extent,extent)]
        padded = np.pad(a,padding)
        image = np.moveaxis(sum(w*padded[...,j*stride:j*stride+a.shape[-1]]
                                for j,w in enumerate(weights)), -1,axis)
    return image


def cpu_levels(points, square):
    n = len(points)//4
    groups = np.arange(len(points))//n
    x,y,power = points.T.astype('f8')
    x -= 301
    y -= 205
    acc = np.zeros((4,112,128),'f8')
    if square:
        x -= .5
        y -= .5
    a,b = x.astype(int),y.astype(int)
    dx,dy = x-a,y-b
    if square:
        for i,j in ((0,0),(1,0),(0,1),(1,1)):
            weight = (dx if i else 1-dx)*(dy if j else 1-dy)
            np.add.at(acc,(groups,b+j,a+i),power*weight/n)
    else:
        np.add.at(acc,(groups,b,a),power/n)
    levels = [acc]
    for stride in (1,2,4):
        levels.append(convolve(levels[-1],np.array([1,4,6,4,1])/16,stride))
    return levels


def cpu_select(levels, raw):
    total = np.zeros(raw.shape[1:])
    for a,b,c,d in ((0,1,2,3),(2,3,0,1)):
        risks = [convolve((s[a]-raw[a])*(s[b]-raw[b])+.25*(s[a]-s[b])**2,np.ones(17)/17)
                 for s in levels]
        which = np.argmin(risks,axis=0)
        other = np.stack([.5*(s[c]+s[d]) for s in levels])
        total += .5*np.take_along_axis(other,which[None],axis=0)[0]
    return total


def check_film():
    film = Film(Transport('slab'), read_json(source('slab')/'views.json')[:1])
    film.matrices[0] = cp.eye(3,dtype='f8')
    rng = np.random.default_rng(10831)
    n = 4*4096
    points = np.column_stack((rng.uniform(324,405,n),rng.uniform(230,288,n),rng.uniform(.01,1,n))).astype('f4')
    p = cp.asarray(points)
    errors = {}
    raw = cpu_levels(points, False)[0]
    for square in (False, True):
        levels = cpu_levels(points, square)
        prefix = 'square-' if square else ''
        for i,m in enumerate(('pixel0','pixel1','pixel2','pixel3','adaptive')):
            expected = levels[i].mean(0) if i<4 else cpu_select(levels,raw)
            result = film.reconstruct(p,None,0,prefix+m)[205:317,301:429].get()
            err = np.linalg.norm(result-expected)/np.linalg.norm(expected)
            if err>2e-5:
                raise ValueError((prefix+m, err))
            errors[prefix+m] = float(err)

    # Four pixels must have the exact overlap areas of a unit square centered at (800.75,600.875).
    pulse = cp.array([[800.75,600.875,1.]],'f4')
    image = film.reconstruct(pulse,None,0,'square-pixel0')
    expected = np.outer([.625,.375],[.75,.25])
    np.testing.assert_allclose(image[600:602,800:802].get(),expected,atol=1e-7)
    np.testing.assert_allclose(float(image.sum()),1.,atol=1e-7)
    # A photon just outside the viewport deposits one fourth of its flux in the left pixel.
    outside = cp.array([[-.25,600.5,1.]],'f4')
    np.testing.assert_allclose(float(film.reconstruct(outside,None,0,'square-pixel0').sum()),.25,atol=1e-7)
    masses = []
    for j in ([0,0,0,0],[8,1,.1,6],[12,0,3,0],[np.nan,0,0,0]):
        y = film.differential(pulse,cp.asarray([j],dtype='f4'),0,16)
        masses.append(float(y.sum()))
    np.testing.assert_allclose(masses,np.ones(4),atol=1e-6)
    return dict(relativeL2VsCPU=errors, squarePixelWeights=expected.tolist(),
                viewportEdgeFlux=.25, differentialMass=masses)


def check_derivatives(case):
    scene = Transport(case) if case in ('mirror','slab') else Glass(case)
    args = tuple(mi.Float(row) for row in np.random.default_rng(8182).uniform(.03,.97,(4,4096)).astype('f4'))
    p, u, v = point_derivatives(scene,args)
    base = np.asarray(p)
    eps = 3e-5
    result = []
    for k, tangent in enumerate((u,v)):
        plus,minus = list(args),list(args)
        plus[k+2],minus[k+2] = args[k+2]+eps,args[k+2]-eps
        high,low = np.asarray(scene.trace(*plus)),np.asarray(scene.trace(*minus))
        valid = (base[2]>0)&(high[2]>0)&(low[2]>0)
        delta = (high[:2,valid]-low[:2,valid])/(2*eps)
        rel = np.linalg.norm(delta-np.asarray(tangent)[:,valid],axis=0)/np.maximum(1e-4,np.linalg.norm(delta,axis=0))
        median,p95 = np.percentile(rel,[50,95])
        if not np.isfinite(rel).all() or median>.05:
            raise ValueError((case,k,median))
        result.append(dict(valid=int(valid.sum()),relativeP50=float(median),relativeP95=float(p95)))
    return result


def paired_paths():
    draws = [Samples(seed) for seed in SEEDS]
    results = {}
    for case in CASES:
        scene = Transport(case) if case in ('mirror','slab') else Glass(case)
        paired = []
        for samples in draws:
            p,_ = trace(scene,samples,False)
            q,j = trace(scene,samples,True)
            stats = compare_hits(p,q,j)
            if stats['changedHit'] or stats['relativeFluxL1'] or stats['movedLive']:
                raise ValueError((case,'Primal paths differ',stats))
            paired.append(stats)
        results[case] = paired
    return results


if __name__=='__main__':
    mi.set_variant('cuda_ad_rgb')
    checked = dict(film=check_film(), derivatives={c:check_derivatives(c) for c in ('mirror','slab','small')},
                   pairedPaths=paired_paths())
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT/'checks.json',checked)
    print('Independent CPU, mass, viewport and path-differential checks passed.')
