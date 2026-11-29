"""Independent affine pixel integrals and singular cases for the GPU implementations."""

from itertools import combinations

import numpy as np

from study_finite_pixel_flux import PARENTS_PER_LIGHT, STUDY, compile_module, cp, launch, save_json, source_lines
from study_six_ray_beams import NODES


def polygon_reference(vertices, width, height):
    """Find source vertices by intersecting constraint pairs, then use Green's area/first moments."""
    transform = np.stack((vertices[1]-vertices[0], vertices[2]-vertices[0], vertices[0]), axis=1)
    u, v, w, power = transform
    unit = [[1, 0, 0], [0, 1, 0], [-1, -1, 1]]
    out = np.zeros((height, width))
    for y, x in np.ndindex(out.shape):
        upper_x, upper_y = (x+1)*w-u, (y+1)*w-v
        if not upper_x.any() or not upper_y.any():
            continue  # The whole source lies exactly on this open upper boundary.
        planes = np.array([*unit, u-x*w, upper_x, v-y*w, upper_y])
        corners = []
        for a,b in combinations(planes, 2):
            h = np.cross(a, b)
            if abs(h[2]) < 1e-14:
                continue
            p = h/h[2]
            if np.min(planes@p) >= -1e-12:
                corners.append(p[:2])
        if len(corners) < 3:
            continue
        points = np.unique(np.round(corners, 13), axis=0)
        center = points.mean(axis=0)
        diff = points-center
        p = points[np.argsort(np.arctan2(diff[:, 1], diff[:, 0]))]
        q = np.roll(p, -1, axis=0)
        cross = p[:, 0]*q[:, 1] - q[:, 0]*p[:, 1]
        out[y, x] = np.sum(cross*(power[2]+(p+q)@power[:2]/3))
    return out


def fixtures():
    weighted = [[2,2,1,1], [12,3,1,4], [3,11,1,2]]
    perspective = [[1,2,1,2], [24,5,2,.5], [2,21,1.8,3.3]]
    cases = {
        'weightedTriangle': (weighted, 7/3), 'perspective': (perspective, 5.8/3),
        'pointOnIntegerEdges': ([[4,3,1,2], [8,6,2,3], [2,1.5,.5,1]], 2.),
        'lineOnIntegerRow': ([[1,2,1,1], [3,2,1,1], [1,2,1,1]], 1.),
        'perspectiveLine': ([[1,2,1,1], [6,4,2,1], [1,2,1,1]], 1.),
        'partlyOffscreen': ([[-1,2,1,1], [1,2,1,1], [-1,2,1,1]], .25),
        'oneValidCorner': ([[3.5,2.3,1,3], [0,0,0,0], [0,0,0,0]], 1.),
        'crossesEyeAndFilm': ([[3.1,2.2,1,.5], [6.3,7.7,1,2.1], [-9,2,-.8,1.1]], None),
    }
    m = compile_module(True)
    f, resolve = m.get_function('fixture'), m.get_function('resolve')
    results = {}
    width, height = 16, 14
    for name, (v, total) in cases.items():
        v = np.asarray(v, dtype='f8')
        h = cp.asarray(v)
        plane = np.stack((v[1,:3]-v[0,:3], v[2,:3]-v[0,:3], v[0,:3]), axis=1)
        inv = cp.asarray(np.linalg.inv(plane) if abs(np.linalg.det(plane))>1e-12 else np.eye(3))
        exact = polygon_reference(v, width, height)
        if total is not None:
            np.testing.assert_allclose(exact.sum(), total, atol=1e-12)
        if name in ('lineOnIntegerRow', 'perspectiveLine'):
            probs = [.75,.25] if name=='lineOnIntegerRow' else [5/9,4/9]
            np.testing.assert_allclose(exact[2,1:3], probs, atol=1e-12)
        errors = []
        for ranges in (0,1):
            target = cp.zeros((height, width), dtype='f8')
            bands = cp.zeros((3, height, width), dtype='f8')
            f((1,), (32,), (h, inv, np.int32(width), np.int32(height), np.int32(ranges), target, bands))
            if ranges:
                launch(resolve, target.size, (cp.cumsum(bands,axis=2), target, inv, np.int32(width), np.int32(height)))
            actual = target.get()
            np.testing.assert_allclose(actual, exact, atol=3e-12, rtol=2e-12, err_msg=name)
            errors.append(float(abs(actual-exact).max()))
        results[name] = {'referenceMass':float(exact.sum()), 'maxPixelErrorClipAndRange':errors}
    return results


def line_checks():
    m = compile_module(True)
    segment = m.get_function('segmentFixture')
    rng = np.random.default_rng(341907)
    width, height = 13, 11
    shapes = [[[1,2,1,1], [6,4,2,1]], [[7,4,1,3], [7,4,1,2]],
              [[0,0,0,0], [3.5,4.25,1,2]], [[22,15,1,4], [-15,-2,-.45,.1]]]
    for _ in range(64):
        h = rng.uniform([-6,-5,-.5,.1], [19,15,2.2,3], (2,4))
        shapes.append(h)
    worst = 0.
    for pair in shapes:
        a,b = np.asarray(pair)
        planes = np.stack([np.eye(3)[2], *[[1,0,-x] for x in range(width+1)], *[[0,1,-y] for y in range(height+1)]])
        f, delta = planes@a[:3], planes@(b-a)[:3]
        roots = -f[delta!=0]/delta[delta!=0]
        cuts = np.unique([0., *roots[(roots>0)&(roots<1)], 1.])
        result = np.zeros((height,width))
        for lo,hi in zip(cuts,cuts[1:]):
            h = a + ((lo+hi)/2)*(b-a)
            if h[2]>0:
                x,y = np.floor(h[:2]/h[2]).astype(int)
                if 0<=x<width and 0<=y<height:
                    result[y,x] += (hi-lo)*h[3]
        actual = cp.zeros_like(cp.asarray(result))
        segment((1,), (1,), (cp.asarray(pair,dtype='f8'),np.int32(width),np.int32(height),actual))
        actual = actual.get()
        np.testing.assert_allclose(actual,result,atol=1e-12)
        worst = max(worst, float(abs(actual-result).max()))
    moment_errors = []
    for q in (2,4,8):
        table = source_lines(q).reshape(-1,2,2)
        a,b = table[:,0],table[:,1]
        mean = (a+b)/2
        second = (a[:,:,None]*a[:,None,:] + b[:,:,None]*b[:,None,:])/3
        second += (a[:,:,None]*b[:,None,:] + b[:,:,None]*a[:,None,:])/6
        moments = [*mean.mean(axis=0), *second.mean(axis=0).ravel()]
        exact = [1/3,1/3,1/6,1/12,1/12,1/6]
        moment_errors.append(float(np.max(np.abs(np.subtract(moments,exact)))))
    assert max(moment_errors)<1e-14
    return {'segments':len(shapes),'maxPixelError':worst,'degreeTwoSourceMomentErrors':moment_errors}


def fold_check():
    # A curved fold projects both sides of b=.37 onto the same receiver row.
    # Integrate the two inverse root intervals with marginal density 2(1-b).
    width,height = 16,8
    def cdf(x):
        if x<=2.24:
            return 0.
        dx = np.sqrt((x-2.24)/18)
        lo,hi = np.clip([.37-dx,.37+dx],0,1)
        return (hi-lo)*(2-hi-lo)
    truth = np.zeros((height,width))
    truth[3] = np.diff([cdf(k) for k in range(width+1)])
    v = np.zeros((651,4))
    for index,(b,c) in zip([0,650,2,325,326,1],NODES):
        v[index] = [2.24+18*(b-.37)**2, 3.375,1.,1.]
    vertices,inv = cp.asarray(v),cp.eye(3)
    clip = compile_module(True).get_function('clipPixels')
    errors = []
    for n in (1,2,4,8):
        image = cp.zeros((height,width),'f8')
        clip((1,),(32,),(vertices,inv,np.int32(width),np.int32(height),np.int32(0),np.int32(4),
                         np.int32(8),np.float64(1e-8),np.int32(n),image,cp.empty(1),cp.zeros(6,'u8')))
        actual = image.get()*(64*PARENTS_PER_LIGHT)
        np.testing.assert_allclose(actual.sum(),1.,atol=1e-12)
        errors.append(float(abs(actual-truth).sum()))
    assert errors[-1]<.01 and all(x>y for x,y in zip(errors,errors[1:])), errors
    return {'referenceMass':float(truth.sum()),'l1BySubdivisions1_2_4_8':errors}


if __name__ == '__main__':
    results = dict(affine=fixtures(), lines=line_checks(), fold=fold_check())
    STUDY.mkdir(parents=True, exist_ok=True)
    save_json(STUDY/'analytic.json', results)
    for name,item in results.items():
        print(name, item)
