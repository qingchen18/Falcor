"""Check one-axis sharing against exact finite pixels and independently projected optical disks."""

import argparse
from pathlib import Path

import numpy as np

from run_fixed_budget_density import read_json, save_json, sha256
from surface_replay_kernel import BEAM, kernel_average


PITCH = 4
TOLERANCE = 1 / 8  # Fraction of one beam's peak. Fixed before measuring any scene.
PHASES = np.linspace(0., 1., 9)
OFFSETS = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])


def slope_bound(axes, q):
    """Peak-normalized error for interpolating in each film direction, including the disk rim."""
    inverse = np.linalg.inv(axes)
    return PITCH * (1 + np.linalg.norm(q)) * (np.linalg.norm(inverse, axis=0) + np.abs(q @ inverse))


def projected_kernel(xy, axes, q):
    z = xy @ np.linalg.inv(axes).T
    denominator = 1 - z @ q
    uv = z / np.where(denominator > 0, denominator, 1)[..., None]
    return np.where(denominator > 0, np.maximum(0., 1 - (uv * uv).sum(axis=-1)), 0.)


def validate_perspective():
    rng = np.random.default_rng(53021)
    ratios, accepted, inspected = [], 0, 0
    for _ in range(200):
        lengths = np.exp(rng.uniform(np.log(1.2), np.log(200), 2))
        angle = rng.uniform(-np.pi, np.pi)
        c, s = np.cos(angle), np.sin(angle)
        axes = np.array([[c, -s], [s, c]]) * lengths
        angle = rng.uniform(-np.pi, np.pi)
        q = np.array([np.cos(angle), np.sin(angle)]) * rng.uniform(0., .7)
        bounds = slope_bound(axes, q)
        # Deliberately concentrate half the checks at the nonsmooth boundary.
        theta = rng.uniform(-np.pi, np.pi, 1024)
        radius = np.r_[rng.uniform(0, 1, 512)**.5, rng.uniform(.97, 1.03, 512)]
        u = np.column_stack((np.cos(theta), np.sin(theta))) * radius[:, None]
        xy = (u @ axes.T) / (1 + u @ q)[:, None]
        direct = np.maximum(0., 1 - radius**2)
        np.testing.assert_allclose(projected_kernel(xy, axes, q), direct, atol=2e-13)
        for axis in (0, 1):
            phase = rng.uniform(0., 1., len(u))
            step = np.eye(2)[axis] * PITCH
            lower = xy - phase[:, None]*step
            estimate = ((1-phase)*projected_kernel(lower, axes, q) +
                        phase*projected_kernel(lower+step, axes, q))
            ratio = np.max(np.abs(estimate-direct)) / bounds[axis]
            if ratio > 1 + 1e-10:
                raise AssertionError('Projective interpolation exceeded its predicted error')
            ratios.append(float(ratio))
            accepted += int(bounds[axis] <= TOLERANCE)
            inspected += len(u)
    return dict(ellipses=200, pointAxisChecks=inspected, admittedAxisTests=accepted,
                largestObservedErrorOverBound=max(ratios))


def ellipse(a, b, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]]) * [a, b]


def finite_pixels(xy, center, axes):
    vertices = (xy[..., None, :] + OFFSETS - center) @ np.linalg.inv(axes).T
    return kernel_average(vertices.reshape(-1, 4, 2)).reshape(xy.shape[:-1])


def interpolate(array, axis):
    # Arrays include a final node on each axis. Other coordinates stay native.
    data = array.T if axis == 0 else array
    i = np.arange(data.shape[0])
    lower = i // PITCH * PITCH
    upper = np.minimum(lower + PITCH, data.shape[0]-1)
    f = (i - lower)[:, None] / PITCH
    sampled = (1-f)*data[lower] + f*data[upper]
    return sampled.T if axis == 0 else sampled


def phase_sweep(output):
    y, x = np.mgrid[:129, :193]
    xy = np.stack((x, y), axis=-1)
    # Different colors make crossing-line and foreign-surface leakage visible.
    beams = [(np.array([85., 57.]), ellipse(55., 1.35, .018), [1., .2, .05]),
             (np.array([86., 59.]), ellipse(48., 1.65, np.pi/2 - .025), [.05, .8, 1.]),
             (np.array([104., 66.]), ellipse(42., 1.45, np.pi/4), [.45, .2, 1.])]
    methods = ('native', 'directional', 'across', 'both-required')
    results, summaries, profiles = {}, {}, {}
    for phase in PHASES:
        delta = np.array([phase, 0.])
        visible = ~((x >= 110+phase) & (x < 121+phase) & (y > 41) & (y < 78))
        images = {method: np.zeros((*x.shape, 3)) for method in methods}
        for center, axes, color in beams:
            bounds = slope_bound(axes, np.zeros(2))
            axis = int(np.argmin(bounds))
            exact = finite_pixels(xy, center+delta, axes)
            along = interpolate(exact, axis)
            across = interpolate(exact, 1-axis)
            if np.max(np.abs(along - exact)) > bounds[axis] + 1e-10:
                raise AssertionError('Finite pixel exceeded its peak error bound')
            fields = (exact, along if bounds[axis] <= TOLERANCE else exact,
                      across, along if max(bounds) <= TOLERANCE else exact)
            for name, value in zip(methods, fields):
                images[name] += (value * visible)[..., None] * color
        results[phase] = images
        if any(np.any(img[~visible]) for img in images.values()):
            raise AssertionError('A foreign receiver acquired light')
    for method in methods:
        errors, energy, phase_deltas = [], [], []
        previous = None
        for phase in PHASES:
            reference = results[phase]['native']
            candidate = results[phase][method]
            errors.append(float(np.linalg.norm(candidate-reference)/np.linalg.norm(reference)))
            energy.append(float(abs(candidate.sum()/reference.sum() - 1)))
            # Follow the same location and subtract the native pixel's own change.
            # Keep away from the deliberately moving foreground silhouette.
            residual = (candidate-reference)[2:-2, 2:108]
            track = (1-phase)*residual[:, :-1] + phase*residual[:, 1:]
            if previous is not None:
                phase_deltas.append(float(np.abs(track-previous).max()))
            previous = track
        summaries[method] = dict(maximumRelativeL2=max(errors), maximumFluxChange=max(energy),
                                 worstTrackedPhaseStep=max(phase_deltas))
    # Measure cross-section of the isolated first line at a quarter-pixel phase.
    # Linear half-height crossings avoid integer rounding of a two-pixel line.
    center, axes, _ = beams[0]
    base = finite_pixels(xy, center+[.25, 0.], axes)
    for method, field in [('native',base), ('directional',interpolate(base,0)), ('across',interpolate(base,1))]:
        cut = field[:, 85]
        top = int(np.argmax(cut))
        left = np.flatnonzero(cut[:top] < cut[top]/2)[-1]
        right = top + np.flatnonzero(cut[top:] < cut[top]/2)[0]
        xl = left + (cut[top]/2-cut[left])/(cut[left+1]-cut[left])
        xr = right-1 + (cut[top]/2-cut[right-1])/(cut[right]-cut[right-1])
        profiles[method] = dict(fwhmPixels=float(xr-xl), peak=float(cut[top]))
    np.savez_compressed(output/'crossing.npz', **results[.5])
    return dict(phases=PHASES.tolist(), beamAxisBounds=[slope_bound(a,np.zeros(2)).tolist() for _,a,_ in beams],
                phaseSweep=summaries, isolatedLine=profiles, projective=validate_perspective())


def projected_work(directory):
    """Continuous covered-area proxy on complete in-frame disks, before occlusion or impact splitting."""
    report = read_json(directory/'runtime.json')
    source = directory/'surface-replay-beams.bin'
    records = np.memmap(source, mode='r', dtype=BEAM)
    capture = report['surfaceReplayInputs']
    if report['photonCount'] != 2600000 or capture['requestedRecords'] != len(records) or capture['recordCount'] != len(records):
        raise ValueError('Incomplete fixed-budget capture')
    matrix = np.asarray(report['camera']['viewProjectionIndexedRows'])
    size = np.array([report['width'],report['height']])
    visited, area = 0, 0.
    totals = dict(fixed4=0., variableXY=0., variableWithMajorAxis=0.)
    strides = {k:np.zeros(4,'i8') for k in totals}
    for start in range(0, len(records), 32768):
        batch = records[start:start+32768]
        c = batch['center'] @ matrix[:,:3].T + matrix[:,3]
        a, b = (batch[name] @ matrix[:,:3].T for name in ('major','minor'))
        # Require all four enclosing corners inside the film and the near/far clip planes.
        valid = np.einsum('ij,ij->i',np.asarray(report['camera']['position'])-batch['center'],batch['normal']) > 0.
        for du,dv in ((-1,-1),(-1,1),(1,-1),(1,1)):
            p = c+du*a+dv*b
            valid &= (p[:,2] > 0) & (p[:,2] < p[:,3]) & (np.abs(p[:,:2]) < p[:,3,None]).all(1)
        c,a,b = c[valid],a[valid],b[valid]
        q = np.column_stack((a[:,3],b[:,3]))/c[:,3,None]
        u = (a[:,:2]-c[:,:2]*q[:,:1]) * ([.5,-.5]*size) / c[:,3,None]
        v = (b[:,:2]-c[:,:2]*q[:,1:]) * ([.5,-.5]*size) / c[:,3,None]
        det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
        good = np.abs(det) > 1e-12
        q,u,v,det = q[good],u[good],v[good],det[good]
        r = np.linalg.norm(q,axis=1)
        area_i = np.pi*np.abs(det)/(1-r*r)**1.5
        area += area_i.sum()
        visited += len(area_i)
        dx = np.column_stack((v[:,1],-u[:,1]))/det[:,None]
        dy = np.column_stack((-v[:,0],u[:,0]))/det[:,None]
        def per_pixel(g):
            return (1+r)*(np.linalg.norm(g,axis=1)+abs(np.einsum('ij,ij->i',g,q)))
        best = np.minimum(per_pixel(dx),per_pixel(dy))
        aa, ab, bb = ((left*right).sum(1) for left,right in ((u,u),(u,v),(v,v)))
        theta = .5*np.arctan2(2*ab,aa-bb)
        radius = np.sqrt(.5*(aa+bb+np.hypot(aa-bb,2*ab)))
        principal = np.column_stack((np.cos(theta),np.sin(theta))) / radius[:,None]
        for key, bound, allowed in [('fixed4',best,(4,)), ('variableXY',best,(4,16,64)),
                                    ('variableWithMajorAxis',np.minimum(best,per_pixel(principal)),(4,16,64))]:
            pitch = np.ones(len(bound))
            for h in allowed:
                pitch[h*bound <= TOLERANCE] = h
            totals[key] += (area_i / pitch).sum()
            strides[key] += [np.sum(pitch == h) for h in (1,4,16,64)]
    if not area > 0:
        raise ValueError('No complete visible-projection candidates')
    return dict(inputBeams=len(records), recordSha256=sha256(source), completeFrontFacingInFrame=visited,
                nativeArea=area, normalizedArea={k:float(v/area) for k,v in totals.items()},
                countsByPitch={k:v.tolist() for k,v in strides.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--capture',nargs=2,action='append',metavar=('NAME','DIRECTORY'),default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = phase_sweep(args.output)
    if args.capture:
        summary['projectedAreaProxy'] = {name:projected_work(Path(path)) for name,path in args.capture}
    save_json(args.output/'bounds.json', summary)
    print(summary)
