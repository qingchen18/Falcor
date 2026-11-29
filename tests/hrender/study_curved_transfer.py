"""Frozen allocation policies on the public bumpy glass, including independent transport checks."""

import argparse
from time import perf_counter

import numpy as np

from curved_glass_transport import CONDITIONS, DEST, Glass, dr, mi, prepare_assets, unit
from study_path_allocation import Reconstruction, TIE_SEED, audit, cp, emitter_distances, field_stage
from study_six_ray_beams import save_json


CONTROLS = ('full','boundary','pilot','shuffled','uniform','oracle')


def hemispherical_check(scene):
    """Launch physically cosine-distributed photons without using the chart sampler or its Jacobian."""
    rng = np.random.default_rng(128613)
    tangent, bitangent = (mi.Vector3f(unit(x)) for x in scene.light_quad[1:])
    stats = np.zeros((2,2))
    depth_flux = np.zeros(9)
    depth_count = np.zeros(9, dtype='i8')
    outside = 0
    count = 32 * 2**18
    chart = scene.chart
    for _ in range(32):
        ru,rv,u,v = (mi.Float(x) for x in rng.random((4,2**18),dtype='f4'))
        radius = dr.sqrt(u)
        sine, cosine = dr.sincos(2*np.pi*v)
        d = tangent*(radius*cosine) + bitangent*(radius*sine) + scene.axis*dr.sqrt(1-u)
        origin = mi.Point3f(scene.light[0]+scene.light[1]*ru+scene.light[2]*rv)
        points, depth = scene.transport(mi.Ray3f(origin,d),mi.Float(scene.intensity*np.pi),8)
        t = dr.dot(chart[0]-origin,scene.axis)/dr.dot(d,scene.axis)
        delta = origin+d*t-chart[0]
        cu,cv = (dr.dot(delta,edge)/dr.squared_norm(edge) for edge in chart[1:])
        invalid = (depth>0) & ((cu<0)|(cv<0)|(cu>1)|(cv>1)|(t<=0))
        outside += int(dr.sum(mi.UInt32(invalid))[0])
        power = np.maximum(np.asarray(points.z),0).astype('f8')
        depths = np.asarray(depth)
        depth_count += np.bincount(depths,minlength=9)
        depth_flux += np.bincount(depths,weights=power,minlength=9)
        power[depths>4] = 0
        stats[0] += (power.sum(),np.sum(power**2))
        samples = (mi.Float(x) for x in rng.random((4,2**18),dtype='f4'))
        weight = np.maximum(np.asarray(scene.trace(*samples).z),0).astype('f8')
        stats[1] += (weight.sum(),np.sum(weight**2))
    mean = stats[:,0]/count
    se = np.sqrt((stats[:,1]/count-mean**2)/(count-1))
    z = (mean[0]-mean[1])/np.linalg.norm(se)
    if outside or abs(z)>5:
        raise ValueError(f'{scene.case}: chart support or radiant power mismatch: outside={outside}, z={z}')
    return dict(raysPerEstimator=count, chartOutsideHits=outside, hemisphereAndChartPower=mean.tolist(),
                standardErrors=se.tolist(), differenceInStandardErrors=float(z),
                countsByTransmissionDepth=depth_count.tolist(), powerByDepth=(depth_flux/count).tolist(),
                sixOrEightFractionAmongThroughEight=float(depth_flux[5:].sum()/depth_flux.sum()))


def branch_overlap(scene):
    # The same jittered direction-chart coordinates at every emitter isolate changes of path class.
    side = 256
    rng = np.random.default_rng(86321)
    i,j = np.indices((side,side)).reshape(2,-1)
    u,v = (mi.Float((cell+jitter)/side) for cell,jitter in zip((i,j),rng.random((2,side**2))))
    routes = []
    for light in range(64):
        a,b = divmod(light,8)
        _, depth = scene.transport(*scene.launch((a+.5)/8,(b+.5)/8,u,v),4)
        routes.append(np.asarray(depth).copy())
    routes = np.asarray(routes)
    # Matrix products count intersections exactly for 65,536 binary entries in float64.
    live = (routes>0).astype('f8')
    both = live @ live.T
    either = live.sum(1)[:,None]+live.sum(1)[None,:]-both
    same = np.zeros_like(both)
    for d in (2,4):
        mask = (routes==d).astype('f8')
        same += mask @ mask.T
    positions = np.array(np.unravel_index(np.arange(64),(8,8))).T/8
    dist = emitter_distances(scene.light_quad)
    same_chart = (positions*8).sum(1).astype(int)%2
    compatible = same_chart[:,None]==same_chart[None,:]
    bins=[]
    for lo,hi in ((0.,.25),(.25,.5),(.5,.75),(.75,1.)):
        take = compatible & (dist>lo) & (dist<=hi)
        bins.append(dict(lower=lo,upper=hi,pairs=int(take.sum()),
                         commonReachableOverUnion=float(both[take].sum()/either[take].sum()),
                         sameDepthOverUnion=float(same[take].sum()/either[take].sum())))
    assert [b['pairs'] for b in bins] == [532, 932, 492, 28]
    return dict(rays=int(routes.size), depthCounts={str(d):int((routes==d).sum()) for d in (0,2,4)},bins=bins)


def paired_timing(renderers, dest, repeats):
    pairs = [(64,m) for m in ('full','boundary','pilot','shuffled')] + [
        (q,m) for q in (32,48) for m in ('boundary','pilot')]
    rng = np.random.default_rng(774951)
    runs = {f'{name}-{q}': [] for q,name in pairs}
    schedule = []
    for cycle in range(repeats+3):
        sequence = []
        for idx in rng.permutation(len(pairs)):
            q,name = pairs[idx]
            key = f'{name}-{q}'
            row = renderers[q].run_frame(name,0)
            sequence.append(key)
            if cycle>=3:
                runs[key].append(row)
        schedule.append(sequence)
    rays = {}
    for q,name in pairs:
        dr.kernel_history_clear()
        with dr.scoped_set_flag(dr.JitFlag.KernelHistory,True):
            renderers[q].run_frame(name,0)
        batches = [int(op['size']) for op in dr.kernel_history() if op.get('uses_optix',False)]
        if sorted(batches)!=sorted({'full':[2600000],'boundary':[2081472,518528],
                                    'pilot':[2081472,128480,390048],'shuffled':[2081472,128480,390048]}[name]):
            raise AssertionError((name,q,batches))
        rays[f'{name}-{q}'] = batches
    save_json(dest/'timing.json',dict(samples=runs, orderByCycle=schedule, warmups=3, repeats=repeats,
              gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), opticalBatches=rays,
              scope='First physical trace through synchronized complete 1080p irradiance-flux film. No presentation.'))


def run_case(case, action, repeats):
    scene = Glass(case)
    dest = DEST/case
    def renderer(order, seed=TIE_SEED):
        return Reconstruction(case,order,seed,scene=scene,reference_path=dest)
    start = perf_counter()
    if action=='fields':
        field_stage(renderer(64),CONTROLS,9,dest)
        field_stage(renderer(48),('boundary','pilot'),9,dest)
        for q in (32,128):
            field_stage(renderer(q),('boundary','pilot'),1,dest)
        for seed in (19739,104729):
            field_stage(renderer(64,seed),('boundary','pilot','shuffled'),1,dest)
    elif action=='audit':
        audit(renderer(64),dest)
        save_json(dest/'optical-check.json',dict(independent=hemispherical_check(scene),routeOverlap=branch_overlap(scene)))
    elif action=='coarse':
        field_stage(renderer(64),('predicted',),9,dest)
    elif action=='timing':
        paired_timing({q:renderer(q) for q in (32,48,64)},dest,repeats)
    else:
        raise ValueError(action)
    print(case,action,f'{perf_counter()-start:.1f}s',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=CONDITIONS,nargs='+',default=CONDITIONS)
    parser.add_argument('--action',choices=('fields','audit','coarse','timing'),nargs='+',default=('fields','audit','coarse','timing'))
    parser.add_argument('--repeats',type=int,default=17)
    args=parser.parse_args()
    if args.repeats<1:
        parser.error('Positive timing repetitions required.')
    prepare_assets()
    mi.set_variant('cuda_ad_rgb')
    for case in args.case:
        for action in args.action:
            run_case(case,action,args.repeats)
