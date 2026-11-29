"""Trace, allocate and integrate one public optical path class at a strict total candidate budget."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from path_allocation_geometry import CASES, DEST, FOLD, facet_matrix, make_scene
from receiver_residual_transport import RESULTS, dr, mi
from study_finite_pixel_flux import camera, cp, launch
from study_receiver_residual import GRIDS
from study_six_ray_beams import DIMENSIONS, PHOTON_COUNT, quadrature, read_json, save_json


PILOT_POLICIES = ('pilot', 'shuffled')
POLICIES = ('full', 'uniform', 'boundary', 'predicted', *PILOT_POLICIES, 'oracle')
MODES = {'uniform': 0, 'boundary': 1, 'predicted': 2, 'oracle': 3}
LIGHTS = 64
TIE_SEED = 4099
CURVE_ORDERS = (20,24,28,36,40,48,56)
I = np.int32


def reference_dir(case):
    return (DEST if case == 'fold' else RESULTS) / case


def camera_pair(record, case):
    slopes = (FOLD, -FOLD) if case == 'fold' else (0., 0.)
    return cp.asarray(np.stack([camera(dict(matrix=facet_matrix(record['matrix'], slope))) for slope in slopes]),
                      dtype='f4')


def optical(scene, light, u, v):
    i, j = light // 8, light % 8
    p = scene.trace((mi.Float64(i)+.5)/8, (mi.Float64(j)+.5)/8, u, v)
    dr.eval(p)
    dr.sync_thread()
    return cp.stack([cp.from_dlpack(a) for a in (p.x, p.y, p.z)], axis=1)


def dimensions(light, dims):
    odd = (light//8 + light%8) % 2 != 0
    return dr.select(odd, dims[1], dims[0]), dr.select(odd, dims[0], dims[1])


def grid_trace(scene, dims):
    per_light = (2*dims[0]+1)*(2*dims[1]+1)
    idx = dr.arange(mi.UInt32, LIGHTS*per_light) + dr.opaque(mi.UInt32, 0)
    light = idx // per_light
    rows, cols = dimensions(light, dims)
    row, col = idx % per_light // (2*cols+1), idx % per_light % (2*cols+1)
    return optical(scene, light, mi.Float(mi.Float64(row)/(2*rows)), mi.Float(mi.Float64(col)/(2*cols)))


def interior_trace(scene, dims, ids, uv=None):
    # The independent randomly placed audit rays and the real refinement rays share only coordinates/transforms.
    cp.cuda.get_current_stream().synchronize()
    idx = mi.UInt32(ids) + dr.opaque(mi.UInt32, 0)
    tri, child = idx // 4, idx % 4
    light, local = tri // (2*dims[0]*dims[1]), tri % (2*dims[0]*dims[1])
    rows, cols = dimensions(light, dims)
    side = local % 2
    if uv is None:
        b = dr.select(child==1, 4., dr.select(child==3, 2., 1.))/mi.Float64(6.)
        c = dr.select(child==2, 4., dr.select(child==3, 2., 1.))/mi.Float64(6.)
    else:
        # Transform local child barycentrics to the parent, using the same corner winding as the renderer.
        u, v = (mi.Float64(cp.ascontiguousarray(uv[:,k])) for k in range(2))
        b = dr.select(child==0,.5*u,dr.select(child==1,1-.5*(u+v),dr.select(child==2,.5*v,.5*(1-v))))
        c = dr.select(child==0,.5*v,dr.select(child==1,.5*u,dr.select(child==2,1-.5*(u+v),.5*(u+v))))
    s = mi.Float64(side)
    u = (mi.Float64(local//2//cols) + s + (1-2*s)*b) / rows
    v = (mi.Float64(local//2%cols) + s + (1-2*s)*c) / cols
    return optical(scene, light, mi.Float(u), mi.Float(v))


def row_selection(keys, per_light):
    # Unique hash tie breaks make the selected set independent of sort stability.
    local = cp.argsort(keys.reshape(LIGHTS,-1), axis=1)[:,-per_light:].astype('u4')
    return (local + cp.arange(LIGHTS,dtype='u4')[:,None] * np.uint32(keys.size//LIGHTS)).ravel()


def gpu_interval(func):
    a, b = cp.cuda.Event(), cp.cuda.Event()
    a.record()
    result = func()
    b.record()
    b.synchronize()
    return result, float(cp.cuda.get_elapsed_time(a,b))


def wall_interval(func):
    cp.cuda.get_current_stream().synchronize()
    start = perf_counter()
    result = func()
    cp.cuda.get_current_stream().synchronize()
    return result, 1000*(perf_counter()-start)


class BoundarySelection:
    """Exact three-class selection for the geometric control, without sorting the grid each frame."""
    def __init__(self, module, dims, seed):
        self.labels,self.counts,self.scatter=[module.get_function(k) for k in
                                             ('boundaryLabels','boundaryCounts','boundaryScatter')]
        self.items=8*dims[0]*dims[1]
        self.tiles=(self.items+255)//256
        ids=np.arange(LIGHTS*self.items,dtype='u4').reshape(LIGHTS,self.items)
        hashed=ids^np.uint32(seed)
        hashed=(hashed^(hashed>>16))*np.uint32(0x7feb352d)
        hashed=(hashed^(hashed>>15))*np.uint32(0x846ca68b)
        hashed^=hashed>>16
        self.order=cp.asarray(np.take_along_axis(ids,np.argsort(hashed,axis=1)[:,::-1],axis=1))

    def select(self, nodes, dims, quota):
        labels=cp.empty(LIGHTS*self.items,'u1')
        counts=cp.empty((LIGHTS,self.tiles,2),'i4')
        picked=cp.empty(LIGHTS*quota,'u4')
        launch(self.labels,len(labels)//4,(nodes,*map(I,dims),labels))
        self.counts((self.tiles,LIGHTS),(256,),(labels,self.order,I(self.items),counts))
        prefix=cp.ascontiguousarray(cp.cumsum(counts,axis=1,dtype='i4'))
        self.scatter((self.tiles,LIGHTS),(256,),(labels,self.order,I(self.items),I(quota),prefix,picked))
        return picked


class Pilots:
    """One real interior observation for every chart coordinate in each lattice orientation."""
    def __init__(self, dims, seed):
        n=8*dims[0]*dims[1]
        ids=np.arange(LIGHTS)
        parity=(ids//8 + ids%8)%2
        owners=np.random.default_rng(seed).permutation(n) % (LIGHTS//2)
        local=np.arange(n)
        assigned=np.concatenate([ids[parity==o][owners]*n+local for o in range(2)])
        self.ids=cp.asarray(assigned.astype('u4'))
        self.owner=cp.asarray(owners.astype('i4'))
        self.parity=cp.asarray(parity.astype('i4'))
        self.slot=cp.asarray((ids//2).astype('i4'))
        self.count=cp.asarray(np.bincount(assigned//n,minlength=LIGHTS).astype('i4'))
        self.offset=cp.asarray((ids*n).astype('u4'))[:,None]
        self.shuffle=cp.asarray(np.random.default_rng(531019).permutation(n).astype('u4'))
        self.n=n

    def allocate(self, study, nodes, truth, dims, per_light, shuffled):
        # All emitters of the same orientation reuse this ranking. Skip their own already-paid pilots.
        keys=cp.empty(len(self.ids),'u8')
        launch(study.pilot_keys,len(keys),(nodes,truth,self.ids,I(len(keys)),*map(I,dims),np.uint32(study.seed),keys))
        ordered=cp.argsort(keys.reshape(2,self.n),axis=1)[:,-per_light:][:,::-1].astype('u4')
        if shuffled:
            # Same pilots and rank histogram. Break only the spatial correspondence being tested.
            ordered=self.shuffle[ordered]
        local=ordered[self.parity]
        eligible=self.owner[local]!=self.slot[:,None]
        keep=eligible & (cp.cumsum(eligible,axis=1,dtype='i4') <= (per_light-self.count)[:,None])
        return (local+self.offset)[keep]


class Reconstruction:
    def __init__(self, case, order, seed, *, scene=None, reference_path=None):
        self.scene = make_scene(case) if scene is None else scene
        self.case, self.order, self.seed = case, order, seed
        self.reference_path = reference_dir(case) if reference_path is None else reference_path
        self.records = read_json(self.reference_path/'views.json')
        self.matrices = [camera_pair(rec, case) for rec in self.records]
        self.quad = cp.asarray(quadrature(order//2), dtype='f4')
        source = Path(__file__).with_name('path_allocation.cu').read_text(encoding='utf8')
        module = cp.RawModule(code=source, options=('--std=c++14',))
        self.rank, self.prepare, self.film, self.probe = [module.get_function(k) for k in
                                                        ('priorities','prepare','film','probe')]
        self.pilot_keys = module.get_function('pilotKeys')
        self.image = cp.empty(DIMENSIONS[::-1], 'f8')
        self.empty = cp.zeros((1,3), 'f4')
        self.uniform = None
        self.pilots = Pilots(GRIDS['80'],seed)
        self.boundaries = BoundarySelection(module,GRIDS['80'],seed)

    def rank_cells(self, nodes, dims, name, known=None):
        count = 8*LIGHTS*dims[0]*dims[1]
        keys = cp.empty(count, 'u8')
        launch(self.rank,count,(nodes, self.empty if known is None else known, *map(I,dims),
                                I(MODES[name]),np.uint32(self.seed),keys))
        return keys

    def pick(self, nodes, dims, policy, per_light, known):
        if policy=='boundary':
            return self.boundaries.select(nodes,dims,per_light)
        if policy=='uniform':
            if self.uniform is None:
                self.uniform=cp.ascontiguousarray(self.boundaries.order[:,:per_light]).ravel()
            return self.uniform
        return row_selection(self.rank_cells(nodes,dims,policy,known),per_light)

    def build(self, nodes, centers, dims, refined):
        total = 8*LIGHTS*dims[0]*dims[1]
        patches = cp.empty((total,19), 'f4')
        launch(self.prepare,total,(nodes,centers,I(refined),*map(I,dims),patches))
        return patches

    def render(self, patches, view):
        total = len(patches)
        self.image.fill(0)
        # Bound a single dispatch on Windows even for the high-order convergence test.
        for first in range(0,total,65536):
            self.film((min(65536,total-first),),(128,),
                      (patches,I(first),self.quad,I(len(self.quad)),I(total),self.matrices[view],
                       *map(I,DIMENSIONS),self.image))

    def path_model(self, policy, known=None):
        dims = GRIDS['full' if policy=='full' else '80']
        per_light = (2*dims[0]+1)*(2*dims[1]+1)
        interior = PHOTON_COUNT//LIGHTS - per_light
        assert LIGHTS*(interior+per_light)==PHOTON_COUNT
        nodes, base_ms = wall_interval(lambda: grid_trace(self.scene,dims))
        stage = {'baseTraceWall':base_ms, 'selectGPU':0., 'pilotTraceWall':0., 'interiorTraceWall':0., 'scatterGPU':0.}
        selected, centers = None, self.empty
        if interior:
            if policy in PILOT_POLICIES:
                witness, stage['pilotTraceWall'] = wall_interval(lambda: interior_trace(self.scene,dims,self.pilots.ids))
                tail, stage['selectGPU'] = gpu_interval(
                    lambda: self.pilots.allocate(self,nodes,witness,dims,interior,policy=='shuffled'))
            else:
                tail, stage['selectGPU'] = gpu_interval(lambda: self.pick(nodes,dims,policy,interior,known))
            points, stage['interiorTraceWall'] = wall_interval(lambda: interior_trace(self.scene,dims,tail))
            selected = cp.concatenate((self.pilots.ids,tail)) if policy in PILOT_POLICIES else tail
            if len(selected)!=LIGHTS*interior:
                raise AssertionError((policy,len(selected),LIGHTS*interior))

            def scatter():
                values = cp.empty((8*LIGHTS*dims[0]*dims[1],3),'f4')
                values[:,2] = -2
                values[tail] = points
                if policy in PILOT_POLICIES:
                    values[self.pilots.ids] = witness
                return values
            centers, stage['scatterGPU'] = gpu_interval(scatter)
        patches, stage['prepareGPU'] = gpu_interval(lambda: self.build(nodes,centers,dims,interior>0))
        return patches, selected, nodes, stage

    def run_frame(self, policy, view, known=None):
        begin = perf_counter()
        patches, selected, nodes, stage = self.path_model(policy,known)
        _, stage['filmGPU'] = gpu_interval(lambda: self.render(patches,view))
        stage['endToEndWall'] = 1000*(perf_counter()-begin)
        return stage

    def oracle_input(self):
        dims = GRIDS['80']
        return interior_trace(self.scene,dims,cp.arange(8*LIGHTS*dims[0]*dims[1],dtype='u4'))


def field_stage(study, policies, views, dest):
    known = study.oracle_input() if 'oracle' in policies else None
    with np.load(study.reference_path/'masks.npz') as masks:
        for policy in policies:
            frames, times = {}, []
            for frame in range(views):
                times.append(study.run_frame(policy,frame,known if policy=='oracle' else None))
                record = study.records[frame]
                x,y = record['lo']
                w,h = record['size']
                v = study.image[y:y+h,x:x+w].get()
                assert np.isfinite(v).all() and v.min()>=0
                frames[f'v{frame}'] = (v*masks[f'v{frame}']).astype('f4')
            name = f'{policy}-q{study.order}-v{views}-s{study.seed}'
            np.savez_compressed(dest/(name+'.npz'),**frames)
            save_json(dest/(name+'.json'),{'policy':policy,'order':study.order,'frames':times,'asset':study.scene.asset_id,
                'nodeRays':PHOTON_COUNT if policy=='full' else 2081472,'extraRays':0 if policy=='full' else 518528,
                'offlineSelectionRays':len(known) if policy=='oracle' else 0,'film':DIMENSIONS,
                'fullFilmEachFrame':True,'denoising':False,'lightingHistory':False})
            print(study.case,name,round(times[-1]['endToEndWall'],2),float(frames['v0'].sum()),flush=True)


def benchmark(study, policies, repeats, dest):
    if 'oracle' in policies:
        raise ValueError('The offline oracle cannot enter the equal-budget timing table.')
    rng = np.random.default_rng(14791)
    results = {p:[] for p in policies}
    for cycle in range(3+repeats):
        for p in rng.permutation(policies):
            values = study.run_frame(p,0)
            if cycle>=3:
                results[p].append(values)
    history = {}
    for p in policies:
        dr.kernel_history_clear()
        with dr.scoped_set_flag(dr.JitFlag.KernelHistory, True):
            study.run_frame(p,0)
        rows = [dict(lanes=int(k['size']),ms=float(k['execution_time']))
                for k in dr.kernel_history() if k.get('uses_optix',False)]
        expected = [PHOTON_COUNT] if p=='full' else [2081472,518528]
        if p in PILOT_POLICIES:
            expected = [2081472,128480,390048]
        if sorted(r['lanes'] for r in rows)!=sorted(expected):
            raise AssertionError((p,rows,expected))
        history[p]=rows
    save_json(dest/f'timing-q{study.order}.json',{'gpu':cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        'repeats':repeats,'warmupCycles':3,'shuffleSeed':14791,'samples':results,'optixAudit':history,
        'boundarySelection':'exact three-class GPU histogram and prefix scan, fixed tie order',
        'scope':'Fresh physical rays to synchronized 1080p flux film, including selection. No swapchain or RGB shading.'})
    print(study.case,'timings',{p:round(float(np.median([x['endToEndWall'] for x in seq])),2)
                                  for p,seq in results.items()},flush=True)


def emitter_distances(light_quad):
    i,j=np.divmod(np.arange(LIGHTS),8)
    _,du,dv=light_quad
    offsets=((i[:,None]-i[None,:])[:,:,None]*du + (j[:,None]-j[None,:])[:,:,None]*dv)/8
    diagonal=max(np.linalg.norm(du+dv),np.linalg.norm(du-dv))
    # Equal distances on an emitter grid must land in the same closed-upper bin at every physical scale.
    return np.round(np.linalg.norm(offsets,axis=-1)/diagonal,12)


def transfer_from_keys(keys, independent, light_quad):
    """Score each donor's top-ranked cells at the target, both at centers and at independent interior samples."""
    ranked=row_selection(keys,8102).get().reshape(LIGHTS,-1)
    loss=(keys>>np.uint64(32)).astype('u4').view('f4').get().reshape(LIGHTS,-1).astype('f8')
    area=loss.shape[1]
    pick=np.zeros_like(loss)
    np.put_along_axis(pick,ranked % area,1.,axis=1)
    center=pick @ loss.T
    random=independent.reshape(LIGHTS,-1).astype('f8')
    interior=pick @ random.T
    ids=np.arange(LIGHTS)
    i,j=np.divmod(ids,8)
    distance=emitter_distances(light_quad)
    compatible=((i+j)[:,None]-(i+j)[None,:])%2==0
    bins=[]
    for lo,hi in ((0.,.25),(.25,.5),(.5,.75),(.75,1.)):
        a,b=np.nonzero(compatible & (distance>lo) & (distance<=hi))
        if not len(a):
            continue
        bins.append({'lower':lo,'upper':hi,'orderedPairs':len(a),
            'centerLossCapture':float(center[a,b].sum()/loss.sum(axis=1)[b].sum()),
            'ownCenterCaptureRatio':float(center[a,b].sum()/center[b,b].sum()),
            'independentInteriorLossCapture':float(interior[a,b].sum()/random.sum(axis=1)[b].sum()),
            'ownCenterRankingOnIndependentRatio':float(interior[a,b].sum()/interior[b,b].sum())})
    if sum(v['orderedPairs'] for v in bins)!=LIGHTS*(LIGHTS//2-1):
        raise AssertionError('Missing an emitter pair.')
    return {'distanceUnit':'fraction of physical emitter diagonal; ordered pairs within the same source chart',
            'spatialFraction':8102/area,'ownCenterLossCapture':float(np.trace(center)/loss.sum()),
            'ownIndependentInteriorLossCapture':float(np.trace(interior)/random.sum()),'bins':bins}


def transfer_audit(study, nodes, known, independent):
    keys=study.rank_cells(nodes,GRIDS['80'],'oracle',known)
    return transfer_from_keys(keys,independent,study.scene.light_quad)


def audit(study, dest):
    dims=GRIDS['80']
    n=8*LIGHTS*dims[0]*dims[1]
    ids=cp.arange(n,dtype='u4')
    uv=cp.random.RandomState(73191).random_sample((n,2), dtype=cp.float32)
    uv=cp.ascontiguousarray(cp.where(uv.sum(axis=1)[:,None]>1,1-uv,uv))
    truth=interior_trace(study.scene,dims,ids,uv)
    known=study.oracle_input()
    nodes=grid_trace(study.scene,dims)
    base=study.build(nodes,study.empty,dims,False)
    with np.load(study.reference_path/'masks.npz') as z:
        visible=cp.asarray(z['v0'],dtype='u1')

    def probe(patches):
        out=cp.empty((n,4),'f4')
        launch(study.probe,n,(nodes,patches,truth,uv,study.matrices[0],visible,*map(I,dims),I(n),I(1),out))
        return out.get()

    def stats(v):
        both=v[:,1]>=0
        weight=v[both,2].astype('f8')
        return {'meanDiscrepancy':float(v[:,0].mean(dtype='f8')), 'commonVisible':int(both.sum()),
                'trueVisible':int((v[:,2]>0).sum()), 'pixelErrorP50P90P99':np.quantile(v[both,1],[.5,.9,.99]).tolist(),
                'weightedPixelError':float(np.average(v[both,1],weights=weight)),
                'hitDisagreement':float(v[:,3].mean(dtype='f8'))}

    base_probe=probe(base)
    del base
    entries={'reducedGridWithoutRefinement':stats(base_probe)}
    transfer=transfer_audit(study,nodes,known,base_probe[:,0])
    facet_masks=[]
    if study.case=='fold':
        x=truth[:,0].get()
        facet_masks=[(base_probe[:,2]>0)&sign for sign in (x<0,x>=0)]
    for policy in POLICIES[1:]:
        patches, chosen, _, _=study.path_model(policy,known if policy=='oracle' else None)
        measured=probe(patches)
        index=chosen.get()
        assert len(np.unique(index))==518528
        entries[policy]=dict(stats(measured), selectedIndependentDiscrepancyFraction=float(
            base_probe[index,0].sum(dtype='f8')/base_probe[:,0].sum(dtype='f8')))
        entries[policy]['selectedVisibleFacetDiscrepancyFraction']=[
            float(base_probe[index,0][m[index]].sum(dtype='f8')/base_probe[m,0].sum(dtype='f8')) for m in facet_masks]
        del patches
    save_json(dest/'audit.json',{'randomIndependentRays':n,'centerOracleRays':n,'randomSeed':73191,
        'fractionOfChildrenSelected':518528/n,'metrics':entries,'allPairsTransfer':transfer,
        'scope':'One held-out uniform interior point per reduced-grid child. Oracle consumes all true centers only for ranking.'})
    print(study.case,'held-out interior probes',entries,flush=True)


def suite(case, dest, repeats):
    primary=Reconstruction(case,64,TIE_SEED)
    field_stage(primary,POLICIES,9,dest)
    audit(primary,dest)
    benchmark(primary,POLICIES[:-1],repeats,dest)
    del primary
    for order in (16,32,128):
        control=Reconstruction(case,order,TIE_SEED)
        field_stage(control,POLICIES,1,dest)
        if order!=128:
            benchmark(control,('full','boundary','pilot'),repeats,dest)
        del control
    for seed in (19739,104729):
        control=Reconstruction(case,64,seed)
        field_stage(control,('uniform','boundary','pilot','shuffled'),1,dest)
        del control


def cost_curve(case, dest, repeats):
    for q in CURVE_ORDERS:
        ctrl=Reconstruction(case,q,TIE_SEED)
        field_stage(ctrl,('boundary','pilot'),9 if q==48 else 1,dest)
        benchmark(ctrl,('boundary','pilot'),repeats,dest)
        del ctrl
    ctrl=Reconstruction(case,32,TIE_SEED)
    field_stage(ctrl,('boundary','pilot'),9,dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--action', choices=('fields','timing','audit','suite','curve'), default='fields')
    parser.add_argument('--order', type=int, choices=sorted((16,32,64,128,*CURVE_ORDERS)), default=64)
    parser.add_argument('--views', type=int, choices=(1,9), default=9)
    parser.add_argument('--seed', type=int, default=TIE_SEED)
    parser.add_argument('--methods', nargs='+', choices=POLICIES)
    parser.add_argument('--repeats', type=int, default=9)
    args=parser.parse_args()
    if args.repeats<1:
        parser.error('At least one measured cycle is required.')
    mi.set_variant('cuda_ad_rgb')
    dest=DEST/args.case
    dest.mkdir(parents=True,exist_ok=True)
    if args.action=='suite':
        suite(args.case,dest,args.repeats)
        raise SystemExit(0)
    if args.action=='curve':
        cost_curve(args.case,dest,args.repeats)
        raise SystemExit(0)
    renderer=Reconstruction(args.case,args.order,args.seed)
    if args.action=='fields':
        field_stage(renderer,args.methods or POLICIES,args.views,dest)
    elif args.action=='timing':
        benchmark(renderer,args.methods or POLICIES[:-1],args.repeats,dest)
    else:
        audit(renderer,dest)
