"""Replay the native screen groups on independently traced public caustic paths."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT/'build/windows-vs2022/bin/Release'
OUT = ROOT/'output/SSPM-Screen-Groups-20261129/public'
METHODS = ('individual', 'groups-fine', 'groups-coarse')
FILM = (1920, 1080)
LAUNCHES = 2_600_000


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def native_replay(scratch, destination, seed, moving, check=False):
    # This branch runs with the Python shipped with Falcor, on the same D3D12 device.
    sys.path[:0] = [str(RUNTIME/'python'), str(ROOT/'build/sspm-quality/pixel-flux-falcor-py310')]
    os.environ['PATH'] = os.pathsep.join(map(str, (RUNTIME,RUNTIME/'usd',RUNTIME/'pythondist',os.environ['PATH'])))
    import numpy as np
    import falcor as fc

    device = fc.Device(type=fc.DeviceType.D3D12)
    flags = fc.ResourceBindFlags.ShaderResource | fc.ResourceBindFlags.UnorderedAccess
    # Falcor's numpy upload requires a writable buffer; copy-on-write leaves the evidence on disk intact.
    data = np.load(scratch/'beams.npy', mmap_mode='c')
    n = len(data)
    power = data[:,13:16].sum(axis=0, dtype='f8')
    if not np.all(np.isfinite(power)) or min(power) <= 0:
        raise ValueError('Invalid input power.')
    views = read(scratch/'views.json')
    def structured(stride, count):
        return device.create_structured_buffer(stride, count, flags)
    world = structured(64,n)
    world.from_numpy(np.asarray(data))
    compact = structured(64,n)
    slots = 1 << (n-1).bit_length()
    keys, owners, order = structured(16,n), structured(4,slots), structured(4,n)
    args, draw = (device.create_buffer(32,flags) for _ in range(2))
    args.from_numpy(np.array([4,n,0,0,0,0,0,0],dtype='u4'))
    moments = device.create_buffer(n*32,flags)
    reset_owners = np.zeros(slots,'u4')
    reset_moments = np.zeros(8*n,'u4')
    gx = min(4096,(n+63)//64)
    gy = (n+64*gx-1)//(64*gx)
    quant = float(2**int(np.floor(59-np.log2(power[0]))))
    tables = []
    for exponent in range(8,18):
        count = 1 << exponent
        i = np.arange(count//2)
        r = np.sqrt(1-np.sqrt(1-(i+.5)/len(i)))
        angle = i*np.pi*(3-np.sqrt(5))
        xy = np.column_stack((r*np.cos(angle),r*np.sin(angle)))
        tables.append(np.vstack((xy,-xy)).astype('f4'))
    nodes = np.concatenate(tables)
    samples = structured(8,len(nodes))
    samples.from_numpy(nodes)
    shader = str(Path(__file__).with_name('ScreenGroupReplay.cs.slang'))
    result = {'inputSha256':hashlib.sha256(data).hexdigest(), 'incidentRGB':power.tolist(), 'paths':LAUNCHES,
              'beams':n,'adapter':device.info.adapter_name, 'views':{}}
    for method in METHODS:
        defines = {'HRENDER_WORLD_FOOTPRINT':'2', 'SCREEN_GROUPS':'1', 'SCREEN_GROUP_FINE':str(int(method=='groups-fine')),
                   'SCREEN_TILED':'0','SCANLINE_BAND_TILES':'16','SCANLINE_NATIVE':'0','SCANLINE_STATS':'0',
                   'SCANLINE_COMPUTE':'0','SCANLINE_RANGES':'0','SCANLINE_JOIN':'0'}
        def program(entry):
            return fc.ComputePass(device,file=shader,cs_entry=entry,shader_model=fc.ShaderModel.SM6_6,defines=defines)
        film = program('integrateFootprints')
        if method != 'individual':
            key,combine,export = map(program,('replayKeys','combineGroups','exportGroups'))
            key.globals.groupInput, key.globals.groupKeys = world,keys
            key.globals.ScanFrame.screenDim = fc.uint2(*FILM)
            key.globals.ScanFrame.sceneCenter = fc.float3(0)
            key.globals.ScanFrame.planeCellScale = 1.
            key.globals.Probe.beamCount = n
            for p in (combine,export):
                for name,buf in (('groupInput',world),('groupMoments',moments),('groupOrder',order),('groupDrawArgs',draw)):
                    p.globals[name] = buf
            combine.globals.groupKeys,combine.globals.groupOwners,combine.globals.groupInputArgs = keys,owners,args
            export.globals.compactBeams = compact
        film.globals.ScanFrame.screenDim = fc.uint2(*FILM)
        film.globals.Probe.fluxScale = quant
        film.globals.Probe.inverseMeanPhotonFlux = 0. if method=='individual' else n/power[0]
        film.globals.diskNodes = samples
        images = {}
        audit = result['views'][method] = []
        for j,view in enumerate(views if moving else views[:1]):
            p = film.globals.Probe
            for i in (0,1,3):
                p[f'row{i}'] = fc.float4(*view['matrix'][i])
            count = n
            rec = {'representatives':n, 'maxRelativeRGBLoss':0.}
            if method != 'individual':
                for i in range(4):
                    key.globals.Probe[f'row{i}'] = fc.float4(*view['matrix'][i])
                owners.from_numpy(reset_owners)
                moments.from_numpy(reset_moments)
                draw.from_numpy(np.array([4,0,0,0,0,0,0,0],dtype='u4'))
                key.execute(gx*64,gy,1)
                combine.execute(gx*64,gy,1)
                export.execute(gx*64,gy,1)
                device.end_frame()
                device.wait()
                count = int(draw.to_numpy().view('u4').ravel()[1])
                records = compact.to_numpy().view('f4').reshape(-1,16)[:count]
                if not (0<count<=n) or not np.isfinite(records).all():
                    raise ValueError('Invalid compacted buffer.')
                loss = np.max(abs(records[:,13:16].sum(axis=0,dtype='f8')/power-1))
                if loss > 2e-4:
                    raise ValueError(f'Compaction loses flux: {loss:g}')
                rec = {'representatives':count, 'maxRelativeRGBLoss':float(loss)}
                if check:
                    check_receiver_moments(data, records)
            audit.append(rec)
            w,h = view['size']
            target = device.create_buffer(w*h*8,flags)
            clear = np.zeros(w*h,'u8')
            film.globals.filmBeams = world if method=='individual' else compact
            film.globals.filmBits = target
            p.beamCount,p.roiSize,p.roiOrigin = count,fc.uint2(w,h),fc.uint2(*view['lo'])
            for sample_count in (256,1024):
                target.from_numpy(clear)
                p.integrationOrder = sample_count
                film.execute(32*min(4096,count),(count+4095)//4096,1)
                device.end_frame()
                device.wait()
                a = target.to_numpy().view('u8').reshape(h,w).astype('f8')/quant
                images[f'v{j}' if sample_count==256 else f'refined{j}'] = a.astype('f4')
        np.savez_compressed(destination/f'{method}-{seed}.npz',**images)
        print(method, audit[0], flush=True)
    save(destination/f'groups-{seed}.json',result)


def check_receiver_moments(original, compact):
    import numpy as np
    def per_surface(rows):
        surfaces = {}
        for b in rows:
            # This fixture uses integral plane distances and exact axis-aligned normals.
            k = (b[9].view('u4').item(), *b[10:13], round(float(b[:3] @ b[10:13])))
            surfaces.setdefault(k, []).append(b)
        return surfaces
    def moments(rows):
        values = np.asarray(rows, dtype='f8')
        centers, u, v = values[:,:3], values[:,3:6], values[:,6:9]
        rgb = values[:,13:16]
        w = rgb @ [.2126,.7152,.0722]
        def second(a):
            return np.einsum('n,ni,nj->ij',w,a,a)
        return np.r_[rgb.sum(axis=0), w@centers, (second(centers)+(second(u)+second(v))/6).ravel()]
    a,b = per_surface(original), per_surface(compact)
    if a.keys()!=b.keys() or len(compact)>=len(original)//2:
        raise AssertionError('Compaction did not preserve and merge the four receiver surfaces.')
    for k in a:
        np.testing.assert_allclose(moments(b[k]),moments(a[k]),rtol=2e-5,atol=2e-6)


def native_check():
    import numpy as np
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as d:
        scratch = Path(d)
        data = np.zeros((96,16),'f4')
        for i,b in enumerate(data):
            j = i//24
            b[0] = (2.04 if i%24>=12 else .005) + (i%3)*.0003
            b[1] = 2. if j==2 else 0.
            b[2] = -.007+(i%5)*.0002
            b[3:6] = [.083,0,.003]
            b[6:9] = [.004,0,.04]
            b[9] = np.uint32(2 if j==1 else 1).view('f4')
            b[11] = -1. if j==3 else 1.
            b[13+i%3] = .2+.07*(i%7)
        np.save(scratch/'beams.npy',data)
        save(scratch/'views.json',[{'matrix':[[.5,0,0,0],[0,0,.5,0],[0,1,0,0],[0,0,0,1]],
                                   'size':[40,64],'lo':[1880,508]}])
        cmd = [str(RUNTIME/'pythondist/python.exe'),str(Path(__file__).resolve()),'--replay',str(scratch),
               '--destination',str(scratch),'--seeds','0','--check']
        subprocess.run(cmd,check=True,timeout=120)
        energies = {}
        for method in METHODS:
            with np.load(scratch/f'{method}-0.npz') as image:
                energies[method] = float(image['refined0'].sum())
        if not energies['individual']>0 or any(abs(x/energies['individual']-1)>.03 for x in energies.values()):
            raise AssertionError(f'Offscreen-center footprint failed at the film edge: {energies}')
        save(OUT.parent/'boundary-check.json',{'edgeFlux':energies,'receiverMomentsVerified':True,
                                                'dispatch':read(scratch/'groups-0.json')['views']})


def run(case, seeds):
    from study_receiver_bandwidth import Glass, Samples, Transport, cp, mi, source, trace
    import numpy as np
    mi.set_variant('cuda_ad_rgb')
    scene = Transport(case) if case in ('mirror','slab') else Glass(case)
    src, dest = source(case), OUT/case
    dest.mkdir(parents=True,exist_ok=True)
    for index,seed in enumerate(seeds):
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            temp = Path(temp)
            save(temp/'views.json',read(src/'views.json'))
            points,jac = trace(scene,Samples(seed),True)
            if len(points)!=LAUNCHES:
                raise ValueError('The optical launch budget changed.')
            live = points[:,2]>0
            points,jac = points[live].get(),jac[live].get()
            # An undefined differential is the same point fallback as the individual control.
            jac[~np.isfinite(jac).all(axis=1)] = 0.
            world = np.zeros((len(points),16),'f4')
            world[:,[0,2]] = points[:,:2]
            world[:,[3,5,6,8]] = jac*np.sqrt(64/(np.pi*LAUNCHES))
            world[:,11] = 1.
            world[:,13:16] = points[:,2:3]/LAUNCHES
            np.save(temp/'beams.npy',world)
            del world,points,jac,live
            cp.get_default_memory_pool().free_all_blocks()
            cmd = [str(RUNTIME/'pythondist/python.exe'),str(Path(__file__).resolve()),'--replay',str(temp),
                   '--destination',str(dest),'--seeds',str(seed)]
            if index==0:
                cmd.append('--motion')
            with (dest/f'replay-{seed}.log').open('w',encoding='utf-8') as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
            print(case,seed,'finished',flush=True)
    score(case,seeds)


def score(case,seeds):
    import numpy as np
    from analyze_receiver_residual import camera_warps, fields, line_metrics, measure, norm
    from study_receiver_bandwidth import OUT as BANDWIDTH, source
    src,dest = source(case),OUT/case
    info = read(BANDWIDTH/case/'scores.json')
    ref = [(x+y)*.5 for x,y in zip(fields(src/'reference.npz','h0'),fields(src/'reference.npz','h1'))]
    masks = [m.astype(bool) for m in fields(src/'masks.npz')]
    warps = camera_warps(read(src/'views.json'),masks,ref)
    centers = info['reference']['centers']
    results = {'referencePathsPerHalf':info['reference']['pathsPerHalf'],'referenceProfiles':[line_metrics(ref[0],x) for x in centers],
               'centers':centers,'methods':{}}
    for method in METHODS:
        with np.load(dest/f'{method}-{seeds[0]}.npz') as z:
            frames = [z[f'v{i}']*m for i,m in enumerate(masks)]
            result = measure(frames,ref,masks[0],warps,centers)
            refined_frames = [z[f'refined{i}']*m for i,m in enumerate(masks)]
            refined = refined_frames[0]
            result.update(refinedL2=float(norm(refined-ref[0])/norm(ref[0])),
                          refinedMotion=measure(refined_frames,ref,masks[0],warps,centers)['yawAndTranslation'],
                          refinedProfiles=[line_metrics(refined,x) for x in centers],
                          quadratureChange=float(norm(refined-frames[0])/norm(ref[0])))
        if len(seeds)>1:
            with np.load(dest/f'{method}-{seeds[1]}.npz') as z:
                result['holdoutRefinedL2']=float(norm(z['refined0']*masks[0]-ref[0])/norm(ref[0]))
        results['methods'][method]=result
    save(dest/'scores.json',results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',nargs='+',choices=('mirror','slab','wide-blocked'),default=('mirror','slab','wide-blocked'))
    parser.add_argument('--seeds',nargs='+',type=int,default=(157231,621817))
    parser.add_argument('--replay',type=Path)
    parser.add_argument('--destination',type=Path)
    parser.add_argument('--motion',action='store_true')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.replay:
        native_replay(args.replay,args.destination,args.seeds[0],args.motion,args.check)
    elif args.check:
        native_check()
    else:
        for case in args.case:
            run(case,args.seeds)
