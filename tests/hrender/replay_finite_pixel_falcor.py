"""Run the fixed optical nodes through the project's native Falcor D3D12 compute passes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT/'build/windows-vs2022/bin/Release'
os.environ['PATH'] = os.pathsep.join(map(str,(RUNTIME,RUNTIME/'usd',RUNTIME/'pythondist',os.environ['PATH'])))
sys.path[:0] = [str(RUNTIME/'python'),str(ROOT/'build/sspm-quality/pixel-flux-falcor-py310')]
import numpy as np
import falcor as fc


def buffer(device,data,flags):
    packed = np.ascontiguousarray(data,dtype='f4')
    obj = device.create_structured_buffer(packed.strides[0],len(packed),flags)
    obj.from_numpy(packed)
    return obj


def replay(case,repeats,cas):
    folder = ROOT/'output/SSPM-Finite-Pixel-Flux-20261128'/case
    refs = ROOT/'output/SSPM-Receiver-Residual-20261128'/case
    records = json.loads((refs/'views.json').read_text(encoding='utf-8'))
    width,height = 1920,1080
    dev = fc.Device(type=fc.DeviceType.D3D12)
    profiler = dev.profiler
    profiler.enabled = True
    read = fc.ResourceBindFlags.ShaderResource
    rw = read|fc.ResourceBindFlags.UnorderedAccess
    entries = ('clearFilm','projectNodes','samplePhotons','slicePhotons')
    shader = Path(__file__).with_name('FinitePixelReplay.cs.slang')
    passes = [fc.ComputePass(dev,file=str(shader),cs_entry=n,shader_model=fc.ShaderModel.SM6_6,
                             defines={'FIXED64':'0' if cas else '1'}) for n in entries]
    clear,project,raw,slice_pass = passes
    with np.load(folder/'native-input.npz') as z:
        nodes = z['nodes']
        if nodes.shape!=(2_600_000,4):
            raise ValueError(nodes.shape)
        identity = hashlib.sha256(nodes.tobytes()).hexdigest()
        # All candidates carry nonnegative normalized source weights. Even if
        # every deposit hits one pixel, total incident power is bounded by max(p).
        flux_scale = float(2**int(np.floor(61-np.log2(max(1.,float(nodes[:,2].max()))))))
        world = buffer(dev,nodes,read)
        tables = {}
        for name in ('q16','q32','slice8'):
            table = z[name]
            padded = np.zeros((len(table),4),dtype='f4')
            padded[:,:table.shape[1]] = table
            tables[name] = (buffer(dev,padded,read),len(table))
    n = len(nodes)
    projected = dev.create_structured_buffer(16,n,rw)
    image = dev.create_buffer((4 if cas else 8)*width*height,rw)
    clear.globals.gFilm = image
    clear.globals.Params.gWidth, clear.globals.Params.gHeight = width,height
    project.globals.gWorld, project.globals.gNodes = world,projected
    project.globals.Params.gCount = n
    for p in (raw,slice_pass):
        p.globals.gNodes,p.globals.gFilm = projected,image
        p.globals.Params.gWidth,p.globals.Params.gHeight = width,height
        if not cas:
            p.globals.Params.gFluxScale = flux_scale

    def end_frame():
        dev.end_frame()
        dev.wait()
        profiler.end_frame()

    def draw(name, frame, grouped=False):
        r = np.asarray(records[frame]['matrix'])[[0,1,3]][:,[0,2,3]]
        m = np.stack(((width/2)*(r[0]+r[2]),(height/2)*(-r[1]+r[2]),r[2]))
        inv = np.linalg.inv(m)
        v = project.globals.Params
        v.gU,v.gV,v.gW = [fc.float3(*h) for h in m]
        suffix = '-'+name if grouped else ''
        with profiler.event('ClearProject'+suffix):
            clear.execute(width*height)
            project.execute(n)
        p = slice_pass if name=='slice8' else raw
        if name=='slice8':
            p.globals.Params.gWorldX, p.globals.Params.gWorldZ = fc.float3(*inv[0]), fc.float3(*inv[1])
        tab,count = tables[name]
        p.globals.gTable, p.globals.Params.gOrder = tab,count
        with profiler.event('PixelIntegral'+suffix):
            for light in range(0,64,8):
                p.globals.Params.gLightOffset = light
                p.execute(2*62*162*count*(4 if name=='slice8' else 1),8)
        if not grouped:
            end_frame()

    meta = {'backend':dev.info.api_name,'adapter':dev.info.adapter_name,'nodeCount':n,'nodesSHA256':identity,
            'accumulation':'fp32 CAS' if cas else 'native 64-bit fixed point atomic add','fluxScale':flux_scale,
            'scope':'Full 1080p projection, clear and optical reconstruction on resident traced nodes. No optical tracing, G-buffer or Present in these measurements.',
            'timings':{}, 'relativeToCUDA':{}}
    with np.load(refs/'masks.npz') as masks:
        # Each method is warmed once before sampling. Alternate the batches on the two scenes.
        methods = ('q16','slice8','q32') if case=='mirror' else ('q32','slice8','q16')
        for name in methods:
            for _ in range(3):
                draw(name,0)
            profiler.start_capture(repeats)
            walls = []
            for _ in range(repeats):
                start = perf_counter()
                draw(name,0)
                walls.append(1000*(perf_counter()-start))
            capture = profiler.end_capture()
            meta['timings'][name] = {'syncWallMs':walls, 'gpuMs':{k:v['records'] for k,v in capture['events'].items()
                                                                 if k.endswith('gpu_time')}}
            fields = {}
            controls = {'q16':'q16', 'q32':'q32-v1', 'slice8':'slice8-n8-t0.25'}
            differences = []
            with np.load(folder/(controls[name]+'.npz')) as cuda:
                for i,r in enumerate(records):
                    draw(name,i)
                    bits = image.to_numpy()
                    full = bits.view('f4') if cas else bits.view('u8').astype('f8')/flux_scale
                    full = full.reshape(height,width)
                    x,y = r['lo']; w,h = r['size']
                    fields[f'v{i}'] = full[y:y+h,x:x+w].copy()*masks[f'v{i}']
                    if f'v{i}' in cuda:
                        a = cuda[f'v{i}'].astype('f8')
                        diff = float(np.linalg.norm(fields[f'v{i}']-a)/np.linalg.norm(a))
                        if not np.isfinite(diff) or diff>.005:
                            raise ValueError(f'D3D12 / CUDA mismatch in {case} {name} view {i}: {diff}')
                        differences.append(diff)
            meta['relativeToCUDA'][name] = differences
            prefix = 'd3d12-' if cas else 'd3d12-fixed64-'
            np.savez_compressed(folder/f'{prefix}{name}.npz',**fields)
            print(case,name,'maximum CUDA difference',max(differences),'GPU',meta['timings'][name]['gpuMs'],flush=True)
    if not cas:
        # Every profiler frame contains all three algorithms. Vary their order so
        # clock changes and thermal effects are shared across the comparisons.
        rng = np.random.default_rng(128171)
        for cycle in range(3+repeats):
            if cycle==3:
                profiler.start_capture(repeats)
            for name in rng.permutation(('q16','q32','slice8')):
                draw(str(name),0,grouped=True)
            end_frame()
        grouped = profiler.end_capture()['events']
        meta['interleavedGpuMs'] = {k:v['records'] for k,v in grouped.items() if k.endswith('gpu_time')}
    (folder/('native.json' if cas else 'native-fixed64.json')).write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=('mirror','slab'),required=True)
    p.add_argument('--repeats',type=int,default=9)
    p.add_argument('--use-cas',action='store_true',help='Float32 compare-and-swap control for atomic contention.')
    args=p.parse_args()
    replay(args.case,args.repeats,args.use_cas)
