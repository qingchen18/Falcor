"""阶段 B 的固定/可变引导对照。渲染器逐帧独立，统计与参考平均只在测试端完成。"""
import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from run_surface_boundary_c2 import clear_rolling
from run_surface_flux_c1 import ROOT, RUNTIME, rgba, run, save, sha, storage
from run_transport_consistency import AFLAGS, FLAGS


HOLDOUT = [104729, 65537, 8191, 12289]
REFERENCE = [40009, 50021, 60013, 70001]
LUMA = np.array([.2126, .7152, .0722])
WALL_Z = 3.365293502807617
CONTACT_Z = -.6087
Y = .9908999800682068
WALL = (880, 440, 1200, 760)
ROIS = {'wall': {'wall': WALL, 'smallBox': (355, 878, 611, 1038)},
        'contact': {'wall': WALL}, 'block': {'block': (880, 420, 1200, 740)}}


def fixture(out, name, position, target, source=None, extra_lines=(), up=(0, 1, 0), near_plane=.1):
    source = source or ROOT/'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'
    path = out/(name+'.pyscene')
    path.write_text('\n'.join(['from falcor import *', f'sceneBuilder.importScene({source.as_posix()!r})',
        *extra_lines, 'camera=Camera()', f'camera.position=float3{position}', f'camera.target=float3{target}',
        f'camera.up=float3{up}', f'camera.nearPlane={near_plane}', 'camera.focalLength=66', 'sceneBuilder.addCamera(camera)',
        'sceneBuilder.selectedCamera=camera', '']), encoding='utf-8')
    return path


def pose(out, name):
    if name == 'block':
        return fixture(out, name, (1.0259,.5755,.0405), (.0607,.5352,-.2179))
    z = WALL_Z if name == 'wall' else CONTACT_Z
    target_z = 2.3653008937835693 if name == 'wall' else z-1
    return fixture(out, name, (0, Y, z), (0, Y, target_z))


def flags(variant):
    return [*FLAGS, *AFLAGS, *(['--game-adaptive-guide'] if variant == 'B' else [])]


def verify(report, variant):
    guide = report['sspmNearGuiding']
    assert report['gameS2']['consistentTransport'] and report['gameS2']['cameraPolicy'] == 1
    assert report['gameS2']['adaptiveGuide'] == guide['adaptiveMixture'] == (variant == 'B')
    assert guide['actualTotalRays'] == report['photonCount']
    for lamp in guide['lights']:
        assert lamp['validCdf']
        expected = .75 if lamp['pilotHits'] else 0.
        if variant == 'B':
            t = min(1., math.sqrt(lamp['pilotHits']*lamp['occupiedBins'])/32)
            demand = 1. if guide.get('viewIndependentProposal') else guide['weightedNearDemand']
            expected *= demand*t*t*(3-2*t)
        assert abs(lamp['guideMixtureWeight']-expected) < 2e-6, (expected, lamp)
    return guide


def samples(out, location, variant, seeds, photons, component='both'):
    name = f'{location}-{variant}-{component}' + ('-reference' if seeds == REFERENCE else '')
    channel = {'both': [], 'global': ['--global-only'], 'caustic': ['--caustic-only']}[component]
    report, temp = run(out, name, scene=pose(out, location), frames=len(seeds), photons=photons,
        extra=[*flags(variant), *channel, '--game-evidence-seeds', ','.join(map(str, seeds)),
               '--capture-frames', ','.join(map(str, range(1, len(seeds))))])
    guide = verify(report, variant)
    assert report['photonNoiseReduction']['photonSeed'] == seeds[-1]
    result = {roi: [] for roi in ROIS[location]}
    for i in range(1, len(seeds)+1):
        frame = temp if i == len(seeds) else temp/f'frame-{i}'
        rgb = rgba(frame/'finalOutput.exr')[..., :3]
        assert np.isfinite(rgb).all() and rgb.min() >= 0
        for roi, (x,y,r,b) in ROIS[location].items():
            result[roi].append(rgb[y:b,x:r].copy())
        if i == 1 and seeds == HOLDOUT and component == 'both':
            with Image.open(frame/'desktop-preview.png') as image:
                image.convert('RGB').save(out/f'{location}-{variant}.jpg', quality=95)
    clear_rolling(out)
    return {roi: np.stack(values).astype('f8') for roi, values in result.items()}, guide


def describe(rgb, reference=None):
    y = rgb @ LUMA
    rg = rgb[...,0]-rgb[...,1]
    def deviation(signal):
        return float(np.sqrt(signal.var(axis=0, ddof=1).mean()))
    values = {'meanY':float(y.mean()), 'stdY':deviation(y), 'stdRG':deviation(rg),
              'zero':float(np.all(rgb <= 1e-8, axis=-1).mean()), 'seedMeans':y.mean(axis=(1,2)).tolist()}
    if reference is not None:
        truth = reference.mean(axis=0) @ LUMA
        values['relativeRmsToReferenceY'] = float(np.sqrt(np.mean((y-truth)**2)/np.mean(truth**2)))
        values['referenceMeanY'] = float(truth.mean())
    return values


def quality(out):
    results = {}
    for location in ROIS:
        reference, _ = samples(out, location, 'B', REFERENCE, 10400000)
        for component in (['both', 'global', 'caustic'] if location == 'wall' else ['both']):
            for variant in ['A', 'B']:
                rgb, guide = samples(out, location, variant, HOLDOUT, 2600000, component)
                results[f'{location}-{component}-{variant}'] = {
                    'regions': {roi:describe(a, reference[roi] if component == 'both' else None)
                                for roi, a in rgb.items()}, 'lastSeedGuide':guide}
                save(out/'quality.json', {'holdoutSeeds':HOLDOUT, 'referenceSeeds':REFERENCE, 'ROIs':ROIS,
                     'reference':'four independent 10.4M-path frames, same B estimator, CPU evaluation only', 'runs':results})
    for component, metric in [('both','stdY'), ('global','stdRG'), ('caustic','stdY')]:
        def wall(variant):
            return results[f'wall-{component}-{variant}']['regions']['wall'][metric]
        assert wall('B') < wall('A')
    a, b = (results['contact-both-'+v]['regions']['wall'] for v in 'AB')
    assert b['stdY'] < 1.05*a['stdY'] and abs(b['meanY']/a['meanY']-1) < .02


def contracts(out):
    # 同一画面、两盏灯。点光源能直达接收面，另一盏朝上且没有可命中的方向。
    plane = ROOT/'tests/hrender/fixtures/SurfaceArrivalFlat.pyscene'
    second = ["l=PointLight('Away')", 'l.position=float3(0,2,0)', 'l.direction=float3(0,1,0)',
              'l.openingAngle=.1', 'l.intensity=float3(16,12,8)', 'sceneBuilder.addLight(l)']
    scene = fixture(out,'two-lights',(0,.5,0),(0,0,0),plane,second,up=(0,0,-1))
    report, _ = run(out,'direct-and-empty',scene=scene,extra=flags('B'),capture=False)
    guide = verify(report,'B')
    assert len(guide['lights']) == 2
    assert any(l['directHits'] and not l['specularPrefixHits'] and l['guideMixtureWeight']>0 for l in guide['lights'])
    assert any(not l['pilotHits'] and l['guideMixtureWeight']==0 for l in guide['lights'])
    save(out/'two-lights.json',guide)


def wall_patch(folder):
    rgb = rgba(folder/'finalOutput.exr')[..., :3]
    p = rgba(folder/'gPosW.exr')
    # 相同世界坐标的后墙方块；用 8×8 个等面积小格抵消镜头变化带来的投影密度差异。
    u = (p[...,0]+.06)/.12
    v = (p[...,1]-Y+.06)/.12
    mask = (p[...,3]>.5)&(np.abs(p[...,2]+1)<.0001)&(u>=0)&(u<1)&(v>=0)&(v<1)
    bins = (u[mask]*8).astype(int)+8*(v[mask]*8).astype(int)
    counts = np.bincount(bins,minlength=64)
    sums = np.bincount(bins, weights=rgb[mask]@LUMA, minlength=64)
    means = np.divide(sums, counts, out=np.zeros(64), where=counts>0)
    return {'pixels':int(mask.sum()), 'cells':[float(m) if n else None for m,n in zip(means,counts)]}


def motion(out):
    result = {}
    frame_means = {}
    # 每条轨迹连续运行 81 帧；诊断每帧保留标量，仅在五个姿态读取世界坐标。
    dz = (CONTACT_Z-WALL_Z)/80
    for variant in 'AB':
        for direction in [1,-1]:
            trajectory, means = [], {}
            start = 0 if direction==1 else 80
            z = WALL_Z+start*dz
            key = f'dolly-{variant}-{direction}'
            scene = fixture(out,key,(0,Y,z),(0,Y,z-1))
            report, temp = run(out,key,scene=scene,frames=81,channels=['finalOutput','gPosW'],
                extra=[*flags(variant),'--camera-step-z',str(dz*direction),'--capture-frames','1,21,41,61',
                       '--game-roi-series'])
            assert abs(report['camera']['position'][2]-(z+80*dz*direction))<2e-5
            verify(report,variant)
            assert len(report['photonRoiFrames']) == 81
            for row in report['photonRoiFrames']:
                samples = np.asarray(row['values']) @ LUMA
                assert np.isfinite(samples).all()
                means[start+(row['frame']-1)*direction] = float(samples.mean())
            for f in (1,21,41,61,81):
                folder = temp if f==81 else temp/f'frame-{f}'
                snapshot = report if f==81 else json.loads((folder/'result.json').read_text(encoding='utf-8'))
                light = verify(snapshot,variant)
                trajectory.append({'step':start+(f-1)*direction,'guideMixture':light['guideMixtureWeight'],
                    'nearDemand':light.get('weightedNearDemand'),'pilotHits':light['lights'][0]['pilotHits'],
                    **wall_patch(folder)})
                if direction==1 and f==41:
                    with Image.open(folder/'desktop-preview.png') as image:
                        image.convert('RGB').save(out/f'dolly-mid-{variant}.jpg',quality=95)
            clear_rolling(out)
            result[f'{variant}:{direction}'] = trajectory
            save(out/'motion.json', result)
            assert len(means) == 81
            frame_means[f'{variant}:{direction}'] = [means[step] for step in range(81)]
            save(out/'motion-screen.json',frame_means)
            # 逐帧统计落盘成功后，释放原始 512 点 RGB 序列，保留相机、计数、计时和复现命令。
            del report['photonRoiFrames']
            report['retainedRoiSeries']={'file':'motion-screen.json','trajectory':f'{variant}:{direction}',
                                         'sampleCountPerFrame':512,'reduction':'mean linear Rec.709 luminance'}
            save(out/key/'result.json',report)


def performance(out):
    results = {}
    for name in ROIS:
        # 主要墙面测量交错 A/B、B/A 两轮，两个保护视角各测速一轮。
        for repeat in range(2 if name=='wall' else 1):
            for variant in ('AB' if repeat==0 else 'BA'):
                report, _ = run(out,f'perf-{repeat}-{name}-{variant}',scene=pose(out,name),
                    frames=96,capture=False,extra=[*flags(variant),'--profile-gpu','--benchmark-warmup','24'])
                verify(report,variant)
                rows=report['performance']['timingFrames']
                results.setdefault(f'{name}-{variant}',[]).extend(r['pipelineGpuMs'] for r in rows if r['frame']>24)
    save(out/'performance.json', {key:{'p50':float(np.median(v)),'p95':float(np.quantile(v,.95)),
         'samples':len(v),'pipelineGpuMs':v} for key,v in results.items()})


def clip_check(out):
    step=(CONTACT_Z-WALL_Z)/80
    z=WALL_Z+45*step
    result={}
    for plane in (.1,.01):
        name=f'clip-{plane:g}'
        scene=fixture(out,name,(0,Y,z),(0,Y,z-1),near_plane=plane)
        report,temp=run(out,name,scene=scene,frames=2,channels=['gPathInfo','gThp','gPosW'],
            extra=[*flags('B'),'--camera-step-z',str(step),'--capture-frames','1','--game-roi-series'])
        rows=[]
        for index,folder in enumerate([temp/'frame-1',temp]):
            path=rgba(folder/'gPathInfo.exr')[450:700:16,750:1250:16,0]
            throughput=rgba(folder/'gThp.exr')[450:700:16,750:1250:16,:3]
            hit=rgba(folder/'gPosW.exr')[450:700:16,750:1250:16]
            signals=np.array(report['photonRoiFrames'][index]['values']) @ LUMA
            snap=report if index else json.loads((folder/'result.json').read_text(encoding='utf-8'))
            rows.append({'z':snap['camera']['position'][2],'meanY':float(signals.mean()),
                         'medianPathLength':float(np.median(path)), 'medianCameraThroughput':float(np.median(throughput)),
                         'backWallFraction':float(((hit[...,3]>.5)&(np.abs(hit[...,2]+1)<.0001)).mean()),
                         'guideMixture':verify(snap,'B')['guideMixtureWeight']})
        result[str(plane)]=rows
        clear_rolling(out)
    save(out/'near-clip.json',result)


def summarize(out):
    def read(name):
        return json.loads((out/name).read_text(encoding='utf-8-sig'))
    quality_data = read('quality.json')
    camera = read('motion.json')
    screen = read('motion-screen.json')
    timings = read('performance.json')
    window = read('launcher.json')
    verify(window,'B')
    assert window['frames']==128 and window['width']==1920 and window['height']==1080
    assert window['photonCount']==2600000 and window['photonMaxBounces']==10
    assert not (window['denoise'] or window['vrEnabled'] or window['photonNoiseReduction']['radianceHistory'])
    intervals=[r['appFrameMs'] for r in window['performance']['appFrameIntervals'] if r['completedFrame']>24]
    assert len(intervals)>90
    runs=quality_data['runs']
    controls={}
    for name in ROIS:
        for region in ROIS[name]:
            key=name+'/'+region
            controls[key]={}
            for variant in 'AB':
                row=runs[name+'-both-'+variant]
                controls[key][variant]={**row['regions'][region],
                    'mixtureLastSeed':row['lastSeedGuide']['guideMixtureWeight']}
    jumps={}
    for key, values in screen.items():
        y=np.array(values)
        change=abs(np.diff(y))/np.maximum((y[:-1]+y[1:])*.5,1e-10)
        peak=int(np.argmax(change))
        jumps[key]={'p95RelativeStep':float(np.quantile(change,.95)),'maxRelativeStep':float(change[peak]),
                    'stepPair':[peak,peak+1]}
    common=np.logical_and.reduce([[v is not None for v in row['cells']]
                                  for trajectory in camera.values() for row in trajectory])
    world={key:[{'step':r['step'],'meanY':float(np.array(r['cells'],dtype='f8')[common].mean()) if common.any() else None,
        'guideMixture':r['guideMixture'],'nearDemand':r['nearDemand']} for r in rows] for key,rows in camera.items()}
    shader_files=['BoundaryTag.cs.slang','NearGuideCDF.cs.slang','NearGuide.slangh']
    source_hash={name:sha(ROOT/'Source/HRender/Shaders/SSPM'/name) for name in shader_files}
    assert source_hash=={name:sha(RUNTIME/'shaders/HRender/Shaders/SSPM'/name) for name in shader_files}
    result={'sourceBase':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'executableSha256':sha(RUNTIME/'HRenderNew.exe'),'shaderSha256':source_hash,
        'adapter':window['adapter'],'dimensions':[1920,1080],
        'comparison':'A fixed 75% when pilot has a proposal; B current-frame adaptive mixture capped at 75%',
        'photons':window['photonCount'],'bounces':window['photonMaxBounces'],'singleFrame':True,
        'denoising':False,'radianceHistory':False,'seeds':HOLDOUT,'referenceSeeds':REFERENCE,
        'reference':'same transport and B estimator, four independent 10.4M-path frames averaged only in the evaluator',
        'quality':controls,'components':{k:v['regions']['wall'] for k,v in runs.items()
            if k.startswith('wall-') and '-both-' not in k},
        'motion':{'poses':81,'sampledWorldPoses':5,'worldCommonCellsOf64':int(common.sum()),
            'worldMeans':world,'screenConsecutiveChanges':jumps,
            'scope':'actual camera motion; screen ROI includes legitimate perspective and optical changes'},
        'pipelineGpuMs':{k:{p:v[p] for p in ('p50','p95','samples')} for k,v in timings.items()},
        'window':{'pose':'front','frames':128,'samples':len(intervals),'p50Ms':float(np.median(intervals)),
            'p95Ms':float(np.quantile(intervals,.95)),'medianEquivalentFps':float(1000/np.median(intervals))},
        'twoLightContract':read('two-lights.json')}
    if (out/'frozen-a-check.json').is_file():
        result['frozenAComparison'] = read('frozen-a-check.json')
    if (out/'near-clip.json').is_file():
        result['nearPlaneDiagnostic'] = read('near-clip.json')
    save(out/'measurements.json',result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=['contracts','quality','motion','performance','clip','summary'])
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    {'contracts':contracts,'quality':quality,'motion':motion,'performance':performance,'clip':clip_check,'summary':summarize}[args.phase](out)
    print(f'{args.phase} complete, {storage(out)/2**20:.1f} MiB retained',flush=True)
