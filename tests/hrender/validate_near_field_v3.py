"""近景候选的距离、动态正确性与独立性能验证，不捕获性能过程图。"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np
from PIL import Image

from run_surface_flux_c1 import ROOT, SEEDS, fixture, run, rgba, save, storage
from run_surface_boundary_c2 import clear_rolling
from run_view_stability_v1 import identity
from run_near_field_v3 import FLAGS
from verify_realtime_evidence import percentile


def contracts(out,boundary=6,label=''):
    flags=[*FLAGS,'--game-surface-boundary',str(boundary)]
    prefix=label+'-' if label else ''
    def render(name,**kwargs):
        attempt=0;target=name
        while (out/target).exists():
            attempt+=1;target=f'{name}-retry{attempt}'
        return run(out,target,**kwargs)
    result={'surfaceBoundary':boundary}
    report,rolling=render(prefix+'contract-near-light-half',scene=out/'fixtures/close.pyscene',frames=2,
        extra=[*flags,'--light-change-at-frame','2','--light-scale','.5','--capture-frames','1'])
    a,b=[rgba(p)[...,:3].astype('f8') for p in [rolling/'frame-1/finalOutput.exr',rolling/'finalOutput.exr']]
    result['lightHalfRelativeL2']=float(np.linalg.norm(b-.5*a)/np.linalg.norm(.5*a))
    assert result['lightHalfRelativeL2']<3e-6
    if boundary==7:
        guide=report['sspmNearGuiding']
        assert guide['actualTotalRays']==guide['requestedTotalRays']==2600000
        assert guide['pilotRays']+guide['mainRays']==2600000
        assert all(row['validCdf'] for row in guide['lights'])
        result['guiding']=guide
    clear_rolling(out)
    _,rolling=render(prefix+'contract-near-water-warm',scene=out/'fixtures/near.pyscene',frames=2,
        extra=[*flags,'--water-change-at-frame','2','--water-deformation','.025','--capture-frames','1'])
    a,warm=[rgba(p)[...,:3].astype('f8') for p in [rolling/'frame-1/finalOutput.exr',rolling/'finalOutput.exr']]
    result['waterChangeMagnitude']=float(np.linalg.norm(warm-a)/np.linalg.norm(a))
    clear_rolling(out)
    _,rolling=render(prefix+'contract-near-water-cold',scene=out/'fixtures/near.pyscene',
        extra=[*flags,'--water-change-at-frame','1','--water-deformation','.025'])
    cold=rgba(rolling/'finalOutput.exr')[...,:3].astype('f8')
    result['waterWarmColdRelativeL2']=float(np.linalg.norm(warm-cold)/np.linalg.norm(cold))
    assert result['waterWarmColdRelativeL2']<3e-6 and result['waterChangeMagnitude']>.001
    clear_rolling(out)
    _,rolling=render(prefix+'contract-near-backlit',scene='tests/hrender/fixtures/AdaptiveThinSheetBacklight.pyscene',extra=flags)
    result['backlitMaxAbs']=float(abs(rgba(rolling/'finalOutput.exr')[...,:3]).max())
    assert result['backlitMaxAbs']==0
    clear_rolling(out)
    report,_=render(prefix+'contract-near-lifecycle',scene=out/'fixtures/close.pyscene',frames=6,
        capture=False,extra=[*flags,'--exercise-lifecycle'])
    result['lifecycleSize']=[report['width'],report['height']]
    assert result['lifecycleSize']==[317,191]
    save(out/(prefix+'contracts-progress.json'),result)
    # 已知解的独立场景：点光源照亮Lambert平面，检查绝对能量和距离一致性。
    probe_sets={}
    for distance in [.4,1.0]:
        scene=out/f'fixtures/{prefix}analytic-near-{distance}.pyscene'
        if not scene.exists():scene,_=fixture(out,f'{prefix}analytic-near-{distance}',distance=distance)
        samples=[]
        x,z=np.meshgrid(np.linspace(-.03,.03,17),np.linspace(-.03,.03,17))
        points=np.stack([x.ravel(),np.zeros(x.size),z.ravel(),np.ones(x.size)],-1)
        for batch in range(2):
            seeds=SEEDS[batch*4:batch*4+4]
            report,rolling=render(f'{prefix}contract-analytic-{distance}-b{batch}',scene=scene,frames=4,
                extra=[*flags,'--game-evidence-seeds',','.join(map(str,seeds)),
                       '--capture-frames','1,2,3'])
            clip=points@np.asarray(report['camera']['viewProjectionIndexedRows']).T
            q=clip[:,:2]/clip[:,3:]*[960.,-540.]+[959.5,539.5]
            base=np.floor(q).astype(int);fraction=q-base
            for frame in range(4):
                path=rolling/f'frame-{frame+1}/finalOutput.exr' if frame<3 else rolling/'finalOutput.exr'
                rgb=rgba(path)[...,:3]
                values=np.zeros((len(points),3),dtype='f8')
                for dy in range(2):
                    for dx in range(2):
                        weight=(fraction[:,0] if dx else 1-fraction[:,0])*(fraction[:,1] if dy else 1-fraction[:,1])
                        values+=rgb[base[:,1]+dy,base[:,0]+dx]*weight[:,None]
                samples.append(values)
            if batch==1:
                Image.open(rolling/'desktop-preview.png').convert('RGB').save(
                    out/f'{prefix}analytic-{distance}-single.jpg',quality=93)
            clear_rolling(out)
        probe_sets[str(distance)]=np.asarray(samples)
    expected=2./(4.+points[:,0]**2+points[:,2]**2)**1.5
    expected=expected[:,None]*np.asarray([16.,12.,8.])*np.asarray([.6,.4,.2])/np.pi
    measured=probe_sets['0.4'].mean((0,1));truth=expected.mean(0)
    result['analyticMeanRgb']=measured.tolist();result['analyticExpectedRgb']=truth.tolist()
    result['analyticMeanRelativeError']=(measured/truth-1).tolist()
    per_seed=probe_sets['0.4'].mean(1)/truth-1
    result['analyticRelativeStandardError']=(per_seed.std(0,ddof=1)/np.sqrt(8)).tolist()
    result['analyticDistanceRelativeL2']=float(np.linalg.norm(probe_sets['0.4']-probe_sets['1.0'])/np.linalg.norm(probe_sets['1.0']))
    close_mean=probe_sets['0.4'].mean((0,1));farther_mean=probe_sets['1.0'].mean((0,1))
    result['analyticDistanceRegionMeanRelativeL2']=float(np.linalg.norm(close_mean-farther_mean)/np.linalg.norm(farther_mean))
    result['analyticDistanceGateScope']='Compare region-mean energy; pointwise noise differs for the original pixel kernel and is reported separately, not required to match sample by sample.'
    result['analyticZeroProbeFraction']=float(np.all(probe_sets['0.4']==0,axis=-1).mean())
    np.savez_compressed(out/(prefix+'analytic-probes.npz'),close=probe_sets['0.4'],farther=probe_sets['1.0'],expected=expected)
    save(out/(prefix+'contracts-progress.json'),result)
    assert result['analyticDistanceRegionMeanRelativeL2']<.02
    if boundary==7:assert result['analyticZeroProbeFraction']==0
    save(out/(prefix+'contracts.json'),result)
    print(json.dumps(result),flush=True)


def performance(out,label,pose,boundary,window,photons=2600000):
    frames=480 if window else 128
    name=f'{label}-{pose}-'+('window' if window else 'gpu')
    if (out/(name+'-summary.json')).is_file():
        print('KEEP '+name,flush=True);return
    # 只检查已确认干扰本阶段的游戏；不结束或操作用户应用。
    game=subprocess.run(['C:/Program Files/PowerShell/7/pwsh.exe','-NoProfile','-Command',
        "$taskGame=Get-Process -Name 'DeltaForceClient-Win64-Shipping' -ErrorAction SilentlyContinue; if($taskGame){exit 2}; exit 0"],
        capture_output=True,timeout=15)
    if game.returncode:raise RuntimeError('Game process is running; this performance case was not started.')
    save(out/(name+'-source.json'),identity())
    report,_=run(out,name,scene=out/'fixtures'/(pose+'.pyscene'),frames=frames,photons=photons,
        capture=False,window=window,extra=[*FLAGS,'--game-surface-boundary',str(boundary),
        '--camera-step-z','.0001' if pose in ['near','close'] else '.001',
        *([] if window else ['--profile-gpu','--benchmark-warmup','32'])])
    assert report['sspm']['generatedFrames']==frames and report['photonMaxBounces']==10
    assert not report['referenceFilmMean']['enabled'] and not report['cutawayCamera']
    perf=report['performance']
    if window:values=[r['appFrameMs'] for r in perf['appFrameIntervals'] if r['completedFrame']>32]
    else:values=[r['pipelineGpuMs'] for r in perf['timingFrames'] if r['frame']>32]
    result={'label':label,'pose':pose,'surfaceBoundary':boundary,'photons':photons,'samples':len(values),
            'p50':percentile(values,.5),'p95':percentile(values,.95),'meanMs':statistics.mean(values),
            'resourceBytes':report['sspmSurfaceResources']['payloadBytes'],'boundary':report['surfaceBoundary']}
    if window:result['meanFps']=1000/statistics.mean(values)
    else:
        stages=[r for r in perf['sspmStages'] if r['frame']>32]
        result['stageP50Ms']={k:percentile([r[k] for r in stages],.5) for k in stages[0] if k!='frame'}
    assert result['boundary']['capacityOverflow']==0 and result['boundary']['planeSlotCollisions']==0
    save(out/(name+'-summary.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['boundary','stageP50Ms']}),flush=True)


def formal(out,boundary=6,label='v3'):
    for repeat in range(3):
        for pose in ['far','near','close','up']:
            choices=[('v2',4),(label,boundary)]
            if repeat%2:choices.reverse()
            for variant,mode in choices:
                performance(out,f'formal-r{repeat}-{variant}',pose,mode,False)
    for pose in ['far','near','close','up']:
        for variant,mode in [('v2',4),(label,boundary)]:
            performance(out,'formal-'+variant,pose,mode,True)
    storage(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['contracts','formal'],required=True)
    p.add_argument('--boundary',type=int,default=6);p.add_argument('--label',default='')
    a=p.parse_args();out=a.output.resolve()
    assert out.is_relative_to(Path('E:/HRenderResults').resolve())
    if a.phase=='contracts':contracts(out,a.boundary,a.label)
    else:formal(out,a.boundary,a.label or 'v3')
