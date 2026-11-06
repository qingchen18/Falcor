"""E：直接对齐独立离线参考；各输出为本帧光子，不使用光照历史。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

from run_caustic_footprint_d import box, settings
from run_surface_flux_c1 import ROOT, RUNTIME, SEEDS, run, save, sha
from run_surface_boundary_c2 import clear_rolling

sys.path.insert(0, str(ROOT/'tools/quality'))
from analyze_images import read, srgb
from compare_box_ground_truth import metrics, REGIONS, Y

REFERENCE = Path('E:/HRenderResults/SSPM-Box-GT-20261104/gpu-65536-unlimited/reference-65536.exr')


def flags(mode, depth):
    value=settings('D')
    value[value.index('--photon-max-bounces')+1]=str(depth)
    return value+['--game-reference-alignment',str(mode)]


def verify_e(report, unused=None):
    assert report['gameS2']['referenceAlignment']==3
    assert report['photonMaxBounces']==24 and report['photonSequence']==2
    assert not report['referenceFilmMean']['enabled']
    assert not report['photonNoiseReduction']['imageDenoising']
    assert not report['photonNoiseReduction']['radianceHistory']


def capture(out, name, mode, depth=10, seed=1337, component='full'):
    extra=flags(mode,depth)+['--seed',str(seed)]
    if component!='full': extra+=['--'+component+'-only']
    report,temp=run(out,name,scene=box(out),extra=extra)
    assert report['gameS2']['referenceAlignment']==mode
    assert report['frames']==1 and not report['referenceFilmMean']['enabled']
    rgb=read(temp/'finalOutput.exr')
    assert np.isfinite(rgb).all() and rgb.min()>=0
    shutil.copy2(temp/'finalOutput.exr',out/(name+'.exr'))
    Image.fromarray(srgb(rgb)).save(out/(name+'.jpg'),quality=95,subsampling=0)
    clear_rolling(out)
    return rgb,report


def pilot(out):
    reference=read(REFERENCE)
    result={}
    for mode in range(4):
        name=['D-control','E-sequence','E-beam','E-both'][mode]
        rgb,report=capture(out,name,mode)
        result[name]=metrics(rgb,reference)
    original=read(Path('E:/HRenderResults/SSPM-Box-RT-20261104/D-full.exr'))
    current=read(out/'D-control.exr')
    result['DControlMaxAbsoluteDifference']=float(np.max(np.abs(original-current)))
    result['referenceSha256']=sha(REFERENCE)
    result['runtimeSha256']=sha(RUNTIME/'HRenderNew.exe')
    save(out/'pilot.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


CASES={'D':(0,10,2600000),'D24':(0,24,2600000),
       'E':(3,24,2600000),'E52':(3,24,5200000)}


def quality(out):
    reference=read(REFERENCE)
    results={}
    for name,(mode,depth,photons) in CASES.items():
        regions={k:[] for k in REGIONS}
        per_seed=[]
        for start in range(0,8,4):
            seeds=SEEDS[start:start+4]
            extra=flags(mode,depth)+['--game-evidence-seeds',','.join(map(str,seeds)),
                                   '--capture-frames','1,2,3']
            report,temp=run(out,f'{name}-{start}',scene=box(out),photons=photons,frames=4,extra=extra)
            assert report['gameS2']['referenceAlignment']==mode and report['photonMaxBounces']==depth
            assert not report['referenceFilmMean']['enabled']
            for i in range(4):
                folder=temp if i==3 else temp/f'frame-{i+1}'
                rgb=read(folder/'finalOutput.exr')
                assert np.isfinite(rgb).all() and rgb.min()>=0
                per_seed.append(metrics(rgb,reference))
                for key,(x,y,r,b) in REGIONS.items(): regions[key].append(rgb[y:b,x:r].copy())
                if start+i==0:
                    shutil.copy2(folder/'finalOutput.exr',out/(name+'.exr'))
                    Image.fromarray(srgb(rgb)).save(out/(name+'.jpg'),quality=95,subsampling=0)
            clear_rolling(out)
        aggregate={}
        for key,data in regions.items():
            a=np.stack(data).astype('f8'); x,y,r,b=REGIONS[key]; ref=reference[y:b,x:r].astype('f8')
            yy=a@Y; ry=ref@Y
            rg=a[...,0]-a[...,1]
            aggregate[key]={'meanYBias':float(yy.mean()/ry.mean()-1),
                'singleFrameRmsY':float(np.sqrt(np.mean((yy-ry)**2)/np.mean(ry*ry))),
                'seedSigmaY':float(np.sqrt(yy.var(0,ddof=1).mean())),
                'seedSigmaRG':float(np.sqrt(rg.var(0,ddof=1).mean())),
                'singleFrameBlock16RgError':float(np.mean([m[key]['block16AlbedoNormalizedRgRms'] for m in per_seed])),
                'zeroFraction':float((a.max(-1)<=0).mean())}
        results[name]={'mode':mode,'maxBounces':depth,'photonCount':photons,'seeds':SEEDS,
                       'regions':aggregate,'perSeed':per_seed}
        save(out/'quality.json',results)
        print(name+' '+json.dumps(aggregate),flush=True)


def performance(out):
    for name,(mode,depth,photons) in CASES.items():
        for repeat in range(2):
            run(out,f'{name}-{repeat}',scene=box(out),photons=photons,frames=192,capture=False,
                extra=flags(mode,depth)+['--profile-gpu','--benchmark-warmup','48'])


def motion(out):
    from run_view_stability_d import capture as motion_capture, ROUTES
    for name,(mode,depth,photons) in CASES.items():
        assert photons==2600000
        def verify(report, unused):
            assert report['gameS2']['referenceAlignment']==mode
            assert report['photonMaxBounces']==depth and report['photonSequence']==2
            assert not report['referenceFilmMean']['enabled']
        motion_capture(out,name,ROUTES,settings_override=flags(mode,depth),verify_override=verify)


def contracts(out):
    from run_view_stability_d import dynamic_scene
    dynamic_scene(out,settings_override=flags(3,24),verify_override=verify_e)
    report,_=run(out,'lifecycle',scene=box(out),frames=8,capture=False,
                 extra=flags(3,24)+['--exercise-lifecycle'])
    verify_e(report)
    assert report['lifecycleCompleted']
    # Mode 0 must remain the frozen D control after E is enabled in the latest launcher.
    rgb,_=capture(out,'D-parity',0)
    previous=read(Path('E:/HRenderResults/SSPM-Box-RT-20261104/D-full.exr'))
    delta=float(np.max(np.abs(rgb-previous)))
    assert delta<1e-5, delta
    save(out/'contracts.json',{'lifecycleCompleted':True,'DControlMaxAbsoluteDifference':delta})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['pilot','quality','performance','motion','contracts'],default='pilot')
    p.add_argument('--cases',nargs='+',choices=list(CASES),default=list(CASES))
    args=p.parse_args()
    args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    CASES={name:CASES[name] for name in args.cases}
    globals()[args.phase](args.output)
