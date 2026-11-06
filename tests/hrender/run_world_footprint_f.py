"""F：世界表面焦散核。同机位、同光子预算、单帧；E 保持可复现。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from run_reference_alignment_e import flags as e_flags, REFERENCE
from run_caustic_footprint_d import box, ridges, crossing_width
from run_surface_flux_c1 import ROOT, RUNTIME, SEEDS, run, save, sha
from run_surface_boundary_c2 import clear_rolling
from analyze_images import read, srgb
from compare_box_ground_truth import metrics, REGIONS, Y


def flags(mode, depth=24):
    return e_flags(3, depth)+['--game-world-footprint', str(mode)]


def verify(report, mode):
    assert report['gameS2']['worldFootprint']==mode
    assert report['gameS2']['referenceAlignment']==3 and report['photonMaxBounces']==24
    assert report['photonSequence']==2 and not report['referenceFilmMean']['enabled']
    assert not report['photonNoiseReduction']['imageDenoising']
    assert not report['photonNoiseReduction']['radianceHistory']
    assert report['surfaceBoundary']['beamRecordsOverflow']==0


def capture(out, name, mode, seed=1337, component='full'):
    extra=flags(mode)+['--seed',str(seed),'--game-statistics-mode','2']
    if component!='full': extra+=['--'+component+'-only']
    report,temp=run(out,name,scene=box(out),extra=extra)
    verify(report,mode)
    rgb=read(temp/'finalOutput.exr')
    assert rgb.min()>=0
    Image.fromarray(srgb(rgb)).save(out/(name+'.jpg'),quality=95,subsampling=0)
    clear_rolling(out)
    return rgb,report


def pilot(out, modes):
    reference=read(REFERENCE)
    result={}
    for mode in modes:
        name=['E','F-world'][mode]
        image,report=capture(out,name,mode)
        result[name]={'regions':metrics(image,reference),'boundary':report['surfaceBoundary']}
        if mode==0:
            control=read(Path('E:/HRenderResults/SSPM-Reference-E-20261104/accepted-quality/E.exr'))
            result[name]['controlMaxAbs']=float(np.abs(image-control).max())
            assert result[name]['controlMaxAbs']<1e-5
        save(out/'pilot.json',result)
        print(name+' '+json.dumps(result[name]['regions']),flush=True)


def quality(out, modes):
    reference=read(REFERENCE)
    results={}
    for mode in modes:
        name=['E','F-world'][mode]
        values={k:[] for k in REGIONS}
        per_seed=[]
        for start in range(0,len(SEEDS),4):
            seeds=SEEDS[start:start+4]
            extra=flags(mode)+['--game-evidence-seeds',','.join(map(str,seeds)),
                               '--capture-frames',','.join(map(str,range(1,len(seeds))))]
            report,temp=run(out,f'{name}-{start}',scene=box(out),frames=len(seeds),extra=extra)
            verify(report,mode)
            for i in range(len(seeds)):
                folder=temp if i==len(seeds)-1 else temp/f'frame-{i+1}'
                image=read(folder/'finalOutput.exr')
                assert np.isfinite(image).all() and image.min()>=0
                per_seed.append(metrics(image,reference))
                for key,(x,y,r,b) in REGIONS.items(): values[key].append(image[y:b,x:r].copy())
                if start+i==0:
                    Image.fromarray(srgb(image)).save(out/(name+'.jpg'),quality=95,subsampling=0)
            clear_rolling(out)  # 独立种子只用于统计，不保留中间原始帧。
        regions={}
        for key,images in values.items():
            a=np.stack(images).astype('f8');x,y,r,b=REGIONS[key];ref=reference[y:b,x:r].astype('f8')
            yy=a@Y;ry=ref@Y
            profiles=ridges(ry) if key!='floor' else []
            widths=[[crossing_width(y[v,u-24:u+25]) for u,v,_ in profiles] for y in yy]
            ratios=[width/profiles[j][2] for row in widths for j,width in enumerate(row) if width is not None]
            regions[key]={'meanYBias':float(yy.mean()/ry.mean()-1),
                'singleFrameRmsY':float(np.sqrt(np.mean((yy-ry)**2)/np.mean(ry*ry))),
                'seedSigmaY':float(np.sqrt(yy.var(0,ddof=1).mean())),
                'seedSigmaRG':float(np.sqrt((a[...,0]-a[...,1]).var(0,ddof=1).mean())),
                'referenceRidges':profiles,'perSeedWidths':widths,
                'medianWidthRatio':float(np.median(ratios)) if ratios else None,
                'zeroFraction':float((a.max(-1)<=0).mean())}
        results[name]={'regions':regions,'perSeed':per_seed,'seeds':SEEDS}
        save(out/'quality.json',results)
        print(name+' '+json.dumps(regions),flush=True)


def motion(out, modes):
    from run_view_stability_d import capture as motion_capture
    for mode in modes:
        name=['E','F-world'][mode]
        def check(report, unused): verify(report,mode)
        motion_capture(out,name,['inside-turn','inside-translate','far-to-near'],
                       settings_override=flags(mode),verify_override=check)


def performance(out, modes):
    for repeat in range(2):
        for mode in (modes if repeat==0 else modes[::-1]):
            name=['E','F-world'][mode]
            report,_=run(out,f'{name}-{repeat}',scene=box(out),frames=160,capture=False,
                         extra=flags(mode)+['--profile-gpu','--benchmark-warmup','32'])
            verify(report,mode)


def contracts(out, modes):
    from run_view_stability_d import dynamic_scene
    mode=modes[-1]
    def check(report,unused=None): verify(report,mode)
    dynamic_scene(out,settings_override=flags(mode),verify_override=check)
    report,_=run(out,'lifecycle',scene=box(out),frames=8,capture=False,
                 extra=flags(mode)+['--exercise-lifecycle'])
    verify(report,mode)
    assert report['lifecycleCompleted']
    save(out/'contracts.json',{'lifecycleCompleted':True})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['pilot','quality','motion','performance','contracts'],default='pilot')
    p.add_argument('--modes',nargs='+',type=int,choices=[0,1],default=[0,1])
    args=p.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    globals()[args.phase](args.output,args.modes)
