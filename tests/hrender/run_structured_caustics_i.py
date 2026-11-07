"""I 原型：源域连续面片与 G 回退；所有测量使用当前帧、真实表面和固定曝光。"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from run_world_footprint_f import flags, box, run, save, REFERENCE
from run_adaptive_guiding import fixture
from run_surface_boundary_c2 import clear_rolling
from analyze_images import read, srgb
from compare_box_ground_truth import metrics
from run_surface_flux_c1 import rgba, ROOT
from run_caustic_footprint_d import POSE, REGIONS
from run_surface_global_c import reproject, Y


def poses(out):
    return {
        'front': Path('D:/Thesis/HRenderNew/data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'),
        'nearbox': box(out),
        'floor': fixture(out, 'i-floor', (.62,.47,.74), (-.18,.01,-.78)),
    }


def options(mode, pose):
    value=flags(2)
    if mode: value+=['--game-structured-caustics',str(mode)]
    if pose=='front': value+=['--camera-target-y','.990944','--camera-target-z','0']
    return value


def check(r, mode):
    assert r['gameS2']['structuredCaustics']==mode
    assert not r['referenceFilmMean']['enabled']
    assert r['surfaceBoundary']['beamRecordsOverflow']==0
    if mode:
        s=r['surfaceBoundary']['structuredCaustics']
        assert s['acceptedCells']+s['rejectedTopologyCells']+s['rejectedCurvatureCells']==mode*mode
        assert s.get('meshFluxRelativeError',0)<1e-5


def pilot(out, modes, selected):
    result={}
    for pose,scene in poses(out).items():
        if pose not in selected: continue
        images={}
        for mode in modes:
            label=('G' if not mode else f'I{mode}')+'-'+pose
            r,temp=run(out,label,scene=scene,extra=options(mode,pose)+['--game-statistics-mode','2'])
            check(r,mode)
            image=read(temp/'finalOutput.exr')
            assert np.isfinite(image).all() and image.min()>=0
            images[mode]=image
            Image.fromarray(srgb(image)).save(out/(label+'.jpg'),quality=94,subsampling=0)
            clear_rolling(out)
            result[label]={'mesh':r['surfaceBoundary'].get('structuredCaustics'),
                           'beamRecords':r['surfaceBoundary']['beamRecordsDrawn']}
            if pose=='nearbox': result[label]['referenceRegions']=metrics(image,read(REFERENCE))
            if mode and 0 in images:
                a=images[0].astype('f8');b=image.astype('f8')
                result[label]['versusG']={'relativeL2':float(np.linalg.norm(b-a)/np.linalg.norm(a)),
                    'meanChange':float(b.mean()/a.mean()-1),
                    'newZeroPixels':int(((b.max(-1)==0)&(a.max(-1)>0)).sum())}
            save(out/'pilot.json',result)
            print(label,json.dumps(result[label]),flush=True)


def performance(out, modes, selected):
    result={}
    for pose,scene in poses(out).items():
        if pose not in selected: continue
        for repeat in range(2):
            for mode in modes if repeat==0 else modes[::-1]:
                label=('G' if not mode else f'I{mode}')+f'-{pose}-{repeat}'
                r,_=run(out,label,scene=scene,extra=options(mode,pose)+['--profile-gpu','--benchmark-warmup','12'],
                        frames=48,capture=False,timeout=600)
                check(r,mode)
                rows=[s for s in r['performance']['sspmStages'] if s['frame']>12]
                values={k:float(np.mean([s[k] for s in rows])) for k in rows[0] if k.endswith('Ms')}
                values['sumSSPMMs']=sum(values.values())
                for sub in ('worldBeamSubstages','structuredCausticsSubstages'):
                    if sub in rows[0]:
                        values[sub]={k:float(np.mean([s[sub][k] for s in rows])) for k in rows[0][sub]}
                result[label]=values
                save(out/'timing.json',result)
                print(label,json.dumps(values),flush=True)


def contracts(out, modes, selected):
    mode=modes[-1]
    result={}
    physical=ROOT/'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'
    for case,changes in [('rough',{'water.roughness = 0.0':'water.roughness = 0.1'}),
                         ('colored',{'spot.intensity = float3(8.0)':'spot.intensity = float3(8,2,1)'})]:
        source=physical.read_text(encoding='utf-8')
        changes['"scene-v4.pbrt"']=repr((physical.parent/'scene-v4.pbrt').as_posix())
        for before,after in changes.items():
            assert source.count(before)==1
            source=source.replace(before,after)
        custom=out/(case+'-source.pyscene');custom.write_text(source,encoding='utf-8')
        scenes=fixture(out,case,tuple(POSE['position']),tuple(POSE['target']),source=custom,up=tuple(POSE['up']))
        images={}
        for m in [0,mode]:
            r,temp=run(out,f'{case}-{m}',scene=scenes,extra=options(m,'nearbox'))
            check(r,m)
            images[m]=read(temp/'finalOutput.exr').astype('f8')
            assert np.isfinite(images[m]).all() and images[m].min()>=0
            clear_rolling(out)
            if m:
                s=r['surfaceBoundary']['structuredCaustics']
                result[case]={'mesh':s,'relativeL2':float(np.linalg.norm(images[m]-images[0])/np.linalg.norm(images[0]))}
                if case=='rough': assert s['acceptedCells']==0 and result[case]['relativeL2']<1e-5
        save(out/'contracts.json',result)
    view=box(out)
    original=None
    for m in [0,mode]:
        r,temp=run(out,f'global-{m}',scene=view,extra=options(m,'nearbox')+['--global-only'])
        check(r,m)
        image=read(temp/'finalOutput.exr')
        if not m: original=image
        else:
            result['globalOnlyMaxAbs']=float(np.abs(image-original).max())
            assert result['globalOnlyMaxAbs']<1e-5
            assert r['surfaceBoundary']['structuredCaustics']['acceptedCells']==0
        clear_rolling(out)
    from run_view_stability_d import dynamic_scene
    dynamic_scene(out,settings_override=options(mode,'nearbox'),verify_override=lambda r,_:check(r,mode))
    result['dynamicScene']=json.loads((out/'dynamic-scene.json').read_text(encoding='utf-8'))
    r,_=run(out,'lifecycle',scene=view,frames=8,capture=False,
            extra=options(mode,'nearbox')+['--exercise-lifecycle'])
    check(r,mode)
    assert r['lifecycleCompleted']
    result['lifecycleCompleted']=True
    save(out/'contracts.json',result)


def motion(out, modes, selected):
    result={}
    for mode in modes:
        label='G' if not mode else f'I{mode}'
        frames=[1,2,9,17]
        r,temp=run(out,label+'-turn',scene=box(out),frames=17,
            extra=options(mode,'nearbox')+['--camera-step-yaw','.003','--camera-motion-start-frame','2',
                '--camera-motion-end-frame','9','--capture-frames','1,2,9'],
            channels=['finalOutput','gPosW','gPathInfo'],timeout=600)
        check(r,mode)
        anchors={};values={}
        for f in frames:
            folder=temp if f==17 else temp/f'frame-{f}'
            snap=r if f==17 else json.loads((folder/'result.json').read_text(encoding='utf-8'))
            rgb=rgba(folder/'finalOutput.exr')[...,:3]
            positions=rgba(folder/'gPosW.exr')
            primary=(rgba(folder/'gPathInfo.exr')[...,0]==1)&(positions[...,3]>.5)
            if f==1:
                for name,(x,y,right,bottom) in REGIONS.items():
                    mask=np.zeros(primary.shape,bool);mask[y:bottom,x:right]=True
                    points=positions[mask&primary][::8].copy();points[:,3]=1
                    anchors[name]=points;values[name]=[]
            for name,points in anchors.items():
                values[name].append(reproject(points,positions,rgb,np.asarray(snap['camera']['viewProjectionIndexedRows'])))
        result[label]={}
        for name,samples in values.items():
            a=np.stack(samples);valid=np.isfinite(a).all(axis=(0,2));a=a[:,valid]
            assert a.shape[1]>200
            delta=np.diff(a[:3],axis=0)@Y
            result[label][name]={'points':a.shape[1],'motionRmsY':float(np.sqrt(np.mean(delta**2))),
                                'heldMaxRGB':float(np.abs(a[-1]-a[-2]).max())}
        clear_rolling(out)
        save(out/'motion.json',result)
        print(label,json.dumps(result[label]),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=['pilot','performance','contracts','motion'],default='pilot')
    parser.add_argument('--modes',type=int,nargs='+',default=[0,256])
    parser.add_argument('--poses',nargs='+',default=['front','nearbox','floor'])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    globals()[args.phase](args.output,args.modes,args.poses)
