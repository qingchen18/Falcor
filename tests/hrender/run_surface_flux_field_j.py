"""J: compare the same traced G photons with bounded-work surface reconstruction."""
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
from run_surface_flux_c1 import rgba
from run_caustic_footprint_d import REGIONS
from run_surface_global_c import reproject, Y


def options(mode, pose):
    result=flags(2)
    if mode: result+=['--game-flux-field',str(mode)]
    if pose=='front': result+=['--camera-target-y','.990944','--camera-target-z','0']
    return result


def poses(out):
    return {'front':Path('D:/Thesis/HRenderNew/data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'),
            'nearbox':box(out), 'floor':fixture(out,'j-floor',(.62,.47,.74),(-.18,.01,-.78))}


def check(r,mode):
    assert r['gameS2']['fluxField']==mode
    assert not r['referenceFilmMean']['enabled']
    b=r['surfaceBoundary']
    assert b['beamRecordsOverflow']==0
    if mode:
        s=b['fluxField']
        assert s['acceptedBeams']+s['fallbackColor']+s['fallbackPlane']+s['fallbackSupport']==b['beamRecordsDrawn']
        if 'fluxRelativeError' in s:
            assert s['fluxRelativeError']<1e-3, s
            assert s['negativeFieldFlux']<max(1e-6,s['sourceFluxInsideAtlas']*1e-3),s


def pilot(out,modes,selected):
    result={}
    for pose,scene in poses(out).items():
        if pose not in selected: continue
        original=None
        for mode in modes:
            label=('G' if not mode else f'J{mode}')+'-'+pose
            r,temp=run(out,label,scene=scene,extra=options(mode,pose)+['--game-statistics-mode','2'])
            check(r,mode)
            image=read(temp/'finalOutput.exr')
            assert np.isfinite(image).all() and image.min()>=0
            Image.fromarray(srgb(image)).save(out/(label+'.jpg'),quality=95,subsampling=0)
            result[label]={'field':r['surfaceBoundary'].get('fluxField'),'beams':r['surfaceBoundary']['beamRecordsDrawn']}
            if pose=='nearbox': result[label]['referenceRegions']=metrics(image,read(REFERENCE))
            if mode==0: original=image.copy()
            elif original is not None:
                a=original.astype('f8');b=image.astype('f8')
                result[label]['versusG']={'relativeL2':float(np.linalg.norm(b-a)/np.linalg.norm(a)),
                    'meanChange':float(b.mean()/a.mean()-1),'newZeroPixels':int(((b.max(-1)==0)&(a.max(-1)>0)).sum())}
            clear_rolling(out);save(out/'pilot.json',result)
            print(label,json.dumps(result[label]),flush=True)


def performance(out,modes,selected):
    result={}
    for pose,scene in poses(out).items():
        if pose not in selected:continue
        for repeat in range(2):
            for mode in modes if repeat==0 else modes[::-1]:
                label=('G' if not mode else f'J{mode}')+f'-{pose}-{repeat}'
                r,_=run(out,label,scene=scene,extra=options(mode,pose)+['--profile-gpu','--benchmark-warmup','12'],
                        frames=48,capture=False,timeout=600)
                check(r,mode)
                rows=[s for s in r['performance']['sspmStages'] if s['frame']>12]
                values={k:float(np.mean([s[k] for s in rows])) for k in rows[0] if k.endswith('Ms')}
                values['sumSSPMMs']=sum(values.values())
                for sub in ('worldBeamSubstages','fluxFieldSubstages'):
                    if sub in rows[0]:values[sub]={k:float(np.mean([s[sub][k] for s in rows])) for k in rows[0][sub]}
                values['field']=r['surfaceBoundary'].get('fluxField')
                result[label]=values;save(out/'timing.json',result);print(label,json.dumps(values),flush=True)


def scaling(out,modes,selected):
    result={}
    scene=poses(out)['front']
    cases=[(650000,1),(1300000,1),(2600000,1),(1300000,.5),(1300000,2)]
    for photons,scale in cases:
        for mode in modes:
            label=('G' if not mode else f'J{mode}')+f'-N{photons}-R{scale}'
            extra=options(mode,'front')+['--profile-gpu','--benchmark-warmup','8','--diagnostic-beam-scale',str(scale)]
            r,_=run(out,label,scene=scene,photons=photons,extra=extra,frames=32,capture=False,timeout=600)
            check(r,mode)
            rows=[s for s in r['performance']['sspmStages'] if s['frame']>8]
            values={k:float(np.mean([s[k] for s in rows])) for k in rows[0] if k.endswith('Ms')}
            for sub in ('worldBeamSubstages','fluxFieldSubstages'):
                if sub in rows[0]:values[sub]={k:float(np.mean([s[sub][k] for s in rows])) for k in rows[0][sub]}
            result[label]={'photons':photons,'radiusScale':scale,'beams':r['surfaceBoundary']['beamRecordsDrawn'],
                'field':r['surfaceBoundary'].get('fluxField'),'timing':values}
            save(out/'scaling.json',result);print(label,json.dumps(result[label]),flush=True)


def motion(out,modes,selected):
    result={}
    for mode in modes:
        label='G' if not mode else f'J{mode}'
        r,temp=run(out,label+'-turn',scene=box(out),frames=17,
            extra=options(mode,'nearbox')+['--camera-step-yaw','.003','--camera-motion-start-frame','2',
                '--camera-motion-end-frame','9','--capture-frames','1,2,9'],
            channels=['finalOutput','gPosW','gPathInfo'],timeout=600)
        check(r,mode);anchors={};values={}
        for f in [1,2,9,17]:
            folder=temp if f==17 else temp/f'frame-{f}'
            snap=r if f==17 else json.loads((folder/'result.json').read_text(encoding='utf-8'))
            rgb=rgba(folder/'finalOutput.exr')[...,:3];positions=rgba(folder/'gPosW.exr')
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
            result[label][name]={'points':a.shape[1],'motionRmsY':float(np.sqrt(np.mean((np.diff(a[:3],axis=0)@Y)**2))),
                'heldMaxRGB':float(np.abs(a[-1]-a[-2]).max())}
        clear_rolling(out);save(out/'motion.json',result);print(label,json.dumps(result[label]),flush=True)


def contracts(out,modes,selected):
    result={};scene=box(out);mode=modes[-1]
    for label,extra in [('global',['--global-only'])]:
        images={}
        for m in [0,mode]:
            r,temp=run(out,f'{label}-{m}',scene=scene,extra=options(m,'nearbox')+extra)
            check(r,m);images[m]=read(temp/'finalOutput.exr').copy();clear_rolling(out)
        result[label]={'maxAbs':float(np.abs(images[mode]-images[0]).max())};assert result[label]['maxAbs']<1e-5
    from run_caustic_footprint_d import POSE
    physical=poses(out)['front'];source=physical.read_text(encoding='utf-8')
    for a,b in [('spot.intensity = float3(8.0)','spot.intensity = float3(8,2,1)'),
                ('"scene-v4.pbrt"',repr((physical.parent/'scene-v4.pbrt').as_posix()))]:
        assert source.count(a)==1;source=source.replace(a,b)
    custom=out/'colored.pyscene';custom.write_text(source,encoding='utf-8')
    colored=fixture(out,'j-colored',tuple(POSE['position']),tuple(POSE['target']),source=custom,up=tuple(POSE['up']))
    images={}
    for m in [0,mode]:
        r,temp=run(out,f'colored-{m}',scene=colored,extra=options(m,'nearbox'));check(r,m)
        images[m]=read(temp/'finalOutput.exr').copy();clear_rolling(out)
        if m:assert r['surfaceBoundary']['fluxField']['acceptedBeams']==0
    result['coloredMaxAbs']=float(np.abs(images[mode]-images[0]).max());assert result['coloredMaxAbs']<1e-5
    from run_view_stability_d import dynamic_scene
    dynamic_scene(out,settings_override=options(mode,'nearbox'),verify_override=lambda r,_:check(r,mode))
    result['dynamicScene']=json.loads((out/'dynamic-scene.json').read_text(encoding='utf-8'))
    r,_=run(out,'lifecycle',scene=scene,frames=8,capture=False,extra=options(mode,'nearbox')+['--exercise-lifecycle']);check(r,mode)
    assert r['lifecycleCompleted'];result['lifecycleCompleted']=True;save(out/'contracts.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['pilot','performance','scaling','motion','contracts'],default='pilot')
    p.add_argument('--modes',type=int,nargs='+',default=[0,512]);p.add_argument('--poses',nargs='+',default=['front','nearbox','floor'])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    globals()[a.phase](a.output,a.modes,a.poses)
