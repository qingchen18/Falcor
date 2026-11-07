"""H 阶段：同机位复杂度、核合并与单帧回归；不保留过程视频帧。"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

from run_world_footprint_f import flags, box, run, save
from run_adaptive_guiding import fixture
from run_surface_boundary_c2 import clear_rolling
from analyze_images import read, srgb
from run_caustic_footprint_d import POSE


def poses(out):
    return {
        'front': Path('D:/Thesis/HRenderNew/data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'),
        'nearbox': box(out),
        'floor': fixture(out, 'h-floor', (.62, .47, .74), (-.18, .01, -.78)),
    }


def inventory(out):
    for name, scene in poses(out).items():
        camera = ['--camera-target-y', '.990944', '--camera-target-z', '0'] if name=='front' else []
        r, _ = run(out, 'G-inventory-'+name, scene=scene, capture=False,
                   extra=flags(2)+camera+['--game-statistics-mode', '2'])
        print(name, json.dumps({k:v for k,v in r['surfaceBoundary'].items()
                               if k.startswith(('beamRecords', 'projected', 'nearPlane'))}), flush=True)


def pilot(out):
    results={}
    for name, scene in poses(out).items():
        camera=['--camera-target-y','.990944','--camera-target-z','0'] if name=='front' else []
        images={}
        for mode in ['G','H']:
            extra=flags(2)+camera+(['--game-beam-aggregation'] if mode=='H' else [])
            r,temp=run(out,mode+'-'+name,scene=scene,extra=extra)
            image=read(temp/'finalOutput.exr')
            assert np.isfinite(image).all() and image.min()>=0
            images[mode]=image
            Image.fromarray(srgb(image)).save(out/f'{mode}-{name}.jpg',quality=94,subsampling=0)
            clear_rolling(out)
            print(mode,name,r['surfaceBoundary'].get('kernelAggregation'),flush=True)
        a=images['G'].astype('f8');b=images['H'].astype('f8')
        results[name]={'relativeL2':float(np.linalg.norm(b-a)/np.linalg.norm(a)),
                      'meanChange':float(b.mean()/a.mean()-1),
                      'maxAbsolute':float(np.abs(b-a).max()),
                      'newZeroPixels':int(((b.max(-1)==0)&(a.max(-1)>0)).sum())}
        save(out/'parity.json',results)
        print(name,results[name],flush=True)


def performance(out, order='GH'):
    results={}
    for name,scene in poses(out).items():
        camera=['--camera-target-y','.990944','--camera-target-z','0'] if name=='front' else []
        for mode in order:
            extra=flags(2)+camera+(['--game-beam-aggregation'] if mode=='H' else [])
            r,_=run(out,mode+'-'+name,scene=scene,extra=extra+['--profile-gpu','--benchmark-warmup','12'],
                    frames=48,capture=False,timeout=600)
            rows=[s for s in r['performance']['sspmStages'] if s['frame']>12]
            results[mode+'-'+name]={k:float(np.mean([s[k] for s in rows])) for k in rows[0] if k.endswith('Ms')}
            results[mode+'-'+name]['beam']={k:float(np.mean([s['worldBeamSubstages'][k] for s in rows]))
                                          for k in rows[0]['worldBeamSubstages']}
            results[mode+'-'+name]['aggregation']=r['surfaceBoundary'].get('kernelAggregation')
            save(out/'timing.json',results)
            print(mode,name,results[mode+'-'+name],flush=True)


def contracts(out):
    scenes=poses(out)
    color=fixture(out,'colored',tuple(POSE['position']),tuple(POSE['target']),up=tuple(POSE['up']),
                  extra_lines=["colored=PointLight('H colored fallback')",'colored.intensity=float3(5,2,1)',
                               'colored.position=float3(.2,1.9,0)','sceneBuilder.addLight(colored)'])
    up=fixture(out,'upward',(.1633,.3741,.9478),(-.1533,.8752,.1424))
    cases={'motion':(scenes['nearbox'],17,['--camera-step-x','.002','--camera-step-yaw','.003',
                    '--camera-motion-start-frame','2','--camera-motion-end-frame','9','--capture-frames','1,9']),
           'colored':(color,1,[]),'overflow':(scenes['nearbox'],1,[]),'upward':(up,1,[])}
    results={}
    for case,(scene,frames,args) in cases.items():
        previous=[]
        for mode in ['G','H']:
            extra=flags(2)+args+(['--game-beam-aggregation'] if mode=='H' else [])
            if mode=='H' and case=='overflow': extra+=['--game-beam-aggregation-limit','1']
            r,temp=run(out,mode+'-'+case,scene=scene,frames=frames,extra=extra)
            if mode=='H' and case=='overflow': assert r['surfaceBoundary']['kernelAggregation']['overflowFallback']
            if mode=='H' and case=='colored':
                assert not r['surfaceBoundary']['exactMonochromeFlux']['enabled']
                assert r['surfaceBoundary']['kernelAggregation']['visitedTiles']==0
            samples=[temp/'frame-1',temp/'frame-9',temp] if frames>1 else [temp]
            checks=[]
            for i,folder in enumerate(samples):
                image=read(folder/'finalOutput.exr').astype('f8')
                assert np.isfinite(image).all() and image.min()>=0
                if mode=='G': previous.append(image)
                else:
                    a=previous[i]
                    check={'relativeL2':float(np.linalg.norm(image-a)/np.linalg.norm(a)),
                           'meanChange':float(image.mean()/a.mean()-1),
                           'newZeroPixels':int(((image.max(-1)==0)&(a.max(-1)>0)).sum())}
                    checks.append(check)
                    assert check['relativeL2']<.0012 and check['newZeroPixels']==0,(case,check)
            if mode=='H': results[case]={'samples':checks,'frames':frames,'aggregation':r['surfaceBoundary']['kernelAggregation']}
            if case=='motion': Image.fromarray(srgb(image)).save(out/f'{mode}-motion-final.jpg',quality=94,subsampling=0)
            clear_rolling(out)
        save(out/'contracts.json',results)
        print(case,results[case],flush=True)
    r,_=run(out,'H-lifecycle',scene=scenes['nearbox'],frames=8,capture=False,
            extra=flags(2)+['--game-beam-aggregation','--exercise-lifecycle'])
    assert r['lifecycleCompleted']
    results['lifecycleCompleted']=True
    save(out/'contracts.json',results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=['inventory','pilot','performance','contracts'], default='inventory')
    parser.add_argument('--performance-order', choices=['GH','HG'], default='GH')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase=='performance':
        performance(args.output, args.performance_order)
    else:
        globals()[args.phase](args.output)
