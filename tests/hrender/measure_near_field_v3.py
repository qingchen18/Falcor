"""V2/V3八种子单帧与独立高光子参考；不把CPU评价均值用于渲染。"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from run_surface_flux_c1 import SEEDS, run, rgba, save, storage
from run_surface_boundary_c2 import clear_rolling
from run_view_stability_v1 import identity
from run_near_field_v3 import FLAGS, ROI
from analyze_photon_color_noise import fluctuations


REFERENCE_SEEDS = [900001, 900019, 900037, 900061, 900089, 900109, 900139, 900151]


def world_samples(rgb, report):
    # 本阶段两近景均直接命中z=-1的同一Lambert后墙，无折射相机路径。
    x,y = np.meshgrid(np.linspace(-.035,.035,17), np.linspace(.955,1.025,17))
    points = np.stack([x.ravel(),y.ravel(),np.full(x.size,-1.),np.ones(x.size)], -1)
    clip = points @ np.asarray(report['camera']['viewProjectionIndexedRows']).T
    pixel = clip[:,:2]/clip[:,3:] * [960.,-540.] + [959.5,539.5]
    base = np.floor(pixel).astype(int);f=pixel-base
    assert (base>=0).all() and (base[:,0]<1919).all() and (base[:,1]<1079).all()
    result=np.zeros((len(points),3),dtype='f8')
    for dy in range(2):
        for dx in range(2):
            weight=(f[:,0] if dx else 1-f[:,0])*(f[:,1] if dy else 1-f[:,1])
            result+=rgb[base[:,1]+dy,base[:,0]+dx]*weight[:,None]
    return points[:,:3],result


def measure(out,label,pose,component,boundary,reference,photon_count=None):
    key=f'{label}-{pose}-{component}'
    assert not (out/(key+'-quality.json')).exists()
    save(out/(key+'-source.json'),identity())
    seeds=REFERENCE_SEEDS if reference else SEEDS
    photons=photon_count if photon_count is not None else (16000000 if reference else 2600000)
    component_flags={'combined':[], 'global':['--global-only'], 'caustic':['--caustic-only']}[component]
    x0,y0,x1,y1=ROI
    values=[];probes=[];zero=[]
    start=0;batch=0
    while start<8:
        count=min(4,8-start,int((232*2**20-storage(out))//(24*2**20)))
        assert count>=1,'阶段临时存储不足，先压缩过程文件'
        selected=seeds[start:start+count]
        name=f'{key}-b{batch}'
        flags=[*FLAGS,'--game-surface-boundary',str(boundary),*component_flags,
               '--game-evidence-seeds',','.join(map(str,selected))]
        if count>1:flags+=['--capture-frames',','.join(map(str,range(1,count)))]
        report,rolling=run(out,name,scene=out/'fixtures'/(pose+'.pyscene'),photons=photons,
            frames=count,channels=['finalOutput'],extra=flags)
        assert report['sspm']['generatedFrames']==count and report['photonMaxBounces']==10
        assert report['photonNoiseReduction']['photonSeed']==selected[-1]
        for local in range(count):
            folder=rolling/f'frame-{local+1}' if local+1<count else rolling
            rgb=rgba(folder/'finalOutput.exr')[...,:3]
            assert np.isfinite(rgb).all() and (rgb>=0).all()
            values.append(rgb[y0:y1,x0:x1].copy())
            points,samples=world_samples(rgb,report);probes.append(samples)
            zero.append(int(np.all(rgb==0,-1).sum()))
            if start==0 and local==0:
                Image.open(folder/'desktop-preview.png').convert('RGB').save(out/(key+'-single.jpg'),quality=93)
        clear_rolling(out)
        start+=count;batch+=1
    frames=np.asarray(values)
    result={'label':label,'pose':pose,'component':component,'photons':photons,'seeds':seeds,
        'roi':ROI,'surfaceBoundary':boundary,'fullFrameZeroRgbPerSeed':zero,
        'fluctuations':fluctuations(frames),'scope':'8 independent fresh photon frames; CPU-only evaluation',
        'reference':reference,'worldProbePoints':points.tolist(),
        'worldProbeMeanRgb':np.mean(probes,axis=(0,1)).tolist()}
    if reference:
        np.savez_compressed(out/(key+'-roi.npz'),mean=frames.mean(0),
                            referenceVariance=frames.var(0),worldSamples=np.asarray(probes))
        # 只作为评价插图，文件名明确CPU参考，不进入实时输出。
        mean=frames.mean(0)
        linear=np.clip(mean,0,1)
        srgb=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
        Image.fromarray(np.rint(srgb*255).astype('u1')).save(out/(key+'-cpu-mean.jpg'),quality=97)
    else:
        np.savez_compressed(out/(key+'-roi.npz'),singleFrames=frames,worldSamples=np.asarray(probes))
    save(out/(key+'-quality.json'),result)
    storage(out)
    print(json.dumps({'key':key,'colorVariance':result['fluctuations']['normalizedColorDirectionVariance'],
                      'zeroRgbPerSeed':zero,'archiveMiB':round(storage(out)/2**20,2)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--label')
    p.add_argument('--pose',choices=['near','close'])
    p.add_argument('--component',choices=['combined','global','caustic'])
    p.add_argument('--boundary',type=int,default=6)
    p.add_argument('--reference',action='store_true')
    p.add_argument('--suite',action='store_true')
    p.add_argument('--candidate-suite',action='store_true')
    p.add_argument('--photons',type=int)
    a=p.parse_args();out=a.output.resolve()
    assert out.is_relative_to(Path('E:/HRenderResults').resolve())
    if a.candidate_suite:
        assert a.label and not a.suite and not a.reference
        for pose in ['close','near']:
            for component in ['combined','global','caustic']:
                path=out/f'{a.label}-{pose}-{component}-quality.json'
                if path.is_file():
                    done=json.loads(path.read_text(encoding='utf-8'))
                    assert done['surfaceBoundary']==a.boundary and not done['reference']
                    assert done['photons']==(a.photons or 2600000)
                    assert json.loads((out/f'{a.label}-{pose}-{component}-source.json').read_text(encoding='utf-8'))==identity()
                    print('KEEP '+path.name,flush=True)
                else:measure(out,a.label,pose,component,a.boundary,False,a.photons)
    elif a.suite:
        for pose in ['close','near']:
            for component in ['combined','global','caustic']:
                for label,boundary,reference in [('v2',4,False),('v3final',6,False),('reference',4,True)]:
                    path=out/f'{label}-{pose}-{component}-quality.json'
                    if path.is_file():
                        done=json.loads(path.read_text(encoding='utf-8'))
                        assert done['surfaceBoundary']==boundary and done['reference']==reference
                        print('KEEP '+path.name,flush=True)
                    else:measure(out,label,pose,component,boundary,reference)
    else:
        assert a.label and a.pose and a.component
        measure(out,a.label,a.pose,a.component,a.boundary,a.reference,a.photons)
