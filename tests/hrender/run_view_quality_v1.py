"""单帧光子质量/预算验证；独立种子统计仅供 CPU 评价，不反馈渲染。"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from run_surface_flux_c1 import SEEDS, run, rgba, save, sha, storage
from run_surface_boundary_c2 import clear_rolling
from run_view_stability_v1 import identity

COMPONENTS={'combined':[], 'global':['--global-only'], 'caustic':['--caustic-only']}
FLAGS=['--game-surface-boundary','3','--game-cutaway-camera','--game-photon-sequence','2']


def images(out,name,component,photons,bounces,smooth,seeds=SEEDS,scene=None):
    index=0;batch_id=0
    while index<len(seeds):
        available=240*2**20-storage(out)
        # 主视角实测 EXR+PNG <16 MiB/帧；极端视角继续按32 MiB保守预留。
        reserve=(16 if scene is None else 32)*2**20
        count=min(4,int(available//reserve),len(seeds)-index)
        assert count>=1,'Curate superseded captures before continuing.'
        batch=seeds[index:index+count]
        flags=[*FLAGS,*COMPONENTS[component],'--photon-max-bounces',str(bounces),
               '--game-evidence-seeds',','.join(map(str,batch))]
        if smooth:flags+=['--game-smooth-global']
        if count>1:flags+=['--capture-frames',','.join(map(str,range(1,count)))]
        report,rolling=run(out,f'{name}-{component}-batch{batch_id}',photons=photons,frames=count,
                           channels=['finalOutput'],scene=scene,extra=flags)
        assert report['photonMaxBounces']==bounces and report['photonSequence']==2
        assert report['photonNoiseReduction']['smoothGlobal']==smooth
        for local,seed in enumerate(batch):
            folder=rolling/f'frame-{local+1}' if local+1<count else rolling
            yield index+local,seed,rgba(folder/'finalOutput.exr')[...,:3].astype('f8'),folder
        clear_rolling(out)
        index+=count;batch_id+=1


def reference(out):
    save(out/'quality-reference-source.json',identity())
    manifest={'purpose':'Independent high-photon/deeper-path CPU reference, never a real-time input',
              'photonsPerSingleFrame':16000000,'maxBounces':20,'seeds':[900001,900007,900019,900037]}
    for component in COMPONENTS:
        total=None;sum2=None
        for i,_,a,_ in images(out,'reference',component,16000000,20,False,seeds=manifest['seeds']):
            if total is None:total=np.zeros_like(a);sum2=np.zeros_like(a)
            total+=a;sum2+=a*a
        mean=total/4
        np.savez_compressed(out/f'reference-{component}.npz',mean=mean.astype('f4'),variance=np.maximum(0,sum2/4-mean*mean).astype('f4'))
        manifest[component]={'meanRgb':mean[100:1040,520:1450].mean((0,1)).tolist()}
        save(out/'quality-reference.json',manifest)
        storage(out)


def metrics(a,reference):
    roi=(slice(450,700),slice(750,1250))
    room=(slice(100,1040),slice(520,1450))
    results={}
    for label,region in [('room',room),('wall',roi)]:
        x,r=a[region],reference[region]
        denominator=np.square(r).sum()
        results[label]={'nrmse':float(np.sqrt(np.square(x-r).sum()/denominator)),
                        'meanRatio':float(x.mean()/r.mean()),'meanRgb':x.mean((0,1)).tolist()}
    return results


def compact_reference(out):
    metadata=json.loads((out/'quality-reference.json').read_text(encoding='utf-8'))
    records=[]
    for component in COMPONENTS:
        path=out/f'reference-{component}.npz'
        with np.load(path) as data:
            if 'variance' not in data:continue
            mean=data['mean'];variance=data['variance']
        metadata[component]['referenceMeanNormalizedVarianceWall']=float(
            variance[450:700,750:1250].sum()/4/np.square(mean[450:700,750:1250]).sum())
        records.append({'path':path.name,'bytes':path.stat().st_size,'sha256':sha(path)})
        temporary=out/f'reference-{component}.compact.npz'
        np.savez_compressed(temporary,mean=mean)
        temporary.replace(path)
    save(out/'quality-reference.json',metadata)
    with (out/'retention-events.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps({'action':'retain exact CPU mean references and scalar uncertainty; remove unused dense variance arrays','files':records})+'\n')
    storage(out)


def evaluate(out,label,photons,bounces,smooth,components=COMPONENTS):
    save(out/(label+'-source.json'),identity())
    summary={'photons':photons,'bounces':bounces,'smoothGlobal':smooth,'seedCount':len(SEEDS),
             'evaluationOnly':True,'components':{}}
    for component in components:
        with np.load(out/f'reference-{component}.npz') as data:ref=data['mean'].astype('f8')
        total=np.zeros_like(ref);sum2=np.zeros_like(ref);results=[];spatial=[];new_black=[]
        for i,seed,a,folder in images(out,label,component,photons,bounces,smooth):
            row=metrics(a,ref);row['seed']=seed;results.append(row)
            total+=a;sum2+=a*a
            y=a[450:700,750:1250].mean(-1)
            # 方形等权核会在单个光子离开支持时跳变；记录一阶/二阶差分。
            # 它也是细节指标，必须与参考误差、均值和方差一起解读。
            d2=np.concatenate([np.diff(y,n=2,axis=0).ravel(),np.diff(y,n=2,axis=1).ravel()])
            spatial.append(float(np.sqrt(np.mean(d2*d2))/y.mean()))
            new_black.append(int((np.all(a==0,-1)&np.any(ref>1e-5,-1)).sum()))
            if i==0:
                shutil.copy2(folder/'desktop-preview.png',out/f'{label}-{component}.png')
                if label=='g0' and component=='combined':
                    shutil.copy2(folder/'finalOutput.exr',out/'g0-combined.exr')
                crop=Image.open(folder/'desktop-preview.png').crop((750,450,1250,700))
                crop.save(out/f'{label}-{component}-wall.png')
        mean=total/len(SEEDS);variance=np.maximum(0,sum2/len(SEEDS)-mean*mean)
        stat={'perSeed':results,'meanImage':metrics(mean,ref),'newBlackPixels':new_black,
              'wallSecondDifference':spatial}
        for region,sl in [('room',(slice(100,1040),slice(520,1450))),('wall',(slice(450,700),slice(750,1250)))]:
            stat[region+'NormalizedVariance']=float(variance[sl].sum()/np.square(mean[sl]).sum())
        summary['components'][component]=stat
        save(out/(label+'-quality.json'),summary)
        print(label+' '+component+' '+json.dumps({k:v for k,v in stat.items() if k!='perSeed'}),flush=True)
    storage(out)


def upward_kernel(out):
    save(out/'up-kernel-source.json',identity())
    summary={'roi':[1390,640,1660,900],'scope':'Fixed native-pixel region corresponding to the user-marked upward-view Global texture; no reference-fit or RGB filtering',
             'seedCount':8,'photons':2600000,'bounces':10}
    for label,smooth in [('old',False),('smooth',True)]:
        values=[];differences=[]
        for i,_,a,folder in images(out,'up-kernel-'+label,'global',2600000,10,smooth,scene=out/'fixtures/up.pyscene'):
            patch=a[640:900,1390:1660]
            values.append(patch.astype('f4'))
            y=patch.mean(-1);d=np.concatenate([np.diff(y,n=2,axis=0).ravel(),np.diff(y,n=2,axis=1).ravel()])
            differences.append(float(np.sqrt(np.mean(d*d))/y.mean()))
            if i==0:
                shutil.copy2(folder/'desktop-preview.png',out/f'up-kernel-{label}.png')
                Image.open(folder/'desktop-preview.png').crop((1390,640,1660,900)).save(out/f'up-kernel-{label}-crop.png')
        values=np.array(values);mean=values.mean(0)
        summary[label]={'normalizedVariance':float(values.var(0).sum()/np.square(mean).sum()),
                        'meanRgb':mean.mean((0,1)).tolist(),'secondDifference':differences}
        np.savez_compressed(out/f'up-kernel-{label}-roi.npz',singleFrames=values)
        save(out/'up-kernel.json',summary)
    summary['varianceReduction']=1-summary['smooth']['normalizedVariance']/summary['old']['normalizedVariance']
    summary['meanChange']=np.mean(summary['smooth']['meanRgb'])/np.mean(summary['old']['meanRgb'])-1
    summary['secondDifferenceReduction']=1-np.mean(summary['smooth']['secondDifference'])/np.mean(summary['old']['secondDifference'])
    save(out/'up-kernel.json',summary)
    print(json.dumps(summary),flush=True);storage(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['reference','compact-reference','evaluate','up-kernel'],required=True)
    p.add_argument('--label',default='quality');p.add_argument('--photons',type=int,default=2600000)
    p.add_argument('--bounces',type=int,default=10);p.add_argument('--smooth',action='store_true')
    p.add_argument('--component',choices=['all',*COMPONENTS],default='all')
    a=p.parse_args();out=a.output.resolve();assert out.is_relative_to(Path('E:/HRenderResults').resolve())
    if a.phase=='reference':reference(out)
    elif a.phase=='compact-reference':compact_reference(out)
    elif a.phase=='up-kernel':upward_kernel(out)
    else:evaluate(out,a.label,a.photons,a.bounces,a.smooth,COMPONENTS if a.component=='all' else [a.component])
