"""V2 的可见性、带宽和彩噪对照；保存原始计时，限制过程图占用。"""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import zipfile

import numpy as np
from PIL import Image

from run_surface_flux_c1 import ROOT, RUNTIME, SEEDS, run, rgba, save, sha, storage
from run_surface_boundary_c2 import clear_rolling
from run_view_stability_v1 import identity, write_fixtures, POSES
from analyze_photon_color_noise import fluctuations
from verify_realtime_evidence import percentile

FLAGS = ['--game-surface-boundary', '3', '--game-photon-sequence', '2',
         '--game-smooth-global', '--photon-max-bounces', '10']
SAMPLING = {'rr1': [], 'rr2': ['--game-roulette-mode','2'],
            'rr3': ['--game-roulette-mode','3'],
            'rr4': ['--game-roulette-mode','4'],
            'scatter2': ['--game-scatter-sampling','2'],
            'scatter3': ['--game-scatter-sampling','3']}


def prepare(out):
    assert not (out/'before.json').exists()
    frozen = json.loads((Path('E:/HRenderResults/SSPM-View-Stability-V1-20261031')/'source-after.json').read_text(encoding='utf-8'))
    current = identity()
    assert current['rendererSources'] == frozen['rendererSources']
    assert current['executableSha256'] == frozen['executableSha256']
    save(out/'before.json', current)
    names = list(current['rendererSources']) + ['tools/run-sspm-game.ps1', 'README-HRenderNew.md']
    with zipfile.ZipFile(out/'source-before.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(ROOT/name, name)
    shutil.copy2(RUNTIME/'HRenderNew.exe', out/'HRenderNew-V1.exe')
    save(out/'source-format.json', {name: {'bom': (b := (ROOT/name).read_bytes()).startswith(b'\xef\xbb\xbf'),
                                          'lf': b.count(b'\n'), 'crlf': b.count(b'\r\n')} for name in names})
    write_fixtures(out)
    save(out/'poses.json', POSES)
    print(f'FROZEN {storage(out)/2**20:.2f} MiB', flush=True)


def view(out, label, pose, flags):
    report, rolling = run(out, label+'-'+pose, scene=out/'fixtures'/(pose+'.pyscene'),
        channels=['finalOutput', 'gPhotonImage', 'gPosW', 'sspmTerminalNormal', 'sspmTerminalSurface', 'gDiffuseRadianceHitDist'],
        extra=[*FLAGS, *flags, '--profile-gpu'])
    folder = out/(label+'-'+pose)
    rgb = rgba(rolling/'finalOutput.exr')[..., :3]
    p = rgba(rolling/'gPosW.exr')
    n = rgba(rolling/'sspmTerminalNormal.exr')
    status = rgba(rolling/'gPhotonImage.exr')[..., 3].astype('u1')
    instance = np.fromfile(rolling/'sspmTerminalSurface.bin', dtype='<u4').reshape(1080,1920,2)[..., 0]
    valid = p[..., 3] > .5
    assert np.allclose(report['camera']['position'],POSES[pose][0],atol=1e-5,rtol=0)
    assert np.allclose(report['camera']['target'],POSES[pose][1],atol=1e-5,rtol=0)
    albedo=rgba(rolling/'gDiffuseRadianceHitDist.exr')[...,:3]
    Image.fromarray((np.clip(albedo,0,1)**(1/2.2)*255).astype('u1')).save(folder/'material-visibility.png')
    probes = np.flatnonzero(valid)[::max(1, int(valid.sum())//8192)][:8192]
    np.savez_compressed(folder/'geometry.npz', status=status, instance=instance, valid=valid,
                        indices=probes, positions=p.reshape(-1,4)[probes], normals=n.reshape(-1,4)[probes])
    Image.open(rolling/'desktop-preview.png').convert('RGB').save(folder/'preview.jpg',quality=94)
    colors=np.zeros((1080,1920,3),dtype='u1')
    colors[valid & ((status&1)!=0)] = (65,155,230)
    colors[valid & ((status&16)!=0)] = (245,150,50)
    colors[valid & ((status&1)==0)] = (255,30,80)
    Image.fromarray(colors).save(folder/'receiver-source.png')
    stats={'validTerminals': int(valid.sum()), 'unrepresentedTerminals':int((valid & ((status&1)==0)).sum()),
           'worldTerminals':int((valid & ((status&16)!=0)).sum()),
           'representedZeroRgb':int((valid & ((status&1)!=0) & (rgb==0).all(-1)).sum()),
           'instances':{str(int(i)):{'pixels':int((valid&(instance==i)).sum()),
                        'meanRgb':rgb[valid&(instance==i)].mean(0,dtype='f8').tolist()}
                        for i in np.unique(instance[valid])},
           'camera':report['camera'],'boundary':report['surfaceBoundary']}
    save(folder/'analysis.json', stats)
    # Final ROI HDRs are enough for local matched comparisons; avoid full frames per trial.
    np.savez_compressed(folder/'roi.npz', right=rgb[500:950,1550:1850], wall=rgb[650:900,1000:1270])
    clear_rolling(out)
    print(json.dumps({k:v for k,v in stats.items() if k not in ['instances','camera','boundary']}),flush=True)


def quality(out,label,component,pose,photons,flags):
    save(out/(label+'-'+component+'-'+pose+'-source.json'),identity())
    component_flags={'global':['--global-only'],'caustic':['--caustic-only'],'combined':[]}[component]
    region=(750,450,1250,700) if pose=='main' else (1390,640,1660,900)
    x0,y0,x1,y1=region
    patches=[];means=[];reference_metrics=[]
    reference=None
    if pose=='main':
        path=Path('E:/HRenderResults/SSPM-View-Stability-V1-20261031')/f'reference-{component}.npz'
        with np.load(path) as data:reference=data['mean'][y0:y1,x0:x1].astype('f8')
    b=0;batch_id=0
    while b<8:
        reserve=(16 if pose=='main' else 32)*2**20
        count=min(2,8-b,int((240*2**20-storage(out))//reserve))
        assert count>=1,'Curate process files before capturing more frames.'
        seeds=SEEDS[b:b+count]
        name=f'{label}-{component}-{pose}-b{batch_id}'
        report,rolling=run(out,name,scene=None if pose=='main' else out/'fixtures'/(pose+'.pyscene'),
            photons=photons,frames=count,channels=['finalOutput'],extra=[*FLAGS,*flags,*component_flags,
            '--game-evidence-seeds',','.join(map(str,seeds)),*(['--capture-frames','1'] if count>1 else [])])
        assert report['photonNoiseReduction']['photonSeed']==seeds[-1]
        assert report['sspm']['generatedFrames']==count and report['photonMaxBounces']==10
        for local in range(count):
            folder=rolling/f'frame-{local+1}' if local+1<count else rolling
            a=rgba(folder/'finalOutput.exr')[...,:3]
            assert np.isfinite(a).all()
            patches.append(a[y0:y1,x0:x1].copy())
            means.append(a[100:1040,520:1450].mean((0,1),dtype='f8').tolist())
            if reference is not None:
                reference_metrics.append(float(np.sqrt(np.square(patches[-1]-reference).sum()/np.square(reference).sum())))
            if b==0 and local==0:
                Image.open(folder/'desktop-preview.png').convert('RGB').save(out/f'{label}-{component}-{pose}.jpg',quality=94)
                Image.open(folder/'desktop-preview.png').crop(region).convert('RGB').save(out/f'{label}-{component}-{pose}-crop.jpg',quality=97)
        clear_rolling(out)
        b+=count;batch_id+=1
    values=np.array(patches)
    result={'seeds':SEEDS,'photons':photons,'pose':pose,'component':component,'region':region,
            'sourceReference':'V1 high-photon CPU-only reference; front-view visibility parity must be checked separately' if reference is not None else None,
            'fluctuations':fluctuations(values),'roomPerSeedMeanRgb':means,'perSeedNrmse':reference_metrics}
    if reference is not None:
        result['meanImageNrmse']=float(np.sqrt(np.square(values.mean(0)-reference).sum()/np.square(reference).sum()))
        result['referenceMeanRgb']=reference.mean((0,1)).tolist()
    np.savez_compressed(out/f'{label}-{component}-{pose}-roi.npz',singleFrames=values)
    save(out/f'{label}-{component}-{pose}-quality.json',result)
    print(json.dumps(result),flush=True);storage(out)


def performance(out,label,pose,photons,flags,window):
    save(out/(label+'-'+pose+'-timing-source.json'),identity())
    report,_=run(out,label+'-'+pose+'-'+('window' if window else 'gpu'),
        scene=None if pose=='main' else out/'fixtures'/(pose+'.pyscene'),photons=photons,
        frames=960 if window else 192,capture=False,window=window,
        extra=[*FLAGS,*flags,'--camera-step-z','.001',
               *([] if window else ['--profile-gpu','--benchmark-warmup','48'])])
    perf=report['performance']
    assert report['sspm']['generatedFrames']==(960 if window else 192)
    assert report['photonMaxBounces']==10 and not report['cutawayCamera']
    if window: values=[r['appFrameMs'] for r in perf['appFrameIntervals'] if r['completedFrame']>48]
    else: values=[r['pipelineGpuMs'] for r in perf['timingFrames'] if r['frame']>48]
    result={'p50':percentile(values,.5),'p95':percentile(values,.95),'meanMs':statistics.mean(values),
            'samples':len(values),'photons':photons,'resourceBytes':report['sspmSurfaceResources']['payloadBytes']}
    if window: result['meanFps']=1000/statistics.mean(values)
    else:
        stages=[r for r in perf['sspmStages'] if r['frame']>48]
        result['stageP50Ms']={k:percentile([r[k] for r in stages],.5) for k in stages[0] if k!='frame'}
    save(out/(label+'-'+pose+'-'+('window' if window else 'gpu')+'-summary.json'),result)
    print(json.dumps(result),flush=True)


def front_parity(out):
    report,rolling=run(out,'front-visibility-parity',channels=['finalOutput'],extra=FLAGS)
    actual=rgba(rolling/'finalOutput.exr')[...,:3]
    path=Path('E:/HRenderResults/SSPM-View-Stability-V1-20261031/g0-combined.exr')
    expected=rgba(path)[...,:3]
    result={}
    for name,s in [('full',(slice(None),slice(None))),('qualityWall',(slice(450,700),slice(750,1250)))]:
        a,b=actual[s].astype('f8'),expected[s].astype('f8')
        result[name]={'relativeL2':float(np.linalg.norm(a-b)/np.linalg.norm(b)),'maxAbs':float(abs(a-b).max())}
    result['frozenCapture']={'path':str(path),'sha256':sha(path)}
    result['source']=identity()
    result['referenceScope']='Front wall only may use the old high-photon reference if visibility parity passes.'
    save(out/'front-visibility-parity.json',result)
    assert result['qualityWall']['relativeL2']<3e-6,result
    clear_rolling(out)
    print(json.dumps({k:v for k,v in result.items() if k!='source'}),flush=True)


def contracts(out,label='v2'):
    flags=[*FLAGS,'--game-surface-boundary','4',*SAMPLING['rr3']]
    result={}
    report,rolling=run(out,label+'-light-response',scene=out/'fixtures/rotate.pyscene',frames=2,
        extra=[*flags,'--light-change-at-frame','2','--light-scale','.5','--capture-frames','1'])
    a,b=[rgba(x)[...,:3].astype('f8') for x in [rolling/'frame-1/finalOutput.exr',rolling/'finalOutput.exr']]
    result['lightHalfRelativeL2']=float(np.linalg.norm(b-.5*a)/np.linalg.norm(.5*a))
    assert result['lightHalfRelativeL2']<3e-6 and report['sspm']['generatedFrames']==2
    clear_rolling(out)
    _,rolling=run(out,label+'-water-warm',frames=2,
        extra=[*flags,'--water-change-at-frame','2','--water-deformation','.025','--capture-frames','1'])
    a,warm=[rgba(x)[...,:3].astype('f8') for x in [rolling/'frame-1/finalOutput.exr',rolling/'finalOutput.exr']]
    with np.load(out/'quality-combined-main-roi.npz') as stored:
        reference=stored['singleFrames'][0].astype('f8')
    result['mainQualityRoiRegression']=float(np.linalg.norm(a[450:700,750:1250]-reference)/np.linalg.norm(reference))
    assert result['mainQualityRoiRegression']<3e-6
    result['waterChangeMagnitude']=float(np.linalg.norm(warm-a)/np.linalg.norm(a))
    clear_rolling(out)
    _,rolling=run(out,label+'-water-cold',extra=[*flags,'--water-change-at-frame','1','--water-deformation','.025'])
    cold=rgba(rolling/'finalOutput.exr')[...,:3].astype('f8')
    result['waterWarmColdRelativeL2']=float(np.linalg.norm(warm-cold)/np.linalg.norm(cold))
    assert result['waterWarmColdRelativeL2']<3e-6 and result['waterChangeMagnitude']>.001
    clear_rolling(out)
    _,rolling=run(out,label+'-backlit',scene='tests/hrender/fixtures/AdaptiveThinSheetBacklight.pyscene',extra=flags)
    result['backlitMaxAbs']=float(abs(rgba(rolling/'finalOutput.exr')[...,:3]).max())
    assert result['backlitMaxAbs']==0
    clear_rolling(out)
    report,_=run(out,label+'-lifecycle',frames=6,capture=False,extra=[*flags,'--exercise-lifecycle'])
    result['lifecycleSize']=[report['width'],report['height']]
    report,_=run(out,label+'-path-diagnostics',capture=False,extra=[*flags,'--game-photon-diagnostics'])
    result['photonDiagnostics']=report['sspmPhotonDiagnostics']
    save(out/(label+'-contracts.json'),result)
    print(json.dumps(result),flush=True)


def loop_parity(out):
    save(out/'kernel-r2-source.json',identity())
    view(out,'r1-reproduced','rotate',['--game-surface-boundary','5'])
    parity={}
    with np.load(out/'matched-r1-rotate/roi.npz') as before,np.load(out/'r1-reproduced-rotate/roi.npz') as after:
        for name in before.files:
            a,b=before[name].astype('f8'),after[name].astype('f8')
            parity[name]={'relativeL2':float(np.linalg.norm(a-b)/np.linalg.norm(a)),
                          'maxAbs':float(abs(a-b).max())}
            assert parity[name]['relativeL2']<3e-6,parity
    save(out/'r1-reproduction-parity.json',parity)
    results={}
    for name,mode in [('two-dimensional',3),('separable',4)]:
        report,rolling=run(out,'indirect-kernel-'+name,scene=out/'fixtures/rotate.pyscene',
            extra=[*FLAGS,'--global-only','--game-global-component','2','--game-surface-boundary',str(mode)])
        rgb=rgba(rolling/'finalOutput.exr')[...,:3].astype('f8')
        if mode==3:reference=rgb
        else:
            results={'relativeL2':float(np.linalg.norm(rgb-reference)/np.linalg.norm(reference)),
                     'maxAbs':float(abs(rgb-reference).max())}
            assert results['relativeL2']<3e-6,results
        clear_rolling(out)
    save(out/'bounded-kernel-loop-parity.json',results)


def domain_regression(out):
    save(out/'domain-regression-source.json',identity())
    results={}
    for pose in POSES:
        view(out,'domain-final',pose,['--game-surface-boundary','4',*SAMPLING['rr3']])
        entry={}
        with np.load(out/f'v2-final-{pose}/roi.npz') as before,np.load(out/f'domain-final-{pose}/roi.npz') as after:
            for name in before.files:
                a,b=before[name].astype('f8'),after[name].astype('f8')
                entry[name]=float(np.linalg.norm(a-b)/np.linalg.norm(a))
                assert entry[name]<3e-6,entry
        with np.load(out/f'v2-final-{pose}/geometry.npz') as before,np.load(out/f'domain-final-{pose}/geometry.npz') as after:
            for name in ['valid','status','instance']:
                assert np.array_equal(before[name],after[name]),(pose,name)
        results[pose]=entry
    save(out/'domain-regression.json',results)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['prepare','view','quality','performance','front-parity','screen','final-quality','views','contracts','formal','window','loop-parity','domain-regression','domain-contracts','remaining-quality'],required=True)
    p.add_argument('--label',default='v1-normal')
    p.add_argument('--pose',choices=['main',*POSES],default='rotate')
    p.add_argument('--sampling',choices=SAMPLING,default='rr1')
    p.add_argument('--component',choices=['global','caustic','combined'],default='global')
    p.add_argument('--photons',type=int,default=2600000)
    p.add_argument('--window',action='store_true')
    p.add_argument('--extra',default='[]')
    a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.phase=='prepare': prepare(out)
    elif a.phase=='front-parity':front_parity(out)
    elif a.phase=='screen':
        for name in ['rr1','rr2','rr3','rr4','scatter3']:
            performance(out,'screen-'+name,'main',2600000,
                        ['--game-surface-boundary','4',*SAMPLING[name]],False)
    elif a.phase=='final-quality':
        front_parity(out)
        quality(out,'equal-budget','global','main',2200000,['--game-surface-boundary','4',*SAMPLING['rr3']])
        for component in ['caustic','combined']:
            for label,sampling in [('baseline','rr1'),('quality','rr3')]:
                quality(out,label,component,'main',2600000,['--game-surface-boundary','4',*SAMPLING[sampling]])
    elif a.phase=='views':
        save(out/'final-views-source.json',identity())
        for pose in POSES:
            if not (out/('v1-normal-'+pose)).exists(): view(out,'v1-normal',pose,[])
            view(out,'v2-final',pose,['--game-surface-boundary','4',*SAMPLING['rr3']])
        view(out,'v2-detail','rotate',['--game-surface-boundary','4'])
        loop_parity(out)
    elif a.phase=='loop-parity':loop_parity(out)
    elif a.phase=='contracts':contracts(out)
    elif a.phase=='domain-contracts':contracts(out,'domain-v2')
    elif a.phase=='domain-regression':domain_regression(out)
    elif a.phase=='remaining-quality':
        for component in ['caustic','combined']:
            quality(out,'equal-budget',component,'main',2200000,['--game-surface-boundary','4',*SAMPLING['rr3']])
        for label,sampling in [('baseline','rr1'),('rr3','rr3')]:
            quality(out,label,'global','up',2600000,['--game-surface-boundary','4',*SAMPLING[sampling]])
    elif a.phase in ['formal','window']:
        save(out/(a.phase+'-source.json'),identity())
        (out/(a.phase+'-environment.txt')).write_text(subprocess.check_output(['nvidia-smi'],text=True),encoding='utf-8')
        configs={'v1':['--game-surface-boundary','3'],
                 'detail':['--game-surface-boundary','4'],
                 'quality':['--game-surface-boundary','4',*SAMPLING['rr3']],
                 'budget':['--game-surface-boundary','4',*SAMPLING['rr3']]}
        if a.phase=='formal':
            for pose in ['main','up','rotate']:
                labels=['v1','detail','quality'] if pose!='main' else ['v1','detail','quality','budget']
                for repeat in range(3):
                    for name in labels[repeat:]+labels[:repeat]:
                        performance(out,f'formal-r{repeat}-{name}',pose,2200000 if name=='budget' else 2600000,configs[name],False)
        else:
            for pose in ['main','up','rotate']:
                for name in ['v1','quality']:
                    performance(out,'formal-'+name,pose,2600000,configs[name],True)
    elif a.phase=='view':
        assert a.pose!='main'
        save(out/(a.label+'-source.json'),identity())
        view(out,a.label,a.pose,json.loads(a.extra))
    elif a.phase=='quality':quality(out,a.label,a.component,a.pose,a.photons,[*SAMPLING[a.sampling],*json.loads(a.extra)])
    else:performance(out,a.label,a.pose,a.photons,[*SAMPLING[a.sampling],*json.loads(a.extra)],a.window)


if __name__=='__main__': main()
