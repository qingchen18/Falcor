"""阶段 A：真实 GPU 材质约定、单帧场景和旧版回归；只保留有界证据。"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image

from run_surface_flux_c1 import ROOT, RUNTIME, run, rgba, save, storage
from run_surface_boundary_c2 import clear_rolling, provenance

FLAGS = ['--game-surface-boundary', '7', '--game-photon-sequence', '2',
         '--game-smooth-global', '--game-roulette-mode', '3', '--photon-max-bounces', '10']
AFLAGS = ['--game-consistent-transport', '--sampling-mode', '0', '--game-camera-policy', '1']
EVIDENCE_SEEDS = [1337, 2112, 4099, 7301]


def fresnel(eta, cosine):
    sin2 = eta*eta*(1-cosine*cosine)
    if sin2 >= 1:
        return 1.
    c = math.sqrt(1-sin2)
    return .5*((eta*cosine-c)/(eta*cosine+c))**2 + .5*((cosine-eta*c)/(cosine+eta*c))**2


def probe(out):
    folder=out/'gpu-contracts'
    folder.mkdir(exist_ok=False)
    cmd=[str(RUNTIME/'HRenderNew.exe'),'--headless','--renderer','preview','--no-nrd',
         '--transport-probe','--scene',str(ROOT/'tests/hrender/fixtures/TransportProbe.pyscene'),
         '--width','1920','--height','1080','--frames','1','--report',str(folder/'result.json')]
    save(folder/'command.json',cmd)
    with (folder/'console.log').open('w',encoding='utf-8') as log:
        result=subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,timeout=300)
    assert result.returncode==0, (folder/'console.log').read_text(encoding='utf-8')[-5000:]
    report=json.loads((folder/'result.json').read_text(encoding='utf-8'))
    rows=report['transportProbe']['cases']
    checks=[]
    for row in rows:
        name,mode=row['material'],row['mode']
        eta=row['ior'] if row['backface'] else 1/row['ior']
        if name in ['TransportWhite','TransportGreen','TransportBlack']:
            error=float(np.max(np.abs(np.array(row['weightValid'][:3])-row['baseColor'][:3])))
            assert error<2e-6 and row['weightValid'][3]==1 and row['events'][2]==1, row
            checks.append({'case':name,'mode':mode,'lambertAbsoluteError':error})
        elif 'Rough' not in name:
            F=fresnel(eta,row['cosTheta'])
            weighted=mode==2 and name=='TransportStandardGlass'
            expectedR=(1. if F==1 else 0.) if weighted else F
            tolerance=6*math.sqrt(F*(1-F)/row['samples'])+2e-5
            assert abs(row['events'][0]-expectedR)<tolerance, row
            expected=1. if mode==0 or F==1 else ((1-F)*eta*eta if weighted else F+(1-F)*eta*eta)
            error=abs(row['weightValid'][0]-expected)
            assert error<tolerance*max(1,eta*eta)+3e-5 and row['weightValid'][3]==1, row
            checks.append({'case':name,'mode':mode,'backface':row['backface'],'cosTheta':row['cosTheta'],
                           'expectedReflection':expectedR,'measuredReflection':row['events'][0],
                           'expectedMeanWeight':expected,'measuredMeanWeight':row['weightValid'][0]})
        if 'Rough' in name and mode==1:
            importance=next(r for r in rows if r['material']==name and r['mode']==0 and
                            r['backface']==row['backface'] and r['cosTheta']==row['cosTheta'])
            assert np.allclose(row['reflected'],importance['reflected'],atol=1e-6,rtol=1e-6)
            assert np.allclose(row['transmitted'][:3],np.array(importance['transmitted'][:3])*eta*eta,atol=1e-6,rtol=3e-6)
            checks.append({'case':name,'backface':row['backface'],'cosTheta':row['cosTheta'],
                           'roughRadianceImportanceRelationPassed':True})
    maximum=0.
    for pair in report['transportProbe']['adjointSamples']:
        a,b=np.array(pair['flux']),np.array(pair['radiance'])
        assert a[3]==b[3],pair
        if not a[3]:
            continue
        wi=np.array([.3,0,1]);wi/=np.linalg.norm(wi)
        wo=np.array(pair['direction'][:3]);ns=np.array(pair['normalEta'][:3]);eta=pair['normalEta'][3]
        correction=abs(np.dot(wi,ns)*wo[2]/(wi[2]*np.dot(wo,ns)))
        expected=b[:3]*correction/(eta*eta if pair['direction'][3] else 1)
        error=float(np.max(abs(a[:3]-expected)/np.maximum(abs(expected),1e-7)))
        maximum=max(maximum,error)
        assert error<2e-5,pair
    save(out/'transport-contracts.json',{'passed':True,'caseCount':len(rows),'checks':checks,
         'adjointCases':len(report['transportProbe']['adjointSamples']),'adjointMaxRelativeError':maximum,
         'scope':'flat-frame furnace/Fresnel; tilted-frame adjoint identity; direct production sampler calls; no image history',
         'totalSamples':sum(r['samples'] for r in rows)})
    print('GPU transport contracts passed',len(rows),flush=True)


def baseline(out):
    out.mkdir(parents=True, exist_ok=False)
    provenance(out, 'before')
    _, rolling = run(out, 'baseline', extra=FLAGS)
    shutil.copy2(rolling/'finalOutput.exr', out/'baseline.exr')
    with Image.open(rolling/'desktop-preview.png') as im:
        im.convert('RGB').save(out/'baseline.jpg', quality=94)
    clear_rolling(out)
    storage(out)


def parity(out):
    _, rolling = run(out, 'legacy-parity', extra=FLAGS)
    a, b = rgba(out/'baseline.exr'), rgba(rolling/'finalOutput.exr')
    error = float(np.linalg.norm(a.astype('f8')-b)/max(np.linalg.norm(a.astype('f8')), 1e-20))
    save(out/'legacy-parity.json', {'relativeL2': error, 'limit': 3e-6})
    assert error < 3e-6, error
    clear_rolling(out)


def calibration(out):
    images={}
    result={}
    for name,consistent,bent in [('flat',True,False),('bent',True,True),('bent-old',False,True)]:
        scene='tests/hrender/fixtures/SurfaceArrival'+('Bent' if bent else 'Flat')+'.pyscene'
        flags=['--game-statistics-mode','1','--photon-max-bounces','2','--global-only',
               '--game-global-component','1',*(AFLAGS if consistent else [])]
        report,rolling=run(out,'calibration-'+name,scene=scene,channels=['finalOutput','gPosW'],extra=flags)
        image=rgba(rolling/'finalOutput.exr')[...,:3]
        p=rgba(rolling/'gPosW.exr')
        mask=(p[...,3]>.5)&(np.abs(p[...,0])<.3)&(np.abs(p[...,2])<.3)
        exact=np.array([.6,.4,.2])*np.array([16,12,8])*2/(np.pi*(p[...,0:1]**2+p[...,2:3]**2+4)**1.5)
        measured=image[mask].mean(0,dtype='f8')
        expected=exact[mask].mean(0,dtype='f8')
        error=measured/expected-1
        result[name]={'measured':measured.tolist(),'expected':expected.tolist(),'relativeMeanError':error.tolist(),
                      'independentArrivals':report['sspm']['independentArrivals'],
                      'recoveredArrivals':report['sspm']['recoveredArrivals'],
                      'invalidSamples':report['sspm']['invalidSample']}
        images[name]=image[mask]
        if consistent:
            assert max(abs(error))<.02, result[name]
            assert report['gameSurface']['independentDepositCompiled']
        clear_rolling(out)
    parity_error=float(np.linalg.norm(images['flat']-images['bent'])/np.linalg.norm(images['flat']))
    assert parity_error<3e-6, parity_error
    assert result['bent']['recoveredArrivals']>0
    save(out/'calibration.json',{'passed':True,'cases':result,'flatBentRelativeL2':parity_error,
                               'scope':'incoming deposits and planar area normalization, not an adjoint shading-normal test'})
    print('Planar calibration and independent arrivals passed',flush=True)


def scenes(out):
    fixtures=out/'fixtures'
    fixtures.mkdir(exist_ok=True)
    poses={'front':None,
           'wall':([0,.9909,4.3153],[0,.9909,3.3153]),
           'block':([1.0259,.5755,.0405],[.0607,.5352,-.2179])}
    metrics={}
    for pose,coords in poses.items():
        metrics[pose]={}
        for variant in ['legacy','transport']:
            sceneName='waterCausticPhysical.pyscene' if variant=='transport' else 'waterCaustic.pyscene'
            source=ROOT/'data/HRender/scenes/water-caustic'/sceneName
            scene=fixtures/(pose+'-'+variant+'.pyscene')
            lines=['from falcor import *',f'sceneBuilder.importScene({source.as_posix()!r})']
            extra=[*FLAGS,*(AFLAGS if variant=='transport' else [])]
            if coords:
                lines+=['camera=Camera()',f'camera.position=float3{tuple(coords[0])}',
                        f'camera.target=float3{tuple(coords[1])}','camera.up=float3(0,1,0)',
                        'camera.focalLength=66','sceneBuilder.addCamera(camera)','sceneBuilder.selectedCamera=camera']
            else:
                extra+=['--camera-target-y','.990944','--camera-target-z','0']
            scene.write_text('\n'.join(lines)+'\n',encoding='utf-8')
            report,rolling=run(out,pose+'-'+variant,scene=scene,extra=extra,channels=['finalOutput','gPosW'])
            im=rgba(rolling/'finalOutput.exr')[...,:3]
            p=rgba(rolling/'gPosW.exr')
            valid=p[...,3]>.5
            metrics[pose][variant]={'validPixels':int(valid.sum()),
                'meanRGB':im[valid].mean(0,dtype='f8').tolist(),
                'zeroRGBFraction':float(np.all(im[valid]<=1e-8,-1).mean()),
                'camera':report['vbuffer'],'settings':report['gameS2']}
            with Image.open(rolling/'desktop-preview.png') as image:
                image.convert('RGB').save(out/(pose+'-'+variant+'.jpg'),quality=94)
            clear_rolling(out)
            save(out/'scene-metrics.json',metrics)
    provenance(out,'after')
    storage(out)


def noise(out):
    # 同种子对照相对波动、绝对色差波动与平均亮度；单帧参考误差需要另外的收敛解。
    summary={}
    rois={'wall':(880,440,1200,760),'block':(880,420,1200,740)}
    for pose,box in rois.items():
        summary[pose]={}
        for variant in ['legacy','transport']:
            flags=[*FLAGS,*(AFLAGS if variant=='transport' else []),
                   '--game-evidence-seeds',','.join(map(str,EVIDENCE_SEEDS)),'--capture-frames','1,2,3']
            _,rolling=run(out,'noise-chroma-'+pose+'-'+variant,scene=out/'fixtures'/(pose+'-'+variant+'.pyscene'),
                          frames=4,channels=['finalOutput'],extra=flags)
            values=[]
            x0,y0,x1,y1=box
            for index in range(4):
                folder=rolling/('frame-'+str(index+1)) if index<3 else rolling
                values.append(rgba(folder/'finalOutput.exr')[y0:y1,x0:x1,:3].copy())
            samples=np.array(values,dtype='f8')
            mean=samples.mean(0)
            variance=samples.var(0,ddof=1)
            red_green = samples[...,0] - samples[...,1]
            lum=mean @ np.array([.2126,.7152,.0722])
            summary[pose][variant]={'seedCount':4,'ROI':box,'meanRGB':mean.mean((0,1)).tolist(),
                'relativeRgbStd':float(np.sqrt(variance.mean()/np.mean(mean**2))),
                'absoluteRgbStd':float(np.sqrt(variance.mean())),
                'absoluteRedGreenStd':float(np.sqrt(red_green.var(0,ddof=1).mean())),
                'zeroSamplesFraction':float(np.mean(np.all(samples<=1e-8,axis=-1))),
                'meanLuminance':float(lum.mean())}
            clear_rolling(out)
            save(out/'noise.json',summary)


def performance(out):
    summaries=[]
    for repeat in range(2):
        for pose in ['front','wall','block']:
            for variant in (['legacy','transport'] if repeat==0 else ['transport','legacy']):
                flags=[*FLAGS,*(AFLAGS if variant=='transport' else []),'--profile-gpu','--benchmark-warmup','24']
                if pose=='front':
                    flags+=['--camera-target-y','.990944','--camera-target-z','0']
                name=f'performance-{repeat}-{pose}-{variant}'
                report,_=run(out,name,scene=out/'fixtures'/(pose+'-'+variant+'.pyscene'),
                             frames=128,capture=False,extra=flags)
                save(out/'performance-progress.json',{'completed':name})
                summaries.append({'run':name,'performance':report['performance']})
    save(out/'performance-raw.json',summaries)


def optics(out):
    results={}
    for name,variant,policy in [('legacy-weighted','legacy',1),('full-camera','transport',3)]:
        flags=[*FLAGS,*(AFLAGS if variant=='transport' else []),'--game-camera-policy',str(policy),
               '--camera-target-y','.990944','--camera-target-z','0']
        report,rolling=run(out,name,scene=out/'fixtures'/('front-'+variant+'.pyscene'),
                          extra=flags,channels=['finalOutput','gPosW'])
        rgb=rgba(rolling/'finalOutput.exr')[...,:3]
        # 同一固定屏幕 ROI，保留未命中和零值；不同相机路径不选成功像素作比较。
        room=rgb[27:1045,451:1469]
        results[name]={'roomMeanRGB':room.mean((0,1),dtype='f8').tolist(),
                       'zeroFraction':float(np.all(room<=1e-8,-1).mean()),'camera':report['vbuffer']}
        with Image.open(rolling/'desktop-preview.png') as image:
            image.convert('RGB').save(out/(name+'.jpg'),quality=94)
        clear_rolling(out)
    save(out/'optics.json',results)


def dynamic(out):
    report,rolling=run(out,'moving-wall',scene=out/'fixtures/wall-transport.pyscene',frames=96,
                      extra=[*FLAGS,*AFLAGS,'--camera-step-z','-.01'])
    assert report['sspm']['generatedFrames']==96 and report['vbuffer']['nonfinite']==0
    assert np.isfinite(rgba(rolling/'finalOutput.exr')).all()
    with Image.open(rolling/'desktop-preview.png') as image:
        image.convert('RGB').save(out/'moving-wall-final.jpg',quality=94)
    clear_rolling(out)


def summarize(out):
    contract=json.loads((out/'transport-contracts.json').read_text(encoding='utf-8'))
    calibration_data=json.loads((out/'calibration.json').read_text(encoding='utf-8'))
    noise_data=json.loads((out/'noise.json').read_text(encoding='utf-8'))
    perf=json.loads((out/'performance-raw.json').read_text(encoding='utf-8'))
    moving=json.loads((out/'moving-wall/result.json').read_text(encoding='utf-8'))
    start=json.loads((out/'wall-transport/result.json').read_text(encoding='utf-8'))['camera']
    assert moving['frames'] == moving['sspm']['generatedFrames'] == 96
    assert moving['success'] and moving['vbuffer']['nonfinite'] == 0
    for point in ('position','target'):
        displacement=np.array(moving['camera'][point])-start[point]
        np.testing.assert_allclose(displacement,[0,0,-.95],rtol=0,atol=2e-5)
    result={'contracts':contract,'calibration':calibration_data,'noise':noise_data,'performance':{},
            'movingWall':{'frames':moving['frames'],'startPosition':start['position'],
                          'endPosition':moving['camera']['position'],'nonfinite':moving['vbuffer']['nonfinite']},
            'cameraScope':'default weighted transmission plus TIR, non-TIR reflection omitted; full-BSDF diagnostic available',
            'limits':['Four independent seeds characterize RGB fluctuation, not a converged quality/error reference.',
                      'Material and transport models differ from V3; lower brightness is not a noise improvement metric.',
                      'Flat Lambert receivers are calibrated; arbitrary normal-mapped receivers and nested media are not certified.',
                      'Near-field support and caustic kernel widths are unchanged.']}
    for pose in ['front','wall','block']:
        result['performance'][pose]={}
        for variant in ['legacy','transport']:
            runs=[r['performance'] for r in perf if r['run'].endswith('-'+pose+'-'+variant)]
            values=[x['pipelineGpuMs'] for r in runs for x in r['timingFrames'] if x['frame']>24]
            trace=[x['traceDepositMs'] for r in runs for x in r['sspmStages'] if x['frame']>24]
            result['performance'][pose][variant]={'pipelineGpuP50Ms':float(np.median(values)),
                'pipelineGpuP95Ms':float(np.quantile(values,.95)),'traceDepositP50Ms':float(np.median(trace)),
                'samples':len(values),'repeats':len(runs),
                'scope':'synchronized GPU pass sum; excludes UI, presentation and CPU waits; not game FPS'}
    launcher=json.loads((out/'launcher.json').read_text(encoding='utf-8'))
    assert launcher['success'] and launcher['gameS2']['consistentTransport']
    assert launcher['gameS2']['cameraPolicy']==1 and launcher['samplingMode']==0
    assert launcher['width']==1920 and launcher['height']==1080 and launcher['photonCount']==2600000
    assert launcher['frames']==128 and launcher['photonMaxBounces']==10 and launcher['gameS2']['freshPhotonsEveryFrame']
    assert not (launcher['denoise'] or launcher['gameS2']['radianceHistory'] or launcher['vrEnabled'])
    assert launcher['scene'].endswith('waterCausticPhysical.pyscene')
    source=json.loads((out/'after-source.json').read_text(encoding='utf-8'))
    result['measurement']={**{key:launcher[key] for key in ('adapter','width','height','photonCount','photonMaxBounces','displayTransform')},
        'executableSha256':source['executableSha256'],'sourceBase':source['head'],'evidenceSeeds':EVIDENCE_SEEDS,
        'redGreenMetric':'RMS over the ROI of the per-pixel sample standard deviation (ddof=1) of linear R-G across seeds.'}
    result['launcher']={'passed':True,'frames':launcher['frames'],'scene':Path(launcher['scene']).name}
    values=[x['appFrameMs'] for x in launcher['performance']['appFrameIntervals'] if x['completedFrame']>24]
    result['launcher']['windowAppFrameP50Ms']=float(np.median(values))
    result['launcher']['windowAppFrameP95Ms']=float(np.quantile(values,.95))
    result['launcher']['approxFpsFromMedianInterval']=float(1000/np.median(values))
    save(out/'summary.json',result)
    print(json.dumps({'performance':result['performance'],'launcher':result['launcher']},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['baseline','parity','probe','calibration','scenes','noise','performance','optics','dynamic','summarize'])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    globals()[args.action](args.out)
