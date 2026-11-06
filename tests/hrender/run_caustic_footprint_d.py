"""同机位验收 D 的单帧焦散。高采样参考只在 CPU 评分时取平均。"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from run_adaptive_guiding import fixture
from run_surface_boundary_c2 import clear_rolling
from run_surface_flux_c1 import ROOT, RUNTIME, SEEDS, rgba, run, save, sha
from run_surface_global_c import BUDGET, Y, check, dilate, options, reproject, scene

REVIEW = ROOT/'docs/delivery/sspm-box-white-review-c'
POSE = json.loads((REVIEW/'analysis.json').read_text(encoding='utf-8'))
REGIONS = POSE['roiXYXY']
REFERENCE_SEEDS = [40009, 50021, 60013, 70001, 80021, 90001, 99991, 110017]


def settings(version):
    return options('C') + (['--game-caustic-footprint'] if version == 'D' else [])


def box(out):
    return fixture(out, 'box', tuple(POSE['position']), tuple(POSE['target']), up=tuple(POSE['up']))


def verify(report, version):
    check(report, 'C')
    assert report['gameS2']['causticFootprint'] == report['surfaceBoundary']['causticFootprint'] == (version == 'D')
    assert report['photonSequence'] == 2 and report['photonMaxBounces'] == 10


def samples(out, version, component, reference=False, label=''):
    seeds = REFERENCE_SEEDS if reference else SEEDS
    budget = 4*BUDGET if reference else BUDGET
    if component == 'global' and not label:
        seeds = seeds[:2]
    regions = {k:[] for k in REGIONS}
    for start in range(0,len(seeds),4):
        batch = seeds[start:start+4]
        flags = settings(version) + {'full':[], 'caustic':['--caustic-only'], 'global':['--global-only']}[component]
        flags += ['--game-evidence-seeds', ','.join(map(str,batch)), '--capture-frames', ','.join(map(str,range(1,len(batch))))]
        name = f"{label}{'reference' if reference else version}-{component}-{start}"
        report, temp = run(out,name,scene=box(out),photons=budget,frames=len(batch),extra=flags)
        verify(report,version)
        for i in range(len(batch)):
            frame = temp if i+1==len(batch) else temp/f'frame-{i+1}'
            image = rgba(frame/'finalOutput.exr')[...,:3]
            assert np.isfinite(image).all() and image.min()>=0
            for k,(x,y,r,b) in REGIONS.items():
                regions[k].append(image[y:b,x:r].copy())
            if not reference and start+i==0:
                with Image.open(frame/'desktop-preview.png') as preview:
                    preview.convert('RGB').save(out/f'{version}-{component}.jpg',quality=94,subsampling=0)
        clear_rolling(out)
    return {k:np.stack(rows) for k,rows in regions.items()}


def grazing(out):
    reference=samples(out,'C','global',True,'grazing-')
    result={}
    for version in 'CD':
        regions=samples(out,version,'global',label='grazing-')
        _,temp=run(out,'grazing-geometry-'+version,scene=box(out),extra=settings(version)+['--global-only'],
                   channels=['gPhotonImage','sspmTerminalNormal','sspmTerminalSurface'])
        states=rgba(temp/'gPhotonImage.exr')[...,3].astype('i4')
        instance=np.fromfile(temp/'sspmTerminalSurface.bin','<u4').reshape(1080,1920,2)[...,0]
        result[version]={}
        for k,(x,y,r,b) in REGIONS.items():
            assert len(np.unique(instance[y:b,x:r]))==1
            data=regions[k].astype('f8'); rg=data[...,0]-data[...,1]
            truth=reference[k].mean(0,dtype='f8')
            result[version][k]={'nearChartPercent':float(100*((states[y:b,x:r]&64)!=0).mean()),
                'sigmaRG':float(np.sqrt(rg.var(0,ddof=1).mean())),
                'referenceRmsRG':float(np.sqrt(np.square(rg-(truth[...,0]-truth[...,1])).mean())),
                'meanRGB':data.mean(axis=(0,1,2)).tolist(),'meanY':float((data@Y).mean()),
                'zeroFraction':float((data.max(axis=-1)<=1e-8).mean())}
        clear_rolling(out)
    save(out/'grazing.json',result)


def second_floor(out):
    view=fixture(out,'floor-oblique',(.62,.47,.74),(-.18,.01,-.78))
    result={}
    for v in 'CD':
        batch=SEEDS[:4]
        flags=settings(v)+['--global-only','--game-evidence-seeds',','.join(map(str,batch)),'--capture-frames','1,2,3']
        _,temp=run(out,'second-floor-'+v,scene=view,frames=4,extra=flags,
                   channels=['finalOutput','gPhotonImage','sspmTerminalNormal','sspmTerminalSurface','gPathInfo'])
        normals=rgba(temp/'sspmTerminalNormal.exr')
        ids=np.fromfile(temp/'sspmTerminalSurface.bin','<u4').reshape(1080,1920,2)[...,0]
        mask=(ids==0)&(normals[...,1]>.99)&(rgba(temp/'gPathInfo.exr')[...,0]==1)
        assert mask.sum()>3000
        colors=[];coverage=[]
        for i in range(1,5):
            folder=temp if i==4 else temp/f'frame-{i}'
            colors.append(rgba(folder/'finalOutput.exr')[...,:3][mask])
            states=rgba(folder/'gPhotonImage.exr')[...,3].astype('i4')
            coverage.append(float(100*((states[mask]&64)!=0).mean()))
            if i==1:
                with Image.open(folder/'desktop-preview.png') as im: im.convert('RGB').save(out/f'floor-view-{v}.jpg',quality=94)
        data=np.stack(colors).astype('f8');rg=data[...,0]-data[...,1]
        result[v]={'pixels':int(mask.sum()),'nearChartPercent':float(np.mean(coverage)),
                   'sigmaRG':float(np.sqrt(rg.var(0,ddof=1).mean())),'meanY':float((data@Y).mean()),
                   'zeroFraction':float((data.max(axis=-1)<=1e-8).mean())}
        clear_rolling(out)
    save(out/'second-floor.json',result)


def peaks(y):
    ring = np.stack([np.roll(y,(dy,dx),axis=(-2,-1)) for dx,dy in
                     [(0,9),(0,-9),(9,0),(-9,0),(7,7),(-7,-7),(7,-7),(-7,7)]])
    return ((y>.7)&(y>ring.max(0)+.05)&(y>ring.mean(0)+.15))[...,9:-9,9:-9]


def crossing_width(row):
    """局部峰相对两侧背景的半高全宽，在像素中心之间线性插值。"""
    mid = len(row)//2
    peak = mid-2 + int(np.argmax(row[mid-2:mid+3]))
    background = float(np.percentile(row,20))
    level = (row[peak]+background)*.5
    left=np.where(row[:peak]<level)[0]; right=np.where(row[peak+1:]<level)[0]
    if not len(left) or not len(right): return None
    l=int(left[-1]); r=peak+1+int(right[0])
    return float((r-1+(row[r-1]-level)/(row[r-1]-row[r]))-(l+(level-row[l])/(row[l+1]-row[l])))


def ridges(reference):
    """测试前从独立参考固定剖面位置，要求亮脊在相邻两行中仍然存在。"""
    candidates=[]
    for y in range(8,reference.shape[0]-8,5):
        for x in range(24,reference.shape[1]-24):
            row=reference[y,x-24:x+25]
            height=row[24]-np.percentile(row,20)
            if height<.20 or np.argmax(row[20:29])!=4: continue
            if min(reference[y+dy,x-5:x+6].max() for dy in (-4,4))<row[24]-.35*height: continue
            width=crossing_width(row)
            if width is not None and 3<=width<=18: candidates.append((height,x,y,width))
    selected=[]
    for _,x,y,w in sorted(candidates,reverse=True):
        if all((x-u)**2+(y-v)**2>24**2 for u,v,_ in selected):
            selected.append((x,y,w))
        if len(selected)==16: break
    return selected


def line_results(reference, caustic):
    result={}
    for k in ['front','side','wall']:
        ref=reference[k].mean(0,dtype='f8')@Y
        profiles=ridges(ref)
        widths={'reference':[w for _,_,w in profiles]}
        for version in 'CD':
            y=caustic[version][k].mean(0,dtype='f8')@Y
            widths[version]=[crossing_width(y[v,u-24:u+25]) for u,v,_ in profiles]
        result[k]={'positionsXY':[[x,y] for x,y,_ in profiles],'widths':widths}
    return result


def quality(out):
    reference=samples(out,'C','full',True)
    full={version:samples(out,version,'full') for version in 'CD'}
    stats={}
    for k,(x,y,r,b) in REGIONS.items():
        target=reference[k].mean(0,dtype='f8')@Y
        ref_peaks=peaks(target)
        stats[k]={}
        for version in 'CD':
            values=full[version][k]@Y
            bright=peaks(values)
            stats[k][version]={
                'meanY':float(values.mean()),'referenceMeanY':float(target.mean()),
                'rmsYAgainstReference':float(np.sqrt(np.square(values-target).mean())),
                'falsePeakPercent':float(100*(bright & ~ref_peaks).mean()),
                'allPeakPercent':float(100*bright.mean()),
                'zeroFraction':float((full[version][k].max(axis=-1)<=1e-8).mean())}
    original=json.loads((REVIEW/'static-peak-check.json').read_text(encoding='utf-8'))
    fixed={}
    for version in 'CD':
        fixed[version]=[]
        peakRule=original['pixels']
        for old in peakRule:
            x,y=old['x'],old['y']
            k='front' if x<REGIONS['front'][2] else 'side'
            u=x-REGIONS[k][0];v=y-REGIONS[k][1]
            frame=full[version][k][0]@Y
            ring=np.array([frame[v+dy,u+dx] for dx in (-16,0,16) for dy in (-16,0,16) if dx or dy])
            center=frame[v,u]
            fixed[version].append({'x':x,'y':y,'Y':float(center),'reference95Y':old['referenceY'],
                'peak':bool(center>.7 and center>ring.max()+.05 and center>ring.mean()+.15),
                'excess':float(center-ring.mean())})
    save(out/'quality.json',{'regions':stats,'fixedNine':fixed})
    del full,reference
    reference=samples(out,'C','caustic',True)
    caustic={version:samples(out,version,'caustic') for version in 'CD'}
    save(out/'lines.json',line_results(reference,caustic))
    del caustic,reference


def motion(out):
    poses={'strafe':['--camera-step-x','-.0005'], 'turn':['--camera-step-yaw','.0004']}
    result={}
    for path,step in poses.items():
        for version in 'CD':
            frames=[1,16,20,33]
            name=f'motion-{path}-{version}'
            flags=settings(version)+step+['--camera-motion-start-frame','17','--camera-motion-end-frame','20',
                '--game-roi-series','--capture-frames','1,16,20']
            report,temp=run(out,name,scene=box(out),frames=33,extra=flags,channels=['finalOutput','gPosW'])
            verify(report,version)
            anchors={}; values={k:[] for k in REGIONS}; matrices=[]
            for frame in frames:
                folder=temp if frame==frames[-1] else temp/f'frame-{frame}'
                snap=report if frame==frames[-1] else json.loads((folder/'result.json').read_text(encoding='utf8'))
                matrix=np.asarray(snap['camera']['viewProjectionIndexedRows']);matrices.append(matrix)
                image=rgba(folder/'finalOutput.exr')[...,:3];positions=rgba(folder/'gPosW.exr')
                for k,(x,y,r,b) in REGIONS.items():
                    if frame==1:
                        anchors[k]=positions[y:b:2,x:r:2].reshape(-1,4).copy()
                        assert (anchors[k][:,3]>.5).all()
                        anchors[k][:,3]=1
                    values[k].append(reproject(anchors[k],positions,image,matrix))
            assert np.array_equal(matrices[0],matrices[1]) and np.array_equal(matrices[2],matrices[3])
            assert not np.allclose(matrices[1],matrices[2])
            regions={}
            for k,samples_by_frame in values.items():
                data=np.stack(samples_by_frame);data=data[:,np.isfinite(data).all(axis=(0,2))]
                assert data.shape[1]>500
                delta=(data[2]-data[1])@Y
                regions[k]={'points':data.shape[1], 'motionRmsY':float(np.sqrt(np.square(delta).mean())),
                    'motionP95AbsY':float(np.quantile(np.abs(delta),.95)),
                    'heldMaxRGB':float(max(np.abs(data[1]-data[0]).max(),np.abs(data[3]-data[2]).max()))}
            rows=np.array([f['values'] for f in report.pop('photonRoiFrames')]);assert rows.shape==(33,512,3)
            fixed=max(np.abs(np.diff(rows[:16],axis=0)).max(),np.abs(np.diff(rows[19:],axis=0)).max())
            result[name]={'regions':regions,'heldPixelMaxRGB':float(fixed)}
            save(out/'motion.json',result)
            clear_rolling(out)
            save(out/name/'result.json',report)


def timing(out):
    result={}
    for name,view in [('box',box(out)),('front',scene(out,'front'))]:
        grouped={v:[] for v in 'CD'}
        for i,v in enumerate('CDDC'):
            report,_=run(out,f'timing-{name}-{i}',scene=view,frames=120,capture=False,
                         extra=settings(v)+['--profile-gpu','--benchmark-warmup','32'])
            verify(report,v)
            rows=[r['pipelineGpuMs'] for r in report['performance']['timingFrames'] if r['frame']>32]
            assert len(rows)==88
            grouped[v].append(rows)
        result[name]={v:{'count':int(np.size(rows)), 'p50':float(np.median(rows)), 'p95':float(np.quantile(rows,.95)),
                         'runP50':[float(np.median(r)) for r in rows]} for v,rows in grouped.items()}
        save(out/'timing.json',result)


def safeguards(out):
    result={}
    for name in ['flat','contact','wallClose']:
        for v in 'CD':
            flags=settings(v)
            if name=='flat': flags+=['--global-only','--game-global-component','1']
            report,temp=run(out,f'guard-{name}-{v}',scene=scene(out,name),extra=flags,
                            channels=['finalOutput','gPosW','sspmTerminalNormal','sspmTerminalSurface'])
            verify(report,v)
            rgb=rgba(temp/'finalOutput.exr')[...,:3]
            pos=rgba(temp/'gPosW.exr');n=rgba(temp/'sspmTerminalNormal.exr')
            ids=np.fromfile(temp/'sspmTerminalSurface.bin','<u4').reshape(1080,1920,2)[...,0]
            if name=='contact':
                floor=(n[...,1]>.99)&(np.abs(pos[...,1])<.0005)
                target=(ids==6)&(pos[...,3]>.5)
                for _ in range(16): target=dilate(target)
                mask=floor&target
            else:
                mask=np.zeros((1080,1920),bool);mask[440:760,880:1200]=True
                if name=='wallClose': mask&=(ids==2)&(pos[...,3]>.5)
            assert mask.sum()>1000 and np.isfinite(rgb).all()
            result[name+v]={'pixels':int(mask.sum()),'meanY':float((rgb[mask]@Y).mean()),
                            'zero':float((rgb[mask].max(axis=-1)<=1e-8).mean())}
            if v=='D' and name!='flat':
                with Image.open(temp/'desktop-preview.png') as preview:
                    preview.convert('RGB').save(out/(name+'.jpg'),quality=92)
            clear_rolling(out)
    report,_=run(out,'resize-reload-D',scene=box(out),capture=False,frames=6,extra=settings('D')+['--exercise-lifecycle'])
    verify(report,'D');assert report['sceneLoads']>=2 and report['lifecycleCompleted']
    result['lifecycle']={k:report[k] for k in ['width','height','sceneLoads','resizeEvents']}
    save(out/'regression.json',result)


def windows(out):
    current=ROOT/'启动HRender-最新版.bat'
    control=ROOT/'历史启动入口/11-C-近景间接光.bat'
    rounds={v:[] for v in 'CD'}
    for i,version in enumerate('CDDC'):
        log=out/f'window-{i}-{version}.json'
        cmd=['cmd.exe','/d','/c',str(control if version=='C' else current)]
        if version=='D' and '-CausticFootprint' not in current.read_text(encoding='utf8'):
            cmd+=['-CausticFootprint']
        with (out/f'window-{i}-{version}.log').open('w',encoding='utf8') as stream:
            subprocess.run(cmd+['-FrameLimit','128','-Report',str(log)],cwd=out,input=b'\n',
                           stdout=stream,stderr=subprocess.STDOUT,timeout=180,check=True)
        report=json.loads(log.read_text(encoding='utf-8-sig'));verify(report,version)
        assert report['success'] and report['frames']==128 and (report['width'],report['height'])==(1920,1080)
        assert report['photonCount']==BUDGET and not report['denoise'] and not report['vrEnabled']
        rows=[f['appFrameMs'] for f in report['performance']['appFrameIntervals'] if f['completedFrame']>32]
        assert len(rows)>=90;rounds[version].append(rows)
    save(out/'window-ms.json',{v:{'count':int(np.size(r)),'p50':float(np.median(r)),
                                  'p95':float(np.quantile(r,.95)),'runP50':[float(np.median(i)) for i in r]}
                              for v,r in rounds.items()})


def budget_probe(out):
    # 改预算的结果另存，不能替代同预算 C/D 验收。
    result={}
    for photons,bounces in [(1300000,10),(1300000,6)]:
        flags=settings('D');flags[flags.index('--photon-max-bounces')+1]=str(bounces)
        tag=f'budget-{photons}-{bounces}'
        case={}
        for name,view in [('box',box(out)),('front',scene(out,'front'))]:
            report,_=run(out,f'{tag}-time-{name}',scene=view,photons=photons,frames=96,capture=False,
                         extra=flags+['--profile-gpu','--benchmark-warmup','32'])
            assert report['gameS2']['causticFootprint'] and report['photonMaxBounces']==bounces
            rows=[r['pipelineGpuMs'] for r in report['performance']['timingFrames'] if r['frame']>32]
            assert len(rows)==64
            case[name]={'p50':float(np.median(rows)),'p95':float(np.quantile(rows,.95))}
        seeds=SEEDS[:4]
        _,temp=run(out,tag+'-quality',scene=box(out),photons=photons,frames=4,
                   extra=flags+['--game-evidence-seeds',','.join(map(str,seeds)),'--capture-frames','1,2,3'])
        case['regions']={}
        samples_by_region={k:[] for k in REGIONS}
        for i in range(1,5):
            image=rgba((temp if i==4 else temp/f'frame-{i}')/'finalOutput.exr')[...,:3]
            for k,(x,y,r,b) in REGIONS.items(): samples_by_region[k].append(image[y:b,x:r]@Y)
        for k,frames in samples_by_region.items():
            values=np.stack(frames)
            case['regions'][k]={'allPeakPercent':float(100*peaks(values).mean()),'meanY':float(values.mean())}
        clear_rolling(out)
        result[tag]=case
        save(out/'budget-probe.json',result)


def summary(out):
    def read(stem):
        return json.loads((out/(stem+'.json')).read_text(encoding='utf8'))
    quality_result=read('quality');lines=read('lines');motion_result=read('motion');floor=read('grazing')
    regression=read('regression');second=read('second-floor')
    widths={k:np.array([v for row in lines.values() for v in row['widths'][k]],dtype='f8') for k in ['C','D','reference']}
    finite=np.isfinite(widths['reference'])&np.isfinite(widths['C'])&np.isfinite(widths['D'])
    assert finite.sum()==len(finite) and len(finite)>=16
    matches=[(k,r['regions'][k]['points']) for path,r in motion_result.items() if path.endswith('-D') for k in REGIONS
             if r['regions'][k]['points']!=motion_result[path[:-1]+'C']['regions'][k]['points']]
    assert not matches
    facts=read('raster-full/result')
    def decreased(table,indicator):
        return all(v['D'][indicator]<v['C'][indicator] for v in table.values())
    checks={
        'fewerFalsePeaksOnAllFourSurfaces':decreased(quality_result['regions'],'falsePeakPercent'),
        'lowerReferenceLuminanceErrorOnAllFourSurfaces':decreased(quality_result['regions'],'rmsYAgainstReference'),
        'regionMeanLuminanceWithinTwoPercent':all(abs(v['D']['meanY']/v['C']['meanY']-1)<.02 for v in quality_result['regions'].values()),
        'noNewZeroSamples':all(v['D']['zeroFraction']<=v['C']['zeroFraction']+1e-5 for v in quality_result['regions'].values()),
        'pairedMedianLineWidthWithinOnePixelOfReference':abs(float(np.median(widths['D']-widths['reference'])))<=1.,
        'reducedRegisteredMotionOnAllSurfaces':all(r['regions'][k]['motionRmsY']<motion_result[name[:-1]+'C']['regions'][k]['motionRmsY']
                                                  for name,r in motion_result.items() if name.endswith('-D') for k in REGIONS),
        'stableWhenHeld':max(v['heldPixelMaxRGB'] for v in motion_result.values())<1e-4,
        'lessGlobalChromaticNoiseBothFloorViews':floor['D']['floor']['sigmaRG']<floor['C']['floor']['sigmaRG'] and second['D']['sigmaRG']<second['C']['sigmaRG'],
        'contactAndNearWall':all(regression[name+'D']['zero']<=regression[name+'C']['zero']+1e-5 and
                                 abs(regression[name+'D']['meanY']/regression[name+'C']['meanY']-1)<.04 for name in ['contact','wallClose']),
        'resizeReload':regression['lifecycle']['sceneLoads']>=2}
    sources=['App/HRenderApp.cpp','App/HRenderApp.h','Passes/SSPM.h','Passes/SSPM.cpp']
    sources+=['Shaders/SSPM/'+f for f in ['CausticBeam.slangh','CausticBeamRecord.slangh','CausticBeamSplat.slang',
        'Generate.rt.slang','Boundary.slangh','BoundaryDensity.cs.slang','BoundaryTag.cs.slang','NearGuide.slangh',
        'PostProcess.cs.slang','SplitSplat.cs.slang','SurfaceGlobal.cs.slang']]
    default='-CausticFootprint' in (ROOT/'启动HRender-最新版.bat').read_text(encoding='utf8')
    launch=['双击根目录“启动HRender-最新版”即可查看 D。','在 Version comparisons 中选择 C，可在同一镜头切换对照。'] if default else [
        '主入口为 C。在 Version comparisons 中选择 D / caustic footprint。','也可从 B/C 历史启动入口直接打开对应版本。']
    save(out/'measurements.json',{'stage':'D / surface transport and continuous caustic beam',
        'controlCommit':'aa11e3b6738fdf871dde530f3548483182d9658a','adapter':facts['adapter'],'resolution':[1920,1080],
        'pathsPerFrame':BUDGET,'maxBounces':10,'vr':False,'nrd':False,'imageDenoising':False,'radianceHistory':False,
        'testSeeds':SEEDS,'referenceSeeds':REFERENCE_SEEDS,'referencePathsPerFrame':4*BUDGET,
        'referenceScope':'CPU mean of 8 held-out high-budget C frames; same estimator, not independent physical ground truth.',
        'camera':facts['camera'],'regionsXYXY':REGIONS,'quality':quality_result,'lines':lines,
        'medianPairedWidthErrorPixels':{v:float(np.median(widths[v]-widths['reference'])) for v in 'CD'},
        'motion':motion_result,'grazing':floor,'secondFloor':second,'regression':regression,
        'timing':read('timing'),'window':read('window-ms'),'beamCounts':read('beam-counts'),'budgetProbe':read('budget-probe'),
        'checks':checks,'launchDescription':launch,'executableSha256':sha(RUNTIME/'HRenderNew.exe'),
        'benchmarkExecutableSha256':(out/'benchmark-executable.sha256').read_text(encoding='utf8').strip()
            if (out/'benchmark-executable.sha256').exists() else sha(RUNTIME/'HRenderNew.exe'),
        'sourceSha256':{s:sha(ROOT/'Source/HRender'/s) for s in sources}})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    phases={'quality':quality,'grazing':grazing,'second-floor':second_floor,'motion':motion,'timing':timing,
            'safeguards':safeguards,'windows':windows,'budget':budget_probe,'summary':summary}
    parser.add_argument('--phase',choices=phases,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    phases[args.phase](args.output)
