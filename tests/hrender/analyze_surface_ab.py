"""Surface/continuation contracts and nested timing analysis from actual GPU runs."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/quality'))
from analyze_images import read, srgb, ROIS

def load(p):
    return json.loads(p.read_text(encoding='utf-8'))

def save(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def diff(a,b):
    return {'relativeL2':float(np.linalg.norm(a.astype('f8')-b)/max(np.linalg.norm(b.astype('f8')),1e-20)),
            'maxAbs':float(abs(a-b).max())}

def dist(a):
    a=np.asarray(a,dtype='f8')
    assert len(a) and np.isfinite(a).all() and np.all(a>=0)
    return {'p50':float(np.median(a)),'p95':float(np.percentile(a,95)),'samples':len(a)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['a-smoke','a-performance','b-cached','b-performance','b-extras'],required=True)
    p.add_argument('--label',default='b-cached-r2');a=p.parse_args()
    out=a.output.resolve();path=out/'metrics.json';m=load(path) if path.exists() else {}
    if a.phase=='a-smoke':
        before=read(out/'before-water/finalOutput.exr')
        reference=read(out/'a-smoke-mode1/finalOutput.exr')
        proof={'originalBalanced':diff(reference,before)}
        assert proof['originalBalanced']['relativeL2']<2e-6
        for mode in [0,2]:
            proof[f'mode{mode}']=diff(read(out/f'a-smoke-mode{mode}/finalOutput.exr'),reference)
            assert proof[f'mode{mode}']['relativeL2']<2e-6
        r1,r2=[load(out/f'a-smoke-mode{i}/result.json')['sspm'] for i in [1,2]]
        keys=['launchedPhotons','eligiblePhotons','causticHits','globalHits','screenDeposits','invalidProjection','invalidSample','depthRejected']
        assert all(r1[k]==r2[k] for k in keys)
        assert all(load(out/'a-smoke-mode0/result.json')['sspm'][k] is None for k in keys)
        proof['waveCountersEqualOriginal']={k:r2[k] for k in keys}
        proof['offCountersAreUnavailable']=True
        m['a-smoke']=proof
    elif a.phase=='a-performance':
        result={}
        for mode in [1,0,2]:
            runs=[]
            for repeat in range(3):
                r=load(out/f'a-performance-r{repeat}-mode{mode}/result.json')['performance']
                frames=[f for f in r['timingFrames'] if f['frame']>48]
                stages=[f for f in r['sspmStages'] if f['frame']>48]
                assert [f['frame'] for f in stages]==[f['frame'] for f in frames]
                row={'gpuMs':dist([f['pipelineGpuMs'] for f in frames]),
                    'stages':{k:dist([f[k] for f in stages]) for k in stages[0] if k!='frame'}}
                for f,s in zip(frames,stages):
                    outer=next(p['gpuMs'] for p in f['passes'] if p['name']=='SSPM')
                    assert sum(v for k,v in s.items() if k!='frame')<=outer+.1
                runs.append(row)
            unprofiled=load(out/f'a-unprofiled-mode{mode}/result.json')['performance']
            result[str(mode)]={'runs':runs,'p50GpuMs':float(np.median([r['gpuMs']['p50'] for r in runs])),
                'p95GpuMs':float(np.median([r['gpuMs']['p95'] for r in runs])),
                'stageP50Ms':{k:float(np.median([r['stages'][k]['p50'] for r in runs])) for k in runs[0]['stages']},
                'headlessAppMs':dist([f['appFrameMs'] for f in unprofiled['appFrameIntervals'] if f['completedFrame']>48])}
        m['a-performance']=result
    elif a.phase=='b-cached':
        result={}
        for d in sorted(out.glob(a.label+'-*')):
            if not d.is_dir() or not (d/'result.json').exists():continue
            data=load(d/'result.json');rgb=read(d/'finalOutput.exr')
            result[d.name[len(a.label)+1:]]={'meanRGB':rgb.astype('f8').mean((0,1)).tolist(),
                'maxRGB':float(rgb.max()),'zeroPixels':int(np.all(rgb==0,axis=-1).sum()),
                'surface':data['gameSurface'],'sspm':data['sspm']}
        required=['water','water-reference','thin','plane','tessellated','arrival-flat','arrival-bent','arrival-coupled','occlusion','split','split-reference']
        assert set(result)==set(required)
        proof={'referenceParity':diff(read(out/f'{a.label}-water-reference/finalOutput.exr'),read(out/'before-water/finalOutput.exr')),
            'triangulation':diff(read(out/f'{a.label}-plane/finalOutput.exr'),read(out/f'{a.label}-tessellated/finalOutput.exr')),
            'arrivalNormalInvariance':diff(read(out/f'{a.label}-arrival-bent/finalOutput.exr'),read(out/f'{a.label}-arrival-flat/finalOutput.exr'))}
        ref=read(out/f'{a.label}-water-reference/finalOutput.exr');new=read(out/f'{a.label}-water/finalOutput.exr')
        mask=(ref.max(-1)>1e-3)&np.all(new==0,axis=-1)
        y,x=np.where(mask)
        proof['newZeroPixelsWhereReferenceLit']={'count':len(x),'firstCoordinates':list(zip(x[:64].tolist(),y[:64].tolist())),
            'scope':'Diagnostic only: boundary/shadow corrections require separate interpretation.'}
        m[a.label]={'cases':result,'proofs':proof}
        save(path,m)
        print(json.dumps(proof,indent=2))
        assert proof['referenceParity']['relativeL2']<2e-6
        assert result['thin']['maxRGB']<1e-6
        # Full-float software bilinear coordinates inherit a few projection
        # ULPs from different triangle intersections. Bound that error well
        # below display precision instead of requiring identical coordinates.
        assert proof['triangulation']['relativeL2']<1e-4
        assert proof['triangulation']['maxAbs']<3e-4*result['plane']['maxRGB']+1e-7
        assert result['arrival-bent']['sspm']['recoveredArrivals']>0
        assert proof['arrivalNormalInvariance']['relativeL2']<2e-6
    elif a.phase=='b-extras':
        result={'dynamic':{},'windowed':{},'coverage':{},'threeSeedQuality':{},'continuousWater':{}}
        result['fusedPlaneParity']=diff(read(out/'b-extras-plane-mode2/finalOutput.exr'),read(out/'b-final-plane/finalOutput.exr'))
        for kind in ['light','water']:
            result['dynamic'][kind]=diff(read(out/f'b-extras-{kind}-step/finalOutput.exr'),read(out/f'b-extras-{kind}-cold/finalOutput.exr'))
        for label in ['seed2112','seed4099','near','far']:
            old=read(out/f'b-extras-{label}-surface0/finalOutput.exr')
            new=read(out/f'b-extras-{label}-surface4/finalOutput.exr')
            r=load(out/f'b-extras-{label}-surface4/result.json')
            result['coverage'][label]={'newZerosWhereControlLit':int(((old.max(-1)>1e-3)&np.all(new==0,-1)).sum()),
                'surface':r['gameSurface']}
        for surface in [0,4]:
            runs=[]
            for repeat in range(3):
                r=load(out/f'b-extras-window-r{repeat}-surface{surface}/result.json')['performance']
                assert not r['gpuProfiling']
                runs.append(dist([f['appFrameMs'] for f in r['appFrameIntervals'] if f['completedFrame']>48]))
            result['windowed'][str(surface)]={'runs':runs,'p50Ms':float(np.median([r['p50'] for r in runs])),
                'p95Ms':float(np.median([r['p95'] for r in runs]))}
            d=load(out/f'b-extras-water-motion-surface{surface}/result.json')
            result['continuousWater'][str(surface)]={'pipelineMs':dist([r['pipelineGpuMs'] for r in d['performance']['timingFrames'] if r['frame']>24]),
                'surface':d['gameSurface'],'sceneUpdateScope':d['controlledWaterChange']}
            paths=[out/('b-final-water' if surface else 'b-final-water-reference')/'finalOutput.exr']
            paths += [out/f'b-extras-seed{s}-surface{surface}/finalOutput.exr' for s in [2112,4099]]
            images=np.stack([read(p) for p in paths])
            regions={}
            for name,(x0,y0,x1,y1) in ROIS.items():
                values=images[:,y0:y1,x0:x1].astype('f8')
                regions[name]={'variance':float(np.var(values,axis=0,ddof=1).mean()),
                    'meanRGB':values.mean((0,1,2)).tolist()}
            result['threeSeedQuality'][str(surface)]=regions
        m[a.phase]=result
        save(path,m)
        assert result['fusedPlaneParity']['relativeL2']<2e-6
        assert all(v['relativeL2']<2e-6 for v in result['dynamic'].values())
        assert all(v['surface']['sparseOverflow']==0 for v in result['coverage'].values())
    else:
        result={}
        directories=list(out.glob(a.label+'-r0-surface*-stats*'))
        assert len(directories)==3
        for variant in sorted(d.name.split('-r0-')[1] for d in directories):
            runs=[]
            for repeat in range(3):
                d=out/f'{a.label}-r{repeat}-{variant}'
                data=load(d/'result.json')['performance']
                frames=[r for r in data['timingFrames'] if r['frame']>48]
                stages=[r for r in data['sspmStages'] if r['frame']>48]
                runs.append({'pipeline':dist([r['pipelineGpuMs'] for r in frames]),
                    'stages':{k:dist([r[k] for r in stages]) for k in stages[0] if k!='frame'}})
            result[variant]={'runs':runs,
                'p50GpuMs':float(np.median([r['pipeline']['p50'] for r in runs])),
                'p95GpuMs':float(np.median([r['pipeline']['p95'] for r in runs])),
                'stageP50Ms':{k:float(np.median([r['stages'][k]['p50'] for r in runs])) for k in runs[0]['stages']}}
        m[a.label]=result
    save(path,m)
    if a.phase!='b-cached':print(json.dumps(m[a.label if a.phase=='b-performance' else a.phase],indent=2))

if __name__=='__main__':
    main()
