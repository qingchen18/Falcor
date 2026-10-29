"""Bounded next-stage memory and Global-component runs on the published main checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from run_surface_ab import ROOT, RUNTIME, command


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def save(p,value):
    p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source_hashes():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'Source/HRender').rglob('*') if p.is_file()}


def storage(out):
    size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    assert size<256*2**20, 'Summarize this batch before collecting more images.'
    assert shutil.disk_usage('D:/').free>12*2**30 and shutil.disk_usage('E:/').free>8*2**30
    return size


def run(out,name,cmd,expected_size=(1920,1080)):
    storage(out)
    d=out/name;d.mkdir()
    save(d/'command.json',cmd)
    print('START '+name,flush=True)
    with (d/'console.log').open('w',encoding='utf-8') as log:
        proc=subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,timeout=300)
    assert proc.returncode==0,d
    r=load(d/'result.json')
    assert r['success'] and not r['denoise'] and not r['vrEnabled']
    assert (r['width'],r['height'])==expected_size
    assert not r.get('photonNoiseReduction',{}).get('radianceHistory',False)
    print(f'DONE {name} | {storage(out)/2**20:.1f} MiB',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['memory','diagnostics','performance','variance'],required=True)
    a=p.parse_args();out=a.output.resolve()
    assert (out/'before.json').is_file()
    provenance=out/(a.phase+'-provenance.json');assert not provenance.exists()
    frozen=source_hashes();exe=sha(RUNTIME/'HRenderNew.exe')
    save(provenance,{'sourceHashes':frozen,'executableSha256':exe})
    if a.phase=='diagnostics':
        cases=[('final-default',[],1,None,3000000,True),
            ('final-surface-b',['--game-surface-mode','4','--game-independent-deposit'],1,None,3000000,True),
            ('packets',['--game-photon-diagnostics'],1,None,3000000,True),
            ('global-all',['--global-only'],1,None,3000000,True),
            ('caustic',['--caustic-only'],1,None,3000000,True),
            ('coupled',['--game-surface-mode','4','--game-photon-diagnostics'],1,'tests/hrender/fixtures/SurfaceArrivalBent.pyscene',200000,False),
            ('recovered',['--game-surface-mode','4','--game-photon-diagnostics','--game-independent-deposit'],1,'tests/hrender/fixtures/SurfaceArrivalBent.pyscene',200000,False),
            ('packets-move',['--game-photon-diagnostics','--move-at-frame','2'],2,None,3000000,False),
            ('packets-cold',['--game-photon-diagnostics','--camera-offset-x','.02'],1,None,3000000,False)]
        for label,extra,frames,scene,photons,capture in cases:
            name='diagnostics-'+label
            cmd=command(out/name,frames=frames,scene=scene,photons=photons,capture=capture,extra=extra)
            if label=='global-all':cmd[cmd.index('--capture-channels')+1]='finalOutput,gEmissive'
            run(out,name,cmd)
    elif a.phase=='performance':
        for repeat in range(3):
            order=[0,4] if repeat%2==0 else [4,0]
            for mode in order:
                name=f'performance-r{repeat}-surface{mode}'
                run(out,name,command(out/name,frames=192,capture=False,extra=['--game-surface-mode',str(mode),
                    '--game-independent-deposit','--profile-gpu','--benchmark-warmup','48','--camera-step-z','.001']))
    elif a.phase=='variance':
        import sys
        import numpy as np
        sys.path.insert(0,str(ROOT/'tools/quality'))
        from analyze_images import read,ROIS
        # Welford statistics live in CPU memory. Only first and last sample
        # frames survive; rolling capture paths are intentionally overwritten.
        seeds=[1337,2112,4099,7301,104729,65537,8191,12289]
        mean_d=np.zeros((1080,1920,3),dtype='f8');mean_i=mean_d.copy()
        m2d=mean_d.copy();m2i=mean_d.copy();cross=mean_d.copy()
        samples=[]
        for n,seed in enumerate(seeds,1):
            frames={};entry={'seed':seed,'components':{}}
            for component,label in [(1,'direct'),(2,'indirect')]:
                name=f'variance-seed{seed}-{label}'
                rolling=out/'last-sample'/label
                cmd=command(out/name,capture=False,seed=seed,extra=['--global-only','--game-global-component',str(component)])
                cmd+=['--capture-no-raw','--capture-channels','finalOutput','--capture-dir',str(rolling)]
                run(out,name,cmd)
                image=rolling/'finalOutput.exr'
                frames[label]=read(image).astype('f8')
                entry['components'][label]={'sha256':sha(image),'rollingCapture':str(image),
                    'meanRGB':frames[label].mean((0,1)).tolist()}
                if n==1:
                    final=out/'final';final.mkdir(exist_ok=True)
                    for filename in ['finalOutput.exr','desktop-preview.png']:
                        shutil.copy2(rolling/filename,final/f'first-{label}-{filename}')
            delta_d=frames['direct']-mean_d;delta_i=frames['indirect']-mean_i
            mean_d+=delta_d/n;mean_i+=delta_i/n
            m2d+=delta_d*(frames['direct']-mean_d)
            m2i+=delta_i*(frames['indirect']-mean_i)
            cross+=delta_d*(frames['indirect']-mean_i)
            if n==1:
                from analyze_surface_ab import diff
                entry['globalRecomposition']=diff((frames['direct']+frames['indirect']).astype('f4'),read(out/'diagnostics-global-all/finalOutput.exr'))
                assert entry['globalRecomposition']['relativeL2']<2e-6
            samples.append(entry)
            save(out/'variance-samples.json',samples)
        regions={}
        for name,(x0,y0,x1,y1) in ROIS.items():
            region=np.s_[y0:y1,x0:x1,:]
            vd=float((m2d[region]/(len(seeds)-1)).mean())
            vi=float((m2i[region]/(len(seeds)-1)).mean())
            cov=float((cross[region]/(len(seeds)-1)).mean())
            total=vd+vi+2*cov
            mean_global=mean_d[region]+mean_i[region]
            regions[name]={'directVariance':vd,'indirectVariance':vi,'covariance':cov,'globalVariance':total,
                'directVarianceFraction':vd/max(total,1e-30),'indirectVarianceFraction':vi/max(total,1e-30),
                'covarianceFraction':2*cov/max(total,1e-30),
                'globalRelativeRms':float(np.sqrt(max(total,0.)/max(np.mean(mean_global*mean_global),1e-30))),
                'directMeanRGB':mean_d[region].mean((0,1)).tolist(),'indirectMeanRGB':mean_i[region].mean((0,1)).tolist()}
        save(out/'variance.json',{'seeds':seeds,'regions':regions,
            'scope':'8 independent single frames; CPU-only analysis, no render-time accumulation. Direct/indirect share path seeds, so covariance is included.'})
    else:
        memory(out)
    assert source_hashes()==frozen and sha(RUNTIME/'HRenderNew.exe')==exe


def memory(out):
    for mode in [0,4,2,3]:
        name=f'memory-cold-{mode}'
        run(out,name,command(out/name,capture=mode in [0,4],
            extra=['--game-surface-mode',str(mode),'--game-independent-deposit']))
    for old,new in [(0,4),(4,0)]:
        name=f'memory-switch-{old}-to-{new}'
        run(out,name,command(out/name,frames=2,
            extra=['--game-surface-mode',str(old),'--game-independent-deposit',
                   '--game-surface-change-at-frame','2','--game-surface-change-to',str(new)]))
    name='memory-resize-release'
    run(out,name,command(out/name,frames=6,capture=False,
        extra=['--game-surface-mode','4','--game-independent-deposit','--exercise-lifecycle',
               '--game-surface-change-at-frame','3','--game-surface-change-to','0']),expected_size=(317,191))


if __name__=='__main__':main()
