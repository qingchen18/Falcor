"""Current-frame SSPM experiments with bounded rolling images and frozen provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from run_surface_ab import ROOT, RUNTIME, command

sys.path.insert(0, str(ROOT/'tools/quality'))
from analyze_images import read, ROIS


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'Source/HRender').rglob('*') if p.is_file()}


def run(out, name, cmd):
    size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    assert size<512*2**20 and shutil.disk_usage('E:/').free>8*2**30
    d=out/name; d.mkdir()
    save(d/'command.json',cmd)
    print('START '+name,flush=True)
    with (d/'console.log').open('w',encoding='utf-8') as log:
        proc=subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,timeout=300)
    assert proc.returncode==0, f'{d}: see console.log'
    report=json.loads((d/'result.json').read_text(encoding='utf-8'))
    assert report['success'] and not report['denoise'] and not report['vrEnabled']
    assert (report['width'],report['height'])==(1920,1080)
    assert not report.get('photonNoiseReduction',{}).get('radianceHistory',False)
    print('DONE '+name,flush=True)
    return report


def moments(images, mode):
    mean=np.mean(images,axis=0,dtype='f8')
    variance=np.var(images,axis=0,ddof=1,dtype='f8')
    result={}
    for label,(x0,y0,x1,y1) in ROIS.items():
        r=np.s_[y0:y1,x0:x1,:]; m=mean[r]; v=variance[r]
        result[label]={'meanRGB':m.mean((0,1)).tolist(),'variance':float(v.mean()),
            'relativeRms':float(np.sqrt(v.mean()/max(np.mean(m*m),1e-30)))}
    return mean,result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--label',required=True)
    parser.add_argument('--phase',choices=['scatter','smoke','estimates','performance','contracts','dynamic-performance'],required=True)
    parser.add_argument('--variants',type=Path)
    parser.add_argument('--seeds',type=int,default=4)
    a=parser.parse_args();out=a.output.resolve()
    assert (out/'before.json').is_file()
    frozen=sources(); exe=sha(RUNTIME/'HRenderNew.exe')
    provenance=out/(a.label+'-provenance.json');assert not provenance.exists()
    save(provenance,{'sourceHashes':frozen,'executableSha256':exe})
    if a.phase=='dynamic-performance':
        for case in ['water-motion','light-step','unprofiled-camera']:
            for variant,extra,photons in [('balanced',[],3000000),('budget',['--game-split-estimate'],2600000)]:
                extra=list(extra);frames=192
                if case=='water-motion':extra+=['--water-motion','--water-change-at-frame','1']
                if case=='light-step':extra+=['--light-change-at-frame','96','--light-scale','.7']
                if case=='unprofiled-camera':extra+=['--camera-step-z','.001'];frames=384
                else:extra+=['--profile-gpu','--benchmark-warmup','48']
                name=a.label+'-'+case+'-'+variant
                run(out,name,command(out/name,frames=frames,photons=photons,capture=False,extra=extra))
        assert sources()==frozen and sha(RUNTIME/'HRenderNew.exe')==exe
        return
    if a.phase=='contracts':
        cases=[]
        for variant,extra,photons in [('balanced',[],3000000),('budget',['--game-split-estimate'],2600000),('quality',['--game-split-estimate'],3000000)]:
            cases.append((variant,None,photons,1,extra))
        for variant,extra in [('balanced',[]),('quality',['--game-split-estimate'])]:
            cases.append(('caustic-'+variant,None,3000000,1,extra+['--caustic-only']))
            for label,z in [('near','-.25'),('far','.25')]:
                cases.append((label+'-'+variant,None,3000000,1,extra+['--camera-offset-z',z]))
            for label,scene in [('plane','QualityLambertPlane.pyscene'),('thin','AdaptiveThinSheetBacklight.pyscene'),
                                ('occlusion','RealtimeLambertOcclusion.pyscene'),('split','AdaptiveSplitSurface.pyscene')]:
                cases.append((label+'-'+variant,'tests/hrender/fixtures/'+scene,200000,1,extra))
        for kind in ['light','water','camera']:
            for label,frames in [('step',2),('cold',1)]:
                extra=['--game-split-estimate']
                if kind=='camera':extra+=['--move-at-frame','2'] if frames==2 else ['--camera-offset-x','.02']
                else:extra += [f'--{kind}-change-at-frame',str(frames)]
                cases.append((kind+'-'+label,None,2600000,frames,extra))
        for label,scene,photons,frames,extra in cases:
            name=a.label+'-'+label
            run(out,name,command(out/name,scene=scene,photons=photons,frames=frames,extra=extra))
        name=a.label+'-resize'
        cmd=command(out/name,frames=6,capture=False,extra=['--game-split-estimate','--exercise-lifecycle'])
        # Lifecycle deliberately ends at a small odd framebuffer size.
        d=out/name;d.mkdir();save(d/'command.json',cmd)
        with (d/'console.log').open('w',encoding='utf-8') as log:
            proc=subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,timeout=300)
        assert proc.returncode==0
        r=json.loads((d/'result.json').read_text());assert r['success'] and (r['width'],r['height'])==(317,191)
        assert sources()==frozen and sha(RUNTIME/'HRenderNew.exe')==exe
        return
    if a.phase in ['estimates','performance']:
        variants=json.loads(a.variants.read_text(encoding='utf-8'))
        if a.phase=='performance':
            names=list(variants)
            for repeat in range(3):
                for variant in names[repeat:]+names[:repeat]:
                    v=variants[variant];name=f'{a.label}-r{repeat}-{variant}'
                    run(out,name,command(out/name,frames=192,capture=False,photons=v.get('photons',3000000),
                        extra=v['args']+['--profile-gpu','--benchmark-warmup','48','--camera-step-z','.001']))
        else:
            seeds=[1337,2112,4099,7301,104729,65537,8191,12289][:a.seeds]
            stats={};means={};samples=[]
            for variant,v in variants.items():
                images=[]
                for seed in seeds:
                    name=f'{a.label}-{variant}-s{seed}';rolling=out/'rolling';rolling.mkdir(exist_ok=True)
                    cmd=command(out/name,seed=seed,capture=False,photons=v.get('photons',3000000),extra=v['args']+['--global-only'])
                    cmd+=['--capture-no-raw','--capture-channels','finalOutput','--capture-dir',str(rolling)]
                    run(out,name,cmd);images.append(read(rolling/'finalOutput.exr'))
                    samples.append({'variant':variant,'seed':seed,'sha256':sha(rolling/'finalOutput.exr')})
                    if seed==seeds[0]:
                        final=out/'final';final.mkdir(exist_ok=True)
                        for source,suffix in [('desktop-preview.png','.png'),('finalOutput.exr','.exr')]:
                            shutil.copy2(rolling/source,final/f'{a.label}-{variant}{suffix}')
                means[variant],stats[variant]=moments(images,variant)
            control=next(iter(variants))
            for variant in variants:
                for label,(x0,y0,x1,y1) in ROIS.items():
                    r=np.s_[y0:y1,x0:x1,:]
                    stats[variant][label]['varianceRatioToControl']=stats[variant][label]['variance']/max(stats[control][label]['variance'],1e-30)
                    stats[variant][label]['meanL2ToControl']=float(np.linalg.norm(means[variant][r]-means[control][r])/max(np.linalg.norm(means[control][r]),1e-30))
            save(out/(a.label+'-statistics.json'),{'seeds':seeds,'variants':variants,'regions':stats,'samples':samples})
        assert sources()==frozen and sha(RUNTIME/'HRenderNew.exe')==exe
        return
    seeds=[1337,2112,4099,7301] if a.phase=='scatter' else [1337]
    stats={};means={};samples=[]
    for mode in [0,1,2]:
        images=[]
        for seed in seeds:
            name=f'{a.label}-m{mode}-s{seed}'
            rolling=out/'rolling';rolling.mkdir(exist_ok=True)
            cmd=command(out/name,seed=seed,capture=False,extra=['--global-only','--game-scatter-sampling',str(mode)])
            cmd+=['--capture-no-raw','--capture-channels','finalOutput','--capture-dir',str(rolling)]
            run(out,name,cmd)
            img=read(rolling/'finalOutput.exr');images.append(img)
            samples.append({'mode':mode,'seed':seed,'sha256':sha(rolling/'finalOutput.exr')})
            if seed==seeds[0]:
                final=out/'final';final.mkdir(exist_ok=True)
                shutil.copy2(rolling/'desktop-preview.png',final/f'{a.label}-m{mode}.png')
        if len(images)>1:
            means[mode],stats[mode]=moments(images,mode)
    if stats:
        for mode in [1,2]:
            for label,(x0,y0,x1,y1) in ROIS.items():
                r=np.s_[y0:y1,x0:x1,:]
                stats[mode][label]['varianceRatioToControl']=stats[mode][label]['variance']/max(stats[0][label]['variance'],1e-30)
                stats[mode][label]['meanL2ToControl']=float(np.linalg.norm(means[mode][r]-means[0][r])/max(np.linalg.norm(means[0][r]),1e-30))
    save(out/(a.label+'-statistics.json'),{'seeds':seeds,'regions':stats,'samples':samples})
    assert sources()==frozen and sha(RUNTIME/'HRenderNew.exe')==exe


if __name__=='__main__':main()
