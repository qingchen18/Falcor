"""无捕获的交错GPU/窗口实测，与受游戏干扰的初筛严格分开。"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess

from run_surface_flux_c1 import run,save,storage
from run_view_stability_v1 import identity
from verify_realtime_evidence import percentile

VARIANTS={'c2':['--game-surface-boundary','2'],
          'v1':['--game-surface-boundary','3','--game-cutaway-camera'],
          'g0':['--game-surface-boundary','3','--game-cutaway-camera','--game-smooth-global']}


def one(out,name,variant,*,window=False,scene=None,bounces=10):
    flags=[*VARIANTS[variant],'--game-photon-sequence','2','--photon-max-bounces',str(bounces),'--camera-step-z','.001']
    if not window:flags+=['--profile-gpu','--benchmark-warmup','48']
    report,_=run(out,name,frames=960 if window else 192,capture=False,window=window,scene=scene,extra=flags)
    perf=report['performance']
    if window:
        values=[r['appFrameMs'] for r in perf['appFrameIntervals'] if r['completedFrame']>48]
    else:values=[r['pipelineGpuMs'] for r in perf['timingFrames'] if r['frame']>48]
    result={'p50':percentile(values,.5),'p95':percentile(values,.95),'meanMs':statistics.mean(values),
            'samples':len(values),'resourcePayloadBytes':report['sspmSurfaceResources']['payloadBytes'],
            'boundary':report['surfaceBoundary'],'photonCount':report['photonCount'],'bounces':report['photonMaxBounces'],
            'scope':'App intervals, no recording/capture/profile' if window else 'Synchronized pipeline GPU timestamps, no capture',
            'dataDirectory':name}
    if window:result['meanFps']=1000/statistics.mean(values)
    else:
        stages=[r for r in perf['sspmStages'] if r['frame']>48]
        result['stageP50Ms']={k:percentile([r[k] for r in stages],.5) for k in stages[0] if k!='frame'}
    assert report['sspm']['generatedFrames']==(960 if window else 192)
    return result


def main(out,phase):
    save(out/f'formal-{phase}-source.json',identity())
    environment=subprocess.run(['nvidia-smi'],capture_output=True,text=True,encoding='utf-8',errors='replace')
    (out/f'formal-{phase}-environment.txt').write_text(environment.stdout,encoding='utf-8')
    if phase=='gpu':
        result={name:{'runs':[]} for name in VARIANTS}
        names=list(VARIANTS)
        for repeat in range(3):
            order=names[repeat:]+names[:repeat]
            for name in order:
                row=one(out,f'formal-gpu-r{repeat}-{name}',name)
                result[name]['runs'].append(row)
                save(out/'formal-gpu-progress.json',result)
                print(name,json.dumps(row),flush=True)
        for name,data in result.items():
            for key in ['p50','p95','meanMs']:data[key]=statistics.median(r[key] for r in data['runs'])
        result['b0SameCount']={}
        for b in [6,8]:result['b0SameCount'][str(b)]=one(out,f'formal-b0-b{b}','v1',bounces=b)
        save(out/'formal-gpu.json',result)
    elif phase=='b0':
        result={str(b):{'runs':[]} for b in [6,8,10]}
        bounces=[6,8,10]
        for repeat in range(3):
            for b in bounces[repeat:]+bounces[:repeat]:
                result[str(b)]['runs'].append(one(out,f'formal-b0-r{repeat}-b{b}','v1',bounces=b))
                save(out/'formal-b0-progress.json',result)
        for data in result.values():
            for key in ['p50','p95','meanMs']:data[key]=statistics.median(r[key] for r in data['runs'])
        save(out/'formal-b0.json',result)
    elif phase=='window':
        result={}
        for name in ['c2','v1','g0']:
            result[name]=one(out,'formal-window-'+name,name,window=True)
            save(out/'formal-window.json',result)
            print(name,json.dumps(result[name]),flush=True)
    else:
        result={}
        for pose in ['side','up','rotate']:
            scene=out/'fixtures'/(pose+'.pyscene')
            result[pose]={'gpu':one(out,'formal-view-gpu-'+pose,'g0',scene=scene),
                          'window':one(out,'formal-view-window-'+pose,'g0',window=True,scene=scene),
                          'c2gpu':one(out,'formal-view-c2-gpu-'+pose,'c2',scene=scene),
                          'c2window':one(out,'formal-view-c2-window-'+pose,'c2',window=True,scene=scene)}
            save(out/'formal-views-performance.json',result)
            print(pose,json.dumps(result[pose]),flush=True)
    storage(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--phase',choices=['gpu','window','views','b0'],required=True)
    a=p.parse_args();main(a.output.resolve(),a.phase)
