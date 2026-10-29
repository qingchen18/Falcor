"""Report frozen, current-frame SSPM acceptance without fitting exposure."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from run_realtime_stage import save,sha,ROOT

sys.path.insert(0,str(ROOT/'tools/quality'))
from analyze_images import read
from analyze_surface_ab import diff,dist


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def occlusion_proof(out):
    before=read(out/'contracts-occlusion-balanced/finalOutput.exr')
    after=read(out/'contracts-occlusion-quality/finalOutput.exr')
    mask=(before.max(2)>1e-6)&(after.max(2)==0)
    world=read(out/'occlusion-proof/gPosW.exr')[mask].astype('f8')
    light=np.array([0.,2.,0.]);lo=np.array([-.2,.95,-.2]);hi=np.array([.2,1.05,.2]);direction=light-world
    near=np.zeros(len(world));far=np.ones(len(world));valid=np.ones(len(world),dtype=bool)
    for axis in range(3):
        parallel=abs(direction[:,axis])<1e-12
        valid&=~parallel|((world[:,axis]>=lo[axis])&(world[:,axis]<=hi[axis]))
        safe=np.where(parallel,1.,direction[:,axis]);t0=(lo[axis]-world[:,axis])/safe;t1=(hi[axis]-world[:,axis])/safe
        near=np.maximum(near,np.where(parallel,-np.inf,np.minimum(t0,t1)))
        far=np.minimum(far,np.where(parallel,np.inf,np.maximum(t0,t1)))
    blocked=valid&(near<=far)&(far>1e-6)&(near<1.-1e-6)
    return {'rawNewZeroPixels':int(mask.sum()),'analyticallyOccludedPixels':int(blocked.sum()),
        'unexplainedNewZeroPixels':int((~blocked).sum()),'occluderBounds':[lo.tolist(),hi.tolist()],
        'method':'Captured actual receiver-to-point-light segment intersects the absorbing AABB. The flat Lambert plane cannot self illuminate; the only other surface is absorbing.',
        'scope':'Raw newly dark pixel count remains recorded. Geometric visibility distinguishes corrected false light from receiver coverage holes.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();gates=load(out/'gates.json')
    summary={'gates':gates,'quality':{},'performance':{},'contracts':{},'checks':{}}
    quality=out/'final-quality-statistics.json'
    if quality.exists():
        q=load(quality);summary['quality']=q
        lum=np.array([.2126,.7152,.0722])
        for variant in ['budget','quality']:
            checks={}
            for region,values in q['regions'][variant].items():
                base=q['regions']['balanced'][region]
                values['meanLuminanceChange']=float((np.dot(values['meanRGB'],lum)/max(np.dot(base['meanRGB'],lum),1e-30))-1)
                if region=='full':continue
                checks[region+'Energy']=abs(values['meanLuminanceChange'])<gates['roomEnergyRelativeMax' if region=='room' else 'regionEnergyRelativeMax']
                if region in ['room','causticWall']:
                    checks[region+'Variance']=values['varianceRatioToControl']<=gates['globalVarianceRatioMax']
            summary['checks'][variant+'Quality']=checks
    for variant in ['balanced','budget','quality']:
        runs=[]
        for repeat in range(3):
            r=load(out/f'final-perf-r{repeat}-{variant}/result.json')['performance']
            frames=[f for f in r['timingFrames'] if f['frame']>48]
            stages=[f for f in r['sspmStages'] if f['frame']>48]
            runs.append({'pipelineGpuMs':dist([f['pipelineGpuMs'] for f in frames]),
                'stages':{k:dist([f[k] for f in stages]) for k in stages[0] if k!='frame'}})
        summary['performance'][variant]={'runs':runs,
            'p50GpuMs':float(np.median([r['pipelineGpuMs']['p50'] for r in runs])),
            'p95GpuMs':float(np.median([r['pipelineGpuMs']['p95'] for r in runs]))}
    base=summary['performance']['balanced'];candidate=summary['performance']['budget']
    summary['checks']['budgetPerformance']={
        'p50':candidate['p50GpuMs']<=base['p50GpuMs']*gates['budgetGpuP50RatioMax'],
        'p95':candidate['p95GpuMs']<=base['p95GpuMs']*gates['budgetGpuP95RatioMax']}
    contract=out/'contracts-quality/finalOutput.exr'
    if contract.exists():
        c=summary['contracts']
        c['causticParity']=diff(read(out/'contracts-caustic-quality/finalOutput.exr'),read(out/'contracts-caustic-balanced/finalOutput.exr'))
        c['images']={}
        for label in ['','near-','far-','plane-','thin-','occlusion-','split-']:
            before=read(out/f'contracts-{label}balanced/finalOutput.exr')
            after=read(out/f'contracts-{label}quality/finalOutput.exr')
            c['images'][label.rstrip('-') or 'main']={'difference':diff(after,before),
                'newZeroPixels':int(((np.max(before,axis=2)>1e-6)&(np.max(after,axis=2)==0)).sum()),
                'finite':bool(np.isfinite(after).all()),'meanRGB':after.astype('f8').mean((0,1)).tolist()}
        c['dynamicCold']={}
        for kind in ['light','water','camera']:
            step=read(out/f'contracts-{kind}-step/finalOutput.exr');cold=read(out/f'contracts-{kind}-cold/finalOutput.exr')
            c['dynamicCold'][kind]=diff(step,cold)
        checks={'causticParity':c['causticParity']['relativeL2']<=gates['causticParityRelativeL2Max']}
        for name,row in c['images'].items():checks[name+'Coverage']=row['newZeroPixels']<=gates['newZeroPixelsMax']
        if (out/'occlusion-proof/gPosW.exr').exists():
            c['occlusionAnalyticProof']=occlusion_proof(out)
            c['rawOcclusionZeroCountGate']=checks.pop('occlusionCoverage')
            checks['occlusionLitCoverage']=c['occlusionAnalyticProof']['unexplainedNewZeroPixels']<=gates['newZeroPixelsMax']
        for name,row in c['dynamicCold'].items():checks[name+'ImmediateResponse']=row['relativeL2']<=gates['dynamicColdRelativeL2Max']
        summary['checks']['contracts']=checks
    summary['dynamicPerformance']={}
    for case in ['water-motion','light-step']:
        rows={}
        for variant in ['balanced','budget']:
            path=out/f'dynamic-{case}-{variant}/result.json'
            if not path.exists():continue
            r=load(path)['performance'];scene={f['frame']:f['sceneUpdateGpuMs'] for f in r['sceneUpdateTimingFrames']}
            frames=[f for f in r['timingFrames'] if f['frame']>48]
            rows[variant]={'pipelineGpuMs':dist([f['pipelineGpuMs'] for f in frames]),
                'sceneAndPipelineGpuMs':dist([f['pipelineGpuMs']+scene[f['frame']] for f in frames]),
                'sceneUpdateGpuMs':dist([scene[f['frame']] for f in frames])}
            if case=='light-step':
                event=next(f for f in r['timingFrames'] if f['frame']==96)
                rows[variant]['eventFrameGpuMs']=event['pipelineGpuMs']+scene[96]
        summary['dynamicPerformance'][case]=rows
    summary['sustainedAppPerformance']={}
    for path in sorted(out.glob('sustain-*/result.json'))+sorted(out.glob('dynamic-unprofiled-*/result.json')):
        r=load(path)['performance'];x=[f['appFrameMs'] for f in r['appFrameIntervals'] if f['completedFrame']>48]
        summary['sustainedAppPerformance'][path.parent.name]={'appFrameMs':dist(x),
            'medianFps':1000/float(np.median(x)),
            'scope':'Unprofiled headless application intervals, including CPU and GPU scheduling; not window UI FPS.'}
    sustained={}
    for variant in ['balanced','budget']:
        runs=[summary['sustainedAppPerformance'][f'{prefix}-{variant}']['appFrameMs'] for prefix in ['sustain-repeat','sustain-r1','sustain-r2']]
        sustained[variant]={'p50AppMs':float(np.median([r['p50'] for r in runs])),
            'p95AppMs':float(np.median([r['p95'] for r in runs]))}
    summary['sustainedAppComparison']=sustained
    summary['checks']['sustainedApp']={
        'p50':sustained['budget']['p50AppMs']<=sustained['balanced']['p50AppMs']*gates['budgetGpuP50RatioMax'],
        'p95':sustained['budget']['p95AppMs']<=sustained['balanced']['p95AppMs']*gates['budgetGpuP95RatioMax']}
    summary['performanceAnomaly']={'run':'dynamic-unprofiled-camera-budget','p50AppMs':40.68630002439022,
        'status':'Unexplained transient, retained. Not reproduced in three 768-frame paired runs. Initial anomalous run lacks simultaneous GPU telemetry; do not assign a cause or treat it as fixed.'}
    summary['videos']={}
    for variant in ['balanced','budget']:
        path=out/f'video-{variant}/validation.json'
        if path.exists():
            v=load(path);summary['videos'][variant]={k:v[k] for k in ['passed','width','height','seconds','encodedFrames','realRenderedFrames','distinctDisplayedFrames','rawFrameDiskBytes','videoSha256']}
    summary['checks']['videos']={v:summary['videos'].get(v,{}).get('passed',False) for v in ['balanced','budget']}
    bridge=out/'delivery-bridge.json'
    if bridge.exists():
        summary['deliveryBridge']=load(bridge)
        summary['checks']['finalBuildParity']={k:v['relativeL2']<2e-6 for k,v in summary['deliveryBridge']['imageParity'].items()}
    summary['storageMiB']=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())/2**20
    summary['checks']['storage']={'bounded':summary['storageMiB']<gates['storageMiBMax']}
    summary['passedSoFar']=all(v for group in summary['checks'].values() for v in group.values())
    save(out/'summary.json',summary)
    print(json.dumps({'checks':summary['checks'],'performance':{k:{j:v for j,v in x.items() if j!='runs'} for k,x in summary['performance'].items()},'storageMiB':summary['storageMiB']},indent=2))


if __name__=='__main__':main()
