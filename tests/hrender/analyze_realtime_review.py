"""Fixed linear-HDR RT review metrics; no exposure fitting or result selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/quality'))
from analyze_images import read, metrics, srgb, ROIS


def load(path): return json.loads(path.read_text(encoding='utf-8'))
def save(path,data): path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def relative(a,b): return float(np.linalg.norm(a.astype('f8')-b)/max(np.linalg.norm(b.astype('f8')),1e-20))


def black_diagnostics(case, reference, output):
    rgb=read(case/'finalOutput.bin')
    diagnostic=np.fromfile(case/'qualityDiagnostic.bin',dtype='<f4').reshape(1080,1920,4)
    lum=rgb@np.array([.2126,.7152,.0722]);ref=reference@np.array([.2126,.7152,.0722])
    room=np.zeros((1080,1920),bool);room[26:1046,450:1470]=True
    lit=room&(ref>=.05)
    zero=lit&(np.max(abs(rgb),axis=-1)<=1e-8)
    dark=lit&(lum<=.01)&(lum<.1*ref)
    reasons=diagnostic[...,0].astype('u4')
    labels={1:'miss',2:'bsdfTermination',4:'tirZeroBranch',8:'coverageMissing',16:'zeroPhotonEstimate',32:'cameraDepthLimit',64:'nonfinite',128:'queryOverflow'}
    result={'case':str(case),'referenceLitPixels':int(lit.sum()),'exactZeroPixels':int(zero.sum()),
        'darkOutlierPixels':int(dark.sum()),'darkOutlierFraction':float(dark.sum()/max(lit.sum(),1)),
        'definition':'fixed room ROI; reference luminance >= .05; candidate luminance <= .01 and < .1 reference',
        'darkReasonCounts':{label:int(np.sum(dark&((reasons&bit)!=0))) for bit,label in labels.items()},
        'darkWithZeroValidReceivers':int(np.sum(dark&(diagnostic[...,1]==0))),
        'limitations':'Reason bits are ORed across both camera branches, not exclusive causal attribution; reference remains provisional.'}
    heat=srgb(rgb).copy();heat[dark]=[255,0,255];heat[zero]=[0,255,255]
    Image.fromarray(heat).save(output)
    return result


def plane_positions(report):
    inv=np.linalg.inv(np.asarray(report['camera']['viewProjectionIndexedRows'],dtype='f8'))
    y,x=np.mgrid[:1080,:1920]
    ndc=np.stack([(x+.5)*2/1920-1,1-(y+.5)*2/1080,np.zeros_like(x),np.ones_like(x)],axis=-1)
    world=ndc@inv.T;world=world[...,:3]/world[...,3,None]
    origin=np.asarray(report['camera']['position']);direction=world-origin
    return origin+direction*(-origin[1]/direction[...,1,None])


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    root=a.root.resolve();out=root/'analysis';out.mkdir(exist_ok=True)
    reference=ROOT/'build/sspm-quality/Q0-reference-seed1337-4096/water.exr'
    ref=read(reference)
    Image.fromarray(srgb(ref)).save(out/'reference-display.png')
    report={'reference':str(reference),'referenceSha256':hashlib.sha256(reference.read_bytes()).hexdigest(),
        'referenceStatus':'provisional high-sample PBRT SPPM, not certified converged ground truth',
        'contract':'1920x1080; 200000 primary photons; fixed exposure; current frame only in RT modes; extra probe cost included',
        'quality':[], 'contracts':{}, 'performance':[], 'videos':[]}
    other=ROOT/'build/sspm-quality/Q0-reference-seed2112/water.exr'
    if other.exists():report['referenceIndependentSeedDifference']=metrics(read(other),ref)
    for seed in [1337,2112,4099]:
        for mode,label in [(0,'rt1'),(1,'strata'),(2,'rt2')]:
            case=root/'quality'/f'{label}-quality-s{seed}'
            if not (case/'validation.json').exists():continue
            validation=load(case/'validation.json');assert validation['passed'],case
            r=load(case/'result.json');q=r['realtimeSspm'];rgb=read(case/'finalOutput.bin')
            report['quality'].append({'mode':mode,'seed':seed,'case':str(case),'metrics':metrics(rgb,ref),
                'counters':q['counters'],'ownBytes':q['declaredOwnedBytesEstimate'],
                'noHistoryOrDenoising':not any(q[k] for k in ['radianceHistoryRead','imageDenoisingExecuted','nrdExecuted'])})
    for label in ['rt0-r20-raw-s1337','rt1-raw-s1337-r2','rt2-final-s1337']:
        case=root/label
        if (case/'finalOutput.bin').exists():
            report.setdefault('earlierCaptures',[]).append({'case':str(case),'metrics':metrics(read(case/'finalOutput.bin'),ref)})
            if (case/'qualityDiagnostic.bin').exists():
                report.setdefault('blackPixels',[]).append(black_diagnostics(case,ref,out/(label+'-black-diagnostic.png')))
    for mode in range(3):
        items=[x for x in report['quality'] if x['mode']==mode]
        if items:report.setdefault('qualitySummary',{})[str(mode)]={
            roi:float(np.median([x['metrics'][roi]['nrmse'] for x in items])) for roi in ROIS}
    if all(str(m) in report.get('qualitySummary',{}) for m in [0,2]):
        b=report['qualitySummary']['0'];c=report['qualitySummary']['2']
        gain=1-c['causticWall']/b['causticWall']
        report['rt2QualityGate']={'causticWallRelativeReduction':gain,'requiredReduction':.30,
            'causticWallNrmse':c['causticWall'],'requiredNrmseMaximum':.15,
            'passed':gain>=.30 and c['causticWall']<=.15,
            'peakWidthGate':'not certified; must not infer detail preservation from sharper-looking lines'}
    control=root/'quality/rt1-quality-s1337/finalOutput.bin'
    frozen=root/'rt0-r20-raw-s1337/finalOutput.bin'
    if control.exists():
        u,v=read(control),read(frozen)
        report['contracts']['r20RawEquivalence']={'maxAbs':float(abs(u-v).max()),'relativeL2':relative(u,v),
            'passed':float(abs(u-v).max())<1e-4}
    contracts=root/'contracts'
    lambert=[]
    for case in [contracts/f'lambert-s{s}' for s in [1337,2112,4099]]+[contracts/'tessellated']:
        if not (case/'finalOutput.bin').exists():continue
        r=load(case/'result.json');pos=plane_positions(r)
        roi=(abs(pos[...,0])<=.5)&(abs(pos[...,2])<=.5)
        rho=np.asarray(next(m for m in r['runtimeMaterials'] if m['name']=='QualityAnalyticLambert')['baseColor'][:3])
        intensity=np.asarray(r['runtimeLights'][0]['intensity'])
        exact=rho*intensity*2/(np.pi*(pos[...,0]**2+pos[...,2]**2+4)[...,None]**1.5)
        rgb=read(case/'finalOutput.bin').astype('f8');err=rgb[roi].mean(0)/exact[roi].mean(0)-1
        lambert.append({'case':case.name,'seed':r['seed'],'relativeMeanErrorRGB':err.tolist(),
            'nrmse':relative(rgb[roi],exact[roi]),'passed':bool(abs(err).max()<=.02)})
    report['contracts']['lambert']=lambert
    if (contracts/'tessellated/finalOutput.bin').exists():
        u,v=read(contracts/'tessellated/finalOutput.bin'),read(contracts/'lambert-s1337/finalOutput.bin')
        r=load(contracts/'tessellated/result.json');pos=plane_positions(r)
        roi=(abs(pos[...,0])<=.5)&(abs(pos[...,2])<=.5)
        report['contracts']['triangulation']={'relativeL2':relative(u[roi],v[roi]),
            'maxAbs':float(abs(u[roi]-v[roi]).max()),'meanRelativeRGB':(u[roi].astype('f8').mean(0)/v[roi].astype('f8').mean(0)-1).tolist()}
    for name in ['thinwall','occlusion','occlusion-absorber']:
        case=contracts/name
        if not (case/'finalOutput.bin').exists():continue
        u=read(case/'finalOutput.bin')
        if name.startswith('occlusion'):
            pos=plane_positions(load(case/'result.json'));m=np.maximum(abs(pos[...,0]),abs(pos[...,2]))
            mask=(m>.29)&(m<.32);u=u[mask]
        report['contracts'][name]={'maxRGB':float(u.max()),'meanRGB':u.astype('f8').mean(axis=tuple(range(u.ndim-1))).tolist(),
            'passed':bool(u.max()<1e-6),'scope':'deep hard shadow ring' if name.startswith('occlusion') else 'unlit front side of opaque double-sided sheet'}
    for left,right,label in [('motion-sequence','motion-cold','motion'),('light-step','light-cold','light'),('water-step','water-cold','water')]:
        l,r=contracts/left,contracts/right
        if not (l/'finalOutput.bin').exists() or not (r/'finalOutput.bin').exists():continue
        u,v=read(l/'finalOutput.bin'),read(r/'finalOutput.bin')
        report['contracts'][label+'ColdReplay']={'maxAbs':float(abs(u-v).max()),'relativeL2':relative(u,v),
            'passed':bool(relative(u,v)<1e-4),'scope':'same scene state, camera pose and sample index; floating atomic summation allowed'}
    for case in sorted((root/'performance').glob('*')):
        if not (case/'validation.json').exists():continue
        r=load(case/'result.json');v=load(case/'validation.json');q=r['realtimeSspm']
        row={'case':case.name,'mode':q['realtimeMode'],'passed':v['passed'],**v['performance']}
        stages=q['stageGpuTimingFrames']
        if stages:
            row['stageFields']=list(stages[-1])
            row['stageP50']={k:float(np.median([s[k] for s in stages[32:]])) for k in stages[-1] if k!='frame'}
        report['performance'].append(row)
        if r['performance']['timingFrames']:
            with (out/(case.name+'-timings.csv')).open('w',newline='',encoding='utf-8') as f:
                rows=r['performance']['timingFrames'];w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for file in (root/'videos').glob('*/video-validation.json'):report['videos'].append(load(file))
    save(out/'review-metrics.json',report)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)
    panels=[]
    for label,path in [('R20 raw',frozen),('RT1 raw control',control),
                       ('RT2 stratified',root/'quality/strata-quality-s1337/finalOutput.bin'),
                       ('RT2 footprints',root/'quality/rt2-quality-s1337/finalOutput.bin'),('PBRT reference',reference)]:
        if path.exists():panels.append((label,Image.fromarray(srgb(read(path))).crop((450,26,1470,1046))))
    canvas=Image.new('RGB',(510*len(panels),550),'#111827');draw=ImageDraw.Draw(canvas)
    for i,(label,im) in enumerate(panels):
        canvas.paste(im.resize((510,510)),(i*510,40));draw.text((i*510+12,6),label,font=font,fill='white')
    canvas.save(out/'stage-comparison.png')
    print(json.dumps({'qualityCases':len(report['quality']),'contracts':list(report['contracts']),
        'performanceCases':len(report['performance']),'videos':len(report['videos']),
        'rt2Gate':report.get('rt2QualityGate')},indent=2))


if __name__=='__main__':main()
