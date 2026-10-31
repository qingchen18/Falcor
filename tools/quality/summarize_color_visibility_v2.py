"""V2匹配比较：独立单帧的颜色波动、真实窗口与GPU时间分开记录。"""
import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np


def load(path): return json.loads(path.read_text(encoding='utf-8'))


def color_variance(values):
    mean=values.mean(0);delta=values-mean
    parallel=(delta*mean).sum(-1)/np.maximum(np.square(mean).sum(-1),1e-30)
    residual=delta-parallel[...,None]*mean
    return np.square(residual).sum()/len(values)/np.square(mean).sum()


def compare(out,label,component='global',pose='main'):
    base=load(out/f'baseline-{component}-{pose}-quality.json')
    candidate=load(out/f'{label}-{component}-{pose}-quality.json')
    a=base['fluctuations'];b=candidate['fluctuations']
    result={'colorVarianceReduction':1-b['normalizedColorDirectionVariance']/a['normalizedColorDirectionVariance'],
            'rgbVarianceReduction':1-b['normalizedRgbVariance']/a['normalizedRgbVariance'],
            'wallMeanRgbRelativeChange':(np.array(b['roiMeanRgb'])/a['roiMeanRgb']-1).tolist(),
            'roomMeanRgbRelativeChange':(np.mean(candidate['roomPerSeedMeanRgb'],axis=0)/np.mean(base['roomPerSeedMeanRgb'],axis=0)-1).tolist(),
            'colorDirectionRmsBefore':a['colorDirectionRms'],'colorDirectionRmsAfter':b['colorDirectionRms']}
    if base['perSeedNrmse']:
        result['singleFrameNrmseBefore']=statistics.mean(base['perSeedNrmse'])
        result['singleFrameNrmseAfter']=statistics.mean(candidate['perSeedNrmse'])
        result['singleFrameNrmseRelativeChange']=result['singleFrameNrmseAfter']/result['singleFrameNrmseBefore']-1
    with np.load(out/f'baseline-{component}-{pose}-roi.npz') as d:before=d['singleFrames'].astype('f8')
    with np.load(out/f'{label}-{component}-{pose}-roi.npz') as d:after=d['singleFrames'].astype('f8')
    result['roiMaxAbsDifference']=float(abs(after-before).max())
    result['roiExactlyEqual']=bool(np.array_equal(after,before))
    if component!='caustic':
        log_ratios=[]
        for omit in range(8):
            keep=np.arange(8)!=omit
            log_ratios.append(np.log(color_variance(after[keep])/color_variance(before[keep])))
        standard_error=np.sqrt(7/8*np.square(log_ratios-np.mean(log_ratios)).sum())
        ratio=1-result['colorVarianceReduction']
        result['pairedSeedJackknife95ReductionInterval']=[float(1-ratio*np.exp(2.365*standard_error)),
                                                         float(1-ratio*np.exp(-2.365*standard_error))]
        result['intervalScope']='Approximate paired delete-one-seed jackknife, log variance ratio, t(7); eight seeds, fixed scene and ROI. Not a perceptual error interval.'
    return result


def bandwidth(out):
    folder=out/'domain-final-rotate'
    report=load(folder/'result.json');matrix=np.array(report['camera']['viewProjectionIndexedRows'])
    side=report['surfaceBoundary']['chartSideWorld']
    with np.load(folder/'geometry.npz') as d:
        mask=(d['status'].ravel()[d['indices']]&16)!=0
        p=d['positions'][mask,:3].astype('f8');n=d['normals'][mask,:3].astype('f8')
    axes=np.argmax(abs(n),axis=1);u=np.zeros_like(n);v=np.zeros_like(n);f=np.zeros_like(n)
    bases=[([0,0,-1],[0,1,0],[1,0,0]),([0,0,1],[0,1,0],[-1,0,0]),
           ([1,0,0],[0,0,-1],[0,1,0]),([1,0,0],[0,0,1],[0,-1,0]),
           ([1,0,0],[0,1,0],[0,0,1]),([-1,0,0],[0,1,0],[0,0,-1])]
    for i in range(len(p)):
        face=axes[i]*2+int(n[i,axes[i]]<0);u[i],v[i],f[i]=bases[face]
    denominator=(n*f).sum(-1)
    du=(u-f*((n*u).sum(-1)/denominator)[:,None])*side/512
    dv=(-v+f*((n*v).sum(-1)/denominator)[:,None])*side/512
    h=np.c_[p,np.ones(len(p))]@matrix.T
    a=np.c_[du,np.zeros(len(p))]@matrix.T;b=np.c_[dv,np.zeros(len(p))]@matrix.T
    x=(a[:,:2]*h[:,3:]-h[:,:2]*a[:,3:])/h[:,3:]**2*[960,-540]
    y=(b[:,:2]*h[:,3:]-h[:,:2]*b[:,3:])/h[:,3:]**2*[960,-540]
    determinant=abs(x[:,0]*y[:,1]-x[:,1]*y[:,0])
    scale=np.clip(np.c_[np.linalg.norm(y,axis=1),np.linalg.norm(x,axis=1)]/np.maximum(determinant[:,None],1e-8),.01,1)
    old=7*(abs(x)+abs(y))
    half=np.maximum(.5,3.5*scale)
    new=2*(half[:,:1]*abs(x)+half[:,1:]*abs(y))
    return {'probes':len(p),'chartSideWorld':side,'chartCellSizeWorld':side/512,
            'oldNarrowProjectedSupportMedianXY':np.median(old,axis=0).tolist(),
            'newNarrowProjectedSupportMedianXY':np.median(new,axis=0).tolist(),
            'worldCellsPerPinholePixelMedianXY':np.median(scale,axis=0).tolist(),
            'scope':'Geometric nominal narrow-kernel support projected into the original pinhole image. Excludes cell integration/bilinear reconstruction and refractive final-pixel mapping; not an exact final-image PSF. Diagonal metric approximation with bounded support.'}


def main(out):
    s={'resolution':[1920,1080],'photons':2600000,'maxBounces':10,
       'scope':'Single-frame game SSPM, VR/NRD/image-denoising/radiance-history off; eight independent seeds for CPU evaluation only.',
       'quality':{},'gpu':{},'window':{},'views':{},'samplingScreen':{}}
    for name in ['rr2','rr3','rr4','scatter3','equal-budget']:
        s['quality'][name]=compare(out,name)
    for component in ['caustic','combined']:s['quality'][component]=compare(out,'quality',component)
    for component in ['caustic','combined']:
        if (out/f'equal-budget-{component}-main-quality.json').exists():
            s['quality']['budget-'+component]=compare(out,'equal-budget',component)
    if (out/'rr3-global-up-quality.json').exists():s['quality']['upGlobal']=compare(out,'rr3','global','up')
    for pose in ['main','up','rotate']:
        s['gpu'][pose]={};s['window'][pose]={}
        names=['v1','detail','quality','budget'] if pose=='main' else ['v1','detail','quality']
        for name in names:
            rows=[load(out/f'formal-r{r}-{name}-{pose}-gpu-summary.json') for r in range(3)]
            result={key:statistics.median(row[key] for row in rows) for key in ['p50','p95','meanMs']}
            result['perRunP50']=[row['p50'] for row in rows]
            result['stageP50Ms']={key:statistics.median(row['stageP50Ms'][key] for row in rows) for key in rows[0]['stageP50Ms']}
            result['resourceBytes']=rows[0]['resourceBytes'];result['photons']=rows[0]['photons']
            s['gpu'][pose][name]=result
        for name in ['v1','quality']:
            s['window'][pose][name]=load(out/f'formal-{name}-{pose}-window-summary.json')
    for pose in ['side','up','rotate']:
        s['views'][pose]={name:load(out/f'{label}-{pose}/analysis.json') for name,label in [('before','v1-normal'),('after','domain-final')]}
    for name in ['rr1','rr2','rr3','rr4','scatter3']:
        s['samplingScreen'][name]=load(out/f'screen-{name}-main-gpu-summary.json')
    s['contracts']=load(out/'domain-v2-contracts.json')
    s['frontParity']=load(out/'front-visibility-parity.json')
    s['loopParity']=load(out/'bounded-kernel-loop-parity.json')
    s['domainRegression']=load(out/'domain-regression.json')
    s['bandwidth']=bandwidth(out)
    s['archiveBytes']=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    assert s['archiveBytes']<250*2**20
    (out/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    with (out/'performance-summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['pose','variant','GPU_P50_ms','GPU_P95_ms','window_FPS','window_P95_ms','resource_bytes'])
        for pose,data in s['gpu'].items():
            for variant,r in data.items():
                w=s['window'][pose].get(variant,{})
                writer.writerow([pose,variant,r['p50'],r['p95'],w.get('meanFps'),w.get('p95'),r['resourceBytes']])
    print(json.dumps({'quality':s['quality'],'gpu':s['gpu'],'window':s['window'],'bandwidth':s['bandwidth']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output.resolve())
