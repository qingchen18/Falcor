"""近景阶段的单帧质量、固定世界探针、焦散剖面和独立性能汇总。"""
import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def profile_width(curve,peak):
    left=max(0,peak-40);right=min(len(curve)-1,peak+40)
    floor=max(float(curve[left:peak+1].min()),float(curve[peak:right+1].min()))
    half=floor+(float(curve[peak])-floor)*.5
    a=peak;b=peak
    while a>left and curve[a]>half:a-=1
    while b<right and curve[b]>half:b+=1
    if a==left and curve[a]>half or b==right and curve[b]>half:
        return None
    x=a+(half-curve[a])/max(1e-30,curve[a+1]-curve[a])
    y=b-1+(curve[b-1]-half)/max(1e-30,curve[b-1]-curve[b])
    return float(y-x)


def quality(out,label,pose,component):
    key=f'{label}-{pose}-{component}'
    info=load(out/(key+'-quality.json'))
    with np.load(out/(key+'-roi.npz')) as data:
        values=data['singleFrames'].astype('f8')
    with np.load(out/f'reference-{pose}-{component}-roi.npz') as data:
        truth=data['mean'].astype('f8');variance=data['referenceVariance'].astype('f8')
    error=np.sqrt(np.square(values-truth).mean((1,2,3))/np.square(truth).mean())
    mean=values.mean(0)
    return {'perSeedNrmse':error.tolist(),'meanSingleFrameNrmse':float(error.mean()),
        'eightFrameMeanNrmse':float(np.linalg.norm(mean-truth)/np.linalg.norm(truth)),
        'roiMeanRgbRelativeToReference':(mean.mean((0,1))/truth.mean((0,1))-1).tolist(),
        'referenceMeanNoiseRmsEstimate':float(np.sqrt(variance.mean()/7/np.square(truth).mean())),
        'colorVariance':info['fluctuations']['normalizedColorDirectionVariance'],
        'rgbVariance':info['fluctuations']['normalizedRgbVariance'],
        'zeroRgbPerSeed':info['fullFrameZeroRgbPerSeed']}


def summarize(out,candidate,partial=False):
    result={'candidate':candidate,'resolution':[1920,1080],'totalRayBudget':2600000,'maxBounces':10,
        'acceptancePolicy':{'priority':'Rendering correctness and single-frame quality first.',
            'equalTimeIsHardGate':False,
            'timingScope':'Actual implementation cost only; V2 coverage defects prevent an equal-quality efficiency conclusion.'},
        'scope':'Eight independent single frames, not accumulated renderer output. All luminance metrics use linear RGB.',
        'reference':'8 independent 16M-photon frames, CPU evaluation only; same 10-bounce SSPM estimator and thesis BSDF, not unbiased path-traced truth.',
        'roi':[780,420,1100,740],
        'bandwidth':'All Global events, including first diffuse arrivals, use the smooth Global kernel and near world-surface support. Caustic retains the original screen kernel. Global variance gains include bandwidth change.',
        'quality':{},'profiles':{},'gpu':{},'window':{}}
    for pose in ['close','near']:
        result['quality'][pose]={}
        for component in ['combined','global','caustic']:
            if not (out/f'{candidate}-{pose}-{component}-quality.json').is_file():
                assert partial;continue
            rows={v:quality(out,v,pose,component) for v in ['v2',candidate]}
            rows['colorVarianceMeaningful']=rows['v2']['colorVariance']>1e-10
            rows['colorVarianceReduction']=(1-rows[candidate]['colorVariance']/rows['v2']['colorVariance']
                                             if rows['colorVarianceMeaningful'] else None)
            rows['nrmseReduction']=1-rows[candidate]['meanSingleFrameNrmse']/rows['v2']['meanSingleFrameNrmse']
            result['quality'][pose][component]=rows
            if component=='caustic':
                curves={}
                for v in ['reference','v2',candidate]:
                    with np.load(out/f'{v}-{pose}-caustic-roi.npz') as data:
                        mean=data['mean'] if v=='reference' else data['singleFrames'].mean(0)
                    curves[v]=(mean[152:169].astype('f8')@np.array([.2126,.7152,.0722])).mean(0)
                peak=40+int(curves['reference'][40:280].argmax())
                candidate_peak=max(0,peak-20)+int(curves[candidate][max(0,peak-20):peak+21].argmax())
                result['profiles'][pose]={'rows':[152,169],'referencePeak':peak,'candidatePeak':candidate_peak,
                    'referenceWidthPixels':profile_width(curves['reference'],peak),
                    'candidateWidthPixels':profile_width(curves[candidate],candidate_peak),
                    'peakRatio':float(curves[candidate][candidate_peak]/curves['reference'][peak]),
                    'curves':{k:v.tolist() for k,v in curves.items()},
                    'scope':'Fixed row average and peak-search rule, applied to CPU means of independent frames. Finite reference noise remains.'}
    result['worldProbes']={}
    for label in ['v2',candidate,'reference']:
        paths=[out/f'{label}-{pose}-combined-roi.npz' for pose in ['near','close']]
        if not all(p.is_file() for p in paths):continue
        values=[]
        for path in paths:
            with np.load(path) as data:values.append(data['worldSamples'])
        means=[x.mean((0,1)) for x in values]
        result['worldProbes'][label]={'nearMeanRgb':means[0].tolist(),'closeMeanRgb':means[1].tolist(),
            'closeToNearRgbRelativeChange':(means[1]/means[0]-1).tolist(),
            'pairedPerSeedMeanRgbRelativeChange':(values[1].mean(1)/values[0].mean(1)-1).tolist(),
            'scope':'Same 17x17 world points on z=-1, bilinear sample, equal photon budgets; finite reference noise and kernel bias differ by distance.'}
    for pose in ['far','near','close','up']:
        result['gpu'][pose]={};result['window'][pose]={}
        for label in ['v2',candidate]:
            rows=[]
            for repeat in range(3):
                path=out/f'formal-r{repeat}-{label}-{pose}-gpu-summary.json'
                if path.is_file():rows.append(load(path))
            if len(rows)==3:
                result['gpu'][pose][label]={'p50':statistics.median(r['p50'] for r in rows),
                    'roundP50':[r['p50'] for r in rows],'roundP95':[r['p95'] for r in rows],
                    'resourceBytes':rows[0]['resourceBytes'],
                    'stageP50Ms':{key:statistics.median(r['stageP50Ms'][key] for r in rows) for key in rows[0]['stageP50Ms']}}
            path=out/f'formal-{label}-{pose}-window-summary.json'
            if path.is_file():result['window'][pose][label]=load(path)
    contract=out/f'{candidate}-contracts.json'
    if contract.is_file():result['contracts']=load(contract)
    if not partial:
        assert 'contracts' in result
        with np.load(out/(candidate+'-analytic-probes.npz')) as data:
            result['contracts']['analyticZeroProbeFraction']=float(np.all(data['close']==0,axis=-1).mean())
        assert result['contracts']['analyticZeroProbeFraction']==0
        assert all(len(rows)==3 for rows in result['quality'].values())
        assert all(len(rows)==2 for rows in result['gpu'].values())
        assert all(len(rows)==2 for rows in result['window'].values())
        result['geometry']={}
        for pose in ['far','near','close','up','side','rotate','transition-a','transition-b','transition-c','mid']:
            row=load(out/f'{candidate}-{pose}-combined/analysis.json')
            result['geometry'][pose]={key:row[key] for key in ['unrepresented','nearChartFallbacks','zeroRgb']}
            result['geometry'][pose].update({key:row['boundary'][key] for key in ['requestedPatches','capacityOverflow','planeSlotCollisions']})
        result['legacyRegression']={}
        for pose in ['far','close']:
            with np.load(out/f'v2-{pose}-combined/probes.npz') as data:
                before=data['linearRgb'].astype('f8');status=data['status']
            with np.load(out/f'legacy-{candidate}-{pose}-combined/probes.npz') as data:
                relative=float(np.linalg.norm(data['linearRgb']-before)/np.linalg.norm(before))
                identical=bool(np.array_equal(data['status'],status))
            assert relative<3e-6 and identical,(pose,relative,identical)
            result['legacyRegression'][pose]={'roiRelativeL2':relative,'identicalStatusMask':identical}
        result['gates']={
            'coverageAndCapacity':all(r['unrepresented']==r['nearChartFallbacks']==r['capacityOverflow']==r['planeSlotCollisions']==0 for r in result['geometry'].values()),
            'globalColorVariance25Percent':all(q['global']['colorVarianceReduction']>=.25 for q in result['quality'].values()),
            'combinedSingleFrameErrorNoWorse':all(q['combined']['nrmseReduction']>=0 for q in result['quality'].values()),
            'worldProbeDistanceDrift2Percent':max(abs(v) for v in result['worldProbes'][candidate]['closeToNearRgbRelativeChange'])<=.02,
            'causticPeakAndWidth5Percent':all(abs(r['peakRatio']-1)<=.05 and r['candidateWidthPixels'] is not None and
                abs(r['candidateWidthPixels']/r['referenceWidthPixels']-1)<=.05 for r in result['profiles'].values()),
            'status':'experimental candidate; preserve V2 default; failed gates remain explicit'}
    with (out/'performance.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(['pose','variant','gpuP50Ms','gpuRoundP95Ms','windowMeanFps','windowP95Ms','optionalResourcesMiB'])
        for pose,variants in result['gpu'].items():
            for label,row in variants.items():
                window=result['window'][pose].get(label,{})
                writer.writerow([pose,label,row['p50'],json.dumps(row['roundP95']),window.get('meanFps'),window.get('p95'),row['resourceBytes']/2**20])
    path=out/('summary-partial.json' if partial else 'summary.json')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({pose:{c:{'nrmseReduction':r['nrmseReduction'],'colorVarianceReduction':r['colorVarianceReduction']} for c,r in rows.items()} for pose,rows in result['quality'].items()},ensure_ascii=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--candidate',default='guidedcdf');p.add_argument('--partial',action='store_true')
    a=p.parse_args();summarize(a.archive.resolve(),a.candidate,a.partial)
