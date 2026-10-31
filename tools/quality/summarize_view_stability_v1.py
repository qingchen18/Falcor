"""汇总当前帧视角/采样/G0证据；性能受干扰时不生成性能提升结论。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/hrender'))
from run_surface_flux_c1 import save,storage
from run_view_stability_v1 import identity


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def single_frame_rmse(row,region):
    return float(np.sqrt(np.mean([p[region]['nrmse']**2 for p in row['perSeed']])))


def paired_error_change(before,after,region):
    a=np.array([p[region]['nrmse']**2 for p in before['perSeed']])
    b=np.array([p[region]['nrmse']**2 for p in after['perSeed']])
    indices=np.random.default_rng(20261031).integers(0,len(a),(10000,len(a)))
    bootstrap=np.sqrt(b[indices].mean(1)/a[indices].mean(1))-1
    return {'relativeRmseChange':float(np.sqrt(b.mean()/a.mean())-1),
            'pairedSeedBootstrap95':np.quantile(bootstrap,[.025,.975]).tolist(),
            'scope':'8 paired independent seeds, conditional on the fixed finite-sample CPU reference'}


def summarize(out):
    studies={name:load(out/(name+'-quality.json')) for name in ['q10','q6','q8','g0']}
    kernel={};budget={}
    for component in ['combined','global','caustic']:
        old=studies['q10']['components'][component];new=studies['g0']['components'][component]
        kernel[component]={
            'roomRmse':paired_error_change(old,new,'room'),'wallRmse':paired_error_change(old,new,'wall'),
            'wallVarianceReduction':1-new['wallNormalizedVariance']/old['wallNormalizedVariance'],
            'roomVarianceReduction':1-new['roomNormalizedVariance']/old['roomNormalizedVariance'],
            'wallSecondDifferenceReduction':1-np.mean(new['wallSecondDifference'])/np.mean(old['wallSecondDifference']),
            'roomMeanChange':new['meanImage']['room']['meanRatio']/old['meanImage']['room']['meanRatio']-1,
            'wallMeanChange':new['meanImage']['wall']['meanRatio']/old['meanImage']['wall']['meanRatio']-1,
            'oldSingleFrameRoomRmse':single_frame_rmse(old,'room'),'newSingleFrameRoomRmse':single_frame_rmse(new,'room')}
    for name in ['q6','q8','q10']:
        study=studies[name];components={}
        for component,row in study['components'].items():
            baseline=studies['q10']['components'][component]
            components[component]={'roomSingleFrameRmse':single_frame_rmse(row,'room'),
                'wallSingleFrameRmse':single_frame_rmse(row,'wall'),
                'roomMeanChangeVs10':row['meanImage']['room']['meanRatio']/baseline['meanImage']['room']['meanRatio']-1,
                'wallMeanChangeVs10':row['meanImage']['wall']['meanRatio']/baseline['meanImage']['wall']['meanRatio']-1,
                'roomMeanRatioToReference':row['meanImage']['room']['meanRatio'],
                'wallMeanRatioToReference':row['meanImage']['wall']['meanRatio']}
        budget[str(study['bounces'])]={'photonCount':study['photons'],'components':components}
    views={pose:{'before':load(out/f'baseline-{pose}-c2/analysis.json'),
                 'after':load(out/f'v1-final-{pose}-candidate/analysis.json')} for pose in ['side','up','rotate']}
    for pose,view in views.items():
        for stage,folder in [('before',f'baseline-{pose}-c2'),('after',f'v1-final-{pose}-candidate')]:
            with np.load(out/folder/'diagnostic-masks.npz') as data:
                # status==2只记局部查找失败；还需包含status==4等原投影根本不成立的真实终点。
                view[stage]['unrepresentedTerminals']=int((data['valid'] & ((data['status']&1)==0)).sum())
    sequence=load(out/'r4-sequence.json')
    quality_pass=(kernel['global']['wallVarianceReduction']>=.05 and
                  abs(kernel['global']['roomMeanChange'])<=.02 and
                  kernel['combined']['roomRmse']['relativeRmseChange']<=.02 and
                  kernel['caustic']['roomRmse']['relativeRmseChange']<=.02)
    gpu=load(out/'formal-gpu.json');window=load(out/'formal-window.json');view_perf=load(out/'formal-views-performance.json')
    performance={'formalMeasurementsValid':True,'invalidProbe':load(out/'performance-interference.json'),
                 'gpu':gpu,'window':window,'views':view_perf,'b0':load(out/'formal-b0.json'),
                 'v1ExtraGpuP50Ms':gpu['v1']['p50']-gpu['c2']['p50'],
                 'g0ExtraGpuP50Ms':gpu['g0']['p50']-gpu['v1']['p50'],
                 'totalExtraGpuP50Ms':gpu['g0']['p50']-gpu['c2']['p50']}
    performance['g0MinusV1PairedGpuP50Ms']=[a['p50']-b['p50'] for a,b in zip(gpu['g0']['runs'],gpu['v1']['runs'])]
    performance['g0MinusC2PairedGpuP50Ms']=[a['p50']-b['p50'] for a,b in zip(gpu['g0']['runs'],gpu['c2']['runs'])]
    performance['viewExtraGpuP50Ms']={pose:v['gpu']['p50']-v['c2gpu']['p50'] for pose,v in view_perf.items()}
    performance['targetsMet']=bool(performance['totalExtraGpuP50Ms']<=1. and window['g0']['p95']<=16.667 and
                                   all(v['window']['p95']<=16.667 for v in view_perf.values()) and
                                   max(performance['viewExtraGpuP50Ms'].values())<=1.)
    result={'resolution':[1920,1080],'photons':2600000,'maxPhotonBounces':10,'cameraMaxPathLength':10,
            'nrd':False,'vr':False,'imageDenoising':False,'radianceHistory':False,
            'baseCommit':identity()['head'],'defaultReplaced':False,'samplingMode':'stable light/world samples, retraced every frame',
            'views':views,'kernel':kernel,'kernelQualityOnlyPassed':bool(quality_pass),'upwardKernel':load(out/'up-kernel.json'),
            'budgetAtSamePhotonCount':budget,'sequenceTemporalRms':{k:v['normalizedTemporalRms'] for k,v in sequence.items()},
            'mainParity':load(out/'final-main-parity.json'),
            'responseContracts':load(out/'final-response-contracts.json'),
            'transportContracts':load(out/'final-transport.json'),
            'performance':performance,
            'referenceScope':'64M photons per component over four CPU-evaluation-only independent 16M/20-bounce frames. Same SSPM estimator, not offline path-tracing truth.',
            'limits':['6/8 bounce candidates fail the indirect-energy gate; equal-time increased-count promotion is rejected before budget tuning.',
                      'Bounded world charts and eight plane slots are tested at three poses, not universal geometric coverage.',
                      'Cutaway is optional camera visibility for large static enclosure planes; photon occlusion is unchanged.',
                      'Stable samples preserve a spatial noise pattern; no claim that stability alone improves single-frame accuracy.']}
    save(out/'summary.json',result)
    save(out/'source-after.json',identity())
    print(json.dumps({'kernelQualityOnlyPassed':quality_pass,'kernel':kernel,'budget':budget,'archiveMiB':storage(out)/2**20}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();summarize(a.output.resolve())
