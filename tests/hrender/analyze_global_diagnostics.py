"""Contract, memory and timing checks for Global-component diagnostics."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from analyze_surface_ab import diff,dist
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/quality'))
from analyze_images import read


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    result={'contracts':{},'packetMoments':{},'performance':{}}
    def report(name):return load(out/name/'result.json')
    def image(name):return read(out/name/'finalOutput.exr')
    proofs=result['contracts']
    proofs['defaultParity']=diff(image('diagnostics-final-default'),image('memory-cold-0'))
    proofs['surfaceBParity']=diff(image('diagnostics-final-surface-b'),image('memory-cold-4'))
    proofs['diagnosticInstrumentationParity']=diff(image('diagnostics-packets'),image('diagnostics-final-default'))
    emission=read(out/'diagnostics-global-all/gEmissive.exr')
    proofs['globalCausticRecomposition']=diff(image('diagnostics-global-all')+image('diagnostics-caustic')-emission,
        image('diagnostics-final-default'))
    proofs['emissionMaxAbs']=float(abs(emission).max())
    for name,value in proofs.items():
        if isinstance(value,dict):assert value['relativeL2']<2e-6,(name,value)
    r=report('diagnostics-packets');cats=r['sspmPhotonDiagnostics']['categories']
    assert cats['directIncoming']['events']+cats['indirectIncoming']['events']==r['sspm']['globalHits']
    assert cats['causticIncoming']['events']==r['sspm']['causticHits']
    assert sum(cats[k]['events'] for k in ['directDeposited','indirectDeposited','causticDeposited'])==r['sspm']['screenDeposits']
    good=cats['directIncoming']['linearSrgbLuminance']+cats['indirectIncoming']['linearSrgbLuminance']
    lost=cats['invalidDiffuseGlobal']['linearSrgbLuminance']
    result['packetMoments']={'seed':r['seed'],'categories':cats,
        'invalidDiffuseGlobalIncidentFraction':lost/(good+lost),
        'scope':'Incoming packets at diffuse-capable receivers; excludes invalid transmission and future transport loss.'}
    coupled=report('diagnostics-coupled')['sspmPhotonDiagnostics']['categories']
    recovered=report('diagnostics-recovered')['sspmPhotonDiagnostics']['categories']
    assert coupled['invalidDiffuseGlobal']['events']==7888
    assert recovered['invalidDiffuseGlobal']['events']==0
    assert coupled['directIncoming']['events']+coupled['invalidDiffuseGlobal']['events']==recovered['directIncoming']['events']
    incident=np.asarray(coupled['directIncoming']['sumRGB'])+coupled['invalidDiffuseGlobal']['sumRGB']
    assert np.allclose(incident,recovered['directIncoming']['sumRGB'],rtol=2e-6)
    moving=report('diagnostics-packets-move')['sspmPhotonDiagnostics']['categories']
    cold=report('diagnostics-packets-cold')['sspmPhotonDiagnostics']['categories']
    assert all(moving[k]['events']==cold[k]['events'] for k in moving)
    assert all(np.allclose(moving[k]['sumRGB'],cold[k]['sumRGB'],rtol=2e-6,atol=1e-12) for k in moving)
    proofs['diagnosticLastFrameClear']=True
    proofs['pureArrivalDiagnosticConservation']=True
    for mode in [0,4]:
        runs=[]
        for repeat in range(3):
            r=report(f'performance-r{repeat}-surface{mode}')
            assert not r['sspmPhotonDiagnostics']['enabled'] and r['globalComponent']==0
            frames=[f for f in r['performance']['timingFrames'] if f['frame']>48]
            runs.append(dist([f['pipelineGpuMs'] for f in frames]))
        result['performance'][str(mode)]={'runs':runs,'p50GpuMs':float(np.median([r['p50'] for r in runs])),
            'p95GpuMs':float(np.median([r['p95'] for r in runs]))}
    result['variance']=load(out/'variance.json')
    result['checkpointComparison']=load(out/'checkpoint-comparison.json')
    comparison=result['checkpointComparison']
    assert comparison['current']['p50']<=1.05*comparison['published']['p50']
    assert comparison['current']['p95']<=1.10*comparison['published']['p95']
    assert len(result['variance']['seeds'])==8
    result['memory']=load(out/'memory-proof.json')
    for mode in [0,4]:
        result['memory'][str(mode)]['finalResourceUsage']=report('diagnostics-final-default' if mode==0 else 'diagnostics-final-surface-b')['sspmSurfaceResources']
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'contracts':proofs,'memoryBytes':{k:v['finalResourceUsage']['payloadBytes'] for k,v in result['memory'].items() if k in ['0','4']},
        'invalidDiffuseIncidentFraction':result['packetMoments']['invalidDiffuseGlobalIncidentFraction'],
        'performance':result['performance'],'roomVariance':result['variance']['regions']['room']},indent=2))


if __name__=='__main__':main()
