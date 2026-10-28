"""Independent parallel-slab Fresnel series and an actual camera TIR test."""
import argparse
import json
from pathlib import Path
import numpy as np


def load(path):
    return np.fromfile(path,dtype='<f4').reshape(1080,1920,4)


def slab(case):
    report=json.loads((case/'result.json').read_text(encoding='utf-8'))
    ior=next(m['ior'] for m in report['runtimeMaterials'] if m['name']=='OpticalSlab')
    matrix=np.asarray(report['camera']['viewProjectionIndexedRows'],dtype=np.float64)
    y,x=np.mgrid[300:780,640:1280]
    ndc=np.stack([(x+.5)*2/1920-1,1-(y+.5)*2/1080,np.zeros_like(x),np.ones_like(x)],axis=-1)
    world=ndc@np.linalg.inv(matrix).T
    ray=world[...,:3]/world[...,3,None]-np.asarray(report['camera']['position'])
    cosine=abs(ray[...,2])/np.linalg.norm(ray,axis=-1)
    cos_transmitted=np.sqrt(1-(1-cosine*cosine)/(ior*ior))
    rs=(cosine-ior*cos_transmitted)/(cosine+ior*cos_transmitted)
    rp=(ior*cosine-cos_transmitted)/(ior*cosine+cos_transmitted)
    fresnel=.5*(rs*rs+rp*rp)
    reference=.5*(1-fresnel)/(1+fresnel)
    image=load(case/'finalOutput.bin')[300:780,640:1280,:3].astype(np.float64)
    mean=image.mean(axis=(0,1));expected=float(reference.mean())
    error=(mean-expected)/expected
    return {'case':str(case.resolve()),'seed':report['seed'],'split':report['qualitySspm']['splitCamera'],
        'gpuIor':ior,'meanRGB':mean.tolist(),'analyticMean':expected,'relativeMeanErrorRGB':error.tolist(),
        'nrmse':float(np.sqrt(np.sum((image-reference[...,None])**2)/(3*np.sum(reference**2)))),
        'passed':bool(max(abs(error))<=.02)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--slabs',type=Path,nargs='+',required=True)
    p.add_argument('--tir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();assert not a.output.exists()
    cases=[slab(c) for c in a.slabs]
    by_seed={}
    for c in cases:by_seed.setdefault(c['seed'],{})[c['split']]=c
    pairs=[]
    for seed,pair in by_seed.items():
        if set(pair)!={True,False}:continue
        delta=(np.asarray(pair[True]['meanRGB'])-pair[False]['meanRGB'])/pair[True]['analyticMean']
        pairs.append({'seed':seed,'relativeMeanDifferenceRGB':delta.tolist(),'passed':bool(max(abs(delta))<=.02)})
    image=load(a.tir/'finalOutput.bin')[460:620,880:1040,:3]
    mask=load(a.tir/'qualityDiagnostic.bin')[460:620,880:1040,0].astype(np.uint32)
    tir={'case':str(a.tir.resolve()),'centralMaximum':float(image.max()),
        'tirZeroBranchFraction':float(np.mean((mask&4)!=0)),
        'depthLimitFraction':float(np.mean((mask&32)!=0)),
        'coverageOrPhotonHoleFraction':float(np.mean((mask&(8|16))!=0))}
    tir['passed']=tir['centralMaximum']<=1e-7 and tir['tirZeroBranchFraction']>.99 and tir['coverageOrPhotonHoleFraction']==0
    result={'slabs':cases,'splitVsNative':pairs,'totalInternalReflection':tir,
        'reference':'unpolarized Fresnel; infinite parallel-slab reflection series (1-F)/(1+F), emission exactly 0.5',
        'passed':len(pairs)>=3 and all(c['passed'] for c in cases) and all(c['passed'] for c in pairs) and tir['passed']}
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result));raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':main()
