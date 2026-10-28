"""Analytic finite-plane central ROI, using actual GPU camera/material values."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cases',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();assert not a.output.exists()
    results=[]
    for case in a.cases:
        r=json.loads((case/'result.json').read_text(encoding='utf-8'))
        matrix=np.asarray(r['camera']['viewProjectionIndexedRows'],dtype=np.float64)
        inv=np.linalg.inv(matrix)
        y,x=np.mgrid[:1080,:1920]
        ndc=np.stack([(x+.5)*2/1920-1,1-(y+.5)*2/1080,np.zeros_like(x),np.ones_like(x)],axis=-1)
        world=ndc@inv.T;world=world[...,:3]/world[...,3,None]
        origin=np.asarray(r['camera']['position'])
        direction=world-origin
        position=origin+direction*(-origin[1]/direction[...,1,None])
        roi=(abs(position[...,0])<=.5)&(abs(position[...,2])<=.5)
        assert roi.sum()>10000
        material=next(m for m in r['runtimeMaterials'] if m['name']=='QualityAnalyticLambert')
        rho=np.asarray(material['baseColor'][:3])
        intensity=np.asarray(r['runtimeLights'][0]['intensity'])
        reference=rho*intensity*2/(np.pi*(position[...,0]**2+position[...,2]**2+4)[...,None]**1.5)
        image=np.fromfile(case/'finalOutput.bin',dtype='<f4').reshape(1080,1920,4)[...,:3]
        error=(image[roi].mean(axis=0)-reference[roi].mean(axis=0))/reference[roi].mean(axis=0)
        results.append({'case':str(case.resolve()),'seed':r['seed'],'roi':'abs(world.x,z)<=0.5, plane y=0',
            'pixelCount':int(roi.sum()),'meanRGB':image[roi].mean(axis=0).tolist(),
            'referenceMeanRGB':reference[roi].mean(axis=0).tolist(),'relativeMeanErrorRGB':error.tolist(),
            'nrmse':float(np.sqrt(np.sum((image[roi]-reference[roi])**2)/np.sum(reference[roi]**2))),
            'passed':max(abs(error))<=.02 and bool(np.isfinite(image).all())})
        if len(results)==1:
            Image.fromarray(np.uint8(roi)*255).save(a.output.with_suffix('.roi.png'))
    result={'cases':results,'passed':len({r['seed'] for r in results})>=3 and all(r['passed'] for r in results),
        'scope':'No fitted gain; actual half-precision material values; fixed geometric ROI; full 1920x1080 acquisition'}
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result));raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':main()
