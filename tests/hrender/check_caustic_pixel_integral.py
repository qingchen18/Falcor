"""用独立的 32x32 像素积分核对椭圆通量和四点积分误差；不替代 GPU 几何测试。"""
import argparse
import json
from pathlib import Path

import numpy as np


def check():
    results=[]
    grid=np.stack(np.meshgrid(np.arange(-28,29),np.arange(-28,29)),axis=-1).astype('f8')
    fine=(np.arange(32)+.5)/32-.5
    fine_offsets=np.stack(np.meshgrid(fine,fine),axis=-1).reshape(-1,2)
    quad=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])/np.sqrt(12)
    for major,minor in [(3,2),(6,2),(12,2),(12,6),(24,3)]:
        for angle in [.13,.71,1.12]:
            matrix=np.array([[np.cos(angle)/major,np.sin(angle)/major],
                             [-np.sin(angle)/minor,np.cos(angle)/minor]])
            for phase in [.07,.31,.73]:
                p=grid-np.array([phase,phase*.71])
                def kernel(delta):
                    uv=(p+delta)@matrix.T
                    return np.maximum(0,1-(uv*uv).sum(-1))*2/(np.pi*major*minor)
                truth=sum(kernel(d) for d in fine_offsets)/len(fine_offsets)
                q=sum(kernel(d) for d in quad)/4
                center=kernel(np.zeros(2))
                results.append({'axes':[major,minor],'angle':angle,'phase':phase,
                    'quadratureFlux':float(q.sum()),'centerFlux':float(center.sum()),
                    'quadratureRms':float(np.sqrt(np.mean((q-truth)**2))),
                    'centerRms':float(np.sqrt(np.mean((center-truth)**2)))})
    assert max(abs(r['quadratureFlux']-1) for r in results)<.01
    assert all(r['quadratureRms']<r['centerRms'] for r in results)
    return {'scope':'Independent 32x32 pixel-area integration of the normalized ellipse; no shader geometry rejection.',
            'configurations':len(results),'maxFluxError':max(abs(r['quadratureFlux']-1) for r in results),
            'maxQuadratureToCenterErrorRatio':max(r['quadratureRms']/r['centerRms'] for r in results),
            'cases':results}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=check()
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print({k:v for k,v in result.items() if k!='cases'})
