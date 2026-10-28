"""Independent triangle quadrature for the GPU support integral (no clipping)."""
import argparse
import json
from pathlib import Path
import numpy as np


def integrate(vertices, order):
    nodes, weights=np.polynomial.legendre.leggauss(order)
    u=(nodes+1)*.5
    w=weights*.5
    a,b,c=np.asarray(vertices,dtype=np.float64)
    p=a+u[:,None,None]*(b-a)+(1-u[:,None,None])*u[None,:,None]*(c-a)
    determinant=abs(np.linalg.det(np.stack([b-a,c-a])))
    values=np.maximum(0,1-abs(p[...,0]))*np.maximum(0,1-abs(p[...,1]))
    return float(np.sum(values*(1-u[:,None])*w[:,None]*w[None,:])*determinant)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    report=json.loads(args.report.read_text(encoding='utf-8'))
    gpu=report['qualitySspm']['kernelAreaProbe']
    cases=[]
    for index,vertices in [(6,[[-.001,-.5],[.001,-.5],[0,.5]]),(7,[[-.7,-.3],[.9,-.1],[-.1,.8]])]:
        values=[integrate(vertices,n) for n in [128,256,512]]
        observed=gpu['cases'][index]['gpuArea']
        error=abs(observed-values[-1])/values[-1]
        converged=abs(values[-1]-values[-2])/values[-1]<.0002
        cases.append({'case':index,'quadratureOrders':[128,256,512],'quadratureValues':values,
            'gpu':observed,'relativeError':error,'numericalConvergencePassed':converged,
            'passed':converged and error<.0003})
    result={'method':'tensor Gauss-Legendre over barycentric triangle; independent of polygon clipping',
            'gpuSixClosedFormsPassed':gpu['passed'],'additionalCases':cases,
            'passed':gpu['passed'] and all(c['passed'] for c in cases)}
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))
    raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':main()
