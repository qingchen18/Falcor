"""用独立的密集像素面积采样核对 F 的圆/四边形积分，覆盖亚像素与掠射角光斑。"""
import argparse
import json
from pathlib import Path

import numpy as np


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def segment(a,b):
    mid=(a+b)*.5
    inside=.5*cross(a,b)*(1-((a*a).sum(-1)+(a*b).sum(-1)+(b*b).sum(-1))/6)
    arc=.25*np.arctan2(cross(a,b),(a*b).sum(-1))
    return np.where(((a-b)**2).sum(-1)<1e-20,0,np.where((mid*mid).sum(-1)<=1,inside,arc))


def edge(a,b):
    d=b-a;aa=(d*d).sum(-1);ab=(a*d).sum(-1)
    disc=ab*ab-aa*((a*a).sum(-1)-1)
    root=np.sqrt(np.maximum(0,disc))
    enter=a+np.clip((-ab-root)/aa,0,1)[...,None]*d
    leave=a+np.clip((-ab+root)/aa,0,1)[...,None]*d
    return np.where(disc<=0,segment(a,b),segment(a,enter)+segment(enter,leave)+segment(leave,b))


def integrated(p,matrix):
    uv=p@matrix.T;dx=matrix[:,0];dy=matrix[:,1]
    a=uv-.5*(dx+dy);b=a+dx;c=b+dy;d=a+dy
    result=np.clip((edge(a,b)+edge(b,c)+edge(c,d)+edge(d,a))/cross(dx,dy),0,1)
    interior=np.maximum.reduce([(q*q).sum(-1) for q in (a,b,c,d)])<=1
    result=np.where(interior,1-(uv*uv).sum(-1)-(dx@dx+dy@dy)/12,result)
    return np.where(np.any(abs(uv)>1+.5*(abs(dx)+abs(dy)),axis=-1),0,result)


def check():
    grid=np.stack(np.meshgrid(np.arange(-16,17),np.arange(-16,17)),axis=-1).reshape(-1,2)
    offsets=(np.arange(96)+.5)/96-.5
    fine=np.stack(np.meshgrid(offsets,offsets),axis=-1).reshape(-1,2)
    gauss=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])/np.sqrt(12)
    cases=[]
    for major,minor in [(12,.08),(4,.2),(2,.6),(6,2)]:
        for angle in [.13,.71,1.12]:
            for phase in [.07,.73]:
                m=np.array([[np.cos(angle)/major,np.sin(angle)/major],[-np.sin(angle)/minor,np.cos(angle)/minor]])
                if phase>.5: m[:,0]*=-1  # 屏幕 Y 翻转及反向四边形也必须保持正通量。
                p=grid-np.array([phase,.71*phase]);norm=2/(np.pi*major*minor)
                exact=integrated(p,m)*norm
                gpu_precision=integrated(p.astype('f4'),m.astype('f4'))*norm
                truth=np.zeros(len(p))
                for chunk in np.array_split(fine,32):
                    uv=(p[:,None,:]+chunk)@m.T
                    truth+=np.maximum(0,1-(uv*uv).sum(-1)).sum(-1)/len(fine)*norm
                uv=(p[:,None,:]+gauss)@m.T
                old=np.maximum(0,1-(uv*uv).sum(-1)).mean(-1)*norm
                cases.append({'axes':[major,minor],'angle':angle,'phase':phase,
                    'flux':float(exact.sum()),'float32Flux':float(gpu_precision.sum()),
                    'pixelL1VsDense':float(abs(exact-truth).sum()),
                    'fourPointL1VsDense':float(abs(old-truth).sum())})
    assert max(abs(c['flux']-1) for c in cases)<1e-10
    assert max(abs(c['float32Flux']-1) for c in cases)<.003
    assert max(c['pixelL1VsDense'] for c in cases)<.003
    assert all(c['pixelL1VsDense']<c['fourPointL1VsDense'] for c in cases)
    return {'scope':'24 rotated and reflected ellipses; 96x96 independent pixel-area sampling; not GPU geometry validation',
        'maxFluxError':max(abs(c['flux']-1) for c in cases),
        'maxFloat32FluxError':max(abs(c['float32Flux']-1) for c in cases),
        'maxPixelL1VsDense':max(c['pixelL1VsDense'] for c in cases),'cases':cases}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result=check();args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print({k:v for k,v in result.items() if k!='cases'})
