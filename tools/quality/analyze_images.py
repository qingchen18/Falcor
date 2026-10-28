"""Fixed-ROI linear radiometry; never fit exposure or select successful pixels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'build/sspm-quality/python-deps'))
import OpenEXR

ROIS={'full':[0,0,1920,1080],'room':[450,26,1470,1046],
      'causticWall':[870,450,1320,800],'waterEdge':[460,200,1458,402],
      'contact':[602,945,845,1010],'floorDetail':[840,990,1070,1025]}


def read(path):
    if path.suffix=='.bin':rgb=np.fromfile(path,dtype='<f4').reshape(1080,1920,4)[...,:3].copy()
    else:
        with OpenEXR.File(str(path),separate_channels=True) as image:
            rgb=np.stack([image.channels()[c].pixels for c in 'RGB'],axis=-1).astype(np.float32)
    assert rgb.shape==(1080,1920,3) and np.isfinite(rgb).all()
    return rgb


def metrics(image,reference):
    result={}
    for name,(x0,y0,x1,y1) in ROIS.items():
        a=image[y0:y1,x0:x1].astype(np.float64);r=reference[y0:y1,x0:x1].astype(np.float64)
        means=a.mean(axis=(0,1));ref_means=r.mean(axis=(0,1))
        result[name]={'rectangle':[x0,y0,x1,y1],'nrmse':float(np.sqrt(np.sum((a-r)**2)/max(np.sum(r*r),1e-20))),
            'meanRGB':means.tolist(),'referenceMeanRGB':ref_means.tolist(),
            'meanRelativeErrorRGB':((means-ref_means)/np.maximum(ref_means,1e-20)).tolist(),
            'nonpositiveFraction':float(np.mean(np.all(a<=0,axis=-1)))}
    return result


def srgb(linear):
    return np.uint8(np.clip(np.where(linear<=.0031308,12.92*linear,1.055*np.maximum(linear,0)**(1/2.4)-.055),0,1)*255+.5)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--images',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--convergence',action='store_true')
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    reference=read(a.reference)
    evidence={'reference':str(a.reference.resolve()),'referenceSha256':hashlib.sha256(a.reference.read_bytes()).hexdigest(),
        'roiContract':'fixed geometric rectangles; full image includes black background; no exposure fit or success masking',
        'display':'exposure 0, fixed sRGB, no tone mapper','results':[]}
    for i,path in enumerate(a.images):
        rgb=read(path);m=metrics(rgb,reference)
        error=np.sqrt(np.mean((rgb-reference)**2,axis=-1))
        # A fixed 0..0.2 linear RMSE scale; values above it saturate red.
        e=np.clip(error/.2,0,1)
        heat=np.stack([e,np.maximum(0,1-abs(2*e-1))*.25,np.maximum(0,1-2*e)*.5],axis=-1)
        Image.fromarray(np.uint8(heat*255)).save(a.output/f'{i:02d}-error.png')
        panel=Image.new('RGB',(1920,1120))
        panel.paste(Image.fromarray(srgb(rgb)),(0,40))
        ImageDraw.Draw(panel).text((20,12),f'{path.parent.name}/{path.name} | room nRMSE {m["room"]["nrmse"]:.4f}',fill='white')
        panel.save(a.output/f'{i:02d}-labelled.png')
        Image.fromarray(srgb(rgb)).crop(tuple(ROIS['causticWall'])).resize((900,700)).save(a.output/f'{i:02d}-caustic-crop.png')
        item={'image':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'metrics':m}
        if a.convergence:
            item['provisionalConvergenceGate']=all(v['nrmse']<.01 and max(abs(x) for x in v['meanRelativeErrorRGB'])<.01 for v in m.values())
        evidence['results'].append(item)
    if a.convergence:evidence['referenceConverged']=all(x['provisionalConvergenceGate'] for x in evidence['results'])
    (a.output/'metrics.json').write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(a.output),'roomNrmse':[x['metrics']['room']['nrmse'] for x in evidence['results']],
        'referenceConverged':evidence.get('referenceConverged','not assessed')}))


if __name__=='__main__':main()
