"""只用既有独立单帧数据量化彩噪；不读取历史来生成渲染输出。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def fluctuations(values):
    values=np.asarray(values,dtype='f8')
    assert values.shape[0]==8 and values.shape[-1]==3 and np.isfinite(values).all()
    mean=values.mean(0);delta=values-mean
    mean_energy=np.square(mean).sum(-1)
    # 去除沿本像素平均RGB方向的幅度变化；剩余是颜色方向变化。
    # 使用固定八种子的CPU均值作为方向，不按每个含噪样本做RGB归一化。
    parallel=(delta*mean).sum(-1)/np.maximum(mean_energy,1e-30)
    chromatic=delta-parallel[...,None]*mean
    total_noise=np.square(delta).sum()/len(values)
    color_noise=np.square(chromatic).sum()/len(values)
    denominator=mean_energy.sum()
    if denominator<=0:
        raise ValueError('Color fluctuation is undefined for a region with zero mean RGB energy.')
    coefficients=np.array([.2126,.7152,.0722])
    luma=values@coefficients;mean_luma=mean@coefficients
    return {'normalizedRgbVariance':float(total_noise/denominator),
            'normalizedColorDirectionVariance':float(color_noise/denominator),
            'colorDirectionRms':float(np.sqrt(color_noise/denominator)),
            'colorDirectionFractionOfRgbVariance':float(color_noise/max(total_noise,1e-30)),
            'normalizedLuminanceVariance':float(luma.var(0).sum()/np.square(mean_luma).sum()),
            'roiMeanRgb':mean.reshape(-1,3).mean(0).tolist()}


def main(archive,output):
    # 已知解：同一颜色只改变强度时，颜色方向波动应为0。
    amplitudes=np.arange(1.,9.)[:,None,None,None]*np.array([.6,.3,.1])[None,None,None,:]
    assert fluctuations(amplitudes)['normalizedColorDirectionVariance']<1e-25
    result={'scope':'CPU evaluation of eight independent photon frames, not image denoising or temporal reuse',
            'roi':[1390,640,1660,900],'component':'Global-only','seedCount':8,'ddof':0,
            'definition':'Project each RGB deviation perpendicular to its per-pixel eight-seed mean RGB. This separates changes in color direction from pure brightness scaling.',
            'limits':['Mean direction is estimated from the same eight samples; this is a matched finite-sample comparison, not exact chromatic error against physical truth.',
                      'The exact per-pixel ROI data here is Global-only in the upward view; do not extend these numbers to Caustic or the PDF main-wall crop.'],
            'sources':{}}
    for name,label in [('old','oldKernel'),('smooth','smoothKernel')]:
        path=archive/f'up-kernel-{name}-roi.npz'
        with np.load(path) as data:values=data['singleFrames']
        result[label]=fluctuations(values)
        result['sources'][path.name]={'path':str(path),'sha256':sha(path)}
    result['colorDirectionVarianceReduction']=1-result['smoothKernel']['normalizedColorDirectionVariance']/result['oldKernel']['normalizedColorDirectionVariance']
    result['regionMeanComparison']={}
    # 区域均值只作分量对照，不将其误作每个像素的局部彩噪。
    quality_path=archive/'g0-quality.json'
    quality=json.loads(quality_path.read_text(encoding='utf-8'))
    for name,row in quality['components'].items():
        values=np.array([r['wall']['meanRgb'] for r in row['perSeed']])
        result['regionMeanComparison'][name]=fluctuations(values)
    result['sources'][quality_path.name]={'path':str(quality_path),'sha256':sha(quality_path)}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'old':result['oldKernel'],'smooth':result['smoothKernel'],
                      'colorVarianceReduction':result['colorDirectionVarianceReduction'],
                      'regionMeanComparison':result['regionMeanComparison']},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.archive.resolve(),a.output.resolve())
