"""压缩淘汰原型的过程数组，保留统计、首帧、来源和逐种子误差。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main(out,candidate=None):
    out=out.resolve()
    assert out.is_relative_to(Path('E:/HRenderResults').resolve())
    manifest=out/((candidate+'-compaction.json') if candidate else 'prototype-compaction.json')
    assert not manifest.exists()
    names=([f'{candidate}-{pose}-{component}' for pose in ['near','close'] for component in ['combined','global','caustic']]
           if candidate else [f'v3final-{pose}-{component}' for pose in ['near','close']
           for component in ['combined','global','caustic']]+['v3-close-combined'])
    records=[]
    for name in names:
        path=(out/(name+'-roi.npz')).resolve()
        assert path.parent==out and path.is_file()
        pose,component=name.rsplit('-',2)[1:]
        with np.load(path) as data:
            frames=data['singleFrames'];world=data['worldSamples']
        with np.load(out/f'reference-{pose}-{component}-roi.npz') as reference:
            truth=reference['mean'].astype('f8')
        errors=frames.astype('f8')-truth
        record={'source':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'originalBytes':path.stat().st_size,'shape':list(frames.shape),
                'perSeedNrmse':np.sqrt(np.square(errors).mean((1,2,3))/np.square(truth).mean()).tolist(),
                'perSeedRoiMeanRgb':frames.mean((1,2),dtype='f8').tolist(),
                'reason':('Superseded guiding prototype; retain mean, world probes, single-frame JPG, source snapshots and per-seed statistics.'
                          if candidate else 'Rejected bandwidth prototypes; keep final statistics, first frame, world probes, source snapshots and quality JSON.')}
        if candidate:
            picture=out/(name+'-single.jpg');assert picture.is_file()
            record.update(retainedPicture=picture.name,pictureSha256=hashlib.sha256(picture.read_bytes()).hexdigest())
        target=out/(name+'-statistics.npz')
        assert not target.exists()
        payload={'mean':frames.mean(0),'worldSamples':world}
        if not candidate:payload.update(variance=frames.var(0),first=frames[0])
        np.savez_compressed(target,**payload)
        with np.load(target) as check:
            assert np.array_equal(check['mean'],frames.mean(0))
            if not candidate:assert np.array_equal(check['first'],frames[0])
        record.update(retained=target.name,retainedBytes=target.stat().st_size,
                      retainedSha256=hashlib.sha256(target.read_bytes()).hexdigest())
        records.append(record)
    # 所有替代文件写入且核验后才删除已明确列出的过程数组。
    manifest.write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for row in records:
        path=(out/row['source']).resolve()
        assert path.parent==out and hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        path.unlink()
    print('Reclaimed MiB',round(sum(r['originalBytes']-r['retainedBytes'] for r in records)/2**20,2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--candidate')
    a=p.parse_args();main(a.archive,a.candidate)
