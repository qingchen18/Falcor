"""核对注册聚合前后图像/状态，然后精简被替代的过程捕获。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main(out,prune):
    out=out.resolve();assert out.is_relative_to(Path('E:/HRenderResults').resolve())
    target=out/'registration-equivalence.json'
    assert not target.exists()
    before=json.loads((out/'f2-source.json').read_text(encoding='utf-8'))
    after=json.loads((out/'f3-source.json').read_text(encoding='utf-8'))
    changed=[key for key in before['rendererSources'] if before['rendererSources'][key]!=after['rendererSources'][key]]
    assert changed==['Source/HRender/Shaders/SSPM/BoundaryTag.cs.slang']
    assert before['executableSha256']==after['executableSha256']
    result={'changedRendererSources':changed,'sameExecutable':True,'qualityMeans':{},'geometryViews':{},'pruned':[]}
    for pose in ['near','close']:
        for component in ['combined','global','caustic']:
            with np.load(out/f'f2-{pose}-{component}-statistics.npz') as d:a=d['mean'].astype('f8')
            with np.load(out/f'f3-{pose}-{component}-roi.npz') as d:b=d['singleFrames'].mean(0).astype('f8')
            relative=float(np.linalg.norm(b-a)/np.linalg.norm(a));assert relative<3e-6,(pose,component,relative)
            result['qualityMeans'][pose+'-'+component]=relative
    for pose in ['far','near','close','up','side','rotate','transition-a','transition-b','transition-c','mid']:
        previous=out/f'f2-{pose}-combined';current=out/f'f3-{pose}-combined'
        with np.load(previous/'probes.npz') as d:a=d['linearRgb'].astype('f8');status=d['status']
        with np.load(current/'probes.npz') as d:
            relative=float(np.linalg.norm(d['linearRgb']-a)/np.linalg.norm(a))
            same=bool(np.array_equal(status,d['status']))
        assert relative<3e-6 and same,(pose,relative,same)
        old=json.loads((previous/'analysis.json').read_text(encoding='utf-8'))
        new=json.loads((current/'analysis.json').read_text(encoding='utf-8'))
        fields=['requestedPatches','capacityOverflow','planeSlotCollisions','affectedTerminalPixels','validReceiverCells']
        assert all(old['boundary'][k]==new['boundary'][k] for k in fields),(pose,old['boundary'],new['boundary'])
        result['geometryViews'][pose]={'roiRelativeL2':relative,'identicalStatusMask':same,
            'matchingBoundaryFields':{k:new['boundary'][k] for k in fields}}
        if prune:
            for path in [previous/'probes.npz',previous/'final.jpg',previous/'crop.jpg']:
                path=path.resolve();assert path.parent==previous.resolve() and path.parent.parent==out
                result['pruned'].append({'file':str(path.relative_to(out)),'sha256':sha(path),'bytes':path.stat().st_size})
    result['scope']='Eight-seed linear mean fields and ten fixed single-frame views; original source snapshots, scalar results and quality single-frame JPGs remain. Registration aggregation only; no kernel, packet, BSDF or radiance-history change.'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for row in result['pruned']:
        p=(out/row['file']).resolve();assert p.parent.parent==out and sha(p)==row['sha256']
        p.unlink()
    print('Max mean relative L2',max(result['qualityMeans'].values()),'reclaimed MiB',round(sum(r['bytes'] for r in result['pruned'])/2**20,2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--prune',action='store_true')
    a=p.parse_args();main(a.archive,a.prune)
