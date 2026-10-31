"""无需GPU复核阶段数据、几何覆盖与可复现身份；不代替实时性能验收。"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def load(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(out,check_source=False):
    summary=load(out/'summary.json')
    assert summary['resolution']==[1920,1080] and summary['photons']==2600000 and summary['maxPhotonBounces']==10
    assert not any(summary[key] for key in ['nrd','vr','imageDenoising','radianceHistory','defaultReplaced'])
    assert summary['performance']['formalMeasurementsValid'] is True
    assert summary['performance']['invalidProbe']['performanceAccepted'] is False
    for name in ['c2','v1','g0']:
        assert len(summary['performance']['gpu'][name]['runs'])==3
        assert summary['performance']['window'][name]['samples']>=900
    for pose,view in summary['views'].items():
        a=view['after'];assert a['missingReceiver']==0,(pose,a['missingReceiver'])
        assert a['unrepresentedTerminals']==0,(pose,a['unrepresentedTerminals'])
        assert a['boundary']['capacityOverflow']==a['boundary']['planeSlotCollisions']==0
        assert a['boundary']['requestedPatches']<=a['boundary']['capacityPatches']
        assert a['vbuffer']['rejectedSamples']==a['vbuffer']['nonfinite']==0
        if pose in ['side','rotate']:assert a['validZeroRgb']==0
    assert summary['mainParity']['relativeL2']<3e-6 and summary['mainParity']['newZeroRgb']==0
    contracts=summary['responseContracts']
    assert contracts['lightResponse']['relativeL2ToHalfIntensity']<3e-6
    assert contracts['lightResponse']['generatedFrames']==2
    assert contracts['waterWarmColdRelativeL2']<3e-6 and contracts['waterChangeMagnitude']>.001
    assert contracts['backlitMaxAbs']==0 and contracts['lifecycle']['success']
    tir=summary['transportContracts']['QualityCameraTIR']
    assert tir['centerMaxAbs']==0 and tir['vbuffer']['reflectionEvents']>0
    assert summary['sequenceTemporalRms']['2']<summary['sequenceTemporalRms']['0']*.5
    for label in ['q10','q6','q8','g0']:
        quality=load(out/(label+'-quality.json'))
        assert quality['seedCount']==8 and len(quality['components'])==3
        for row in quality['components'].values():assert len(row['perSeed'])==8
    # 通过/失败保持为原始事实；不要求某候选一定放行，更不把尚未测量的性能改成通过。
    assert summary['kernelQualityOnlyPassed']==bool(
        summary['kernel']['global']['wallVarianceReduction']>=.05 and
        abs(summary['kernel']['global']['roomMeanChange'])<=.02 and
        summary['kernel']['combined']['roomRmse']['relativeRmseChange']<=.02 and
        summary['kernel']['caustic']['roomRmse']['relativeRmseChange']<=.02)
    manifest=load(out/'data-manifest.json')
    for row in manifest['files']:
        path=(out/row['path']).resolve();assert path.is_relative_to(out.resolve())
        assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256'],path
    if check_source:
        source=load(out/'source-after.json')
        for relative,digest in source['rendererSources'].items():assert sha(ROOT/relative)==digest,relative
        assert sha(ROOT/'build/windows-vs2022/bin/Release/HRenderNew.exe')==source['executableSha256']
    size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    assert size<=250*2**20,size
    print(json.dumps({'verified':True,'sourceChecked':check_source,'manifestFiles':len(manifest['files']),
        'archiveMiB':size/2**20,'performanceTargetsMet':summary['performance']['targetsMet'],
        'scope':'Saved evidence/source verification; measured target failures are retained.'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--check-source',action='store_true')
    a=p.parse_args();verify(a.output.resolve(),a.check_source)
