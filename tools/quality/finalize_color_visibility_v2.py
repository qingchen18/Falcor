"""最终源码/证据一致性核验，只清理本阶段已审阅的9张PDF过程PNG。"""
import argparse
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT/'tests/hrender'))
from run_view_stability_v1 import identity
from run_surface_flux_c1 import save,sha,storage


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def validate_report(folder,frames,photons):
    r=load(folder/'result.json');cmd=load(folder/'command.json')
    assert r['success'] and [r['width'],r['height']]==[1920,1080]
    assert r['photonCount']==photons and r['photonMaxBounces']==10
    assert r['sspm']['generatedFrames']==frames
    assert not r['denoise'] and not r['vrEnabled'] and not r['cutawayCamera']
    assert not r['photonNoiseReduction']['radianceHistory'] and not r['photonNoiseReduction']['imageDenoising']
    assert not r['referenceFilmMean']['enabled'] and r['gameScatter']['mode']==0
    assert '--capture-dir' not in cmd


def main(out):
    expected=Path('E:/HRenderResults/SSPM-Color-Visibility-V2-20261031').resolve()
    assert out==expected
    current=identity();assert current==load(out/'source-after.json')
    assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='main'
    before=load(out/'before.json');assert current['head']==before['head']
    changed=[name for name,value in before['rendererSources'].items() if current['rendererSources'][name]!=value]
    allowed=['Source/HRender/App/HRenderApp.cpp','Source/HRender/Passes/SSPM.cpp','Source/HRender/Passes/SSPM.h',
             'Source/HRender/Shaders/SSPM/BoundaryDensity.cs.slang','Source/HRender/Shaders/SSPM/Generate.rt.slang']
    assert set(changed)==set(allowed),changed
    assert set(current['rendererSources'])==set(before['rendererSources'])
    scene_paths=subprocess.check_output(['git','ls-files','--','data/HRender/scenes/water-caustic'],cwd=ROOT,text=True).splitlines()
    assert len(scene_paths)>=5
    subprocess.run(['git','diff','--quiet','HEAD','--','data/HRender/scenes/water-caustic'],cwd=ROOT,check=True)
    save(out/'scene-hashes.json',{name:sha(ROOT/name) for name in scene_paths})
    formats=load(out/'source-format.json')
    for name in current['rendererSources']:
        p=ROOT/name;data=p.read_bytes();fmt=formats[name]
        assert data.startswith(b'\xef\xbb\xbf')==fmt['bom'],name
        if fmt['lf']==fmt['crlf'] and fmt['lf']:
            assert data.count(b'\n')==data.count(b'\r\n'),name
        elif fmt['lf'] and not fmt['crlf']:
            assert not data.count(b'\r\n'),name
        if '/Shaders/' in name:
            deployed=ROOT/'build/windows-vs2022/bin/Release/shaders'/Path(name).relative_to('Source')
            assert sha(deployed)==sha(p),(name,str(deployed))
    cases=0
    for pose in ['main','up','rotate']:
        names=['v1','detail','quality']+(['budget'] if pose=='main' else [])
        for variant in names:
            for repeat in range(3):
                validate_report(out/f'formal-r{repeat}-{variant}-{pose}-gpu',192,2200000 if variant=='budget' else 2600000)
                cases+=1
        for variant in ['v1','quality']:
            validate_report(out/f'formal-{variant}-{pose}-window',960,2600000);cases+=1
    s=load(out/'summary.json')
    for pose in ['side','up','rotate']:
        d=s['views'][pose]['after'];assert d['unrepresentedTerminals']==0
        assert d['boundary']['capacityOverflow']==d['boundary']['planeSlotCollisions']==0
    assert s['quality']['caustic']['roiExactlyEqual']
    assert s['contracts']['lightHalfRelativeL2']<3e-6 and s['contracts']['waterWarmColdRelativeL2']<3e-6
    assert s['contracts']['backlitMaxAbs']==0 and s['contracts']['lifecycleSize']==[317,191]
    video=load(out/'video-final/validation.json')
    assert video['passed'] and video['encodedFrames']==240 and abs(video['seconds']-8)<.05
    assert [video['width'],video['height']]==[1920,1080] and video['rawFrameDiskBytes']==0
    assert not any(video[x] for x in ['radianceHistory','imageDenoising','nrd','vr'])
    assert sha(out/'video-final/dolly-8s.mp4')==video['videoSha256']
    qa=load(out/'pdf-qa.json');assert qa['pages']==9 and qa['embeddedImages']==15
    qa['visualInspection']='All nine Poppler-rendered pages inspected: text/images/tables legible, no clipped or overlapping content.'
    temporary=(ROOT/'tmp/pdfs/color-v2').resolve()
    assert temporary.is_relative_to(ROOT.resolve()) and temporary==Path('D:/Thesis/HRenderNew/tmp/pdfs/color-v2').resolve()
    pages=[temporary/f'page-{i}.png' for i in range(1,10)]
    removed=[]
    for p in pages:
        assert p.resolve().parent==temporary and p.is_file()
        removed.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
    qa['removedProcessPngs']=removed;save(out/'pdf-qa.json',qa)
    for p in pages:p.unlink()
    result={'verified':True,'branch':'main','head':current['head'],'rendererSourceChangesThisStage':changed,
            'formalCasesChecked':cases,'frameBudgetTargetsAllMet':all(w['quality']['p95']<=16.667 for w in s['window'].values()),
            'oldV6AndLegacySamplingSourcesUnchanged':True,'sceneAssetsMatchHEAD':True,
            'sourceAndDeployedShadersMatch':True,'pdfPagesVisuallyReviewed':9,'processPdfPngsRemoved':9,
            'pdfSha256':sha(ROOT/'output/pdf/SSPM-ViewQuality-V2-Mobile.pdf'),
            'archiveMiBBeforeManifest':storage(out)/2**20,'videoRealRenderedFrames':video['realRenderedFrames']}
    save(out/'verification.json',result)
    files=[]
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.name not in ['data-manifest.json','work-status.md']:
            files.append({'path':p.relative_to(out).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
    save(out/'data-manifest.json',{'scope':'V2 immutable evidence; operational work-status excluded','files':files})
    for row in files:
        p=(out/row['path']).resolve();assert p.is_relative_to(out) and p.stat().st_size==row['bytes'] and sha(p)==row['sha256']
    storage(out);print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    main(p.parse_args().archive.resolve())
