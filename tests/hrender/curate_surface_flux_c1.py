"""发布 C1 的最终图片和可复核标量数据；构建产物与 HDR 留在外部有界档案。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

from run_surface_flux_c1 import ROOT, RUNTIME, save, sha, storage


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def curate(out):
    summary=load(out/'summary.json');calibration=load(out/'calibration.json')
    destination=ROOT/'docs/delivery/sspm-surface-flux-c1'
    assert not destination.exists()
    source={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'Source/HRender').rglob('*') if p.is_file()}
    phases=['smoke','calibration','performance','water','window','lifecycle']
    executable=sha(RUNTIME/'HRenderNew.exe')
    for phase in phases:
        provenance=load(out/('provenance-'+phase+'.json'))
        assert provenance['sourceHashes']==source and provenance['executableSha256']==executable,phase
    old=load(out/'before.json')
    changed=[name for name,value in source.items() if value!=old['files'][name]['sha256']]
    expected={'Source/HRender/App/HRenderApp.cpp','Source/HRender/App/HRenderApp.h',
              'Source/HRender/Passes/SSPM.cpp','Source/HRender/Passes/SSPM.h',
              *['Source/HRender/Shaders/SSPM/'+name for name in ['Generate.rt.slang','ResolveFlux.cs.slang','SplitSplat.cs.slang','PostProcess.cs.slang']]}
    assert set(changed)==expected
    deployed=[]
    for path in (ROOT/'Source/HRender/Shaders').rglob('*'):
        if path.suffix not in ['.slang','.slangh']:continue
        target=RUNTIME/'shaders/HRender'/path.relative_to(ROOT/'Source/HRender')
        assert target.is_file() and sha(path)==sha(target),target
        deployed.append(target.relative_to(RUNTIME).as_posix())
    after={'baseCommit':old['head'],'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
           'rendererSources':source,'changedRendererFiles':changed,'preservedRendererFiles':len(source)-len(changed),
           'executableSha256':executable,'deployedShaders':deployed,
           'scope':'Release build verified; all six measurement phases use these exact renderer source and executable hashes. Working tree not committed.'}
    save(out/'source-after.json',after)
    with zipfile.ZipFile(out/'source-after.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name in source:archive.write(ROOT/name,name)
    shutil.copy2(RUNTIME/'HRenderNew.exe',out/'HRenderNew-after.exe')
    # 所有删除目标均在本阶段已解析的绝对目录中；日志压缩后逐项校验再清理。
    removed=[]
    logs=list(out.rglob('console.log'))+[out/'launcher-console.log']
    with zipfile.ZipFile(out/'console-logs.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in logs:
            assert path.resolve().is_relative_to(out)
            archive.write(path,path.relative_to(out).as_posix())
    with zipfile.ZipFile(out/'console-logs.zip') as archive:
        for path in logs:
            relative=path.relative_to(out).as_posix();digest=sha(path)
            assert hashlib.sha256(archive.read(relative)).hexdigest()==digest
            removed.append({'path':relative,'bytes':path.stat().st_size,'sha256':digest,'action':'lossless console-logs.zip'})
            path.unlink()
    rolling=out/'rolling'
    assert rolling.resolve().parent==out and rolling.name=='rolling'
    for path in rolling.rglob('*'):
        if path.is_file():removed.append({'path':path.relative_to(out).as_posix(),'bytes':path.stat().st_size,'sha256':sha(path),'action':'remove temporary capture after final retention'})
    shutil.rmtree(rolling)
    save(out/'retention.json',{'removedOrCompressed':removed,'finalRawHDR':'before-plane, surface-smoke-plane, before-water and three selected water outputs',
          'scope':'Only final single-frame HDR, pictures, command/data records and source/executable snapshots retained.'})
    destination.mkdir(parents=True)
    (destination/'images').mkdir();(destination/'performance').mkdir()
    for name in ['summary.json','calibration.json','control-parity.json','water.json','water-display.json','source-after.json','retention.json','launcher-test.json']:
        shutil.copy2(out/name,destination/name)
    lifecycle=load(out/'surface-lifecycle/result.json')
    assert lifecycle['success'] and (lifecycle['width'],lifecycle['height'])==(317,191)
    save(destination/'lifecycle.json',{'success':True,'frames':lifecycle['renderedFrames'] if 'renderedFrames' in lifecycle else 6,
          'resolution':[317,191],'surfaceFlux':lifecycle['photonNoiseReduction']['surfaceFlux'],
          'scope':'Six-frame resize/refresh/scene lifecycle; not a quality or performance benchmark.'})
    for name in ['Plane-Comparison.png','Distance-Brightness.png','Water-Comparison.png']:
        shutil.copy2(out/'final'/name,destination/'images'/name)
    runs=[]
    with (destination/'performance/gpu-frames.jsonl').open('w',encoding='utf-8') as stream:
        for path in sorted(out.glob('perf-r*-*/result.json')):
            report=load(path);name=path.parent.name
            runs.append({'run':name,'command':load(path.parent/'command.json'),'sourceReportSha256':sha(path)})
            stages={row['frame']:row for row in report['performance']['sspmStages']}
            for frame in report['performance']['timingFrames']:
                stream.write(json.dumps({'run':name,**frame,'sspmStages':stages.get(frame['frame'])},separators=(',',':'))+'\n')
    with (destination/'performance/window-frames.jsonl').open('w',encoding='utf-8') as stream:
        for variant in ['control','surface']:
            directory=out/('window-'+variant);report=load(directory/'result.json')
            runs.append({'run':directory.name,'command':load(directory/'command.json'),'sourceReportSha256':sha(directory/'result.json')})
            for frame in report['performance']['appFrameIntervals']:
                stream.write(json.dumps({'variant':variant,**frame},separators=(',',':'))+'\n')
    save(destination/'performance/runs.json',runs)
    (destination/'README.md').write_text('# SSPM C1 面积与能量标定资料\n\n'
        '固定 1920×1080、逐帧新光子、论文 BSDF，无 VR、NRD、图像降噪或光照历史。\n\n'
        'calibration.json 保存十二场景的八种子区域均值、解析值、置信区间和独立角点面积校验。'
        'summary.json 保存门槛与配对计时；performance/ 保留原始逐帧数据。图片均为实际单帧或明确标注的解析参考。\n\n'
        'Source hash 与程序版本见 source-after.json；重要 HDR 和程序快照位于 '
        '`E:/HRenderResults/SSPM-SurfaceFlux-C1-20261030`，不纳入 Git。\n\n'
        '运行 `python tests/hrender/verify_surface_flux_c1.py --delivery docs/delivery/sspm-surface-flux-c1` '
        '可无 GPU 复核已存数据，不替代 HDR 重新采集。\n',encoding='utf-8')
    records=[]
    for path in sorted(destination.rglob('*')):
        if not path.is_file():continue
        binary=path.suffix=='.png'
        content=path.read_bytes() if binary else path.read_text(encoding='utf-8').replace('\r\n','\n').encode('utf-8')
        records.append({'path':path.relative_to(destination).as_posix(),'method':'binary' if binary else 'utf8-lf',
                        'sha256':hashlib.sha256(content).hexdigest(),'bytes':path.stat().st_size})
    save(destination/'data-manifest.json',{'files':records})
    print('Curated',destination,'| external archive',round(storage(out)/2**20,2),'MiB',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    curate(parser.parse_args().output.resolve())
