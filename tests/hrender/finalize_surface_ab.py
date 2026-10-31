"""Audit frozen runs and save compact source provenance before image pruning."""
import ast
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = Path('E:/HRenderResults/SSPM-AB-20261029')
RUNTIME = ROOT/'build/windows-vs2022/bin/Release'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def save(p, value):
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True,encoding='utf-8').strip()


def main():
    assert not (OUT/'after.json').exists(), 'Refuse to overwrite final provenance.'
    source={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'Source/HRender').rglob('*') if p.is_file()}
    exe=sha(RUNTIME/'HRenderNew.exe')
    for phase in ['b-final','b-final-performance','b-extras']:
        p=load(OUT/(phase+'-provenance.json'))
        assert p['executableSha256']==exe and p['sourceHashes']==source, phase
    deployed={}
    for path, digest in source.items():
        f=Path(path)
        if f.suffix not in ['.slang','.slangh']:continue
        binary=RUNTIME/'shaders/HRender'/f.relative_to('Source/HRender')
        assert binary.is_file() and sha(binary)==digest, binary
        deployed[path]=digest
    before=load(OUT/'before.json')
    for item in before['files']:
        b=(ROOT/item['path']).read_bytes()
        assert b.startswith(b'\xef\xbb\xbf')==item['bom'], item['path']
        if item['lf'] and item['lf']==item['crlf']:
            assert b.count(b'\n')==b.count(b'\r\n'), item['path']
    assert git('branch','--show-current')=='main'
    assert git('rev-parse','HEAD')==before['head']
    assert git('rev-parse','stash@{0}')=='573ab610b19b1aad2974793ffd1406654bbfea43'
    subprocess.run(['git','diff','--check'],cwd=ROOT,check=True)
    files=[ROOT/p for p in source]
    additional=['历史启动入口/01-S2-初始对照.bat','tools/start-hrender.bat','tools/run-sspm-game.ps1','README-HRenderNew.md',
        'docs/optimization/SSPM-Next-Optimization-Plan.md','docs/optimization/SSPM-AB-Implementation-Review.md',
        'tests/hrender/run_surface_ab.py','tests/hrender/analyze_surface_ab.py','tests/hrender/prune_surface_ab.ps1',
        'tests/hrender/finalize_surface_ab.py','tools/quality/create_surface_ab_review.py',
        'tests/hrender/fixtures/SurfaceArrivalFlat.pyscene','tests/hrender/fixtures/SurfaceArrivalBent.pyscene']
    files += [ROOT/p for p in additional]
    for f in files:
        if f.suffix=='.py': ast.parse(f.read_text(encoding='utf-8'),filename=str(f))
        if f.suffix in ['.cpp','.h','.slang','.slangh','.py','.ps1','.md']:
            assert all(line.rstrip()==line for line in f.read_text(encoding='utf-8-sig').splitlines()), f
    doc=(ROOT/'docs/optimization/SSPM-AB-Implementation-Review.md').read_text(encoding='utf-8')
    links=[]
    for path,line in re.findall(r'\]\((D:/Thesis/HRenderNew/[^)]+):(\d+)\)',doc):
        lines=Path(path).read_text(encoding='utf-8').splitlines()
        assert 0<int(line)<=len(lines)
        links.append({'path':path,'line':int(line),'lineCount':len(lines),'text':lines[int(line)-1]})
    with zipfile.ZipFile(OUT/'source-before.zip') as z:
        assert z.testzip() is None
        for item in before['files']:
            assert hashlib.sha256(z.read(item['path'])).hexdigest()==item['sha256']
        delta=[]
        old_names=set(z.namelist())
        for f in sorted(set(files)):
            name=f.relative_to(ROOT).as_posix()
            old=z.read(name).decode('utf-8').replace('\r\n','\n') if name in old_names else ''
            new=f.read_text(encoding='utf-8').replace('\r\n','\n')
            delta.extend(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),
                fromfile='before/'+name,tofile='after/'+name))
    (OUT/'SSPM-AB.patch').write_text(''.join(delta),encoding='utf-8',newline='\n')
    with zipfile.ZipFile(OUT/'source-after.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(set(files)):z.write(f,f.relative_to(ROOT).as_posix())
    shutil.copy2(RUNTIME/'HRenderNew.exe',OUT/'HRenderNew-final.exe')
    m=load(OUT/'metrics.json')
    a=m['a-smoke']; b=m['b-final']; extra=m['b-extras']; perf=m['b-final-performance']
    control=perf['surface0-stats1']; candidate=perf['surface4-stats1']
    expected_no_nrds=[]
    for p in OUT.glob('*/result.json'):
        if not p.parent.name.startswith(('a-smoke-','a-performance-','a-unprofiled-','b-final-','b-extras-')):continue
        r=load(p)
        assert r['success'] and not r['denoise'] and not r['vrEnabled'], p
        if r['renderer']=='sspm-game':
            assert not r['photonNoiseReduction']['radianceHistory']
            assert not r['photonNoiseReduction']['imageDenoising']
            expected_no_nrds.append(p.parent.name)
    coverage=[b['cases']['water']['surface']]+[v['surface'] for v in extra['coverage'].values()]
    gates={'aImageParity':max(v['relativeL2'] for v in a.values() if isinstance(v,dict) and 'relativeL2' in v)<2e-6,
        'thinBacklight':b['cases']['thin']['maxRGB']<1e-6,
        'independentArrival':b['proofs']['arrivalNormalInvariance']['relativeL2']<2e-6 and b['cases']['arrival-bent']['sspm']['recoveredArrivals']>0,
        'newZeroPixels':b['proofs']['newZeroPixelsWhereReferenceLit']['count']==0 and all(v['newZerosWhereControlLit']==0 for v in extra['coverage'].values()),
        'noMissingReceiverInTestedViews':all(v['projectionStatus']['missingSurface']==0 for v in coverage),
        'noSparseOverflowInTestedViews':all(v['sparseOverflow']==0 for v in coverage),
        'dynamicColdParity':all(v['relativeL2']<2e-6 for v in extra['dynamic'].values()),
        'gpuP50Budget':candidate['p50GpuMs']<=1.05*control['p50GpuMs'],
        'gpuP95Budget':candidate['p95GpuMs']<=1.10*control['p95GpuMs'],
        'windowP50Budget':extra['windowed']['4']['p50Ms']<=12,
        'windowP95Budget':extra['windowed']['4']['p95Ms']<=13.5}
    assert all(v for k,v in gates.items() if 'Budget' not in k), gates
    assert "[string]$Receivers = 'Legacy'" in (ROOT/'tools/run-sspm-game.ps1').read_text(encoding='utf-8')
    save(OUT/'verification.json',{'gates':gates,'defaultReceivers':'Legacy','candidateAcceptedAsDefault':False,
        'gpuP50IncreasePercent':100*(candidate['p50GpuMs']/control['p50GpuMs']-1),
        'sourceMatchesAllFinalPhases':True,'deployedShaderCount':len(deployed),'BOMAndEOLPreserved':True,
        'sourceLinks':links,'noNRDNoVRGameCases':expected_no_nrds,'pdfPages':4,'pdfVisuallyChecked':True,
        'limitations':['Not a full dynamic acceptance; only final-frame coverage readback.',
            'Near camera retains 11 previously existing outside-projection terminal points.',
            'Different coplanar instances still truncate the kernel.',
            'About 111.6 MiB additional payload is allocated even in Legacy mode.']})
    save(OUT/'after.json',{'head':before['head'],'branch':'main','stash':git('rev-parse','stash@{0}'),
        'executableSha256':exe,'files':{f.relative_to(ROOT).as_posix():sha(f) for f in sorted(set(files))},
        'sourceHashes':source,'deployedShaderHashes':deployed,'patchLineEndings':'LF for review',
        'mainSceneHashes':{p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'data/HRender/scenes/water-caustic').rglob('*') if p.is_file()},
        'sourceBeforeSha256':sha(OUT/'source-before.zip'),'sourceAfterSha256':sha(OUT/'source-after.zip'),
        'pdfSha256':sha(OUT/'final/SSPM-AB-Review.pdf'),'protectedPriorEvidence':'E:/HRenderResults/SSPM-Noise-20261029'})
    print(json.dumps({'gates':gates,'shaderCount':len(deployed),'executableSha256':exe},indent=2))


if __name__=='__main__':main()
