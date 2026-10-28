"""Freeze a runnable quality candidate and its source before another revision."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
from freeze_v6 import digest


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--label',required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[2];out=a.output.resolve()
    assert not out.exists()
    runtime=root/'build/windows-vs2022/bin/Release'
    shutil.copytree(runtime,out/'runtime',ignore=shutil.ignore_patterns('*.pdb','__pycache__'))
    files=[]
    for relative in ['Source/HRender','data/HRender','tests/hrender','tools/quality']:
        shutil.copytree(root/relative,out/'source'/relative,ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['runtime','source']:
        for path in sorted((out/name).rglob('*')):
            if not path.is_file():continue
            original=runtime/path.relative_to(out/name) if name=='runtime' else root/path.relative_to(out/name)
            actual=digest(path);assert actual==digest(original)
            files.append({'path':path.relative_to(out).as_posix(),'bytes':path.stat().st_size,'sha256':actual})
    manifest={'label':a.label,'recordedUtc':datetime.now(timezone.utc).isoformat(),
        'baseCommit':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        'preQualityEnginePatch':str(root/'build/sspm-quality/v6-frozen-20261023/tracked-diff.patch'),
        'executableSha256':digest(runtime/'HRenderNew.exe'),'fileCount':len(files),'files':files}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k!='files'}))


if __name__=='__main__':main()
