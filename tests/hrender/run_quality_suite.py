"""Run named, bounded full-HD cases serially. Never overwrite a previous run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    cases=json.loads(a.manifest.read_text(encoding='utf-8'))
    results=[]
    for case in cases:
        command=[sys.executable,str(ROOT/'tests/hrender/run_quality_case.py'),'--output',str(a.output/case['name'])]
        for key in ['renderer','stage','frames','photons','seed','warmup','scene','capture-frames']:
            if key in case:command+=['--'+key,str(case[key])]
        for key in ['profile','no-capture','windowed']:
            if case.get(key):command+=['--'+key]
        if case.get('extra'):command+=['--extra',*case['extra']]
        print('START '+case['name'],flush=True)
        code=subprocess.call(command,cwd=ROOT,env={**os.environ,'PYTHONIOENCODING':'utf-8'})
        results.append({'name':case['name'],'exitCode':code,'command':command})
        (a.output/'suite-results.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
        if code:return code
    return 0


if __name__=='__main__':raise SystemExit(main())
