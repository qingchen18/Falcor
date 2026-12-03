"""Run optical footprint interval experiments sequentially on one GPU."""

import argparse
from datetime import datetime
import math
import os
from pathlib import Path
import subprocess
import sys

from run_fixed_budget_density import OUTPUT, ROOT, RUNTIME, read_json, save_json, sha256
from run_surface_replay import REFERENCE_BOX


CONTROL = 'held-out-hits'
CANDIDATES = ('spans-horizontal','spans-xy','spans-diagonal','spans-chord32','spans-chord96')
DRIVER = ROOT/'tests/hrender/run_caustic_scanline.py'


def select(directory):
    batch = read_json(directory/'gpu/summary.json')
    cases = [batch['cases'][name+'-1-1337'] for name in ('near','front','ring-mixed')]
    # Choose with static GPU timestamps only, then test new frames, seeds and scenes.
    scores = {m:math.prod(c[m]['reconstructMs']['totalMs']['p50']/c[CONTROL]['reconstructMs']['totalMs']['p50']
                          for c in cases)**(1/len(cases)) for m in CANDIDATES}
    return min(scores,key=scores.get),scores


def environment():
    query = 'name,driver_version,utilization.gpu,memory.used,pstate,power.draw'
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu='+query,'--format=csv,noheader'],text=True).strip()
    processes = subprocess.check_output(['tasklist','/FI','IMAGENAME eq Carpenter*','/FO','CSV','/NH'],
                                        encoding='mbcs',errors='replace')
    return dict(capturedAt=datetime.now().astimezone().isoformat(),gpu=gpu,
                silverPinesRunning='"carpenter' in processes.lower(),clocksLocked=False)


def study(args):
    out = args.output.resolve()
    ref = args.reference_root.resolve()
    box = args.box_reference.resolve()
    if not out.is_relative_to(OUTPUT) or out == OUTPUT:
        raise ValueError('Choose an experiment directory in project output')
    out.mkdir(parents=True,exist_ok=True)
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    dep = ROOT/'build/sspm-quality/mitsuba-replay-deps'
    if dep.is_dir():
        env['PYTHONPATH'] = os.pathsep.join(filter(None,(str(dep),env.get('PYTHONPATH'))))
    def run(*cmd):
        subprocess.run(list(map(str,cmd)),cwd=ROOT,env=env,check=True)
    def batch(label,phase,cases,modes,extra=()):
        run(sys.executable,'-B',DRIVER,'--phase',phase,'--cases',*cases,'--modes',*modes,*extra,'--output',out/label)

    shader = Path('HRender/Shaders/SSPM/ScreenOpticalSpans.slangh')
    if sha256(ROOT/'Source'/shader) != sha256(RUNTIME/'shaders'/shader):
        raise ValueError('Rebuild the current Release shader before using this driver')
    if args.step in ('all','pilot'):
        batch('gpu','gpu',('near','front','ring-mixed'),(CONTROL,*CANDIDATES),('--frames',58))
    if args.step == 'pilot':
        return
    candidate,scores = select(out)
    modes = (CONTROL,candidate)
    refs = ('--offline',ref,'--box-reference',box)
    if args.step in ('all','public'):
        run(sys.executable,'-B',ROOT/'tests/hrender/study_impact_holdout.py','--fixture','public-slab',
            '--modes',*modes,'--reference-root',ref,'--output',out/'public-mesh-budget')
    if args.step in ('all','image'):
        batch('quality','quality',('near','near-rgb','tilt','curved','lens','front','ring-mixed'),modes,refs)
        batch('directions','quality',('tilt','near-rgb'),(CONTROL,*CANDIDATES),refs)
        batch('large-footprints','quality',('near',),modes,('--scales',4))
        batch('confirm','quality',('curved','near','lens'),modes,('--seeds',58013,*refs))
        batch('motion','motion',('near','lens'),modes)
        run(sys.executable,'-B',ROOT/'tests/hrender/study_impact_holdout.py','--fixture','saddle',
            '--modes',*modes,'--spp',16384,'--output',out/'saddle')
    if args.step in ('all','time'):
        save_json(out/'test-inputs.json',dict(selected=candidate,pilotScores=scores,boxReference=str(box),
                  boxReferenceSha256=sha256(box),referenceRoot=str(ref),environmentBefore=environment()))
        batch('window-1','window-motion',('front','ring-mixed'),modes,('--frames',108))
        batch('scale-work','work',('near',),modes,('--scales',1,2,4))
        batch('scale-gpu','gpu',('near',),modes,('--scales',1,2,4,'--frames',74))
        batch('window-2','window-motion',('front','ring-mixed'),modes[::-1],('--frames',108))
        save_json(out/'environment-after.json',environment())
    if args.step in ('all','release'):
        save_json(out/'release-environment.json',environment())
        batch('release-window-1','window-motion',('front','ring-mixed'),modes,('--frames',108))
        run(os.environ['COMSPEC'],'/d','/c',ROOT/'Start-HRender-SSPM-Paper.bat','-Mode','OpticalSpans',
            '-Frames',32,'-Report',out/'launcher.json')
        batch('release-window-2','window-motion',('front','ring-mixed'),modes[::-1],('--frames',108))
        save_json(out/'release-environment-after.json',environment())
    if args.step in ('all','audits'):
        run(sys.executable,'-B',ROOT/'tests/hrender/check_optical_span_edges.py','--root',out)
        run(sys.executable,'-B',ROOT/'tests/hrender/study_public_span_variance.py','--root',out,'--reference-root',ref)
    if args.step in ('all','controls'):
        # The engine baselines trace their own paths. Match the film, light budget and motion.
        comparisons = ('classic','o256','tent-pyramid')
        batch('controls-quality','quality',('near','lens','curved'),(candidate,*comparisons),refs)
        for i,order in enumerate((comparisons,comparisons[::-1]),1):
            batch(f'controls-window-{i}','window-motion',('front','ring-mixed'),order,('--frames',108))
    if args.step in ('all','slab-launcher'):
        run(os.environ['COMSPEC'],'/d','/c',ROOT/'Start-HRender-SSPM-Paper.bat','-Mode','OpticalSpans',
            '-Scene','SMS','-Frames',32,'-Report',out/'launcher-sms.json')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--step',choices=('all','pilot','public','image','time','release','audits','controls','slab-launcher'),default='all')
    parser.add_argument('--reference-root',type=Path,default=OUTPUT/'SSPM-Fixed-Budget-S2-20261110')
    parser.add_argument('--box-reference',type=Path,default=REFERENCE_BOX)
    study(parser.parse_args())
