"""Run the fixed-budget impact estimators, independent references and real Windows launchers in sequence."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

from run_fixed_budget_density import OUTPUT, ROOT, RUNTIME, save_json, sha256
from run_surface_replay import REFERENCE_BOX


MODES = ('density-filtered', 'held-out-hits', 'impact-pyramid', 'residual-pyramid', 'tent-pyramid')
DRIVER = ROOT/'tests/hrender/run_caustic_scanline.py'
HOLDOUT = ROOT/'tests/hrender/study_impact_holdout.py'


def run_study(directory, reference, box):
    directory.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    dep = ROOT/'build/sspm-quality/mitsuba-replay-deps'
    if dep.is_dir():
        env['PYTHONPATH'] = os.pathsep.join(filter(None,(str(dep),env.get('PYTHONPATH'))))
    env['PYTHONIOENCODING'] = 'utf-8'

    def run(*args):
        subprocess.run([str(x) for x in args], cwd=ROOT, env=env, check=True)

    def batch(label, phase, cases, modes=MODES, extra=()):
        print(label,flush=True)
        run(sys.executable,DRIVER,'--phase',phase,'--cases',*cases,'--modes',*modes,*extra,'--output',directory/label)

    shader = Path('HRender/Shaders/SSPM/ScreenImpactPyramid.slangh')
    if sha256(ROOT/'Source'/shader) != sha256(RUNTIME/'shaders'/shader):
        raise RuntimeError('Release is missing the current impact shader. Rebuild HRenderNew before running the study.')
    refs = ('--offline',reference,'--box-reference',box)
    save_json(directory/'inputs.json',dict(cornellReference=str(box),cornellReferenceSha256=sha256(box),
              planarReferenceRoot=str(reference),methods=MODES))
    batch('smoke','work',('curved',))
    for label,fixture in (('holdout','strip'),('saddle','saddle')):
        run(sys.executable,HOLDOUT,'--fixture',fixture,'--modes',*MODES,'--spp',16384,'--output',directory/label)

    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,utilization.gpu,memory.used,pstate,power.draw',
                                   '--format=csv,noheader'],text=True).strip()
    game_process = subprocess.check_output(['tasklist','/FI','IMAGENAME eq Carpenter*','/FO','CSV','/NH'],
                                           encoding='mbcs',errors='replace')
    save_json(directory/'environment.json',dict(capturedAt=datetime.now().astimezone().isoformat(),gpu=gpu,
              game='Silver Pines',gameProcess='Carpenter*',gameProcessRunning='"carpenter' in game_process.lower(),clocksLocked=False))

    batch('window-1','window-motion',('front','ring-mixed'),extra=('--frames',108))
    batch('final-quality','quality',('near','curved','lens','front','ring-mixed','tilt'),extra=refs)
    batch('confirm','quality',('curved','lens','near'),extra=('--seeds',58013,*refs))
    batch('window-2','window-motion',('front','ring-mixed'),modes=MODES[::-1],extra=('--frames',108))
    batch('gpu-final','gpu',('front','ring-mixed','curved','near'),extra=('--frames',76))
    batch('motion','motion',('near','lens'))
    batch('scale-work','work',('near',),extra=('--scales',1,4))
    batch('scale-gpu','gpu',('near',),extra=('--scales',1,4,'--frames',60))

    # Entire renderer controls use their own transport. Match the camera and emission budget.
    batch('engine-controls/quality','quality',('near','curved','lens'),modes=(MODES[0],'classic','o256'),extra=refs)
    for order,modes in enumerate((('classic','o256'),('o256','classic')),1):
        batch(f'engine-controls/window-{order}','window-motion',('front','ring-mixed'),modes=modes,extra=('--frames',108))

    if (OUTPUT/'SSPM-Paper-Scenes/SMS-2020-Fig18/slab_falcor9.xml').is_file() and (reference/'reference-sms-final/reference.json').is_file():
        run(sys.executable,HOLDOUT,'--fixture','public-slab','--modes','density-filtered','held-out-hits','tent-pyramid',
            '--reference-root',reference,'--output',directory/'public-slab')

    launcher = ROOT/'Start-HRender-SSPM-Paper.bat'
    for name,mode in (('paper-window',()),('candidate-window',('-Mode','ImpactDensity')),
                      ('residual-window',('-Mode','ResidualPyramid'))):
        run(os.environ.get('COMSPEC','cmd.exe'),'/d','/c',launcher,*mode,'-Frames',32,'-Report',directory/(name+'.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--reference-root',type=Path,default=OUTPUT/'SSPM-Fixed-Budget-S2-20261110')
    parser.add_argument('--box-reference',type=Path,default=REFERENCE_BOX)
    args = parser.parse_args()
    target = args.output.resolve()
    if target.exists() or not target.is_relative_to(OUTPUT) or not args.box_reference.is_file():
        parser.error('A fresh project output folder and the Cornell reference EXR are required')
    run_study(target,args.reference_root.resolve(),args.box_reference.resolve())
