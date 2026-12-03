"""Verify the single-frame receiver estimator in Release, sequentially on one GPU."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from run_caustic_scanline import MODES, check_camera
from run_fixed_budget_density import OUTPUT, ROOT, RUNTIME, read_json, save_json, sha256
from run_surface_replay import REFERENCE_BOX
from validate_optical_spans import CONTROL, environment


def study(args):
    root = args.output.resolve()
    if not root.is_relative_to(OUTPUT) or root == OUTPUT:
        raise ValueError('Choose a project output subdirectory')
    root.mkdir(parents=True, exist_ok=True)
    for shader in ('ScreenReceiverField.slangh','ScreenFootprintBands.slangh','Generate.rt.slang','SplitSplat.cs.slang'):
        if sha256(ROOT/'Source/HRender/Shaders/SSPM'/shader) != sha256(RUNTIME/'shaders/HRender/Shaders/SSPM'/shader):
            raise ValueError(f'Stale Release shader: {shader}')
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONPATH'] = os.pathsep.join(filter(None,(str(ROOT/'build/sspm-quality/mitsuba-replay-deps'),env.get('PYTHONPATH'))))
    modes = (CONTROL,args.candidate)
    transport = ('--work-mode',args.work_mode,'--split-depth',args.split_depth,'--roulette',args.roulette)

    def run(script, *flags):
        subprocess.run([sys.executable,'-B',str(ROOT/'tests/hrender'/script),*map(str,flags)],cwd=ROOT,env=env,check=True)

    def batch(label, phase, cases, methods=modes, extra=(), work=None, depth=None, roulette=None):
        run('run_caustic_scanline.py','--phase',phase,'--cases',*cases,'--modes',*methods,
            '--work-mode',args.work_mode if work is None else work,
            '--split-depth',args.split_depth if depth is None else depth,
            '--roulette',args.roulette if roulette is None else roulette,'--output',root/label,*extra)

    if args.step in ('all','pilot'):
        batch('pilot','gpu',('front','ring-mixed','near'),
              (CONTROL,'receiver-field4','receiver-field8','receiver-field8-light'),('--frames',46))
        batch('pilot-motion','motion',('near','lens'),(CONTROL,'receiver-field4','receiver-field8-light'))
        batch('stage-work','work',('front',),(CONTROL,'receiver-field-projected','optical-cached-hits'))

    if args.step == 'transport':
        for work in args.work_modes:
            batch(f'transport-{work}','gpu',('front','ring-mixed'),(args.candidate,'optical-cached-hits'),('--frames',52),work)

    if args.step == 'scheduling':
        for work,depth,roulette in ((56,6,3),(56,3,3),(56,1,3),(52,6,3),(56,6,2),(56,6,1)):
            batch(f'schedule-{work}-{depth}-{roulette}','window-motion',('front','ring-mixed'),(args.candidate,),
                  ('--frames',76),work,depth,roulette)

    if args.step in ('all','verify','quality'):
        refs = ('--offline',args.reference_root,'--box-reference',args.box_reference)
        batch('quality','quality',('front','ring-mixed','near','lens','curved','tilt'),extra=refs)
        batch('second-seed','quality',('near','lens'),extra=('--seeds',58013,*refs))
        run('check_optical_span_edges.py','--root',root,'--candidate',args.candidate,*transport)
        run('study_impact_holdout.py','--fixture','public-slab','--modes',*modes,
            '--reference-root',args.reference_root,'--output',root/'public-slab',*transport)
    if args.step in ('all','verify','motion'):
        batch('motion','motion',('near','lens'))
    if args.step in ('all','verify','ring'):
        reuse = ('--reuse-reference', args.ring_reference) if args.ring_reference else ()
        run('study_receiver_field_ring.py','--modes',*modes,'--output',root/'ring-reference','--spp',args.ring_spp,*transport,*reuse)
    if args.step in ('all','verify','release'):
        save_json(root/'release-environment.json',environment())
        for i, order in enumerate((modes,modes[::-1]),1):
            batch(f'release-window-{i}','window-motion',('front','ring-mixed'),order,('--frames',108))
        batch('release-gpu','gpu',('front','ring-mixed','near'),extra=('--frames',58))
        for name,scene in [('front','Waterbox'),('ring-mixed','RingMixed')]:
            report = root/f'launcher-{name}.json'
            preset = ['-Mode','DenseField'] if args.candidate=='receiver-field8' else []
            subprocess.run([os.environ['COMSPEC'],'/d','/c',str(ROOT/'Start-HRender-SSPM-Paper.bat'),*preset,'-Scene',scene,
                            '-Frames','40','-Report',str(report)],cwd=ROOT,check=True)
            r = read_json(report)
            game = r['gameS2']
            if (not r['success'] or r['snapshot'] or r['width']!=1920 or r['height']!=1080 or r['denoise']
                    or r['sspmNearGuiding']['actualTotalRays']!=2_600_000 or r['photonMaxBounces']!=24
                    or game['causticScanline']!=MODES[args.candidate] or game['photonWorkMode']!=args.work_mode or not game['freshPhotonsEveryFrame']
                    or game['photonSplitDepth']!=args.split_depth or r['photonNoiseReduction']['rouletteMode']!=args.roulette
                    or game['imageDenoising'] or game['radianceHistory']):
                raise ValueError(f'Launcher settings do not match the measured estimator: {name}')
            check_camera(r['camera'],read_json(root/'quality'/f'{name}-1-1337'/args.candidate/'result.json')['camera'])
        save_json(root/'release-environment-after.json',environment())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--step',choices=('all','verify','pilot','transport','scheduling','quality','motion','ring','release'),default='verify')
    p.add_argument('--candidate',choices=('receiver-field4','receiver-field8','receiver-field-projected','receiver-field-stretch4','receiver-field-stretch8','receiver-field-active'),default='receiver-field8')
    p.add_argument('--work-modes',type=int,nargs='+',default=[48,50,56])
    p.add_argument('--work-mode',type=int,default=48)
    p.add_argument('--split-depth',type=int,default=6)
    p.add_argument('--roulette',type=int,default=3)
    p.add_argument('--ring-spp',type=int,default=32768)
    p.add_argument('--ring-reference',type=Path)
    p.add_argument('--reference-root',type=Path,default=OUTPUT/'SSPM-Fixed-Budget-S2-20261110')
    p.add_argument('--box-reference',type=Path,default=REFERENCE_BOX)
    study(p.parse_args())
