"""Compare dense, active-tile and paired-probe receiver fields on the same input."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from run_caustic_scanline import check_camera, command, run
from run_fixed_budget_density import OUTPUT, ROOT, RUNTIME, read_json, save_json, sha256
from run_surface_replay import REFERENCE_BOX
from run_surface_scatter import WARMUP, percentiles
from study_receiver_selection import POSES, scene_for_view
from validate_optical_spans import environment


DENSE, ACTIVE, PROBES = 'receiver-field8', 'receiver-field-active', 'receiver-field-probes'
CASES = ('front', 'near', 'ring-mixed')


def crossing(root, modes):
    root.mkdir()
    scene, focal = scene_for_view('entry', root)
    first, last, frames = 2, 100, 140
    dz, yaw = -.035, .0015
    start = POSES['entry'][0]
    evidence = dict(start=start, stepZ=dz, yawRadians=yaw, lastMovingFrame=last, methods={})
    previous = None
    for mode in modes:
        cmd = command(scene, focal, mode, 1., 1337)
        cmd += ['--camera-motion-start-frame',str(first),'--camera-motion-end-frame',str(last),
                '--camera-step-z',str(dz),'--camera-step-yaw',str(yaw)]
        row, report = run(root/mode, cmd, mode, frames, 'window')
        camera = row['camera']
        np.testing.assert_allclose(camera['position'], (*start[:2],start[2]+dz*(last-first+1)), atol=2e-5)
        if previous:
            check_camera(previous, camera)
        previous = camera
        intervals = report['performance']['appFrameIntervals']
        segments = {'outdoorsMoving': [], 'indoorsMoving': [], 'stopped': []}
        for entry in intervals:
            frame = entry['completedFrame']
            if frame <= WARMUP: continue
            z = start[2]+dz*(min(last,frame)-first+1)
            label = 'stopped' if frame > last else 'indoorsMoving' if z <= 1. else 'outdoorsMoving'
            segments[label].append(entry['appFrameMs'])
        evidence['methods'][mode] = dict(overall=row['frameMs'], endCamera=camera, segments={
            key:dict(count=len(values), **percentiles(values)) for key,values in segments.items()})
    save_json(root/'crossing.json', evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path, required=True)
    parser.add_argument('--step', choices=('windows','crossing-repeat','images','motion','exterior','public','slab','launcher','all'), default='all')
    args = parser.parse_args()
    root = args.output.resolve()
    if not root.is_relative_to(OUTPUT) or root == OUTPUT:
        parser.error('Use a project output subdirectory')
    root.mkdir(parents=True,exist_ok=True)
    modes = (DENSE,ACTIVE,PROBES)
    scripts = ROOT/'tests/hrender'
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONPATH'] = os.pathsep.join(filter(None,(str(ROOT/'build/sspm-quality/mitsuba-replay-deps'),env.get('PYTHONPATH'))))
    def script(name,*flags):
        subprocess.run([sys.executable,'-B',str(scripts/name),*map(str,flags)],cwd=ROOT,env=env,check=True)
    def batch(label, phase, cases, order, *flags):
        script('run_caustic_scanline.py','--phase',phase,'--cases',*cases,'--modes',*order,*flags,'--output',root/label)
    def enabled(step):
        return args.step in ('all',step)
    for name in ('ScreenReceiverField.slangh','ScreenFieldProbe.slangh','ScreenFootprintBands.slangh'):
        if sha256(ROOT/'Source/HRender/Shaders/SSPM'/name) != sha256(RUNTIME/'shaders/HRender/Shaders/SSPM'/name):
            raise RuntimeError(f'Rebuild Release to deploy {name}')
    if enabled('windows'):
        save_json(root/'before-windows.json',environment())
        for label,order in (('window-1',modes),('window-2',modes[::-1])):
            batch(label,'window-motion',CASES,order,'--frames',108)
        crossing(root/'crossing',(DENSE,ACTIVE))
    if enabled('windows') or args.step=='crossing-repeat':
        crossing(root/'crossing-2',(ACTIVE,DENSE))
    if enabled('windows'):
        batch('gpu','gpu',CASES,modes,'--frames',58)
        save_json(root/'after-windows.json',environment())
    refs = OUTPUT/'SSPM-Fixed-Budget-S2-20261110'
    if enabled('images'):
        flags = ('--offline',refs,'--box-reference',REFERENCE_BOX)
        batch('quality','quality',(*CASES,'lens','curved','tilt'),modes,*flags)
        batch('second-seed','quality',('near','lens'),(DENSE,ACTIVE),'--seeds',58013,*flags)
        script('check_optical_span_edges.py','--root',root,'--candidate',ACTIVE)
        script('study_receiver_field_ring.py','--modes',*modes,'--output',root/'ring','--spp',32768,
               '--reuse-reference',OUTPUT/'SSPM-Receiver-Realtime-20261201/rt/ring-reference')
    if enabled('motion'):
        batch('motion','motion',('near','lens'),modes)
    if enabled('exterior'):
        for i, order in enumerate(((ACTIVE,'o256'),('o256',ACTIVE)),1):
            batch(f'o256-window-{i}','window-motion',('front','near'),order,'--frames',108)
        script('study_paper_motion.py','--output',root/'exterior-motion','--modes',ACTIVE,'o256')
        batch('o256-quality','quality',('front',),(ACTIVE,'o256'))
        reference = root/'exterior-reference'/'camera.pbrt'
        script(ROOT/'tools/quality/export_pbrt_reference.py','--camera-report',
               root/'o256-quality/front-1-1337'/ACTIVE/'result.json','--output',reference,'--max-depth',24)
        script('check_exterior_diffuse_reference.py','--manifest',reference.with_suffix('.json'),
               '--motion-root',root/'exterior-motion')
    if enabled('public'):
        script('study_impact_holdout.py','--fixture','public-slab','--modes','held-out-hits',*modes,
               '--reference-root',refs,'--output',root/'public')
    if enabled('public') or args.step=='slab':
        script('study_slab_camera_paths.py','--reference-root',refs,'--output',root/'slab-transport')
    if enabled('launcher'):
        for case,scene in (('front','Waterbox'),('ring-mixed','RingMixed')):
            dest = root/('launcher-'+case+'.json')
            subprocess.run([os.environ['COMSPEC'],'/d','/c',str(ROOT/'Start-HRender-SSPM-Paper.bat'),
                            '-Scene',scene,'-Frames','40','-Report',str(dest)],cwd=ROOT,check=True)
            r = read_json(dest)
            if (not r['success'] or r['snapshot'] or r['gameS2']['causticScanline']!=40
                    or r['width']!=1920 or r['height']!=1080 or r['sspmNearGuiding']['actualTotalRays']!=2600000
                    or r['photonMaxBounces']!=24 or not r['gameS2']['freshPhotonsEveryFrame']
                    or r['gameS2']['imageDenoising'] or r['denoise'] or r['gameS2']['radianceHistory']):
                raise ValueError(f'Incorrect desktop preset for {scene}')
            check_camera(r['camera'],read_json(root/'quality'/(case+'-1-1337')/ACTIVE/'result.json')['camera'])


if __name__ == '__main__':
    main()
