"""Exercise the directional interpolation rule and matched controls on the native renderer."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from compare_surface_scatter import LUMA, read, rgba
from run_caustic_scanline import MODES, SIZE, check_camera, command, film_positions, fixture, run
from run_fixed_budget_density import OUTPUT, ROOT, RUNTIME, read_json, save_json, sha256
from run_surface_replay import REFERENCE_BOX
from run_surface_scatter import verify_game_settings
from study_paper_motion import REGIONS, sample_plane
from validate_optical_spans import environment


UNIT, SHARE, BOTH = 'directional-native', 'directional-share', 'directional-both'
PAPER = 'receiver-field-active'
SCENES = ('front','near','lens','curved')


def one_pixel(root, reference):
    root.mkdir()
    scene, focal = fixture('front', root)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        scratch = Path(temp)
        zero, _ = run(root/'calibration', command(scene, focal, UNIT, 1., 1337), UNIT, 1, 'quality',
                      scratch, extra_channels=('gPosW',))
        pos = rgba(scratch/'gPosW.exr')
        x0,y0,x1,y1 = REGIONS['wall']
        pitch = float(np.median(np.diff(pos[y0:y1,x0:x1,0].astype('f8'), axis=1)))
        if not 0 < pitch < .1:
            raise ValueError('Invalid horizontal terminal pixel pitch in the calibrated camera')
    modes = (UNIT,SHARE,BOTH,PAPER,'o256')
    samples, paths, offsets, images = {}, {}, {}, {}
    cameras = []
    for mode in modes:
        folder = root/mode
        folder.mkdir()
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            scratch = Path(temp)
            cmd = command(scene,focal,mode,1.,1337)
            cmd += ['--headless','--frames','9','--report',str(folder/'result.json'),
                    '--capture-dir',str(scratch),'--capture-no-raw','--capture-channels','finalOutput,gPosW,gPathInfo',
                    '--capture-frames','1,2,3,4,5,6,7,8','--camera-motion-start-frame','2',
                    '--camera-motion-end-frame','9','--camera-step-x',str(pitch/8)]
            save_json(folder/'command.json', cmd)
            with (folder/'console.log').open('wb') as log:
                subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
            report = read_json(folder/'result.json')
            if (not report['success'] or (report['width'],report['height']) != SIZE
                    or report['sspmNearGuiding']['actualTotalRays'] != 2600000 or report['photonMaxBounces'] != 24
                    or report['denoise'] or report['gameS2']['radianceHistory']
                    or not report['gameS2']['freshPhotonsEveryFrame']):
                raise ValueError('Changed conditions in single-pixel sweep')
            if mode == 'o256':
                verify_game_settings(report, mode)
            elif report['gameS2']['causticScanline'] != MODES[mode]:
                raise ValueError('Incorrect screen estimator')
            series = {name: [] for name in REGIONS}
            images[mode], offsets[mode] = {}, {}
            for i in range(9):
                raw = scratch if i == 8 else scratch/f'frame-{i+1}'
                camera = (report if i == 8 else read_json(raw/'result.json'))['camera']
                if mode == UNIT:
                    cameras.append(camera)
                else:
                    check_camera(cameras[i],camera)
                image, pos, path = read(raw/'finalOutput.exr'), rgba(raw/'gPosW.exr'), rgba(raw/'gPathInfo.exr')
                if i == 0:
                    check_camera(camera,zero['camera'])
                for region,(x0,y0,x1,y1) in REGIONS.items():
                    yy,xx = np.mgrid[y0:y1:3,x0:x1:3]
                    start = np.column_stack((xx.ravel(),yy.ravel())).astype('f8')
                    if i == 0:
                        images[mode][region] = image[y0:y1,x0:x1].copy()
                        anchors = pos[yy,xx,:3].reshape(-1,3).astype('f8')
                        if mode == UNIT:
                            normal = np.linalg.svd(anchors-anchors.mean(0),full_matrices=False)[2][-1]
                            if np.ptp(anchors @ normal) > .001 or not np.all(pos[yy,xx,3] > .5):
                                raise ValueError('Invalid receiver patch')
                            signature = path[yy,xx].reshape(-1,4)[:,[0,2,3]]
                            paths[region] = (anchors,normal,signature)
                        else:
                            np.testing.assert_allclose(anchors,paths[region][0],atol=2e-6,rtol=0)
                        offsets[mode][region] = start
                    color, uv = sample_plane(*paths[region], offsets[mode][region], pos,path,image)
                    offsets[mode][region] = uv
                    series[region].append(color @ LUMA)
            samples[mode] = {key:np.stack(values) for key,values in series.items()}
            np.savez_compressed(folder/'first-frame.npz', **images[mode])
    metrics = {}
    with np.load(reference/'diffuse-crops.npz') as ground:
        check_camera(cameras[0], read_json(reference/'camera.json')['camera'])
        for region in REGIONS:
            valid = np.logical_and.reduce([np.isfinite(s[region]).all(axis=0) for s in samples.values()])
            if valid.sum() < 200:
                raise ValueError('Too few tracked points')
            x0,y0,x1,y1 = REGIONS[region]
            yy,xx = np.mgrid[y0:y1:3,x0:x1:3]
            displacement = offsets[UNIT][region][valid] - np.column_stack((xx.ravel(),yy.ravel()))[valid]
            median = np.median(displacement,axis=0)
            if region == 'wall' and abs(abs(median[0])-1.) > .04:
                raise ValueError(f'Failed to traverse one optical pixel: {median}')
            metrics[region] = dict(points=int(valid.sum()), medianFilmShift=median.tolist(), methods={})
            control_delta = np.diff(samples[UNIT][region][:,valid],axis=0)
            target = ground[region].astype('f8').mean(0)
            for mode in modes:
                series = samples[mode][region][:,valid]
                delta = np.diff(series,axis=0)
                metrics[region]['methods'][mode] = dict(
                    stepP95=float(np.quantile(np.abs(delta),.95)),
                    stepResidualVsNativeP95=float(np.quantile(np.abs(delta-control_delta),.95)),
                    firstFrameRelativeL2=float(np.linalg.norm(images[mode][region]-target)/np.linalg.norm(target)))
    save_json(root/'summary.json', dict(horizontalWorldPitch=pitch, phases=9, regions=metrics,
        referenceSha256=sha256(reference/'diffuse-crops.npz'),camera=cameras[0]))


def film_through_front(points, camera):
    """Project through the Cornell fixture's flat front (z=1, exterior IOR 1, interior 1.8)."""
    eye = np.asarray(camera['position'])
    lateral = points[:, :2] - eye[:2]
    distance = np.linalg.norm(lateral, axis=1)
    air, water, n2 = eye[2] - 1., 1. - points[:, 2], 1.8**2
    slope = distance / (air + water / np.sqrt(n2))
    for _ in range(5):
        root = np.sqrt(n2 + (n2-1.) * slope**2)
        slope -= (slope * (air + water/root) - distance) / (air + water*n2/root**3)
    front = np.column_stack((eye[:2] + lateral * (air*slope/np.maximum(distance, 1e-20))[:, None],
                             np.ones(len(points))))
    return film_positions(front, camera) - .5


def classic_subpixel(root, reference, geometry):
    base = read_json(root/'subpixel/summary.json')
    target_camera = read_json(root/'subpixel'/SHARE/'result.json')['camera']
    check_camera(base['camera'], read_json(geometry/'motion.json')['cameras'][0])
    check_camera(base['camera'], read_json(reference/'camera.json')['camera'])
    folder = root/'classic-subpixel'
    folder.mkdir()
    scene, focal = fixture('front', folder)
    pitch = base['horizontalWorldPitch']
    with np.load(geometry/'first-frame-crops.npz') as geo:
        anchors = {name:geo[name+'World'][::3, ::3].reshape(-1, 3).astype('f8') for name in REGIONS}
    tracks = {}
    results = {}
    for name, (x0,y0,x1,y1) in REGIONS.items():
        yy, xx = np.mgrid[y0:y1:3, x0:x1:3]
        start = np.column_stack((xx.ravel(), yy.ravel()))
        optical = film_through_front(anchors[name], base['camera'])
        error = np.linalg.norm(optical-start, axis=1).max()
        if error > .01 or len(start) != base['regions'][name]['points']:
            raise ValueError(f'Classic optical track did not register on {name}: {error}')
        # Use only the change in optical coordinates. Frame one then coincides exactly with the native samples.
        tracks[name] = start - optical
        results[name] = dict(points=len(start), maximumInitialRegistrationPixels=float(error))
    samples = {name:[] for name in REGIONS}
    with tempfile.TemporaryDirectory(dir=folder) as temp, np.load(reference/'diffuse-crops.npz') as truth:
        scratch = Path(temp)
        cmd = command(scene, focal, 'classic', 1., 1337, 'front') + [
            '--headless','--frames','9','--report',str(folder/'result.json'),'--capture-dir',str(scratch),
            '--capture-no-raw','--capture-channels','finalOutput','--capture-frames','1,2,3,4,5,6,7,8',
            '--camera-motion-start-frame','2','--camera-motion-end-frame','9','--camera-step-x',str(pitch/8)]
        save_json(folder/'command.json', cmd)
        with (folder/'console.log').open('wb') as log:
            subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240)
        report = read_json(folder/'result.json')
        if (not report['success'] or report['renderer'] != 'sspm' or report['sspm']['launchedPhotons'] != 2600000
                or report['photonMaxBounces'] != 24 or report['denoise'] or report['sspm']['generatedFrames'] != 9
                or (report['width'], report['height'], report['frames']) != (*SIZE, 9)):
            raise ValueError('Unexpected classic measurement settings')
        check_camera(target_camera, report['camera'])
        first_crops = {}
        for i in range(9):
            raw = scratch if i == 8 else scratch/f'frame-{i+1}'
            camera = report['camera'] if i == 8 else read_json(raw/'result.json')['camera']
            np.testing.assert_allclose(camera['position'], np.asarray(base['camera']['position'])+[i*pitch/8,0,0],
                                       rtol=0, atol=2e-6)
            image = read(raw/'finalOutput.exr')
            for name,(x0,y0,x1,y1) in REGIONS.items():
                xy = film_through_front(anchors[name],camera) + tracks[name]
                xi, yi = np.floor(xy).astype(int).T
                fx, fy = (xy - np.floor(xy)).T
                y = ((1-fy)*((1-fx)*(image[yi,xi]@LUMA)+fx*(image[yi,xi+1]@LUMA))
                     + fy*((1-fx)*(image[yi+1,xi]@LUMA)+fx*(image[yi+1,xi+1]@LUMA)))
                samples[name].append(y)
                if i == 0:
                    patch = first_crops[name] = image[y0:y1,x0:x1].copy()
                    ref = truth[name].astype('f8').mean(0)
                    results[name].update(firstFrameRelativeL2=float(np.linalg.norm(patch-ref)/np.linalg.norm(ref)),
                                         meanYOverReference=float((patch@LUMA).mean()/(ref@LUMA).mean()))
                if i == 8:
                    delta = xy - (film_through_front(anchors[name],base['camera'])+tracks[name])
                    median = np.median(delta,axis=0)
                    np.testing.assert_allclose(median,base['regions'][name]['medianFilmShift'],atol=.003,rtol=0)
                    results[name]['medianFilmShift'] = median.tolist()
        np.savez_compressed(folder/'first-frame.npz', **first_crops)
    for name,series in samples.items():
        results[name]['stepP95'] = float(np.quantile(np.abs(np.diff(series,axis=0)),.95))
    np.savez_compressed(folder/'luminance.npz', **samples)
    save_json(folder/'summary.json',dict(regions=results, geometrySha256=sha256(geometry/'first-frame-crops.npz'),
        referenceSha256=sha256(reference/'diffuse-crops.npz')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--step',choices=('work','quality','optical','gpu','windows','motion','subpixel','classic-subpixel','all'),default='all')
    parser.add_argument('--repeat-windows',action='store_true',help='Repeat window timings in reverse order.')
    parser.add_argument('--exterior-reference',type=Path,default=OUTPUT/'SSPM-Paper-O256-Motion-20261201/front-reference')
    args = parser.parse_args()
    root = args.output.resolve()
    if not root.is_relative_to(OUTPUT) or root == OUTPUT:
        parser.error('Select a project output subdirectory')
    root.mkdir(parents=True,exist_ok=True)
    shader = Path('HRender/Shaders/SSPM/ScreenFootprintBands.slangh')
    if sha256(ROOT/'Source'/shader) != sha256(RUNTIME/'shaders'/shader):
        raise ValueError('Build the Release target with the current shader')
    def batch(label, phase, cases, modes, *extra):
        subprocess.run([sys.executable,'-B',str(ROOT/'tests/hrender/run_caustic_scanline.py'),'--phase',phase,
            '--cases',*cases,'--modes',*modes,*map(str,extra),'--output',str(root/label)],cwd=ROOT,check=True)

    if args.step in ('work','all'):
        batch('work','work',SCENES,(UNIT,SHARE,BOTH,'directional-optical','pixel','tiled'))
    if args.step in ('quality','all'):
        refs = ('--offline',OUTPUT/'SSPM-Fixed-Budget-S2-20261110','--box-reference',REFERENCE_BOX)
        batch('quality','quality',SCENES,(UNIT,SHARE,BOTH,PAPER,'o256','classic'),*refs)
        batch('second-seed','quality',('lens','curved'),(UNIT,SHARE), '--seeds',58013,*refs)
    if args.step in ('optical','all'):
        batch('optical','quality',('front','lens','curved'),('pixel','tiled','directional-optical'),
              '--offline',OUTPUT/'SSPM-Fixed-Budget-S2-20261110')
    if args.step in ('windows','all'):
        modes = (UNIT,SHARE,BOTH,PAPER,'o256')
        orders = (modes,modes[::-1]) if args.repeat_windows else (modes,)
        for i,order in enumerate(orders,1):
            save_json(root/f'window-{i}-environment.json',environment())
            batch(f'window-{i}','window-motion',('front','lens','curved'),order,'--frames',108)
        batch('optical-window','window-motion',('front','lens'),('pixel','tiled','directional-optical','classic'),'--frames',76)
        save_json(root/'window-end-environment.json',environment())
    if args.step in ('gpu','all'):
        batch('gpu','gpu',SCENES,(UNIT,SHARE,BOTH,PAPER),'--frames',58)
    if args.step in ('motion','all'):
        subprocess.run([sys.executable,'-B',str(ROOT/'tests/hrender/study_paper_motion.py'),
            '--output',str(root/'motion'),'--modes',UNIT,SHARE,PAPER,'o256','--parts','combined'],cwd=ROOT,check=True)
    if args.step in ('subpixel','all'):
        one_pixel(root/'subpixel',args.exterior_reference)
    if args.step in ('classic-subpixel','all'):
        geometry = args.exterior_reference.parent/'verification/exterior-motion/receiver-field-active-combined'
        classic_subpixel(root,args.exterior_reference,geometry)


if __name__ == '__main__':
    main()
