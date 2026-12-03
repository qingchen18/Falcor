"""Reproduce the same-kernel screen-space caustic reconstruction comparison."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from compare_surface_scatter import LUMA, NEAR_REGIONS, crop, match_camera, read, reproject, rgb_error, rgba
from run_density_s2 import offline, relative_l2
from run_fixed_budget_density import CASES as REFERENCE_ROIS, PHOTON_COUNT, ROOT, RUNTIME, read_json, reference_for, save_json, sha256
from run_fixed_budget_gpu import PROBES
from run_surface_replay import CURVED_ROI, scene_for_replay
from run_surface_scatter import WARMUP, percentiles, render_args, scene_for, verify_game_settings


MODES = {'pixel': 1, 'scanline': 2, 'compute-cas': 3, 'compute-short': 4, 'compute-long': 5,
         'groups-fine': 6, 'groups-coarse': 7, 'tiled': 8, 'bands-fine': 9, 'bands-fast': 10,
         'density-bands': 11, 'density-filtered': 12, 'cached-projection': 13,
         'shared-line-4': 14, 'shared-line-8': 15, 'disk-clip': 16, 'visible-cells': 17,
         'visible-hits': 18, 'held-out-hits': 19, 'area-residual': 20, 'bounded-residual': 21,
         'sampled-level': 22, 'sampled-area': 23, 'local-residual': 24, 'impact-pyramid': 25,
         'residual-pyramid': 26, 'tent-pyramid': 27,
         'spans-horizontal': 28, 'spans-xy': 29, 'spans-diagonal': 30, 'spans-chord32': 31, 'spans-chord96': 32,
         'receiver-field4': 33, 'receiver-field8': 34, 'receiver-field8-light': 35,
         'receiver-field-projected': 36, 'optical-cached-hits': 37,
         'receiver-field-stretch4': 38, 'receiver-field-stretch8': 39, 'receiver-field-active': 40,
         'optical-fold-a': 41, 'optical-fold-b': 42, 'receiver-field-probes': 43,
         'directional-native': 44, 'directional-share': 45, 'directional-both': 46, 'directional-optical': 47}
ENGINE_CONTROLS = ('classic', 'o256')
CASES = ('tilt', 'lens', 'near', 'ring-mixed', 'front', 'curved', 'near-rgb')
CHANNELS = ('finalOutput', 'sspmGameIndirectHorizontal')
LAST_MOVING_FRAME = 21
MOTION_FRAMES = (1, 8, 9, 14, 15, 20, LAST_MOVING_FRAME, 22, 52, 82)
SIZE = (1920, 1080)


def check_camera(a, b):
    for name in ('position', 'target', 'aspectRatio', 'focalLength'):
        np.testing.assert_allclose(a[name], b[name], rtol=1e-6, atol=1e-6)
    if 'viewProjectionIndexedRows' in a and 'viewProjectionIndexedRows' in b:
        match_camera(a, b)


def film_positions(points, camera):
    matrix = np.asarray(camera['viewProjectionIndexedRows'])
    clip = points @ matrix[:, :3].T + matrix[:, 3]
    return (clip[..., :2] / clip[..., 3, None] * [.5, -.5] + .5) * SIZE


def register_classic_camera(camera, reference, position):
    # Legacy reports omit the matrix. Independently project the legacy renderer's own hits
    # to verify optical alignment, including roll and film framing, at this exact frame.
    check_camera(camera, reference)
    yy, xx = np.mgrid[8:SIZE[1]:16, 8:SIZE[0]:16]
    points = position[yy, xx]
    hits = (points[..., 3] > .5) & np.isfinite(points).all(axis=-1)
    xyz1 = np.column_stack((points[hits, :3], np.ones(hits.sum())))
    clip = xyz1 @ np.asarray(reference['viewProjectionIndexedRows']).T
    front = clip[:,3] > 0.
    projected = (clip[front, :2] / clip[front, 3, None] * [.5, -.5] + .5) * SIZE
    expected = np.column_stack((xx[hits][front], yy[hits][front])) + .5
    residual = np.linalg.norm(projected - expected, axis=1)
    aligned = residual <= 1.5  # Includes the classic renderer's within-pixel camera sample.
    if aligned.sum() < max(32, len(residual)//4):
        raise ValueError('Classic hit positions do not register with the comparison camera')
    camera['viewProjectionIndexedRows'] = reference['viewProjectionIndexedRows']
    camera['matrixLayout'] = reference['matrixLayout']
    return {'projectedHits': len(residual), 'within1p5Pixels': int(aligned.sum()),
            'medianAlignedPixels': float(np.median(residual[aligned]))}


def fixture(case, directory):
    if case == 'near-rgb':
        base, focal = scene_for('near', directory)
        scene = directory / 'nearbox-rgb.pyscene'
        scene.write_text(base.read_text(encoding='utf-8') + """
sceneBuilder.getLight('Spotlight').intensity = float3(8, 4, 1)
fill = PointLight('Blue fill')
fill.intensity = float3(1, 3, 8)
fill.position = float3(.2, 1.90, 0)
fill.direction = float3(0, -1, 0)
fill.openingAngle = 1.5707
sceneBuilder.addLight(fill)
""", encoding='utf-8')
        return scene, focal
    if case == 'curved':
        return scene_for_replay(case, directory)
    if case != 'tilt':
        return scene_for(case, directory)
    library = ROOT / 'data/HRender/scenes/caustic-benchmarks/caustic_scenes.py'
    scene = directory / 'tilted-occluded-lens.pyscene'
    scene.write_text(f"""from runpy import run_path
from falcor import TriangleMesh

factory = run_path({str(library)!r})
matte = factory['diffuse']('Matte', (.57, .57, .57))
glass = factory['dielectric']('LensGlass', 1.52)
factory['quad'](sceneBuilder, 'Tilted floor', (4.8, 4.3), matte, (0, 0, 0), (0, 0, 11))
factory['quad'](sceneBuilder, 'Occluding card', (.24, .95), matte, (.29, .1, .44), (0, 0, 90))
factory['place'](sceneBuilder, 'Lens', TriangleMesh.createSphere(.53, 120, 64), glass, (0, .89, 0))
factory['spotlight'](sceneBuilder, 'Key', (-1.02, 2.82, .65), (0, .77, 0), (19, 15, 11), .52)
factory['camera'](sceneBuilder, (2.48, 3.05, 3.91), (.21, .52, -.1))
""", encoding='utf-8')
    return scene, '66'


def command(scene, focal, mode, scale, seed, case=None, work_mode=48, split_depth=6, roulette=3):
    if mode in ENGINE_CONTROLS:
        settings = render_args(case, scene, focal, mode)
        # The fixture is the shared camera. Older launchers sometimes also set its target.
        for opt in ('--camera-target-x', '--camera-target-y', '--camera-target-z',
                    '--camera-position-x', '--camera-position-y', '--camera-position-z'):
            if opt in settings:
                index = settings.index(opt)
                del settings[index:index+2]
        settings[settings.index('--seed')+1] = str(seed)
        if '--benchmark-warmup' not in settings:
            settings += ['--benchmark-warmup', str(WARMUP)]
        return [str(RUNTIME/'HRenderNew.exe'), *settings]
    return [str(RUNTIME / 'HRenderNew.exe'), '--renderer', 'sspm-game',
            '--width', str(SIZE[0]), '--height', str(SIZE[1]), '--scene', str(scene), '--camera-focal-length', focal,
            '--photon-count', str(PHOTON_COUNT), '--photon-max-bounces', '24', '--seed', str(seed),
            '--no-nrd', '--regenerate-every-frame', '--game-surface-boundary', '7', '--game-photon-sequence', '2',
            '--game-smooth-global', '--game-roulette-mode', str(roulette), '--game-consistent-transport', '--sampling-mode', '0',
            '--game-camera-policy', '1', '--game-adaptive-guide', '--game-surface-global', '--game-caustic-footprint',
            '--game-reference-alignment', '3', '--game-world-footprint', '2', '--game-global-refracted-support',
            '--game-global-page-halo', '--game-photon-split-depth', str(split_depth), '--game-photon-work-mode', str(work_mode),
            '--game-cache-receiver-geometry', '--benchmark-warmup', str(WARMUP), '--game-global-retention', '1',
            '--game-emission-strata', '1', '--game-split-estimate', '--game-surface-flux',
            '--game-caustic-scanline', str(MODES[mode]), '--diagnostic-beam-scale', str(scale)]


def run(directory, cmd, mode, frames, phase, scratch=None, extra_channels=(), fragment_map=False):
    directory.mkdir()
    timed = phase in ('window', 'window-motion', 'gpu')
    cmd += ['--frames', str(frames), '--report', str(directory/'result.json')]
    if mode != 'classic':
        statistics = ('2' if fragment_map else '1') if mode in MODES and phase in ('quality', 'work') else '0'
        if '--game-statistics-mode' in cmd:
            cmd[cmd.index('--game-statistics-mode')+1] = statistics
        else:
            cmd += ['--game-statistics-mode', statistics]
    if phase not in ('window', 'window-motion'):
        cmd += ['--headless']
    if phase == 'window-motion':
        cmd += ['--camera-motion-start-frame', '2', '--camera-motion-end-frame', str(frames),
                '--camera-step-yaw', '.003', '--camera-step-z', '-.006']
    if phase == 'gpu':
        cmd += ['--profile-gpu']
    if scratch:
        channels = CHANNELS if mode in MODES and phase != 'motion' else ('finalOutput',)
        channels = (*channels,*extra_channels)
        if phase == 'motion' or mode == 'classic':
            channels = (*channels, 'gPosW')
        cmd += ['--capture-dir', str(scratch), '--capture-no-raw', '--capture-channels', ','.join(channels)]
    if phase == 'motion':
        cmd += ['--capture-frames', ','.join(map(str, MOTION_FRAMES[:-1])), '--camera-motion-start-frame', '2',
                '--camera-motion-end-frame', str(LAST_MOVING_FRAME), '--camera-step-yaw', '.003',
                '--camera-step-z', '-.006']
    save_json(directory/'command.json', cmd)
    with (directory/'console.log').open('wb') as log:
        subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True,
                       timeout=600 if phase == 'motion' else 240)
    report = read_json(directory/'result.json')
    game = report.get('gameS2', {})
    stats = report['surfaceBoundary'].get('causticScanline', {}) if mode in MODES else {}
    if (not report['success'] or (report['width'], report['height']) != SIZE or report['frames'] != frames or
            report['photonCount'] != PHOTON_COUNT or report['photonMaxBounces'] != 24 or report['denoise'] or report['vrEnabled']):
        raise ValueError(f'Mismatched engine budget: {directory}')
    if mode == 'o256':
        verify_game_settings(report, mode)
    if mode == 'classic':
        emission = report['sspm']
        if (emission['analyticPhotons'] + emission['emissivePhotons'] != PHOTON_COUNT or
                (emission['statisticsAvailable'] and emission['launchedPhotons'] != PHOTON_COUNT)):
            raise ValueError(f'Mismatched classic photon budget: {directory}')
    if mode in MODES and (report['sspmNearGuiding']['actualTotalRays'] != PHOTON_COUNT or
            game['imageDenoising'] or game['radianceHistory'] or not game['freshPhotonsEveryFrame'] or
            game['fluxField'] or game['terminalFluxField'] or stats['mode'] != MODES[mode] or
            game['photonWorkMode'] != int(cmd[cmd.index('--game-photon-work-mode')+1]) or
            game['photonSplitDepth'] != int(cmd[cmd.index('--game-photon-split-depth')+1]) or
            report['photonNoiseReduction']['rouletteMode'] != int(cmd[cmd.index('--game-roulette-mode')+1]) or
            not np.isclose(game['diagnosticBeamScale'], float(cmd[cmd.index('--diagnostic-beam-scale') + 1])) or
            stats['diagnostics'] != (phase in ('quality', 'work'))):
        raise ValueError(f'Mismatched benchmark configuration: {directory}')
    result = {'camera': report['camera'], 'scanline': stats}
    if not timed:
        return result, report

    timings = report['performance']
    if phase == 'gpu':
        stage = [row['causticScanlineSubstages'] for row in timings['sspmStages'] if row['frame'] > WARMUP]
        values = [row['pipelineGpuMs'] for row in timings['timingFrames'] if row['frame'] > WARMUP]
        if len(stage) != frames - WARMUP or len(values) != len(stage):
            raise ValueError('Incomplete GPU timings')
        result['pipelineGpuMs'] = percentiles(values)
        result['reconstructMs'] = {key: percentiles([sample[key] for sample in stage]) for key in stage[0]}
    else:
        values = [row['appFrameMs'] for row in timings['appFrameIntervals'] if row['completedFrame'] > WARMUP]
        if len(values) != frames - WARMUP - 1:
            raise ValueError('Incomplete unprofiled window timings')
        result['frameMs'] = percentiles(values)
        result['medianFps'] = 1000 / result['frameMs']['p50']
    result['sampleCount'] = len(values)
    return result, report


def paired_images(directory, case, scene, focal, scale, seed, modes, motion, reference_dir, box_reference,
                  curved_reference, keep_preview, work_mode, split_depth, roulette):
    frames = MOTION_FRAMES if motion else (1,)
    measurements, images, anchors, samples = {}, {}, {}, {}
    reference = None
    capture_order = [m for m in modes if m != 'classic'] + [m for m in modes if m == 'classic']
    for mode in capture_order:
        with tempfile.TemporaryDirectory(dir=directory, prefix='raw-') as temp:
            scratch = Path(temp)
            result, report = run(directory/mode, command(scene, focal, mode, scale, seed, case, work_mode, split_depth, roulette), mode, frames[-1],
                                 'motion' if motion else 'quality', scratch)
            measurements[mode] = result
            images[mode], samples[mode] = {}, {}
            focus_corners = None
            for frame in frames:
                folder = scratch if frame == frames[-1] else scratch/f'frame-{frame}'
                camera = (report if frame == frames[-1] else read_json(folder/'result.json'))['camera']
                position = rgba(folder/'gPosW.exr') if motion or mode == 'classic' else None
                if mode == 'classic' and 'viewProjectionIndexedRows' not in camera:
                    other = images[capture_order[0]][frame]['camera']
                    result.setdefault('cameraRegistration', {})[frame] = register_classic_camera(camera, other, position)
                image = read(folder/'finalOutput.exr')
                flux = read(folder/'sspmGameIndirectHorizontal.exr') if mode in MODES and not motion else None
                if not np.isfinite(image).all() or (flux is not None and not np.isfinite(flux).all()):
                    raise ValueError(f'Nonfinite pixel: {mode} frame {frame}')
                images[mode][frame] = {'camera': camera, 'display': image, 'flux': flux}
                if motion:
                    matrix = np.asarray(camera['viewProjectionIndexedRows'])
                    if case == 'lens' and keep_preview:
                        if frame == frames[0]:
                            x0, y0, x1, y1 = REFERENCE_ROIS['lens']['focus']
                            corners = position[[y0,y0,y1-1,y1-1], [x0,x1-1,x0,x1-1]]
                            if not np.all(corners[:, 3] > .5):
                                raise ValueError('The moving focus must start on the receiver')
                            focus_corners = corners[:, :3]
                        if frame in (LAST_MOVING_FRAME-1, LAST_MOVING_FRAME):
                            film = film_positions(focus_corners, camera)
                            x0,y0 = np.maximum(0, np.floor(film.min(axis=0)-3).astype(int))
                            x1,y1 = np.minimum(SIZE, np.ceil(film.max(axis=0)+3).astype(int))
                            if x1 <= x0 or y1 <= y0:
                                raise ValueError('The focus left the camera frustum')
                            prefix = directory/mode/f'moving-focus-{frame}'
                            np.savez_compressed(prefix.with_suffix('.npz'), image=image[y0:y1,x0:x1],
                                                world=position[y0:y1,x0:x1], roi=[x0,y0,x1,y1])
                            save_json(prefix.with_suffix('.json'), camera)
                    if not anchors:
                        regions = {'focus': (1072, 720, 96, 96)} if case == 'lens' else NEAR_REGIONS
                        for name, bounds in regions.items():
                            patch = crop(position, bounds)[::4, ::4].reshape(-1, 4)
                            anchor = patch[patch[:, 3] > .5].copy()
                            anchor[:, 3] = 1.
                            anchors[name] = anchor
                    samples[mode][frame] = {name: reproject(anchor, position, image, matrix)
                                            for name, anchor in anchors.items()}
                if keep_preview and frame == frames[-1]:
                    shutil.copyfile(folder/'desktop-preview.png', directory/mode/'single-frame.png')
            if case == 'lens' and reference_dir is not None and not motion:
                x, y, width, height = PROBES['lens']
                if reference is None:
                    reference, metadata = offline('lens', reference_dir, report, (x, y, x+width, y+height))
                patch = image[y:y+height, x:x+width]
                result['offlineProbe'] = {'relativeL2': relative_l2(patch, reference), 'spp': metadata['spp'],
                                          'meanYOverReference': float((patch @ LUMA).mean() / (reference @ LUMA).mean())}
                bounds = REFERENCE_ROIS['lens']['focus']
                full, _ = offline('lens', reference_dir, report, bounds)
                x0, y0, x1, y1 = bounds
                result['offlineFocus'] = rgb_error(full, image[y0:y1, x0:x1])
                if keep_preview:
                    np.savez_compressed(directory/mode/'focus-linear.npz', candidate=image[y0:y1,x0:x1], reference=full)
            if case == 'near' and box_reference is not None and not motion:
                if reference is None:
                    reference = reference_for('cornell', report, box_reference)
                result['offlineBox'] = {name: rgb_error(crop(reference, bounds), crop(image, bounds))
                                        for name, bounds in NEAR_REGIONS.items()}
                result['offlineRoomFrame'] = rgb_error(reference,image)
                panel = (540,110,680,890)
                result['offlineBoxLarge'] = dict(rgb_error(crop(reference,panel),crop(image,panel)),regionXYWH=panel)
                if keep_preview:
                    regions = {'box':(680,350,320,290), 'wall':NEAR_REGIONS['wall'], 'floor':NEAR_REGIONS['floor']}
                    np.savez_compressed(directory/mode/'room-details.npz',
                                        **{name:crop(image,bounds) for name,bounds in regions.items()},
                                        **{name+'XYWH':np.asarray(bounds) for name,bounds in regions.items()})
            if case == 'curved' and curved_reference is not None and not motion:
                from analyze_surface_replay import exr, reference_data
                source, _, info = reference_data('curved', curved_reference, report)
                x0,y0,x1,y1 = CURVED_ROI
                if reference is None:
                    reference = exr(source)
                result['offlineCurved'] = dict(rgb_error(reference, image[y0:y1,x0:x1]), spp=info['spp'])
                if keep_preview:
                    np.savez_compressed(directory/mode/'curved-linear.npz', image=image[y0:y1,x0:x1])

    control = modes[0]
    baseline = measurements[control]['scanline']
    comparisons = {}
    for mode in modes[1:]:
        candidate = measurements[mode]['scanline']
        if not motion and candidate and baseline and (baseline['beams'] == 0 or baseline['beams'] != candidate['beams'] or
                           baseline['inputFingerprint'] != candidate['inputFingerprint']):
            raise ValueError(f'Mismatched nonempty beam multiset: {control}/{mode}')
        per_frame = comparisons[mode] = {}
        for frame in frames:
            a, b = images[control][frame], images[mode][frame]
            match_camera(a['camera'], b['camera'])
            per_frame[frame] = {channel: rgb_error(a[channel], b[channel]) for channel in ('display', 'flux')
                                if a[channel] is not None and b[channel] is not None}
            if case == 'curved':
                x, y, right, bottom = CURVED_ROI
                per_frame[frame]['curvedReceiver'] = rgb_error(a['display'][y:bottom,x:right], b['display'][y:bottom,x:right])
    if len(modes) == 2:
        measurements['frames'] = comparisons[modes[1]]
    else:
        measurements['comparisons'] = comparisons
    if motion:
        for name in anchors:
            series_by_mode = {mode: np.stack([samples[mode][frame][name] for frame in frames]) for mode in modes}
            valid = np.logical_and.reduce([np.isfinite(series).all(axis=(0, 2)) for series in series_by_mode.values()])
            if valid.sum() < 24:
                raise ValueError(f'Insufficient matched world positions: {name}')
            if keep_preview and case=='near':
                np.savez_compressed(directory/f'{name}-world-motion.npz',frames=np.array(frames),world=anchors[name][valid],
                                    **{mode:series[:,valid].astype('f4') for mode,series in series_by_mode.items()})
            delta = {mode: np.diff(series[:,valid] @ LUMA, axis=0) for mode,series in series_by_mode.items()}
            p95 = lambda v: float(np.percentile(abs(v), 95))
            adjacent = [i for i,(a,b) in enumerate(zip(frames,frames[1:])) if b == a+1 and b <= LAST_MOVING_FRAME]
            stop_index = frames.index(LAST_MOVING_FRAME)
            held = {mode:values[stop_index+1:,valid] @ LUMA - (values[stop_index,valid] @ LUMA)[None,:]
                    for mode,values in series_by_mode.items()}
            measurements.setdefault('motion', {})[name] = {
                'matchedPoints': int(valid.sum()),
                'movingFramePairs': [[frames[i],frames[i+1]] for i in adjacent],
                'movingP95AbsDeltaY': {mode: p95(v[adjacent]) for mode,v in delta.items()},
                'movingResidualVsControlP95': {mode: p95(v[adjacent]-delta[control][adjacent]) for mode,v in delta.items()},
                'adjacentP95AbsDeltaY': {mode: p95(v[adjacent[-1]]) for mode,v in delta.items()},
                'adjacentResidualVsControlP95': {mode: p95(v[adjacent[-1]]-delta[control][adjacent[-1]]) for mode,v in delta.items()},
                'stoppedP95AbsDeltaY': {mode: p95(v[stop_index]) for mode,v in delta.items()},
                'heldFramesAfterStop': [f-LAST_MOVING_FRAME for f in frames[stop_index+1:]],
                'heldP95AbsDeltaY': {mode:[p95(sample) for sample in values] for mode,values in held.items()},
            }
        for mode in modes:
            for frame in frames[stop_index+1:]:
                match_camera(images[mode][LAST_MOVING_FRAME]['camera'],images[mode][frame]['camera'])
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('quality', 'work', 'gpu', 'window', 'window-motion', 'motion'), required=True)
    parser.add_argument('--cases', nargs='+', choices=CASES, required=True)
    parser.add_argument('--modes', nargs='+', choices=(*MODES, *ENGINE_CONTROLS))
    parser.add_argument('--scales', nargs='+', type=float, default=(1.,))
    parser.add_argument('--seeds', nargs='+', type=int, default=(1337,))
    parser.add_argument('--frames', type=int, default=44)
    parser.add_argument('--split-depth', type=int, choices=(0,1,*range(3,13)), default=6)
    parser.add_argument('--roulette', type=int, choices=(1,2,3), default=3)
    parser.add_argument('--work-mode', type=int, choices=(48,49,50,52,54,56,560,561,568), default=48,
                        help='Transport control 48; add 1 for bounds, 2 for material hit groups, 4 for reordering, 8 for inline tracing or 512 for optical geometry.')
    parser.add_argument('--offline', type=Path)
    parser.add_argument('--box-reference', type=Path)
    curved_reference = ROOT/'output/SSPM-Surface-Replay-20261112'
    parser.add_argument('--curved-reference', type=Path,
                        default=curved_reference if (curved_reference/'curved-reference/reference.json').is_file() else None)
    args = parser.parse_args()
    modes = tuple(args.modes or (('scanline',) if args.phase == 'work' else ('pixel', 'scanline')))
    out = args.output.resolve()
    if (out.exists() or not out.is_relative_to(ROOT/'output') or any(not .5 <= scale <= 4 for scale in args.scales)
            or (args.phase in ('gpu', 'window', 'window-motion') and args.frames <= WARMUP+1)
            or (args.phase == 'motion' and not set(args.cases) <= {'near','lens'}) or len(set(modes)) != len(modes)
            or (set(modes).intersection(ENGINE_CONTROLS) and (args.phase in ('gpu', 'work') or list(args.scales) != [1.]))
            or (args.phase in ('quality', 'motion') and len(modes) < 2)):
        parser.error('Use a fresh output directory, beam scales 0.5..4 and distinct modes. Motion supports near and lens.')
    out.mkdir(parents=True)
    shader_dir = RUNTIME/'shaders/HRender/Shaders/SSPM'
    summary = {'phase': args.phase, 'modes': modes, 'resolution': SIZE, 'photonCount': PHOTON_COUNT, 'maxBounces': 24,
               'warmupFrames': WARMUP, 'seeds': args.seeds, 'workMode': args.work_mode,
               'splitDepth': args.split_depth, 'roulette': args.roulette,
               'executableSha256': sha256(RUNTIME/'HRenderNew.exe'),
               'shaderSha256': sha256(shader_dir/'CausticScanline.slang'),
               'includeSha256': {name: sha256(shader_dir/name) for name in ('ScreenFootprintGroups.slangh', 'ScreenFootprintTiles.slangh',
                                  'ScreenFootprintBands.slangh', 'ScreenFootprintCells.slangh', 'CausticBeamRecord.slangh',
                                  'Generate.rt.slang', 'WorldFootprint.slangh')},
               'cases': {}}
    if (shader_dir/'ScreenImpactPyramid.slangh').is_file():
        summary['includeSha256']['ScreenImpactPyramid.slangh'] = sha256(shader_dir/'ScreenImpactPyramid.slangh')
    if (shader_dir/'ScreenOpticalSpans.slangh').is_file():
        summary['includeSha256']['ScreenOpticalSpans.slangh'] = sha256(shader_dir/'ScreenOpticalSpans.slangh')
    if any(MODES.get(mode,0) >= 33 for mode in modes):
        for name in ('ScreenReceiverField.slangh', 'Boundary.slangh', 'SplitSplat.cs.slang'):
            summary['includeSha256'][name] = sha256(shader_dir/name)
    if 'receiver-field-probes' in modes:
        summary['includeSha256']['ScreenFieldProbe.slangh'] = sha256(shader_dir/'ScreenFieldProbe.slangh')
    for case in args.cases:
        scene, focal = fixture(case, out)
        for scale in args.scales:
            for seed in args.seeds:
                label = f'{case}-{scale:g}-{seed}'
                print(label, flush=True)
                directory = out/label
                directory.mkdir()
                if args.phase in ('quality', 'motion'):
                    result = paired_images(directory, case, scene, focal, scale, seed, modes, args.phase == 'motion',
                                           args.offline, args.box_reference, args.curved_reference,
                                           scale == 1 and seed == args.seeds[0], args.work_mode, args.split_depth, args.roulette)
                else:
                    order = modes if len(summary['cases']) % 2 == 0 else modes[::-1]
                    result = {mode: run(directory/mode, command(scene, focal, mode, scale, seed, case, args.work_mode, args.split_depth, args.roulette), mode,
                                        1 if args.phase == 'work' else args.frames, args.phase)[0] for mode in order}
                    for mode in modes[1:]:
                        check_camera(result[modes[0]]['camera'], result[mode]['camera'])
                        if mode in MODES and modes[0] in MODES:
                            control, candidate = (result[m]['scanline'] for m in (modes[0], mode))
                            if control['beams'] != candidate['beams']:
                                raise ValueError(f'Mismatched beam counts: {label}')
                            if args.phase == 'work' and control['inputFingerprint'] != candidate['inputFingerprint']:
                                raise ValueError(f'Mismatched beam fingerprint: {label}')
                summary['cases'][label] = result
                save_json(out/'summary.json', summary)


if __name__ == '__main__':
    main()
