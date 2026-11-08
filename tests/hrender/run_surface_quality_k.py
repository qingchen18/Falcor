"""Isolate the two reported SSPM regressions at the original camera poses."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from run_adaptive_guiding import fixture
from run_surface_boundary_c2 import clear_rolling, provenance
from run_surface_flux_c1 import ROOT, SEEDS, rgba, run, save
from run_surface_flux_field_j import check, options
from analyze_images import read, srgb


USER_CAMERAS = {
    'small': ((.9840, .7378, 2.8409), (.6788, .5143, 1.9152), (.0003, 1., .0009)),
    'large': ((1.0279, .7225, .4523), (.1831, .6001, -.0687), (0., 1., 0.)),
}
REGIONS = {
    'small': {'boxFront': (1000, 505, 1280, 792), 'boxSide': (1365, 510, 1505, 800),
              'wall': (1070, 140, 1620, 370), 'floor': (625, 640, 777, 843)},
    'large': {'boxSide': (716, 315, 992, 981), 'wall': (1240, 160, 1780, 849)},
}
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
BASES = {'G': 0, 'J512': 512, 'K-caustic': 512, 'K-global': 512, 'K': 512}


def settings(mode, pose):
    args = options(BASES[mode], pose)
    if mode in {'K-caustic', 'K'}:
        args += ['--game-flux-field-fractional']
    if mode in {'K-global', 'K'}:
        args += ['--game-global-refracted-support']
    return args


def scene_for(out, pose):
    if pose == 'front':
        return ROOT / 'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'
    position, target, up = USER_CAMERAS[pose]
    return fixture(out, pose, position, target, up=up)


def verify(report, mode):
    check(report, BASES[mode])
    assert report['gameS2']['fluxFieldFractional'] == (mode in {'K-caustic', 'K'})
    assert report['gameS2']['globalRefractedSupport'] == (mode in {'K-global', 'K'})
    assert report['photonMaxBounces'] == 24


def crop(image, bounds):
    x, y, right, bottom = bounds
    return image[y:bottom, x:right]


def save_preview(out, label, rgb):
    assert np.isfinite(rgb).all() and rgb.min() >= 0
    Image.fromarray(srgb(rgb)).save(out / f'{label}.jpg', quality=95, subsampling=0)


def relative_l2(image, reference):
    return float(np.linalg.norm(image - reference) / max(np.linalg.norm(reference), 1e-8))


def gradient_error(image, reference):
    residual = image - reference
    squared = sum(np.square(np.diff(residual, axis=axis)).sum(dtype='f8') for axis in (0, 1))
    reference_squared = sum(np.square(np.diff(reference, axis=axis)).sum(dtype='f8') for axis in (0, 1))
    return float(np.sqrt(squared / max(reference_squared, 1e-16)))


def launch_global(out, label, mode, pose, scene, *, extra, **kwargs):
    report, temp = run(out, label, scene=scene, extra=settings(mode, pose) + extra, **kwargs)
    verify(report, mode)
    return report, temp


def global_quality(out, modes, *, runner=launch_global, cleanup=clear_rolling):
    pose = 'small'
    scene = scene_for(out, pose)
    seeds = SEEDS[:4]
    results = {}
    for mode in modes:
        extra = ['--global-only', '--game-global-component', '2',
            '--game-evidence-seeds', ','.join(map(str, seeds)), '--capture-frames', '1,2,3']
        label = f'{pose}-{mode}-indirect'
        report, temp = runner(out, label, mode, pose, scene, frames=len(seeds), extra=extra,
                              channels=['finalOutput', 'gPhotonImage'])
        samples = {key: [] for key in REGIONS[pose]}
        for index, seed in enumerate(seeds, start=1):
            folder = temp if index == len(seeds) else temp / f'frame-{index}'
            row = report if index == len(seeds) else json.loads((folder / 'result.json').read_text(encoding='utf-8'))
            assert row['photonNoiseReduction']['photonSeed'] == seed
            rgb = read(folder / 'finalOutput.exr')
            assert np.isfinite(rgb).all() and rgb.min() >= 0
            for key, bounds in REGIONS[pose].items():
                samples[key].append(crop(rgb, bounds).copy())
            if index == 1:
                save_preview(out, label, rgb)
        status = rgba(temp / 'gPhotonImage.exr')[..., 3].astype(np.uint32)
        regions = {}
        for key, frames in samples.items():
            rgb = np.stack(frames)
            rg = rgb[..., 0] - rgb[..., 1]
            bg = rgb[..., 2] - rgb[..., 1]
            regions[key] = {
                'meanRGB': rgb.mean(axis=(0, 1, 2), dtype='f8').tolist(),
                'seedSigmaChroma': float(np.sqrt((rg.var(0, ddof=1) + bg.var(0, ddof=1)).mean())),
                'nearChartFraction': float(((crop(status, REGIONS[pose][key]) & 64) != 0).mean()),
            }
        results[mode] = {'regions': regions, 'surfaceBoundary': report['surfaceBoundary']}
        cleanup(out)
        save(out / 'global-quality.json', {'seeds': seeds, 'regions': REGIONS[pose], 'results': results})


def caustic_quality(out, pose_list):
    results = {}
    for pose in pose_list:
        scene = scene_for(out, pose)
        base = None
        results[pose] = {}
        for mode in ['G', 'J512', 'K-caustic']:
            label = f'{pose}-{mode}-caustic'
            report, temp = run(out, label, scene=scene, extra=settings(mode, pose) + ['--caustic-only'])
            verify(report, mode)
            rgb = read(temp / 'finalOutput.exr')
            save_preview(out, label, rgb)
            if base is None:
                base = rgb
                beam_count = report['surfaceBoundary']['beamRecordsDrawn']
                camera = report['camera']
            assert report['camera'] == camera
            assert report['surfaceBoundary']['beamRecordsDrawn'] == beam_count
            regions = {}
            for key, bounds in REGIONS[pose].items():
                y = crop(rgb, bounds) @ LUMA
                ref = crop(base, bounds) @ LUMA
                regions[key] = {'relativeL2Y': relative_l2(y, ref),
                                'relativeGradientL2Y': gradient_error(y, ref),
                                'meanY': float(y.mean())}
            results[pose][mode] = {'relativeL2RGB': relative_l2(rgb, base), 'regions': regions,
                                   'surfaceBoundary': report['surfaceBoundary']}
            clear_rolling(out)
            save(out / 'caustic-quality.json', results)


def full_frames(out, pose_list, modes):
    for pose in pose_list:
        scene = scene_for(out, pose)
        for mode in modes:
            label = f'{pose}-{mode}-full'
            report, temp = run(out, label, scene=scene, extra=settings(mode, pose))
            verify(report, mode)
            save_preview(out, label, read(temp / 'finalOutput.exr'))
            clear_rolling(out)


def performance(out, pose_list, modes, save_frame):
    results = {}
    for pose in pose_list:
        scene = scene_for(out, pose)
        for mode in modes:
            label = f'{pose}-{mode}-timing'
            extra = settings(mode, pose) + ['--profile-gpu', '--benchmark-warmup', '12']
            report, temp = run(out, label, scene=scene, extra=extra, frames=48, capture=save_frame)
            verify(report, mode)
            rows = [row for row in report['performance']['sspmStages'] if row['frame'] > 12]
            means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k.endswith('Ms')}
            results[label] = {'samples': len(rows), 'stagesMeanMs': means, 'sspmMeanMs': sum(means.values()),
                              'scatterMeanMs': float(np.mean([r['fluxFieldSubstages']['scatterMs'] for r in rows]))}
            if save_frame:
                save_preview(out, f'{pose}-{mode}-full', read(temp / 'finalOutput.exr'))
                clear_rolling(out)
            save(out / 'performance.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=['global', 'caustic', 'full', 'performance'], required=True)
    parser.add_argument('--poses', nargs='+', choices=['front', *USER_CAMERAS], default=list(USER_CAMERAS))
    parser.add_argument('--modes', nargs='+', choices=list(BASES)[1:])
    parser.add_argument('--save-frame', action='store_true', help='Save the last timed frame.')
    args = parser.parse_args()
    if args.phase == 'caustic' and 'front' in args.poses:
        parser.error('Caustic quality requires one of the two user camera poses.')
    args.output.mkdir(parents=True, exist_ok=False)
    provenance(args.output, args.phase)
    if args.phase == 'global':
        global_quality(args.output, args.modes or ['J512', 'K-global'])
    elif args.phase == 'caustic':
        caustic_quality(args.output, args.poses)
    elif args.phase == 'full':
        full_frames(args.output, args.poses, args.modes or ['J512', 'K'])
    else:
        performance(args.output, args.poses, args.modes or ['J512', 'K'], args.save_frame)


if __name__ == '__main__':
    main()
