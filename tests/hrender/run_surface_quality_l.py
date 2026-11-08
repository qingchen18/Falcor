"""Paired static, GPU timing and surface-registered motion checks for the L halo pass."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from run_surface_boundary_c2 import provenance
from run_surface_flux_c1 import ROOT, rgba, run, save
from run_surface_quality_k import LUMA, REGIONS, crop, relative_l2, save_preview, scene_for, settings, verify
from analyze_images import read


def launch(out, name, mode, pose, scene, *, extra=(), **kwargs):
    options = settings(mode if mode == 'J512' else 'K', pose)
    if mode == 'L':
        options += ['--game-global-page-halo']
    report, captures = run(out, name, scene=scene, extra=options + list(extra), **kwargs)
    verify(report, mode if mode == 'J512' else 'K')
    assert report['gameS2']['globalPageHalo'] == (mode == 'L')
    return report, captures


def receiver_counts(report):
    b = report['surfaceBoundary']
    return {key: b[key] for key in ('requestedPatches', 'capacityOverflow', 'planeSlotCollisions',
                                    'validReceiverCells', 'cellsWithPhotonFlux')}


def clear_captures(out):
    captures = (out / 'rolling').resolve()
    assert captures.parent == out.resolve() and captures.name == 'rolling'
    assert captures.is_relative_to((ROOT / 'output').resolve())
    shutil.rmtree(captures)


def timing(out, poses):
    results = {}
    for pose in poses:
        scene = scene_for(out, pose)
        for repeat, order in enumerate([('K', 'L'), ('L', 'K')]):
            for mode in order:
                name = f'{pose}-{mode}-{repeat + 1}'
                report, _ = launch(out, name, mode, pose, scene, frames=48, capture=False,
                                   extra=['--profile-gpu', '--benchmark-warmup', '12'])
                rows = [r for r in report['performance']['sspmStages'] if r['frame'] > 12]
                assert len(rows) == 36
                stages = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key.endswith('Ms')}
                results[name] = {'stagesMeanMs': stages, 'sspmMeanMs': sum(stages.values()),
                                 'counts': receiver_counts(report)}
                save(out / 'timing.json', results)


def quality(out, poses):
    results = {}
    for pose in poses:
        scene = scene_for(out, pose)
        for component in (['full', 'indirect'] if pose == 'small' else ['full']):
            control = None
            for mode in ('K', 'L'):
                name = f'{pose}-{mode}-{component}'
                extra = ['--global-only', '--game-global-component', '2'] if component == 'indirect' else []
                report, captures = launch(out, name, mode, pose, scene, extra=extra,
                                          channels=['finalOutput', 'gPhotonImage'])
                image = read(captures / 'finalOutput.exr')
                status = rgba(captures / 'gPhotonImage.exr')[..., 3].astype(np.uint32)
                save_preview(out, name, image)
                result = {'counts': receiver_counts(report), 'camera': report['camera'],
                          'seed': report['photonNoiseReduction']['photonSeed'],
                          'nearPixels': int(((status & 64) != 0).sum())}
                results[name] = result
                if control is None:
                    control = image, status, result
                else:
                    baseline, baseline_status, baseline_result = control
                    assert result['camera'] == baseline_result['camera'] and result['seed'] == baseline_result['seed']
                    result['versusK'] = {
                        'relativeL2RGB': relative_l2(image, baseline),
                        'changedNearPixels': int((((status ^ baseline_status) & 64) != 0).sum()),
                        'newZeroPixels': int(((image.max(-1) == 0) & (baseline.max(-1) > 0)).sum()),
                        'regions': {key: relative_l2(crop(image, bounds), crop(baseline, bounds))
                                    for key, bounds in REGIONS.get(pose, {}).items()},
                    }
                clear_captures(out)
                save(out / 'quality.json', results)


def match_samples(anchors, position, paths, instances, rgb):
    pixels, points, signatures, instance_ids = anchors
    dy, dx = np.mgrid[-32:33, -32:33].reshape(2, -1)
    colors = np.full((len(points), 3), np.nan, dtype=np.float32)
    for start in range(0, len(points), 64):
        rows = slice(start, start + 64)
        y = np.clip(pixels[rows, 0, None] + dy, 0, position.shape[0] - 1)
        x = np.clip(pixels[rows, 1, None] + dx, 0, position.shape[1] - 1)
        hit = position[y, x]
        distance2 = np.square(hit[..., :3] - points[rows, None, :]).sum(axis=-1)
        matches = ((hit[..., 3] > .5) & (instances[y, x] == instance_ids[rows, None]) &
                   np.all(paths[y, x] == signatures[rows, None, :], axis=-1))
        distance2[~matches] = np.inf
        closest = distance2.argmin(axis=1)
        idx = np.arange(len(closest))
        picked = rgb[y[idx, closest], x[idx, closest]]
        picked[distance2[idx, closest] > .0015**2] = np.nan
        colors[rows] = picked
    return colors


def motion(out, _poses, modes=('K', 'L'), runner=launch):
    scene = scene_for(out, 'small')
    frames = [1, 2, 3, 4, 8]
    channels = ['finalOutput', 'gPosW', 'gPathInfo', 'sspmTerminalSurface']
    results = {}
    for path, step in [('yaw', ['--camera-step-yaw', '.0015']), ('forward', ['--camera-step-z', '-.006'])]:
        series = {}
        for mode in modes:
            name = f'{path}-{mode}'
            report, captures = runner(out, name, mode, 'small', scene, frames=frames[-1], channels=channels,
                                      extra=step + ['--camera-motion-start-frame', '2', '--camera-motion-end-frame', '4',
                                                    '--capture-frames', '1,2,3,4'])
            anchors = {}
            samples = {key: [] for key in REGIONS['small']}
            counts, cameras = [], []
            for frame in frames:
                folder = captures if frame == frames[-1] else captures / f'frame-{frame}'
                row = report if frame == frames[-1] else json.loads((folder / 'result.json').read_text(encoding='utf-8'))
                rgb = read(folder / 'finalOutput.exr')
                position = rgba(folder / 'gPosW.exr')
                paths = rgba(folder / 'gPathInfo.exr')[..., [0, 2]]
                instances = np.fromfile(folder / 'sspmTerminalSurface.bin', dtype='<u4').reshape(1080, 1920, 2)[..., 0]
                if frame == 1:
                    for key, (left, top, right, bottom) in REGIONS['small'].items():
                        y, x = np.mgrid[top:bottom:8, left:right:8].reshape(2, -1)
                        valid = (position[y, x, 3] > .5) & (paths[y, x, 1] > 0)
                        y, x = y[valid], x[valid]
                        anchors[key] = np.column_stack([y, x]), position[y, x, :3], paths[y, x], instances[y, x]
                for key, anchor in anchors.items():
                    samples[key].append(match_samples(anchor, position, paths, instances, rgb))
                counts.append(receiver_counts(row))
                cameras.append(row['camera']['viewProjectionIndexedRows'])
                if frame == 4:
                    save_preview(out, name, rgb)
            assert cameras[0] != cameras[3] and cameras[3] == cameras[4]
            series[mode] = {key: np.stack(values) for key, values in samples.items()}
            results[name] = {'counts': counts, 'cameras': cameras, 'regions': {}}
            clear_captures(out)

        assert results[f'{path}-{modes[0]}']['cameras'] == results[f'{path}-{modes[1]}']['cameras']
        for key in REGIONS['small']:
            valid = np.isfinite(series[modes[0]][key]).all(axis=(0, 2)) & np.isfinite(series[modes[1]][key]).all(axis=(0, 2))
            assert valid.sum() >= 50, (path, key, int(valid.sum()))
            for mode in modes:
                rgb = series[mode][key][:, valid]
                luma = rgb @ LUMA
                chroma = rgb[..., [0, 2]] - rgb[..., 1, None]
                results[f'{path}-{mode}']['regions'][key] = {
                    'matchedPoints': int(valid.sum()),
                    'movingP95DeltaY': float(np.percentile(np.abs(np.diff(luma[:4], axis=0)), 95)),
                    'movingRmsChroma': float(np.sqrt(np.square(np.diff(chroma[:4], axis=0)).mean())),
                    'heldMaxDeltaRGB': float(np.abs(rgb[-1] - rgb[-2]).max()),
                }
        save(out / 'motion.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=['timing', 'quality', 'motion'], required=True)
    parser.add_argument('--poses', nargs='+', choices=['front', 'small', 'large'], default=['front', 'small', 'large'])
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to((ROOT / 'output').resolve()):
        parser.error('Use a new directory under HRenderNew/output.')
    out.mkdir(parents=True, exist_ok=False)
    provenance(out, args.phase)
    globals()[args.phase](out, args.poses)
