"""Check surface scatter image parity and stationary/translated/rotated receiver stability."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

from capture_sspm_paper import NEAR_REGIONS, crop, match_camera
from run_fixed_budget_density import ROOT, RUNTIME, read_json, save_json, sha256
from run_surface_flux_c1 import read, rgba
from run_surface_global_c import reproject
from run_surface_scatter import CASES, FIELD_MODES, SEED, render_args, scene_for, verify_game_settings


LUMA = np.asarray((.2126, .7152, .0722))
SNAPSHOTS = (1, 8, 9, 24, 25, 33, 40, 41)
LAST_MOVING_FRAME = 33
CHANNELS = ('finalOutput', 'gPosW')


def capture(output, scratch, case, scene, focal, mode, path, component, max_bounces=24, seed=SEED):
    args = render_args(case, scene, focal, mode, max_bounces)
    args[args.index('--seed')+1] = str(seed)
    cmd = [str(RUNTIME/'HRenderNew.exe'), *args, '--headless', '--capture-no-raw', '--capture-dir', str(scratch),
           '--report', str(output/'result.json')]
    if component == 'caustic':
        cmd += ['--caustic-only']
    if component in ('direct', 'indirect'):
        cmd += ['--global-only', '--game-global-component', '1' if component == 'direct' else '2']
    if path == 'static':
        cmd += ['--frames', '1', '--capture-channels', 'finalOutput']
    else:
        cmd += ['--frames', str(SNAPSHOTS[-1]), '--capture-channels', ','.join(CHANNELS),
                '--capture-frames', ','.join(map(str, SNAPSHOTS[:-1])), '--camera-motion-start-frame', '2',
                '--camera-motion-end-frame', str(LAST_MOVING_FRAME)]
        if path == 'forward':
            cmd += ['--camera-step-z', '-.006']
        elif path == 'yaw':
            cmd += ['--camera-step-yaw', '.003']
    save_json(output/'command.json', cmd)
    with (output/'console.log').open('wb') as log:
        subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    report = read_json(output/'result.json')
    assert report['success'] and (report['width'], report['height']) == (1920, 1080)
    assert report['photonCount'] == 2600000 and report['photonMaxBounces'] == max_bounces
    assert not report['denoise'] and not report['vrEnabled']
    assert not report['photonNoiseReduction']['radianceHistory'] and not report['photonNoiseReduction']['imageDenoising']
    assert report['photonNoiseReduction']['photonSeed'] == seed
    if component in ('direct', 'indirect'):
        assert report['enableGlobal'] and not report['enableCaustic']
        assert report['globalComponent'] == (1 if component == 'direct' else 2)
    verify_game_settings(report, mode)
    return report


def rgb_error(control, candidate):
    error = candidate - control
    c_y, t_y = control @ LUMA, candidate @ LUMA
    return {'relativeL2': float(np.linalg.norm(error) / max(float(np.linalg.norm(control)), 1e-20)),
            'controlMeanY': float(c_y.mean()), 'candidateMeanY': float(t_y.mean()),
            'p95AbsDeltaY': float(np.percentile(np.abs(c_y-t_y), 95)),
            'newNearBlackPixels': int(np.count_nonzero((c_y > 1e-5) & (t_y <= 1e-6)))}


def preview_error(control_path, candidate_path):
    with Image.open(control_path) as image:
        control = np.asarray(image.convert('RGB'), dtype=np.int16)
    with Image.open(candidate_path) as image:
        candidate = np.asarray(image.convert('RGB'), dtype=np.int16)
    delta = np.abs(candidate-control).max(axis=2)
    return {'maxCodeDelta': int(delta.max()), 'pixelsWithAtLeastTwoCodesDelta': int(np.count_nonzero(delta >= 2)),
            'newBlackPixelsFromAtLeastTwoCodes': int(np.count_nonzero((control.max(axis=2) >= 2) & (candidate.max(axis=2) == 0)))}


def static(output, case, scene, focal, modes, component):
    result, reference, control_report = {}, None, None
    for mode in modes:
        run = output / mode
        run.mkdir()
        with tempfile.TemporaryDirectory(dir=output, prefix='raw-') as temp:
            scratch = Path(temp)
            report = capture(run, scratch, case, scene, focal, mode, 'static', component)
            image = read(scratch/'finalOutput.exr')
            shutil.copyfile(scratch/'desktop-preview.png', run/'single-frame.png')
        field = report['surfaceBoundary']['fluxField']
        if reference is None:
            reference, control_report = image, report
        match_camera(control_report['camera'], report['camera'])
        assert report['displayTransform'] == control_report['displayTransform']
        base_field = control_report['surfaceBoundary']['fluxField']
        assert field['acceptedBeams'] == base_field['acceptedBeams'] and field['terminalComplete'] == base_field['terminalComplete']
        result[mode] = {'fullImage': rgb_error(reference, image), 'field': field,
                        'display8Bit': preview_error(output/modes[0]/'single-frame.png', run/'single-frame.png'),
                        'nativeGlobalAtomic': report['surfaceBoundary'].get('planarGlobalNativeAtomic', False)}
        if case == 'near':
            result[mode]['nearRegions'] = {name: rgb_error(crop(reference, bounds), crop(image, bounds))
                                           for name, bounds in NEAR_REGIONS.items()}
    return result


def moving(output, scene, focal, modes, path):
    anchors, cameras, result, motion_samples = {}, {}, {}, {}
    for mode in modes:
        run = output / mode
        run.mkdir()
        series = {name: [] for name in NEAR_REGIONS}
        cameras[mode] = []
        with tempfile.TemporaryDirectory(dir=output, prefix='raw-') as temp:
            scratch = Path(temp)
            report = capture(run, scratch, 'near', scene, focal, mode, path, 'combined')
            for frame in SNAPSHOTS:
                folder = scratch if frame == SNAPSHOTS[-1] else scratch / f'frame-{frame}'
                snap = report if frame == SNAPSHOTS[-1] else read_json(folder/'result.json')
                matrix = np.asarray(snap['camera']['viewProjectionIndexedRows'])
                cameras[mode].append(matrix)
                image = read(folder/'finalOutput.exr')
                position = rgba(folder/'gPosW.exr')
                if not anchors:
                    for name, bounds in NEAR_REGIONS.items():
                        patch = crop(position, bounds)[::4, ::4].reshape(-1, 4)
                        anchor = patch[patch[:, 3] > .5].copy()
                        anchor[:, 3] = 1.
                        anchors[name] = anchor
                for name, anchor in anchors.items():
                    series[name].append(reproject(anchor, position, image, matrix))
                if frame == LAST_MOVING_FRAME:
                    shutil.copyfile(folder/'desktop-preview.png', run/'moving-frame.png')
            if path == 'still':
                assert np.allclose(cameras[mode][0], cameras[mode][-1])
            else:
                assert not np.allclose(cameras[mode][0], cameras[mode][-3])
                assert np.allclose(cameras[mode][-3], cameras[mode][-1])
        motion_samples[mode] = {name: np.stack(samples) for name, samples in series.items()}
        assert np.allclose(cameras[mode], cameras[modes[0]])
    for name in anchors:
        controls = motion_samples[modes[0]][name]
        shared = np.logical_and.reduce([np.isfinite(motion_samples[mode][name]).all(axis=(0, 2)) for mode in modes])
        count = int(shared.sum())
        if count < 24:
            raise ValueError(f'Insufficient matched world points for {path}/{name}: {count}')
        for mode in modes:
            image = motion_samples[mode][name][:, shared]
            y = image @ LUMA
            moving_delta = np.abs(y[[2, 4]] - y[[1, 3]])
            held_delta = y[-1]-y[-2]
            result.setdefault(mode, {})[name] = {'matchedWorldPoints': count,
                'movingP95AbsDeltaY': float(np.percentile(moving_delta, 95)),
                'heldRmsY': float(np.sqrt(np.mean(held_delta**2))),
                'versusControl': rgb_error(controls[:, shared], image)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variants', nargs='+', choices=tuple(k for k in FIELD_MODES if k != 'classic'), required=True)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=('near', 'lens'))
    parser.add_argument('--motion', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'output') or 'o256' in args.variants or len(set(args.variants)) != len(args.variants):
        parser.error('Choose distinct candidates and a fresh project output directory.')
    out.mkdir(parents=True)
    modes = ('o256', *args.variants)
    result = {'executableSha256': sha256(RUNTIME/'HRenderNew.exe'), 'snapshots': SNAPSHOTS,
              'lastMovingFrame': LAST_MOVING_FRAME, 'regionsXYWH': NEAR_REGIONS, 'static': {}, 'motion': {}}
    for case in args.cases:
        scene, focal = scene_for(case, out)
        for component in ('combined', 'caustic') if case == 'lens' else ('combined',):
            name = f'{case}-{component}'
            print(name, flush=True)
            (out/name).mkdir()
            result['static'][name] = static(out/name, case, scene, focal, modes, component)
            save_json(out/'summary.json', result)
    if args.motion:
        directory = out/'movement'
        directory.mkdir()
        scene, focal = scene_for('near', directory)
        for path in ('still', 'forward', 'yaw'):
            print(path, flush=True)
            (directory/path).mkdir()
            result['motion'][path] = moving(directory/path, scene, focal, modes, path)
            save_json(out/'summary.json', result)


if __name__ == '__main__':
    main()
