"""Pair three GPU density estimates on one frame, or profile the full GPU render."""

import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from fixed_budget_density import LUMA, NORMAL_MIN, PHOTON, TERMINAL, analyze_roi, roi_photons, row_dot, row_square, unit
from run_fixed_budget_density import DIMENSIONS, OUTPUT, PHOTON_COUNT, ROOT, RUNTIME, case_scene, read_json, save_json, sha256


PROBES = {'cornell': (832, 472, 32, 32), 'lens': (1104, 752, 32, 32), 'sms': (1104, 480, 32, 32)}
VARIANTS = {'independent': (.5, False, 0), 'cooperative': (.5, True, 0), 'wide': (1., True, 0),
            'grid': (.5, False, 1), 'grid-wide': (1., False, 1), 'packed': (.5, False, 2)}


def render(directory, case, mode, seed, variant, frames, warmup, samples, phase, pool=False, camera=0,
           adaptive=False, roulette=False, roi=None):
    directory.mkdir()
    scene, focal = case_scene(case, directory)
    exe = RUNTIME / 'HRenderNew.exe'
    capture = directory / 'scratch'
    scale, cooperative, index = VARIANTS[variant]
    command = [str(exe), '--renderer', 'sspm-realtime', '--headless', '--frames', str(frames),
               '--width', str(DIMENSIONS[0]), '--height', str(DIMENSIONS[1]), '--realtime-mode', '1',
               '--quality-no-jitter', '--no-nrd', '--photon-count', str(PHOTON_COUNT), '--photon-max-bounces', '24',
               '--seed', str(seed), '--scene', str(scene), '--camera-focal-length', focal,
               '--realtime-density-gpu', str(mode), '--realtime-density-cell-scale', str(scale),
               '--realtime-density-samples', str(samples), '--report', str(directory / 'report.json')]
    if cooperative:
        command.append('--realtime-density-cooperative')
    if index:
        command += ['--realtime-density-index', str(index)]
    if pool:
        command.append('--realtime-density-pool')
    if camera:
        command += ['--realtime-camera-policy', str(camera)]
    if adaptive:
        command.append('--realtime-density-adaptive')
    if roulette:
        command.append('--realtime-density-early-roulette')
    if roi is not None:
        command += ['--realtime-density-probe', ','.join(map(str, roi))]
    if phase == 'quality':
        command += ['--capture-dir', str(capture)]
        if variant != 'cooperative':
            command.append('--realtime-density-inputs')
    else:
        command += ['--profile-gpu', '--benchmark-warmup', str(warmup)]
    save_json(directory / 'command.json', command)
    print(directory.name, flush=True)
    with (directory / 'console.log').open('wb') as log:
        proc = subprocess.run(command, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, timeout=300)
    if proc.returncode:
        raise RuntimeError(f'HRenderNew exited with {proc.returncode}. See {directory / "console.log"}')
    report = read_json(directory / 'report.json')
    gpu = report['realtimeSspm']
    if (not report['success'] or report['frames'] != frames or (report['width'], report['height']) != DIMENSIONS or
            report['denoise'] or report['vrEnabled'] or gpu['imageDenoisingExecuted'] or gpu['radianceHistoryRead'] or
            gpu['stored'] != gpu['indexedPhotons'] or gpu['emitted'] != PHOTON_COUNT or gpu['stickyFailureBits'] or
            gpu['maxBounces'] != 24 or gpu['mode'] != mode or gpu['samplesPerComponent'] != samples or
            gpu['cellScale'] != scale or gpu['cooperative'] != cooperative or gpu.get('index', 0) != index or
            gpu.get('proposalPool', False) != pool or gpu.get('cameraPolicy', 0) != camera or
            gpu.get('adaptiveCaustic', False) != adaptive or gpu.get('earlyDiffuseRoulette', False) != roulette or
            gpu['roiXYWH'] != list(roi or (0, 0, 0, 0)) or gpu.get('gatherTimingRoi', False) != (phase == 'performance' and roi is not None)):
        raise ValueError(f'Invalid GPU capture contract for {directory}')
    return report


def cpu_reference(capture, report, roi):
    x, y, width, height = roi
    w, h = DIMENSIONS
    records = np.fromfile(capture / 'photons.bin', dtype=PHOTON)
    if len(records) != report['realtimeSspm']['stored']:
        raise ValueError('Raw photon record count differs from the range index')
    terminals = np.empty((2, height, width), dtype=TERMINAL)
    with (capture / 'terminals.bin').open('rb') as file:
        for branch in range(2):
            for row in range(height):
                file.seek(((branch * h + y + row) * w + x) * TERMINAL.itemsize)
                terminals[branch, row] = np.fromfile(file, dtype=TERMINAL, count=width)
    rect = (x, y, x + width, y + height)
    camera = np.array(report['camera']['viewProjectionIndexedRows'], dtype='f8')
    radii = tuple(report['densityInputs'][key] for key in ('radiusC', 'radiusG'))
    if report['realtimeSspm'].get('adaptiveCaustic', False):
        return adaptive_reference(records, terminals, radii, report['realtimeSspm']['cellScale'])
    _, images, emission = analyze_roi(records, terminals, rect, camera, np.array(DIMENSIONS), radii, 4)
    return images['exact'], emission


def adaptive_reference(records, terminals, radii, scale):
    """Enumerate the variable-bandwidth density without GPU range bounds or sampling."""
    exact = np.zeros((2, *terminals.shape[1:], 3))
    valid = terminals['position'][..., 3] != 0
    if not valid.any():
        return exact, terminals['emission'][..., :3].sum(axis=0, dtype='f8')
    positions = terminals['position'][..., :3][valid].astype('f8')
    selected = roi_photons(records, positions, max(radii) * (1.001 + scale))
    kind = (selected['kind'] & 2) != 0
    for c, component in enumerate((kind, ~kind)):
        photons = selected[component]
        if not len(photons):
            continue
        position = photons['position'].astype('f8')
        normal = unit(photons['normal'].astype('f8'))
        flux = .5 * photons['power'].astype('f8')
        key = np.column_stack((photons['surface'], (photons['kind'] >> 2) & 1))
        radius = radii[c]
        bandwidth = np.full(len(photons), radius)
        if c == 0:
            cells = np.floor(photons['position'] / np.float32(radius * scale)).astype(np.int32)
            _, cell_ids, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
            low = np.full((len(counts), 3), 0xffffffff, dtype='u4')
            high = np.zeros_like(low)
            np.minimum.at(low, cell_ids, key)
            np.maximum.at(high, cell_ids, key)
            pure = np.all(low == high, axis=1)
            expected = counts * np.pi / scale**2
            factor = np.clip(np.sqrt(96. / np.maximum(96., expected)), .2, 1.)
            bandwidth *= np.where(pure, factor, 1.)[cell_ids]
        axis = int(np.argmax(np.ptp(position, axis=0)))
        order = np.argsort(position[:, axis])
        axis_coordinates = position[order, axis]
        for branch, y, x in zip(*np.nonzero(valid)):
            t = terminals[branch, y, x]
            origin = t['position'][:3].astype('f8')
            tangent_normal = unit(t['normal'][None, :3].astype('f8'))[0]
            receiver = np.r_[t['key'][:2], np.uint32(t['albedo'][3]) & 1]
            reach = radius * 1.001
            lo, hi = np.searchsorted(axis_coordinates, [origin[axis] - reach, origin[axis] + reach])
            ids = order[lo:hi]
            ids = ids[np.all(key[ids] == receiver, axis=1)]
            delta = position[ids] - origin
            gap = row_dot(delta, tangent_normal)
            support = bandwidth[ids]
            accept = (np.abs(gap) <= .01 * support) & (row_dot(normal[ids], tangent_normal) >= NORMAL_MIN)
            radial = np.maximum(0., row_square(delta) - gap**2)
            weight = np.maximum(0., 1. - radial / support**2)**2 * (3. / (np.pi * support**2))
            throughput = t['throughput'][:3].astype('f8') * t['albedo'][:3].astype('f8') / np.pi
            exact[c, y, x] += ((weight * accept) @ flux[ids]) * throughput
    return exact, terminals['emission'][..., :3].sum(axis=0, dtype='f8')


def relative_l2(image, target):
    denominator = np.linalg.norm(target)
    return float(np.linalg.norm(image - target) / denominator) if denominator > 0 else None


def neighbor_correlation(error):
    left = np.concatenate((error[:, :-1].ravel(), error[:-1].ravel()))
    right = np.concatenate((error[:, 1:].ravel(), error[1:].ravel()))
    left -= left.mean()
    right -= right.mean()
    scale = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / scale) if scale > 0 else None


def comparison(path, case, samples, values, index):
    images = [values[:, :, i] + values[:, :, i + 1] + values[:, :, 6] if case == 'cornell' else values[:, :, i]
              for i in (0, 2, 4)]
    exposure = 1 if case == 'cornell' else .75 / max(float(np.percentile(images[0] @ LUMA, 95)), 1e-10)
    sheet = Image.new('RGB', (600, 230), '#18232c')
    labels = ImageDraw.Draw(sheet)
    h, w = values.shape[:2]
    labels.text((6, 5), f'{case}  /  {w} x {h} source pixels  /  m = {samples}', fill='white')
    labels_for_estimator = ('Stratified ranges', 'Moments + residual') if index else ('Importance', 'Shared residual')
    for i, (name, image) in enumerate(zip(('Full KDE', *labels_for_estimator), images)):
        x = 6 + 198 * i
        v = np.clip(image * exposure, 0, 1)
        v = np.where(v <= .0031308, 12.92 * v, 1.055 * v**(1 / 2.4) - .055)
        sheet.paste(Image.fromarray(np.uint8(v * 255 + .5)).resize((192, 192), Image.Resampling.NEAREST), (x, 22))
        labels.text((x, 215), name, fill='white')
    sheet.save(path)


def quality(directory, case, variant, seed, samples, pool=False, camera=0, references=None, adaptive=False, roulette=False, roi=None):
    capture = directory / 'scratch'
    try:
        roi = roi or PROBES[case]
        report = render(directory, case, 3, seed, variant, 1, 0, samples, 'quality', pool, camera, adaptive, roulette, roi)
        values = np.fromfile(capture / 'density-probe.bin', dtype='<f4').reshape(roi[3], roi[2], 7, 4)[..., :3].astype('f8')
        if not np.isfinite(values).all():
            raise ValueError('GPU probe contains non-finite RGB')
        parity = None
        exact = np.moveaxis(values[:, :, :2, :], 2, 0)
        if variant != 'cooperative':
            cpu, emission = cpu_reference(capture, report, roi)
            parity = [relative_l2(g, c) for g, c in zip(exact, cpu)]
            np.testing.assert_allclose(values[:, :, 6], emission, rtol=1e-5, atol=1e-7)
            for gpu, expected, error in zip(exact, cpu, parity):
                if (error is not None and error > 3e-4) or (error is None and np.any(np.abs(gpu) > 1e-8)):
                    raise ValueError(f'GPU exact parity error {error} for {directory}')
        result = {'gpu': report['realtimeSspm'], 'exactCpuRelativeL2CausticGlobal': parity,
                  'components': {}, 'neighborErrorCorrelation': {}}
        if references:
            from run_density_s2 import offline
            x, y, w, h = roi
            ref, details = offline(case, references, report, (x, y, x + w, y + h))
            if ref is not None:
                total = values[:, :, 0] + values[:, :, 1] + values[:, :, 6]
                estimate = values[:, :, 4] + values[:, :, 5] + values[:, :, 6]
                result['offlineReference'] = {'exactRelativeL2': relative_l2(total, ref),
                    'estimatedRelativeL2': relative_l2(estimate, ref),
                    'exactMeanYOverReference': float((total @ LUMA).sum() / (ref @ LUMA).sum()), 'reference': details}
                if case == 'lens':
                    ref_y = ref @ LUMA
                    _, x = np.unravel_index(np.argmax(ref_y), ref_y.shape)
                    profiles = [image[:, x] @ LUMA for image in (ref, total, estimate)]
                    result['offlineReference']['verticalHalfPeakWidthPx'] = [
                        int(np.count_nonzero(profile >= .5 * (profile.max() + profile.min()))) for profile in profiles]
        for c, component in enumerate(('caustic', 'global')):
            target = exact[c]
            result['components'][component] = {
                name: relative_l2(values[:, :, offset + c], target)
                for name, offset in (('importance', 2), ('residual', 4))
            }
            result['neighborErrorCorrelation'][component] = {
                name: neighbor_correlation((values[:, :, offset + c] - target) @ LUMA)
                for name, offset in (('importance', 2), ('residual', 4))
            }
        comparison(directory / 'comparison.png', case, samples, values, VARIANTS[variant][2])
        return result
    finally:
        if capture.exists():
            for file in ('photons.bin', 'terminals.bin', 'density-probe.bin'):
                (capture / file).unlink(missing_ok=True)
            capture.rmdir()


def performance(directory, case, variant, mode, seed, frames, warmup, samples, pool=False, camera=0,
                adaptive=False, roulette=False, roi=None):
    report = render(directory, case, mode, seed, variant, frames, warmup, samples, 'performance', pool, camera, adaptive, roulette, roi)
    gpu = report['realtimeSspm']
    timing = [row for row in gpu['stageGpuTimingFrames'] if warmup < row['frame'] <= frames]
    pipeline = [row['pipelineGpuMs'] for row in report['performance']['timingFrames'] if warmup < row['frame'] <= frames]
    if len(timing) != frames - warmup or len(pipeline) != len(timing):
        raise ValueError('Incomplete synchronized GPU timings')
    columns = {key: [row[key] for row in timing] for key in ('cameraMs', 'generationMs', 'binBuildMs', 'tileBuildMs', 'gatherMs', 'composeMs')}
    columns['indexAndGatherMs'] = [row['binBuildMs'] + row['tileBuildMs'] + row['gatherMs'] for row in timing]
    columns['pipelineGpuMs'] = pipeline
    return {'frames': len(timing), 'gpu': {k: v for k, v in gpu.items() if k != 'stageGpuTimingFrames'},
            'medianAndP95Ms': {key: np.percentile(v, [50, 95]).tolist() for key, v in columns.items()},
            'pipelineP99Ms': float(np.percentile(pipeline, 99))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('quality', 'performance'), required=True)
    parser.add_argument('--cases', choices=PROBES, nargs='+', default=list(PROBES))
    parser.add_argument('--variants', choices=VARIANTS, nargs='+', default=['independent', 'cooperative', 'wide'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[1337])
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--frames', type=int, default=30)
    parser.add_argument('--warmup', type=int, default=8)
    parser.add_argument('--pool', action='store_true')
    parser.add_argument('--camera', choices=range(5), type=int, default=0)
    parser.add_argument('--references', type=Path)
    parser.add_argument('--adaptive', action='store_true')
    parser.add_argument('--early-roulette', action='store_true')
    parser.add_argument('--roi', type=int, nargs=4, metavar=('X', 'Y', 'W', 'H'), help='Override the probe or time only this gather crop.')
    parser.add_argument('--modes', type=int, choices=(1, 2), nargs='+', default=(1, 2), help='Modes for performance runs.')
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(OUTPUT.resolve()) or out == OUTPUT.resolve() or out.exists():
        parser.error('--output must be a new subdirectory in the project output folder')
    if args.samples not in range(1, 129) or not 2 <= args.warmup < args.frames <= 1000:
        parser.error('Expected a valid sample count and at least two warmup frames')
    if (args.pool or args.adaptive or args.early_roulette) and any(not VARIANTS[variant][2] for variant in args.variants):
        parser.error('Proposal pooling, adaptive support and early roulette require a local index')
    if args.roi and args.phase == 'performance':
        x, y, w, h = args.roi
        if any(not VARIANTS[variant][2] for variant in args.variants) or x % 8 or y % 4 or w % 8 or h % 4:
            parser.error('Timing crops require a local index and whole 8x4 tiles')
    if shutil.disk_usage(OUTPUT).free < 5 * 1024**3:
        parser.error('GPU experiment requires at least 5 GiB of free project disk space')
    out.mkdir(parents=True)
    shaders = ROOT / 'Source/HRender/Shaders/SSPMRealtime'
    protocol = {'phase': args.phase, 'frames': args.frames if args.phase == 'performance' else 1,
                'warmup': args.warmup if args.phase == 'performance' else 0, 'samples': args.samples,
                'proposalPool': args.pool, 'cameraPolicy': args.camera,
                'adaptiveCaustic': args.adaptive, 'earlyDiffuseRoulette': args.early_roulette, 'roi': args.roi,
                'exeSha256': sha256(RUNTIME / 'HRenderNew.exe'),
                'shaderSha256': {p.name: sha256(p) for p in sorted(shaders.glob('FixedBudget*'))}}
    save_json(out / 'protocol.json', protocol)
    results = {}
    for case in args.cases:
        for seed in args.seeds:
            for variant in args.variants:
                name = f'{case}-{seed}-{variant}'
                if args.phase == 'quality':
                    results[name] = quality(out / name, case, variant, seed, args.samples, args.pool, args.camera,
                                            args.references, args.adaptive, args.early_roulette, args.roi)
                else:
                    for mode in args.modes:
                        if mode == 1 and VARIANTS[variant][1]:
                            continue
                        tag = f'{name}-{mode}'
                        results[tag] = performance(out / tag, case, variant, mode, seed, args.frames, args.warmup, args.samples,
                                                   args.pool, args.camera, args.adaptive, args.early_roulette, args.roi)
                save_json(out / 'summary.json', results)


if __name__ == '__main__':
    main()
