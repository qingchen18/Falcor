"""Compare the S2 range estimators on paired 1080p captures, then remove raw buffers."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from density_range_estimator import BOUNDS_BUDGET, LEAF_SIZE, REPEATS, SAMPLES, TILE_SIZE, replay
from fixed_budget_density import LUMA, PHOTON, TERMINAL
from run_fixed_budget_density import DIMENSIONS, OUTPUT, PHOTON_COUNT, ROOT, RUNTIME, case_scene, read_json, save_json, sha256
from run_fixed_budget_gpu import PROBES, neighbor_correlation


SEEDS = (1337, 58013)
REFERENCE_REGIONS = {'lens': 'focus', 'sms': 'through-glass'}
SIGNAL = {'cornell': 1, 'lens': 0, 'sms': 0}


def capture(directory, scene, focal, seed, camera_policy=0):
    directory.mkdir()
    raw = directory / 'scratch'
    report_path = directory / 'capture.json'
    cmd = [str(RUNTIME / 'HRenderNew.exe'), '--renderer', 'sspm-realtime', '--headless', '--frames', '1',
           '--width', str(DIMENSIONS[0]), '--height', str(DIMENSIONS[1]), '--realtime-mode', '1',
           '--realtime-density-inputs', '--quality-no-jitter', '--no-nrd', '--photon-count', str(PHOTON_COUNT),
           '--photon-max-bounces', '24', '--seed', str(seed), '--scene', str(scene), '--camera-focal-length', focal,
           '--realtime-camera-policy', str(camera_policy),
           '--capture-dir', str(raw), '--report', str(report_path)]
    save_json(directory / 'command.json', cmd)
    print(f'Capture {scene.name}, seed {seed}', flush=True)
    with (directory / 'console.log').open('wb') as log:
        subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
    report = read_json(report_path)
    stats = report['realtimeSspm']
    if (not report['success'] or not stats['valid'] or report['frames'] != 1 or
            (report['width'], report['height']) != DIMENSIONS or report['vrEnabled'] or report['denoise'] or
            stats['emitted'] != PHOTON_COUNT or stats['maxBounces'] != 24 or stats['seed'] != seed or stats['cameraPolicy'] != camera_policy or
            stats['radianceHistoryRead'] or stats['imageDenoisingExecuted']):
        raise ValueError('The render did not satisfy the S2 comparison contract')
    schema = stats['densityInputSchema'], stats['photonStride'], stats['terminalStride'], stats['terminalLayers']
    if schema != (1, PHOTON.itemsize, TERMINAL.itemsize, 2):
        raise ValueError(f'Unrecognized density capture schema: {schema}')
    photon_path, terminal_path = raw / 'photons.bin', raw / 'terminals.bin'
    if (photon_path.stat().st_size != stats['stored'] * PHOTON.itemsize or
            terminal_path.stat().st_size != 2 * np.prod(DIMENSIONS) * TERMINAL.itemsize):
        raise ValueError('Density capture length differs from recorded counts')
    save_json(directory / 'inputs.json', {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size}
                                         for p in (photon_path, terminal_path)})
    return report


def terminals_at(path, box):
    x0, y0, x1, y1 = box
    width, height = DIMENSIONS
    data = np.empty((2, y1 - y0, x1 - x0), dtype=TERMINAL)
    with path.open('rb') as stream:
        for branch in range(2):
            for row in range(y0, y1):
                stream.seek(((branch * height + row) * width + x0) * TERMINAL.itemsize)
                data[branch, row - y0] = np.fromfile(stream, dtype=TERMINAL, count=x1 - x0)
    return data


def offline(case, root, report, box):
    if root is None or case not in REFERENCE_REGIONS:
        return None, None
    sys.path.insert(0, str(ROOT / 'tools/quality'))
    from analyze_images import OpenEXR

    directory = root / f'reference-{case}-final'
    path = directory / 'reference.json'
    reference = read_json(path)
    if reference['camera'] != report['camera'] or reference['resolution'] != list(DIMENSIONS):
        raise ValueError('Offline reference has a different camera or film')
    if reference['sceneSha256'] != sha256(Path(report['scene'])):
        raise ValueError('Offline reference has a different input scene')
    region = reference['regions'][REFERENCE_REGIONS[case]]
    image_path = directory / region['image']
    if sha256(image_path) != region['sha256']:
        raise ValueError('Offline EXR differs from the recorded reference')
    x0, y0, x1, y1 = box
    a, b, c, d = region['roi']
    if not (a <= x0 < x1 <= c and b <= y0 < y1 <= d):
        raise ValueError('Offline reference does not cover the frozen probe')
    with OpenEXR.File(str(image_path), separate_channels=True) as exr:
        channels = exr.channels()
        image = np.stack([channels[channel].pixels for channel in 'RGB'], axis=-1).astype('f8')
    return image[y0 - b:y1 - b, x0 - a:x1 - a], dict(region, referenceJson=str(path), spp=reference['spp'])


def relative_l2(image, reference):
    denominator = np.linalg.norm(reference)
    return float(np.linalg.norm(image - reference) / denominator) if denominator > 0 else None


def p50_p95_max(values):
    return np.percentile(values, [50, 95, 100]).tolist() if len(values) else [0, 0, 0]


def quality(data, reference, estimate):
    result = {key: data[key] for key in ('treeNodes', 'treeLeaves', 'trees', 'treeBuildSeconds', 'momentBuildSeconds',
                                         'momentNodes', 'momentLeafPhotonVisits', 'maxMomentAbsError')}
    total = data['full'].sum(axis=0) + data['emission']
    narrow = data['halfRadius'].sum(axis=0) + data['emission']
    if reference is not None:
        result['reference'] = {'fullRelativeL2': relative_l2(total, reference),
                               'halfRadiusRelativeL2': relative_l2(narrow, reference),
                               'fullMeanYOverReference': float((total @ LUMA).sum() / (reference @ LUMA).sum()),
                               'halfRadiusMeanYOverReference': float((narrow @ LUMA).sum() / (reference @ LUMA).sum())}
    for c, name in enumerate(('caustic', 'global')):
        full = data['full'][c]
        energy = float((full @ LUMA).sum())
        values = {'fullMeanY': float((full @ LUMA).mean()),
                  'halfRadiusMeanY': float((data['halfRadius'][c] @ LUMA).mean()),
                  'halfRadiusRelativeChange': relative_l2(data['halfRadius'][c], full),
                  'fullP99Y': float(np.percentile(full @ LUMA, 99)),
                  'zeroSupportFraction': float(np.mean(data['accepted'][c] == 0)),
                  'acceptedP50P95Max': p50_p95_max(data['accepted'][c].ravel())}
        if estimate and energy > 0:
            values['interiorEnergyFraction'] = float((data['interior'][c] @ LUMA).sum() / energy)
            values['boundsVisitsP50P95Max'] = p50_p95_max(data['boundsVisits'][c])
            values['frontierRangesP50P95Max'] = p50_p95_max(data['frontierSizes'][c])
            for m, label in enumerate(('momentPlusResidual', 'stratifiedRanges')):
                images = data['estimates'][m, :, c]
                norm = np.linalg.norm(full)
                rms = np.sqrt(np.mean(np.sum((images - full)**2, axis=(1, 2, 3)))) / norm
                corr = [neighbor_correlation((image - full) @ LUMA) for image in images]
                values[label] = {'sampleRelativeRms': float(rms),
                                 'sampleRelativeL2': [relative_l2(image, full) for image in images],
                                 'neighborLumaCorrelation': corr}
        result[name] = values
    return result


def preview(path, rows):
    gap, panel_size, title_height, label_height = 10, 160, 22, 20
    row_height = panel_size + title_height + label_height + gap
    columns = max(len(panels) for _, panels in rows)
    sheet = Image.new('RGB', (gap + columns * (panel_size + gap), len(rows) * row_height + gap), '#18232c')
    painter = ImageDraw.Draw(sheet)
    exposures = {}
    for row, (name, panels) in enumerate(rows):
        y = gap + row * row_height
        painter.text((gap, y), name, fill='white')
        exposure = .75 / max(np.percentile(panels[0][1] @ LUMA, 95), 1e-8)
        exposures[name] = float(exposure)
        for col, (label, linear) in enumerate(panels):
            x = gap + col * (panel_size + gap)
            clipped = np.clip(linear * exposure, 0., 1.)
            srgb = np.where(clipped <= .0031308, 12.92 * clipped, 1.055 * clipped**(1 / 2.4) - .055)
            panel = Image.fromarray(np.uint8(255 * srgb + .5))
            sheet.paste(panel.resize((panel_size, panel_size), Image.Resampling.NEAREST), (x, y + title_height))
            painter.text((x, y + title_height + panel_size + 3), label, fill='white')
    sheet.save(path)
    return exposures


def run_case(case, directory, args):
    directory.mkdir()
    scene, focal = case_scene(case, directory)
    x, y, width, height = PROBES[case]
    box = (x, y, x + width, y + height)
    records = {}
    terminal_crops = {}
    transmission_crops = {}
    results = {}
    arrays = {}
    folders = []
    try:
        for seed in SEEDS:
            folder = directory / str(seed)
            folders.append(folder)
            records[seed] = capture(folder, scene, focal, seed)
            terminal_crops[seed] = terminals_at(folder / 'scratch/terminals.bin', box)
            (folder / 'scratch/terminals.bin').unlink()
        first, second = (records[seed] for seed in SEEDS)
        if first['camera'] != second['camera']:
            raise ValueError('Crossed captures have different cameras')
        if first['realtimeSspm']['sourceAllocations'] != second['realtimeSspm']['sourceAllocations']:
            raise ValueError('Crossed captures have different emitter allocations')
        reference, reference_info = offline(case, args.references, first, box)
        if case == 'sms' and args.transmission_control:
            for seed in SEEDS:
                control = directory / f'transmission-{seed}'
                folders.append(control)
                captured = capture(control, scene, focal, seed, camera_policy=3)
                if captured['camera'] != first['camera']:
                    raise ValueError('Transmission control has a different camera')
                transmission_crops[seed] = terminals_at(control / 'scratch/terminals.bin', box)
                for name in ('photons.bin', 'terminals.bin'):
                    (control / 'scratch' / name).unlink()
        for seed in SEEDS:
            folder = directory / str(seed)
            photons = np.fromfile(folder / 'scratch/photons.bin', dtype=PHOTON)
            radii = tuple(records[seed]['realtimeSspm'][key] for key in ('radiusC', 'radiusG'))
            camera_seeds = SEEDS if case == 'sms' else (seed,)
            for camera_seed in camera_seeds:
                start = time.perf_counter()
                same = seed == camera_seed
                label = f'{seed}-{camera_seed}'
                print(f'  {case}: photon {seed}, camera {camera_seed}', flush=True)
                terminal = terminal_crops[camera_seed]
                replayed = replay(photons, terminal, box, radii, 47533 + seed, same, args.bounds_budget,
                                  not args.axis_bounds, args.leaf_extent)
                results[label] = quality(replayed, reference, same)
                results[label]['analysisSeconds'] = time.perf_counter() - start
                valid = terminal['position'][..., 3] > 0
                results[label]['nonPrimaryDiffuseTerminalFraction'] = float(np.mean(
                    terminal['key'][..., 3][valid] != 2166136261))
                for key in ('full', 'halfRadius', 'emission'):
                    arrays[f'{label}-{key}'] = replayed[key].astype('f4')
                if same:
                    arrays[f'{label}-estimators'] = replayed['estimates'][:, 0].astype('f4')
            if transmission_crops:
                label = f'transmission-{seed}'
                print(f'  {case}: photon {seed}, weighted transmission', flush=True)
                control = replay(photons, transmission_crops[seed], box, radii, 47533 + seed, estimate=False)
                results[label] = quality(control, reference, False)
                for key in ('full', 'halfRadius', 'emission'):
                    arrays[f'{label}-{key}'] = control[key].astype('f4')
            del photons
            (folder / 'scratch/photons.bin').unlink()
    finally:
        for parent in folders:
            folder = parent / 'scratch'
            if folder.exists():
                for name in ('terminals.bin', 'photons.bin'):
                    (folder / name).unlink(missing_ok=True)
                folder.rmdir()
    first_label = f'{SEEDS[0]}-{SEEDS[0]}'
    component = SIGNAL[case]
    first_full = arrays[f'{first_label}-full']
    first_emission = arrays[f'{first_label}-emission']
    estimation = arrays[f'{first_label}-estimators']
    rows = [(f'{case.upper()} | {"Global" if component else "Caustic"} | same photons and camera', [
        ('Complete KDE', first_full[component]), ('A: moments + residual', estimation[0, component]),
        ('B: stratified ranges', estimation[1, component])])]
    if reference is not None:
        rows.append((f'{case.upper()} | total linear lighting | matched projection', [
            ('Offline reference', reference), ('Complete KDE', first_full.sum(axis=0) + first_emission),
            ('Half world radius', arrays[f'{first_label}-halfRadius'].sum(axis=0) + first_emission)]))
    summary = {'roi': box, 'signal': 'global' if component else 'caustic', 'seeds': SEEDS,
               'camera': first['camera'], 'reference': reference_info, 'pairings': results}
    if case == 'sms':
        comparisons = {}
        for name, pairs in {
            'changeCameraFreezePhotons': [((SEEDS[0], SEEDS[0]), (SEEDS[0], SEEDS[1])),
                                         ((SEEDS[1], SEEDS[1]), (SEEDS[1], SEEDS[0]))],
            'changePhotonsFreezeCamera': [((SEEDS[0], SEEDS[0]), (SEEDS[1], SEEDS[0])),
                                         ((SEEDS[1], SEEDS[1]), (SEEDS[0], SEEDS[1]))],
        }.items():
            comparisons[name] = []
            for (p0, c0), (p1, c1) in pairs:
                a, b = arrays[f'{p0}-{c0}-full'], arrays[f'{p1}-{c1}-full']
                comparisons[name].append({'causticRelativeL2': relative_l2(a[0], b[0]),
                                          'globalRelativeL2': relative_l2(a[1], b[1])})
        a, b = (terminal_crops[seed] for seed in SEEDS)
        comparisons['pixelOpticalSignatureChangeFraction'] = float(np.mean(np.any(a['key'][..., 3] != b['key'][..., 3], axis=0)))
        summary['frozenPairComparison'] = comparisons
    if transmission_crops:
        summary['transmissionControl'] = {
            'matchingReceiverRecords': bool(np.array_equal(*transmission_crops.values())),
            'scope': 'Physical transmission weights and TIR. Non-TIR camera reflections are omitted.'}
        if reference is not None:
            label = f'transmission-{SEEDS[0]}'
            rows.append(('SMS | camera policy diagnostic | same photons', [
                ('Offline reference', reference), ('Original camera', first_full.sum(axis=0) + first_emission),
                ('Weighted transmission', arrays[f'{label}-full'].sum(axis=0) + arrays[f'{label}-emission'])]))
    summary['previewExposure'] = preview(directory / 'comparison.png', rows)
    np.savez_compressed(directory / 'crops.npz', **arrays)
    save_json(directory / 'measurements.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--references', type=Path)
    parser.add_argument('--cases', nargs='+', choices=PROBES, default=list(PROBES))
    parser.add_argument('--bounds-budget', type=int, default=BOUNDS_BUDGET)
    parser.add_argument('--axis-bounds', action='store_true', help='Use world AABBs alone as an ablation.')
    parser.add_argument('--leaf-extent', type=float, default=0., help='Also split leaves wider than this fraction of the kernel radius.')
    parser.add_argument('--transmission-control', action='store_true', help='Replay SMS with the existing weighted-transmission camera approximation.')
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(OUTPUT.resolve()) or out == OUTPUT.resolve():
        parser.error('--output must be a new subdirectory in the project output folder')
    if shutil.disk_usage(OUTPUT).free < 5 * 1024**3 or args.bounds_budget < 1:
        parser.error('At least 5 GiB of free project space and a positive bounds budget are required')
    if not np.isfinite(args.leaf_extent) or args.leaf_extent < 0.:
        parser.error('--leaf-extent must be finite and nonnegative')
    out.mkdir(parents=True)
    tools = ('density_range_estimator.py', 'fixed_budget_density.py', Path(__file__).name)
    save_json(out / 'protocol.json', {'resolution': DIMENSIONS, 'photons': PHOTON_COUNT, 'maxBounces': 24,
              'boundsBudgetPerGroupAndComponent': args.bounds_budget, 'strataPerReceiverAndComponent': SAMPLES,
              'repeats': REPEATS, 'tileSize': TILE_SIZE, 'leafSize': LEAF_SIZE, 'kernel': 'same as S1',
              'actualSlabBounds': not args.axis_bounds, 'leafExtentInRadii': args.leaf_extent,
              'transmissionControl': args.transmission_control,
              'scope': 'CPU crop replay of native GPU photon/terminal records; no GPU performance claim',
              'exeSha256': sha256(RUNTIME / 'HRenderNew.exe'),
              'toolsSha256': {name: sha256(Path(__file__).with_name(name)) for name in tools}})
    summary = {}
    for case in args.cases:
        summary[case] = run_case(case, out / case, args)
        save_json(out / 'summary.json', summary)


if __name__ == '__main__':
    main()
