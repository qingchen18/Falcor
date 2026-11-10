"""Run the same-photon density pilot. Retain only measurements and comparison crops."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from fixed_budget_density import BUDGETS, LUMA, METHODS, PHOTON, PREVIEW_BUDGET, TERMINAL, WINDOW, analyze_roi


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'output'
RUNTIME = ROOT / 'build/windows-vs2022/bin/Release'
PHOTON_COUNT = 2_600_000
DIMENSIONS = (1920, 1080)
CASES = {
    'cornell': {'block': (800, 440, 896, 536), 'seam': (1216, 608, 1312, 704), 'floor': (1544, 1008, 1640, 1072)},
    'lens': {'focus': (1072, 720, 1168, 816), 'rim': (1176, 736, 1272, 800)},
    'sms': {'wood': (672, 496, 768, 592), 'through-glass': (1072, 448, 1168, 544)},
}
SIGNALS = {'cornell': 'beauty', 'lens': 'caustic', 'sms': 'caustic'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def case_scene(case, directory):
    if case == 'lens':
        return ROOT / 'data/HRender/scenes/caustic-benchmarks/lens-focus.pyscene', '66'
    if case == 'sms':
        return OUTPUT / 'SSPM-Paper-Scenes/SMS-2020-Fig18/slab_falcor9.xml', '33.333333981'
    from run_adaptive_guiding import fixture

    pose = read_json(ROOT / 'docs/delivery/sspm-box-white-review-c/analysis.json')
    return fixture(directory, 'nearbox', tuple(pose['position']), tuple(pose['target']), up=tuple(pose['up'])), '66'


def reference_for(case, report, path):
    if case != 'cornell' or path is None:
        return None
    execution = read_json(path.with_name('execution.json'))
    camera = report['camera']
    for key in ('position', 'target', 'focalLength', 'viewProjectionIndexedRows'):
        if not np.allclose(camera[key], execution['camera'][key], rtol=1e-5, atol=1e-5):
            raise ValueError(f'Independent reference camera differs at {key}')
    if execution['resolution'] != list(DIMENSIONS):
        raise ValueError('Independent reference resolution differs')
    sys.path.insert(0, str(ROOT / 'tools/quality'))
    from analyze_images import read

    return read(path)


def comparison_strip(path, name, images, emission, signal, reference):
    order = ('exact', 'window', *METHODS)
    if signal == 'beauty':
        panels = [images[key].sum(axis=0) + emission for key in order]
    else:
        panels = [images[key][0] for key in order]
    labels = ('Full KDE', '7 px mask', 'Uniform', 'Importance', 'Shared residual')
    if reference is not None:
        panels.append(reference)
        labels += ('Offline 65536 spp',)
    exposure = 1 if reference is not None else .75 / max(float(np.percentile(panels[0] @ LUMA, 95)), 1e-10)
    h, w = panels[0].shape[:2]
    gap, title, label_height = 6, 24, 19
    panel_width = max(w * 2, 130)
    sheet = Image.new('RGB', (gap + len(panels) * (panel_width + gap), title + h * 2 + label_height + gap), '#192129')
    painter = ImageDraw.Draw(sheet)
    painter.text((gap, 6), f'{name}  /  {signal}  /  m = {PREVIEW_BUDGET}', fill='white')
    for i, (label, panel) in enumerate(zip(labels, panels)):
        x = gap + i * (panel_width + gap)
        linear = np.clip(panel * exposure, 0, 1)
        srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear**(1/2.4) - .055)
        rgb = Image.fromarray(np.uint8(255 * srgb + .5))
        sheet.paste(rgb.resize((w * 2, h * 2), Image.Resampling.NEAREST), (x, title))
        painter.text((x, title + h * 2 + 4), label, fill='white')
    sheet.save(path)
    return exposure


def analyze_capture(case, directory, capture, report, sizes, ref_path):
    info = report['realtimeSspm']
    contract = (info['densityInputSchema'], info['photonStride'], info['terminalStride'], info['terminalLayers'])
    if contract != (1, PHOTON.itemsize, TERMINAL.itemsize, 2):
        raise ValueError(f'Unrecognized capture schema {contract}')
    photon_path, terminal_path = capture / 'photons.bin', capture / 'terminals.bin'
    w, h = DIMENSIONS
    if (photon_path.stat().st_size != info['stored'] * PHOTON.itemsize or
            terminal_path.stat().st_size != 2 * w * h * TERMINAL.itemsize):
        raise ValueError('Capture size does not match the GPU record counts')
    records = np.fromfile(photon_path, dtype=PHOTON)
    if int(np.count_nonzero(records['kind'] & 2)) != info['causticRecords']:
        raise ValueError('Photon class count disagrees with the capture report')
    reference = reference_for(case, report, ref_path)
    matrix = np.array(report['camera']['viewProjectionIndexedRows'], dtype='f8')
    radii = (info['radiusC'], info['radiusG'])
    result = {'capture': info, 'camera': report['camera'], 'sha256': {p.name: sha256(p) for p in (photon_path, terminal_path)},
              'reference': {'path': str(ref_path), 'sha256': sha256(ref_path)} if reference is not None else None, 'tiles': {}}
    regions = {}
    with terminal_path.open('rb') as file:
        for label, (x0, y0, x1, y1) in CASES[case].items():
            crop = np.empty((2, y1 - y0, x1 - x0), dtype=TERMINAL)
            for branch in range(2):
                for y in range(y0, y1):
                    file.seek(((branch * h + y) * w + x0) * TERMINAL.itemsize)
                    crop[branch, y - y0] = np.fromfile(file, dtype=TERMINAL, count=x1 - x0)
            regions[label] = crop
    exact_controls = {}
    for size in sizes:
        rois = {}
        for label, roi in CASES[case].items():
            print(f'  {case} {size}x{size} {label}', flush=True)
            start = time.perf_counter()
            x0, y0, x1, y1 = roi
            data, images, emission = analyze_roi(records, regions[label], roi, matrix, np.array(DIMENSIONS), radii, size)
            data['cpuAnalysisSeconds'] = time.perf_counter() - start
            controls = np.stack([images[key] for key in ('exact', 'projected', 'window')])
            if size == sizes[0]:
                exact_controls[label] = controls
            else:
                np.testing.assert_allclose(controls, exact_controls[label], rtol=1e-9, atol=1e-10)
                data['deterministicTileParityMaxAbs'] = float(np.max(np.abs(controls - exact_controls[label])))
            crop = reference[y0:y1, x0:x1].astype('f8') if reference is not None else None
            if crop is not None:
                total = images['exact'].sum(axis=0) + emission
                data['offlineReference'] = {'fullKdeRelativeL2': float(np.linalg.norm(total - crop) / np.linalg.norm(crop)),
                                            'fullKdeMeanYOverReference': float(np.sum(total @ LUMA) / np.sum(crop @ LUMA))}
            if size == sizes[0]:
                data['preview'] = label + '.png'
                data['previewExposureMultiplier'] = comparison_strip(directory / data['preview'], f'{case} {label}', images, emission, SIGNALS[case], crop)
            rois[label] = data
        result['tiles'][size] = rois
    return result


def run_case(case, seed, out, sizes, reference):
    directory = out / f'{case}-{seed}'
    directory.mkdir()
    scene, focal = case_scene(case, directory)
    capture = directory / 'scratch'
    report_path = directory / 'capture.json'
    command = [str(RUNTIME / 'HRenderNew.exe'), '--renderer', 'sspm-realtime', '--headless', '--frames', '1',
               '--width', str(DIMENSIONS[0]), '--height', str(DIMENSIONS[1]), '--realtime-density-inputs',
               '--realtime-mode', '1', '--quality-no-jitter', '--no-nrd', '--photon-count', str(PHOTON_COUNT),
               '--photon-max-bounces', '24', '--seed', str(seed), '--scene', str(scene), '--camera-focal-length', focal,
               '--capture-dir', str(capture), '--report', str(report_path)]
    save_json(directory / 'command.json', command)
    print(f'Capture {case}, seed {seed}', flush=True)
    try:
        with (directory / 'console.log').open('wb') as log:
            proc = subprocess.run(command, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        if proc.returncode != 0:
            raise RuntimeError(f'Capture failed with code {proc.returncode}. See {directory / "console.log"}')
        report = read_json(report_path)
        info = report['realtimeSspm']
        if (not report['success'] or report['frames'] != 1 or (report['width'], report['height']) != DIMENSIONS or
                report['vrEnabled'] or report['denoise'] or info['emitted'] != PHOTON_COUNT or info['maxBounces'] != 24 or
                info['radianceHistoryRead'] or info['imageDenoisingExecuted']):
            raise ValueError(f'Capture contract failed for {case}')
        result = analyze_capture(case, directory, capture, report, sizes, reference)
        save_json(directory / 'measurements.json', result)
        return result
    finally:
        if capture.exists():
            # These are the only large scratch files produced by the capture mode.
            for name in ('photons.bin', 'terminals.bin'):
                (capture / name).unlink(missing_ok=True)
            capture.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', choices=CASES, nargs='+', default=list(CASES))
    parser.add_argument('--seeds', type=int, nargs='+', default=[1337])
    parser.add_argument('--tile-sizes', type=int, choices=(2, 4, 8, 16), nargs='+', default=[8, 4])
    parser.add_argument('--cornell-reference', type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(OUTPUT.resolve()) or out == OUTPUT.resolve():
        parser.error('--output must be a new subdirectory in the project output folder')
    if shutil.disk_usage(OUTPUT).free < 5 * 1024**3:
        parser.error('Density capture requires at least 5 GiB of project disk space')
    out.mkdir(parents=True)
    reference = args.cornell_reference.resolve(strict=True) if args.cornell_reference else None
    provenance = {
        'exeSha256': sha256(RUNTIME / 'HRenderNew.exe'), 'frameSize': DIMENSIONS, 'pathsPerFrame': PHOTON_COUNT,
        'methods': METHODS, 'budgets': BUDGETS, 'previewBudget': PREVIEW_BUDGET, 'windowHalfWidth': WINDOW,
        'kernel': 'normalized tangent-plane quartic disk; material/instance/side and plane/normal checks',
        'scope': 'CPU expectation/variance on fixed ROIs with GPU-traced inputs; no density GPU timing',
        'toolsSha256': {name: sha256(Path(__file__).with_name(name)) for name in ('fixed_budget_density.py', Path(__file__).name)},
    }
    save_json(out / 'protocol.json', provenance)
    results = {}
    for case in args.cases:
        for seed in args.seeds:
            results[f'{case}-{seed}'] = run_case(case, seed, out, args.tile_sizes, reference)
            save_json(out / 'summary.json', results)


if __name__ == '__main__':
    main()
