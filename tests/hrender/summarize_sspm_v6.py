"""Summarize separately versioned SSPM evidence; never start the renderer.

Reads completed validation JSON for numerical metrics, and optional selected raw
images for a common-exposure comparison panel. Missing validation is retained.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from validate_sspm_adaptive import estimator_version, read_captures, require, write_json


def reports_from(inputs):
    reports = []
    for item in inputs:
        path = Path(item)
        if path.is_file():
            require(path.name == 'result.json', 'Expected result.json or a completed suite folder')
            reports.append(path)
        elif (path / 'result.json').exists():
            reports.append(path / 'result.json')
        else:
            reports.extend(sorted(path.glob('*/result.json')))
    return list(dict.fromkeys(path.resolve() for path in reports))


def summarize(paths):
    runs, budgets = [], {}
    for path in paths:
        report = json.loads(path.read_text(encoding='utf-8'))
        validation_path = path.parent / 'validation.json'
        validation = json.loads(validation_path.read_text(encoding='utf-8')) if validation_path.exists() else {}
        audited = validation.get('validation', {})
        audit = audited.get('audit', {})
        composition = audit.get('finalComposition', {})
        settings = report.get('adaptiveSettings', {})
        row = {'report': str(path), 'case': path.parent.name, 'renderer': report.get('renderer'),
               'executableSha256': validation.get('executableSha256'), 'validationPassed': validation.get('passed') is True,
               'validationError': validation.get('error'), 'estimatorVersion': estimator_version(report),
               'settings': settings, 'seed': report.get('seed'), 'photonCount': report.get('photonCount'),
               'cameraSampling': report.get('cameraSampling'),
               'width': report.get('width'), 'height': report.get('height'),
               'coverage': composition, 'timing': audited.get('timing'), 'analyticLambert': audit.get('analyticLambert')}
        runs.append(row)
        analytic = row['analyticLambert']
        if analytic:
            identity = (report.get('renderer'), estimator_version(report), report['width'], report['height'], report['photonCount'],
                        json.dumps(settings, sort_keys=True, separators=(',', ':')),
                        json.dumps(report.get('cameraSampling'), sort_keys=True, separators=(',', ':')))
            budgets.setdefault(identity, []).append(row)
    groups = []
    for identity, rows in budgets.items():
        seeds = {}
        for row in rows:
            seeds.setdefault(row['seed'], row)
        independent = list(seeds.values())
        actual = np.array([row['analyticLambert']['actualMean'] for row in independent])
        reference = np.array([row['analyticLambert']['analyticMean'] for row in independent])
        error = actual.mean(axis=0) / reference.mean(axis=0) - 1
        standard_deviation = actual.std(axis=0, ddof=1 if len(independent) > 1 else 0)
        critical = {2: 12.706204736, 3: 4.30265273, 4: 3.182446305, 5: 2.776445105}.get(len(independent))
        interval = critical * standard_deviation / np.sqrt(len(independent)) if critical is not None else None
        full_coverage = all(row['analyticLambert']['terminalMissingPixels'] == row['analyticLambert']['atlasInvalidPixels'] ==
                            row['analyticLambert']['queryCoverage']['missingQueryPixels'] == 0 for row in independent)
        status = ('insufficient-independent-seeds' if len(independent) < 3 else
                  'pass' if full_coverage and np.all(abs(error) <= .02) else 'fail')
        groups.append({'renderer': identity[0], 'estimatorVersion': identity[1], 'width': identity[2], 'height': identity[3],
                       'photonCount': identity[4], 'settings': rows[0]['settings'],
                       'cameraSampling': rows[0]['cameraSampling'], 'runs': [row['report'] for row in rows],
                       'independentSeeds': list(seeds), 'independentSeedSamples': len(seeds), 'repeatedSeedCaptures': len(rows) - len(seeds),
                       'meanRGB': actual.mean(axis=0).tolist(), 'seedStdRGB': standard_deviation.tolist(),
                       'mean95StudentTHalfwidthRGB': interval.tolist() if interval is not None else None,
                       'relativeMeanError': error.tolist(), 'fullROICoverage': full_coverage,
                       'twoPercentMeanTargetStatus': status,
                       'scope': 'Entire fixed world ROI, including missing pixels. Student-t interval describes selected-seed variation, not estimator bias.'})
    return {'schemaVersion': 1, 'runs': runs, 'analyticGroups': groups,
            'allRecordedImplementationChecksPassed': bool(runs) and all(row['validationPassed'] for row in runs),
            'scope': 'Versions and all settings are grouped separately. High-budget SSPM images are reconstruction surrogates, not physical caustic ground truth.',
            'performanceAcceptance': 'Not decided by this summary; timestamp consistency and independent load telemetry remain required.'}


def panel(cases, output):
    from PIL import Image, ImageDraw, ImageFont
    require(len(cases) >= 2, 'A comparison panel needs at least two actual captures')
    records, union, dimensions = [], None, None
    for label, report_path in cases:
        report, images = read_captures(report_path, ('finalOutput', 'gPosW'))
        linear = images['finalOutput'][..., :3]
        shape = linear.shape[:2]
        require(dimensions is None or dimensions == shape, 'Panel captures must have identical original dimensions')
        dimensions = shape
        support = (images['gPosW'][..., 3] > .5) | np.any(linear > 0, axis=-1)
        union = support if union is None else union | support
        mapped = np.maximum(linear, 0) / (1 + np.maximum(linear, 0))
        srgb = np.where(mapped <= .0031308, mapped * 12.92, 1.055 * mapped ** (1 / 2.4) - .055)
        image = Image.fromarray(np.uint8(np.round(np.clip(srgb, 0, 1) * 255)))
        records.append({'label': label, 'report': str(Path(report_path).resolve()), 'renderer': report.get('renderer'),
                        'settings': report.get('adaptiveSettings'), 'cameraSampling': report.get('cameraSampling'), 'image': image})
    yy, xx = np.nonzero(union)
    h, w = dimensions
    crop = [max(0, int(xx.min()) - 8), max(0, int(yy.min()) - 8), min(w, int(xx.max()) + 9), min(h, int(yy.max()) + 9)] if len(xx) else [0, 0, w, h]
    font_path = Path('C:/Windows/Fonts/segoeui.ttf')
    font = ImageFont.truetype(str(font_path), 18) if font_path.exists() else ImageFont.load_default()
    columns = min(4, len(records))
    rows = (len(records) + columns - 1) // columns
    for detail in (False, True):
        result = Image.new('RGB', (columns * 400, rows * 435 + 60), (24, 24, 24))
        draw = ImageDraw.Draw(result)
        draw.text((10, 5), 'Actual SSPM captures: fixed exposure 1, Reinhard + sRGB; no per-image normalization.', fill='white', font=font)
        draw.text((10, 29), f'Shared union-support crop {crop}; interior holes retained.' if detail else 'Original full frames; identical camera, scene and capture dimensions.', fill='white', font=font)
        for index, row in enumerate(records):
            image = row['image'].crop(crop) if detail else row['image'].copy()
            if detail:
                scale = min(400 / image.width, 400 / image.height)
                image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.NEAREST)
            else:
                image.thumbnail((400, 400), Image.Resampling.LANCZOS)
            x, y = index % columns * 400, index // columns * 435 + 60
            draw.text((x + 8, y + 4), row['label'], fill='white', font=font)
            result.paste(image, (x + (400 - image.width) // 2, y + 30))
        target = output.with_name(output.stem + '-detail' + output.suffix) if detail else output
        result.save(target)
    evidence = {'full': str(output), 'detail': str(output.with_name(output.stem + '-detail' + output.suffix)),
                'sharedCropXYXYExclusive': crop, 'exposure': 1, 'transform': 'Reinhard + sRGB',
                'inputs': [{key: value for key, value in row.items() if key != 'image'} for row in records]}
    write_json(output.with_suffix('.json'), evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--panel', type=Path)
    parser.add_argument('--panel-case', nargs=2, action='append', metavar=('LABEL', 'RESULT_JSON'))
    args = parser.parse_args()
    require(not args.output.exists(), 'Preserve existing summaries; use a fresh output name')
    result = summarize(reports_from(args.inputs))
    if args.panel:
        require(args.panel_case, 'Supply --panel-case LABEL RESULT_JSON for each actual stage capture')
        require(not args.panel.exists(), 'Preserve existing panels; use a fresh output name')
        result['panel'] = panel(args.panel_case, args.panel)
    write_json(args.output, result)
    print(json.dumps({'output': str(args.output), 'runs': len(result['runs']), 'analyticGroups': len(result['analyticGroups']), 'gpuStarted': False}))


if __name__ == '__main__':
    main()
