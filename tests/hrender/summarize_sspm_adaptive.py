"""Summarize preserved experiments without turning a surrogate into ground truth."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_sspm_adaptive_acceptance import timing_summary
from validate_sspm_adaptive import analytic_lambert, read_captures, write_json


def budget_summary(reports):
    grouped = {}
    for path in reports:
        report, images = read_captures(path)
        if report.get('renderer') != 'sspm-adaptive' or not str(report.get('scene', '')).endswith('AdaptiveLambertPlane.pyscene'):
            continue
        result = analytic_lambert(report, images)
        settings = report['adaptiveSettings']
        suite = 'resolution' if path.parent.name.startswith('resolution-') else 'budget'
        key = (f"{suite}/{report['width']}x{report['height']}-{report['photonCount']}"
               f"-r{settings['minRadius']}..{settings['maxRadius']}-target{settings['targetPhotons']}")
        grouped.setdefault(key, []).append({'report': str(path), 'seed': report['seed'], **result})
    result = {}
    for key, rows in grouped.items():
        by_seed = {}
        for row in rows:
            by_seed.setdefault(row['seed'], row)
        independent = list(by_seed.values())
        actual = np.array([row['actualMean'] for row in independent])
        expected = np.array([row['analyticMean'] for row in independent])
        mean_error = actual.mean(axis=0) / expected.mean(axis=0) - 1
        std = actual.std(axis=0, ddof=1 if len(independent) > 1 else 0)
        # Three preselected seeds support a t interval with 2 degrees of freedom,
        # not a normal-distribution 1.96 interval. Repeated identical seeds are
        # retained as evidence but never counted as independent observations.
        critical = {2: 12.706204736, 3: 4.30265273, 4: 3.182446305, 5: 2.776445105}.get(len(independent))
        halfwidth = critical * std / np.sqrt(len(independent)) if critical is not None else None
        covered = all(row['terminalMissingPixels'] == row['atlasInvalidPixels'] == row['queryCoverage']['missingQueryPixels'] == 0
                      for row in independent)
        high_budget = '-3000000-' in key
        status = 'insufficient-independent-seeds' if len(independent) < 3 else 'pass' if np.all(abs(mean_error) <= .02) and covered else 'fail'
        result[key] = {'samples': len(rows), 'independentSeedSamples': len(independent), 'seeds': list(by_seed),
                       'repeatedSeedCaptures': len(rows) - len(independent),
                       'meanRGB': actual.mean(axis=0).tolist(),
                       'seedStdRGB': std.tolist(),
                       'mean95StudentTHalfwidthRGB': halfwidth.tolist() if halfwidth is not None else None,
                       'relativeMeanError': mean_error.tolist(),
                       'relativeMeanErrorMinAcrossSeeds': np.min(actual / expected - 1, axis=0).tolist(),
                       'relativeMeanErrorMaxAcrossSeeds': np.max(actual / expected - 1, axis=0).tolist(),
                       'withinTwoPercentTarget': bool(np.all(abs(mean_error) <= .02)),
                       'fullROICoverage': covered,
                       'highBudgetTargetStatus': status if high_budget else 'low-budget-diagnostic',
                       'selectionBiasNote': 'Choosing the first radius whose observed count reaches target couples bandwidth to random count; finite-sample stopping bias is possible. Fixed-radius ablations distinguish this from source-power normalization. No ad-hoc k/(k-1) correction is applied to discrete square supports.',
                       'scope': 'Full world-ROI primary metric, including missing coverage; conditional successful-query values are diagnostics only. Student-t interval describes variation across selected seeds, not estimator bias.',
                       'runs': rows}
    return result


def adaptive_quality(reports):
    selected = []
    for path in reports:
        if not path.parent.name.startswith('quality-adaptive-'):
            continue
        report = json.loads(path.read_text(encoding='utf-8'))
        selected.append((path, report))
    reference_paths = [path for path, report in selected if path.parent.name.startswith('quality-adaptive-3000000-s')]
    if not reference_paths:
        return None
    references = [read_captures(path, ('finalOutput', 'gPosW'))[1] for path in reference_paths]
    reference = np.mean([images['finalOutput'][..., :3] for images in references], axis=0)
    roi = np.logical_or.reduce([images['gPosW'][..., 3] > .5 for images in references])
    denominator = max(float(np.mean(reference[roi] ** 2)), 1e-30)
    rows = []
    groups = {}
    for path, report in selected:
        _, images = read_captures(path, ('finalOutput', 'gPosW'))
        actual = images['finalOutput'][..., :3]
        mask = images['gPosW'][..., 3] > .5
        error = actual[roi] - reference[roi]
        validation_path = path.parent / 'validation.json'
        validation = json.loads(validation_path.read_text(encoding='utf-8')) if validation_path.exists() else {}
        query = validation.get('validation', {}).get('audit', {}).get('finalComposition', {})
        rows.append({'report': str(path), 'case': path.parent.name, 'photonCount': report['photonCount'], 'seed': report['seed'],
                     'kernelSettings': report.get('adaptiveSettings'),
                     'surrogateRelativeRMSE': float(np.sqrt(np.mean(error ** 2) / denominator)),
                     'referenceTerminalPixels': int(roi.sum()), 'terminalCoverageMiss': int((roi & ~mask).sum()),
                     'queryPixels': query.get('queryPixels'), 'queryMissTerminalPixels': query.get('queryMissTerminalPixels'),
                     'queryMissFraction': query.get('queryMissTerminalPixels', 0) / max(1, query.get('queryPixels', 0) + query.get('queryMissTerminalPixels', 0)),
                     'roiMeanRGB': actual[roi].mean(axis=0).tolist()})
        settings = report['adaptiveSettings']
        key = f"{report['photonCount']}-r{settings['minRadius']}..{settings['maxRadius']}"
        groups.setdefault(key, []).append((report['seed'], actual))
    group_statistics = {}
    for key, runs in groups.items():
        by_seed = {}
        for seed, actual in runs:
            by_seed.setdefault(seed, actual)
        stack = np.array(list(by_seed.values()))
        mean = stack.mean(axis=0)
        dx = np.diff(mean, axis=1)[roi[:, 1:] & roi[:, :-1]]
        dy = np.diff(mean, axis=0)[roi[1:, :] & roi[:-1, :]]
        variance = stack.var(axis=0, ddof=1) if len(stack) > 1 else None
        group_statistics[key] = {'independentSeeds': len(stack), 'seeds': list(by_seed),
                                 'meanImageSurrogateRelativeRMSE': float(np.sqrt(np.mean((mean[roi] - reference[roi]) ** 2) / denominator)),
                                 'seedNoiseRelativeRMS': float(np.sqrt(np.mean(variance[roi]) / denominator)) if variance is not None else None,
                                 'gradientRMS': float(np.sqrt((np.sum(dx ** 2) + np.sum(dy ** 2)) / max(1, dx.size + dy.size))),
                                 'gradientScope': 'Spatial changes combine true detail, edges, holes and residual noise; this metric alone does not certify sharpness',
                                 'noiseScope': 'Across-seed variance under identical camera and estimator; single-seed fixed-kernel cases do not estimate noise variance'}
    return {'scope': 'Three-seed 3M adaptive average is a reconstruction surrogate under the same estimator, not a physical caustic ground truth',
            'referenceReports': [str(path) for path in reference_paths], 'runs': rows, 'groupStatistics': group_statistics}


def panel(reports, output, detail_output=None):
    from PIL import Image, ImageDraw, ImageFont
    names = [('quality-legacy-200000-nrd0', 'Legacy 200k / NRD off'),
             ('quality-legacy-200000-nrd1', 'Legacy 200k / NRD on'),
             ('quality-adaptive-200000-s1337', 'Adaptive 200k / NRD absent'),
             ('quality-legacy-3000000-nrd0', 'Legacy 3M / NRD off'),
             ('quality-legacy-3000000-nrd1', 'Legacy 3M / NRD on'),
             ('quality-adaptive-3000000-s1337', 'Adaptive 3M / NRD absent')]
    lookup = {path.parent.name: path for path in reports}
    if not all(name in lookup for name, _ in names):
        return None
    font_path = Path('C:/Windows/Fonts/segoeui.ttf')
    font = ImageFont.truetype(str(font_path), 18) if font_path.exists() else ImageFont.load_default()
    source_images = []
    union = None
    for name, label in names:
        _, images = read_captures(lookup[name], ('finalOutput', 'gPosW', 'sspmReceiverPosition'))
        linear = np.maximum(images['finalOutput'][..., :3], 0)
        mapped = linear / (1 + linear)
        srgb = np.where(mapped <= .0031308, mapped * 12.92, 1.055 * mapped ** (1 / 2.4) - .055)
        image = Image.fromarray(np.uint8(np.round(np.clip(srgb, 0, 1) * 255)))
        support = (images['gPosW'][..., 3] > .5) | np.any(linear > 0, axis=-1)
        if 'sspmReceiverPosition' in images:
            support |= images['sspmReceiverPosition'][..., 3] > .5
        if union is None:
            union = support
        else:
            if union.shape != support.shape:
                raise ValueError('Panel inputs must use identical full-frame dimensions')
            union |= support
        source_images.append(image)
    def make_panel(images, path, title, detail=False):
        result = Image.new('RGB', (3 * 400, 2 * 435 + 60), (24, 24, 24))
        draw = ImageDraw.Draw(result)
        draw.text((12, 5), title, fill='white', font=font)
        draw.text((12, 29), 'Fixed Reinhard + sRGB, exposure 1. Identical crop/scale; no per-image normalization.', fill='white', font=font)
        for i, ((_, label), original) in enumerate(zip(names, images)):
            image = original.copy()
            if detail:
                scale = min(400 / image.width, 400 / image.height)
                image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.NEAREST)
            else:
                image.thumbnail((400, 400), Image.Resampling.LANCZOS)
            x, y = (i % 3) * 400, (i // 3) * 435 + 60
            draw.text((x + 8, y + 4), label, fill='white', font=font)
            result.paste(image, (x + (400 - image.width) // 2, y + 30))
        result.save(path)
    output = Path(output)
    make_panel(source_images, output, 'Full frame; original camera, scene and coverage retained.')
    yy, xx = np.nonzero(union)
    if len(xx):
        height, width = union.shape
        crop = [max(0, int(xx.min()) - 8), max(0, int(yy.min()) - 8),
                min(width, int(xx.max()) + 9), min(height, int(yy.max()) + 9)]
    else:
        crop = [0, 0, source_images[0].width, source_images[0].height]
    detail_output = Path(detail_output) if detail_output else output.with_name(output.stem + '-detail' + output.suffix)
    make_panel([image.crop(crop) for image in source_images], detail_output,
               f'Detail: shared union-support crop {crop}; nearest-neighbor scale, holes retained.', detail=True)
    record = {'full': str(output), 'detail': str(detail_output), 'sharedCropXYXYExclusive': crop,
              'cropRule': 'Bounding union of terminal geometry, nonzero radiance and available receiver atlas across all six full frames, plus 8 px margin; no interior pixel removed',
              'exposure': 1, 'transform': 'Reinhard then sRGB, identical for every input',
              'inputs': {name: str(lookup[name]) for name, _ in names}}
    write_json(output.with_suffix('.json'), record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--panel', type=Path)
    parser.add_argument('--detail-panel', type=Path)
    args = parser.parse_args()
    reports = []
    for folder in args.folders:
        reports.extend(sorted(folder.glob('*/result.json')))
    reports = list(dict.fromkeys(reports))
    result = {'reports': [str(path) for path in reports], 'analyticBudgets': budget_summary(reports),
              'performance': {}, 'adaptiveQuality': adaptive_quality(reports),
              'scope': 'Only existing captures are read; missing experiments are not treated as passing'}
    result['analyticHighBudgetTargets'] = {name: row['highBudgetTargetStatus'] for name, row in result['analyticBudgets'].items()
                                         if row['highBudgetTargetStatus'] != 'low-budget-diagnostic'}
    for path in reports:
        report = json.loads(path.read_text(encoding='utf-8'))
        images = read_captures(path)[1] if report.get('performance', {}).get('timingFrames') else None
        timing = timing_summary(report, images)
        if timing:
            result['performance'][path.parent.name] = timing
    if args.panel:
        result['panel'] = panel(reports, args.panel, args.detail_panel)
    write_json(args.output, result)
    print(json.dumps({'summary': str(args.output), 'reports': len(reports), 'panel': result.get('panel')}))


if __name__ == '__main__':
    main()
