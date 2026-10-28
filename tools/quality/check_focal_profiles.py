"""Freeze resolvable peaks from the reference before opening any candidate."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_images import read

LUMA = np.array([.2126, .7152, .0722])
SCANLINES = [(y, 870, 1320) for y in [500, 550, 600, 650, 700]]
SCANLINES += [(y, 840, 1070) for y in [995, 1005, 1015]]


def describe(profile, peak, radius=32):
    if peak <= 0 or peak >= len(profile) - 1 or profile[peak] < profile[peak - 1] or profile[peak] < profile[peak + 1]:
        return None
    lo, hi = max(0, peak - radius), min(len(profile) - 1, peak + radius)
    base = max(float(profile[lo:peak + 1].min()), float(profile[peak:hi + 1].min()))
    height = float(profile[peak])
    half = base + .5 * (height - base)
    left, right = peak, peak
    while left > lo and profile[left] > half:
        left -= 1
    while right < hi and profile[right] > half:
        right += 1
    if left == lo and profile[left] > half or right == hi and profile[right] > half or left == peak or right == peak:
        return None
    crossing_left = left + (half - profile[left]) / max(profile[left + 1] - profile[left], 1e-20)
    crossing_right = right - (half - profile[right]) / max(profile[right - 1] - profile[right], 1e-20)
    return {'position': int(peak), 'peak': height, 'baseline': base, 'prominence': height - base,
            'fwhm': float(crossing_right - crossing_left), 'left': float(crossing_left), 'right': float(crossing_right)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--images', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    a.output.mkdir(parents=True)
    reference = read(a.reference) @ LUMA
    selected = []
    for y, x0, x1 in SCANLINES:
        profile = reference[y, x0:x1]
        peaks = [i for i in range(32, len(profile) - 32) if profile[i] >= profile[i - 1] and profile[i] > profile[i + 1]]
        described = [describe(profile, i) for i in peaks]
        eligible = [v for v in described if v and v['fwhm'] >= 8 and v['prominence'] >= .03]
        kept = []
        # Resolve overlapping descriptions from the reference alone. Always keep
        # the more prominent peak, without inspecting candidate performance.
        for feature in sorted(eligible, key=lambda f: -f['prominence']):
            if all(abs(feature['position'] - other['position']) >= max(8, .5 * (feature['fwhm'] + other['fwhm'])) for other in kept):
                kept.append(feature)
        for feature in sorted(kept, key=lambda f: f['position']):
            selected.append({'y': y, 'x0': x0, 'x1': x1, 'reference': feature})
    contract = {'reference': str(a.reference.resolve()), 'scanlines': SCANLINES, 'features': selected,
        'selection': 'Unsmoothed linear luminance; all reference local peaks with prominence >=0.03 and interpolated FWHM >=8 pixels; +/-32 pixel local baselines; reference-only overlap suppression',
        'matching': 'Highest candidate peak within half the reference FWHM (minimum 4, maximum 16 pixels); unresolved peaks fail; no exposure fitting',
        'thresholds': {'relativePeakAndWidthError': .15, 'positionPixels': 2}}
    (a.output / 'frozen-reference-features.json').write_text(json.dumps(contract, indent=2) + '\n', encoding='utf-8')
    results = []
    for path in a.images:
        image = read(path) @ LUMA
        features = []
        for feature in selected:
            y, x0, x1 = feature['y'], feature['x0'], feature['x1']
            target = feature['reference']
            center = target['position']
            radius = max(4, min(16, int(np.ceil(target['fwhm'] * .5))))
            profile = image[y, x0:x1]
            peak = center - radius + int(np.argmax(profile[center - radius:center + radius + 1]))
            actual = describe(profile, peak)
            item = {'y': y, 'referencePeakX': x0 + center, 'reference': target, 'candidate': actual, 'passed': False}
            if actual:
                peak_error = actual['peak'] / target['peak'] - 1
                width_error = actual['fwhm'] / target['fwhm'] - 1
                position_error = actual['position'] - center
                item.update({'relativePeakError': peak_error, 'relativeWidthError': width_error, 'positionErrorPixels': position_error,
                             'passed': bool(abs(peak_error) <= .15 and abs(width_error) <= .15 and abs(position_error) <= 2)})
            features.append(item)
        results.append({'image': str(path.resolve()), 'featureCount': len(features), 'passedFeatures': sum(f['passed'] for f in features),
                        'allFeaturesPassed': bool(features) and all(f['passed'] for f in features), 'features': features})
        figure, axes = plt.subplots(4, 2, figsize=(14, 13), constrained_layout=True)
        for axis, (y, x0, x1) in zip(axes.flat, SCANLINES):
            axis.plot(np.arange(x0, x1), reference[y, x0:x1], label='PBRT SPPM 4096', linewidth=1)
            axis.plot(np.arange(x0, x1), image[y, x0:x1], label=path.parent.name, linewidth=1)
            for feature in selected:
                if feature['y'] == y:
                    axis.axvline(x0 + feature['reference']['position'], alpha=.2, color='black')
            axis.set_title(f'y={y}; linear luminance')
            axis.legend(fontsize=7)
        figure.savefig(a.output / f'{len(results):02d}-profiles.png', dpi=120)
        plt.close(figure)
    result = {'contract': contract, 'results': results,
              'limitation': 'A candidate missing the detail gate is not accepted through blur or reference smoothing. Reference local uncertainty remains separately reported.'}
    (a.output / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'referenceFeatures': len(selected), 'candidates': [{'name': Path(x['image']).parent.name, 'passed': x['passedFeatures'], 'total': x['featureCount']} for x in results]}))


if __name__ == '__main__':
    main()
