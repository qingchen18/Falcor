"""Audit camera-only native/legacy SSPM A/B captures without starting GPU work.

Legacy fixed selectors are a biased compatibility policy. Photon transport and
the rough receiver atlas must remain unchanged; camera endpoints and auxiliary
query patches may change. Black pixels alone do not reveal a ray-miss cause.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from validate_sspm_adaptive import require, write_json


def validate_camera_policy(report, expected_legacy=None):
    policy = report.get('cameraSampling')
    require(isinstance(policy, dict), 'Missing explicit camera sampling policy')
    legacy = policy.get('policy') == 'legacy-fixed-lobe'
    require(policy.get('policy') in ('native-importance', 'legacy-fixed-lobe'), 'Unknown camera sampling policy')
    require(policy.get('mode') == int(legacy), 'Camera mode disagrees with its named policy')
    require(policy.get('biasedCompatibilityPolicy') is legacy, 'Legacy policy bias label is missing or incorrect')
    require(policy.get('invalidSamplesTerminate') is True, 'Camera invalid-sample termination contract changed')
    require(policy.get('photonSamplingMode') == report.get('samplingMode') == 0, 'Camera compatibility changed photon sampling')
    require(policy.get('legacyDielectricSelector') == float(np.float32(.1)) and
            policy.get('legacyMixtureSelector') == float(np.float32(.2)), 'Fixed legacy selectors changed')
    if expected_legacy is not None:
        require(legacy is expected_legacy, 'Camera policy does not match its command/case')
    return policy


def mapped_captures(path, report):
    result = {}
    for item in report['captures']:
        fmt = item['format']
        channels = 4 if fmt.startswith('RGBA') else 2 if fmt.startswith('RG') else 1
        dtype = '<u4' if 'Uint' in fmt else '<f2' if '16' in fmt else '<f4'
        raw = Path(path).parent / (item['name'] + '.bin')
        require(raw.stat().st_size == item['bytes'], 'Raw capture byte count changed: ' + item['name'])
        result[item['name']] = np.memmap(raw, dtype=dtype, mode='r', shape=(item['height'], item['width'], channels))
    return result


def classify_pixels(images):
    terminal = images['gPosW'][..., 3] > .5
    # VBufferPM clears missing depth to (0, 0, 0, 1); w == 1 is background.
    depth_hit = (images['gDiffuseDepth'][..., 3] > 0) & (images['gDiffuseDepth'][..., 3] < 1)
    atlas = (images['sspmReceiverPosition'][..., 3] > .5) & (images['sspmReceiverNormalArea'][..., 3] > 0)
    black = np.all(images['finalOutput'][..., :3] == 0, axis=-1)
    query = images['sspmV6QueryInfo'][..., 0] > 0
    classes = {'terminalLit': terminal & ~black, 'terminalBlack': terminal & black,
               'depthHitNonterminalLit': depth_hit & ~terminal & ~black,
               'depthHitNonterminalBlack': depth_hit & ~terminal & black,
               'noDepthNonterminalLit': ~depth_hit & ~terminal & ~black,
               'noDepthNonterminalBlack': ~depth_hit & ~terminal & black}
    counts = {name: int(mask.sum()) for name, mask in classes.items()}
    require(sum(counts.values()) == terminal.size, 'Camera pixel classification is not exhaustive/disjoint')
    rgb_sum = images['finalOutput'][..., :3].sum(axis=(0, 1), dtype=np.float64)
    summary = {'allPixels': int(terminal.size), 'terminalPixels': int(terminal.sum()),
               'straightDepthHitPixels': int(depth_hit.sum()), 'validRoughAtlasPixels': int(atlas.sum()),
               'queryMissTerminalPixels': int((terminal & ~query).sum()), 'categories': counts,
               'atlasValidNonterminalBlackPixels': int((atlas & ~terminal & black).sum()),
               'depthHitAtlasInvalidNonterminalBlackPixels': int((depth_hit & ~atlas & ~terminal & black).sum()),
               'radianceRgbPixelSum': rgb_sum.tolist(),
               'lumaPixelSum': float(rgb_sum @ np.array([.2126, .7152, .0722])),
               'scope': 'Straight depth/rough-atlas occupancy is independent of the camera optical path. Nonterminal black pixels may include valid reflection escapes, rejected samples, depth limits and other causes; per-pixel ray logs are absent.'}
    return summary, {'terminal': terminal, 'depthHit': depth_hit, 'black': black, 'query': query}


def compare_power(first, second):
    if first.shape != second.shape:
        return {'passed': False, 'sameShape': False}
    squared_error, squared_reference, maximum = 0., 0., 0.
    bounded, finite = True, True
    for start in range(0, first.shape[0], 64):
        a = first[start:start + 64, :, :3].astype(np.float64)
        b = second[start:start + 64, :, :3].astype(np.float64)
        error = abs(a - b)
        finite &= bool(np.isfinite(a).all() and np.isfinite(b).all())
        bounded &= bool(np.all(error <= 3e-5 + 1e-4 * abs(a)))
        maximum = max(maximum, float(error.max()))
        squared_error += float(np.sum(error * error))
        squared_reference += float(np.sum(a * a))
    rmse = float(np.sqrt(squared_error / max(squared_reference, 1e-30)))
    exact_alpha = bool(np.array_equal(first[..., 3], second[..., 3]))
    return {'sameShape': True, 'alphaBitIdentical': exact_alpha, 'finite': finite,
            'maxAbsoluteRGBDifference': maximum, 'rgbRelativeRMSE': rmse,
            'pointwiseFloatTolerancePassed': bounded,
            'passed': finite and exact_alpha and bounded and rmse <= 1e-5}


def compare(native_path, legacy_path):
    paths = (native_path, legacy_path)
    reports = [json.loads(Path(path).read_text(encoding='utf-8')) for path in paths]
    native, legacy = reports
    require(native['renderer'] == legacy['renderer'] == 'sspm-v6', 'Camera A/B requires two v6 captures')
    policies = [validate_camera_policy(report, expected) for report, expected in zip(reports, (False, True))]
    context = ('scene', 'width', 'height', 'frames', 'photonCount', 'seed', 'samplingMode', 'camera',
               'adaptiveSettings', 'composition', 'enableGlobal', 'enableCaustic', 'denoise')
    require(all(native.get(key) == legacy.get(key) for key in context), 'Camera A/B changed a non-camera-policy context')
    for key in set(policies[0]) | set(policies[1]):
        if key not in ('mode', 'policy', 'biasedCompatibilityPolicy'):
            require(policies[0].get(key) == policies[1].get(key), 'Camera A/B changed policy support metadata')
    statistics = {}
    for key in sorted(set(native['adaptiveSspm']) | set(legacy['adaptiveSspm'])):
        values = [report['adaptiveSspm'].get(key) for report in reports]
        if (isinstance(values[0], int) and not isinstance(values[0], bool)) or key == 'sourceAllocations':
            statistics[key] = {'native': values[0], 'legacy': values[1], 'equal': values[0] == values[1]}
    images = [mapped_captures(path, report) for path, report in zip(paths, reports)]
    rough_channels = ('gDiffuseDepth', 'sspmReceiverPosition', 'sspmReceiverNormalArea', 'sspmReceiverSurface')
    rough = {name: {'bitIdentical': bool(np.array_equal(images[0][name], images[1][name]))} for name in rough_channels}
    power = {name: compare_power(images[0][name], images[1][name]) for name in (
        'sspmCausticFlux', 'sspmGlobalFlux', 'sspmCausticFluxFold0', 'sspmCausticFluxFold1',
        'sspmGlobalFluxFold0', 'sspmGlobalFluxFold1', 'sspmIrradiance')}
    classifications, masks = zip(*(classify_pixels(image) for image in images))
    a, b = masks
    both = a['terminal'] & b['terminal']
    occupancy = {'bothTerminalPixels': int(both.sum()),
                 'nativeOnlyTerminalPixels': int((a['terminal'] & ~b['terminal']).sum()),
                 'legacyOnlyTerminalPixels': int((~a['terminal'] & b['terminal']).sum()),
                 'neitherTerminalPixels': int((~a['terminal'] & ~b['terminal']).sum()),
                 'bothTerminalPositionChangedPixels': int((both & np.any(images[0]['gPosW'][..., :3] != images[1]['gPosW'][..., :3], axis=-1)).sum()),
                 'nativeDepthHitNonterminalBlackToLegacyLitTerminalPixels': int((a['depthHit'] & ~a['terminal'] & a['black'] & b['terminal'] & ~b['black']).sum()),
                 'legacyDepthHitNonterminalBlackToNativeLitTerminalPixels': int((b['depthHit'] & ~b['terminal'] & b['black'] & a['terminal'] & ~a['black']).sum())}
    validation = []
    for path in paths:
        file = Path(path).parent / 'validation.json'
        result = json.loads(file.read_text(encoding='utf-8')) if file.exists() else {}
        validation.append({'path': str(file), 'passed': result.get('passed') is True, 'error': result.get('error')})
    passed = (all(item['equal'] for item in statistics.values()) and all(item['bitIdentical'] for item in rough.values()) and
              all(item['passed'] for item in power.values()) and all(item['passed'] for item in validation) and
              all(item['queryMissTerminalPixels'] == 0 for item in classifications))
    return {'native': str(Path(native_path).resolve()), 'legacy': str(Path(legacy_path).resolve()),
            'passed': passed, 'cameraSampling': policies, 'recordedIndependentValidation': validation,
            'photonStatistics': statistics, 'roughAtlas': rough, 'mainPhotonPowerAndKernel': power,
            'cameraPixelClassification': dict(zip(('native', 'legacy'), classifications)), 'occupancyTransitions': occupancy,
            'vbufferEvents': {name: report.get('vbuffer') for name, report in zip(('native', 'legacy'), reports)},
            'auxiliaryReceivers': {name: report['adaptiveSspm'].get('auxiliaryReceiver') for name, report in zip(('native', 'legacy'), reports)},
            'auxiliaryScope': 'Terminal-specific auxiliary patches may change with camera policy, so their counts/powers are reported rather than required equal. Main rough-atlas photon transport is required equal.',
            'conclusionScope': 'Camera-only A/B of a biased compatibility policy. More occupied/lit pixels or changed RGB do not establish unbiased rendering, and global event counters do not identify every nonterminal pixel as a reflection miss.',
            'gpuStarted': False}


def self_test():
    for legacy in (False, True):
        report = {'samplingMode': 0, 'cameraSampling': {'mode': int(legacy), 'policy': 'legacy-fixed-lobe' if legacy else 'native-importance',
            'biasedCompatibilityPolicy': legacy, 'legacyDielectricSelector': float(np.float32(.1)),
            'legacyMixtureSelector': float(np.float32(.2)), 'invalidSamplesTerminate': True, 'photonSamplingMode': 0}}
        validate_camera_policy(report, legacy)
        report['cameraSampling']['photonSamplingMode'] = 1
        rejected = False
        try:
            validate_camera_policy(report, legacy)
        except AssertionError:
            rejected = True
        require(rejected, 'Camera mode silently changed photon sampling')
    empty = np.zeros((1, 6, 4))
    image = {name: empty.copy() for name in ('gPosW', 'gDiffuseDepth', 'sspmReceiverPosition', 'sspmReceiverNormalArea', 'finalOutput', 'sspmV6QueryInfo')}
    image['gDiffuseDepth'][..., 3] = 1
    image['gPosW'][0, :2, 3] = 1
    image['gDiffuseDepth'][0, :4, 3] = .5
    image['finalOutput'][0, [0, 2, 4], :3] = 1
    image['sspmV6QueryInfo'][0, :2, 0] = 1
    classification, _ = classify_pixels(image)
    require(all(value == 1 for value in classification['categories'].values()), 'Pixel classes overlap or conflate nonterminal and zero-irradiance terminals')
    return {'passed': True, 'cameraPoliciesVerified': 2, 'photonModeChangesRejected': True,
            'sixDisjointPixelCategories': True, 'gpuStarted': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path, nargs='?')
    parser.add_argument('legacy', type=Path, nargs='?')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        if args.native is None and args.legacy is None:
            return
    require(args.native is not None and args.legacy is not None and args.output is not None, 'Supply native, legacy and a fresh --output')
    require(not args.output.exists(), 'Preserve existing camera A/B evidence; use a fresh output')
    try:
        result = compare(args.native, args.legacy)
    except (AssertionError, KeyError, ValueError, OSError) as error:
        result = {'passed': False, 'error': f'{type(error).__name__}: {error}', 'gpuStarted': False}
    write_json(args.output, result)
    print(json.dumps({'output': str(args.output), 'passed': result['passed'], 'gpuStarted': False}))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
