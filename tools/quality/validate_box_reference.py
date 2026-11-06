"""独立半批估计目标图残余噪声，同时核对另一实现和路径截断。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from analyze_images import read
from compare_box_ground_truth import REGIONS, Y, block, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    case = out/'gpu-65536-unlimited'
    execution = json.loads((case/'execution.json').read_text(encoding='utf-8'))
    assert execution['status'] == 'completed' and execution['completedSpp'] == 65536
    assert execution['maxDepth'] == -1 and execution['independentSpp'] == [32768, 32768]
    ref = read(case/'reference-65536.exr')
    a, b = [read(case/f'independent-{i}.exr') for i in range(2)]
    assert np.allclose((a.astype('f8')+b)/2, ref, rtol=2e-7, atol=1e-7)
    pbrt = read(out/'seed-a/box.exr')
    finite = read(out/'gpu-16384/reference-16384.exr')
    halved = read(case/'reference-32768.exr')
    pair = metrics(a, b)
    external = metrics(pbrt, ref)
    tail = metrics(finite, ref)
    doubled = metrics(halved, ref)
    regions = {}
    for name, (x, y, r, d) in REGIONS.items():
        # 两个等长独立半批之差的一半，与它们均值的采样方差相同。
        difference = ((a[y:d, x:r].astype('f8')-b[y:d, x:r])/2)@Y
        truth = ref[y:d, x:r].astype('f8')@Y
        rms = float(np.sqrt(np.sum(difference*difference)/np.sum(truth*truth)))
        small = block(difference[..., None], 8)
        small_truth = block(truth[..., None], 8)
        coarse = float(np.sqrt(np.sum(small*small)/np.sum(small_truth*small_truth)))
        regions[name] = {'estimatedFullImageNoiseRmsY': rms, 'estimatedBlock8NoiseRmsY': coarse,
            'independentPairMeanRGBDifference': pair[name]['meanRGBRelativeDifference'],
            'samplingPrecisionMet': rms < .02 and coarse < .003 and
                max(abs(v) for v in pair[name]['meanRGBRelativeDifference']) < .002}
    manifest = json.loads((out/'seed-a/box.json').read_text(encoding='utf-8'))
    result = {'schemaVersion': 1, 'reference': str(case/'reference-65536.exr'),
        'referenceSha256': hashlib.sha256((case/'reference-65536.exr').read_bytes()).hexdigest(),
        'cameraAligned': execution['camera'] == manifest['camera'] and execution['cameraRayMaxError'] < 2e-6,
        'noExposureFit': True, 'noDenoising': not execution['imageDenoising'],
        'noDensityKernel': not execution['densityKernel'], 'maxDepth': -1,
        'regions': regions, 'independentHalfComparison': pair,
        'nested32768To65536': doubled, 'pbrtComparison': external, 'depth24Comparison': tail,
        'crossRendererMaxRegionMeanDifference': max(abs(v['meanYRelativeDifference']) for v in external.values()),
        'depth24MaxRegionMeanDifference': max(abs(v['meanYRelativeDifference']) for v in tail.values()),
        'samplingPrecisionSatisfiedForAllROIs': all(v['samplingPrecisionMet'] for v in regions.values()),
        'exactGroundTruthClaimed': False,
        'scope': '固定近景的高质量数值参考；半批方差估计不构成逐像素真值或所有场景的正确性证明。',
        'thresholds': {'estimatedRmsY': .02, 'estimatedBlock8RmsY': .003, 'independentMeanRGBDifference': .002}}
    (out/'reference-validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['regions','crossRendererMaxRegionMeanDifference',
        'depth24MaxRegionMeanDifference','samplingPrecisionSatisfiedForAllROIs']},ensure_ascii=False))


if __name__ == '__main__':
    main()
