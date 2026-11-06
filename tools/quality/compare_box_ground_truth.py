"""同机位 HDR 对齐与离线参考误差核对，固定曝光且不筛选成功像素。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from analyze_images import read, srgb

REGIONS = {'front': [560, 220, 930, 875], 'side': [1035, 220, 1215, 885],
           'wall': [1425, 266, 1770, 700], 'floor': [1400, 1025, 1800, 1068]}
Y = np.array([.2126, .7152, .0722])
ALBEDO = np.array([.72509765625, .7099609375, .68017578125])


def block(a, size):
    h, w = a.shape[:2]
    return a[:h//size*size, :w//size*size].reshape(h//size, size, w//size, size, -1).mean((1, 3))


def relative_rms(a, b):
    return float(np.sqrt(np.sum((a-b)**2)/np.maximum(np.sum(b*b), 1e-30)))


def metrics(a, b):
    result = {}
    for region, (x, y, r, d) in REGIONS.items():
        aa, bb = a[y:d, x:r].astype('f8'), b[y:d, x:r].astype('f8')
        ay, by = (aa@Y)[..., None], (bb@Y)[..., None]
        ac, bc = aa/ALBEDO, bb/ALBEDO
        arg, brg = (ac[..., 0]-ac[..., 1])[..., None], (bc[..., 0]-bc[..., 1])[..., None]
        result[region] = {
            'meanRGB': aa.mean((0, 1)).tolist(), 'referenceMeanRGB': bb.mean((0, 1)).tolist(),
            'meanYRelativeDifference': float(ay.mean()/by.mean()-1),
            'meanRGBRelativeDifference': (aa.mean((0, 1))/bb.mean((0, 1))-1).tolist(),
            'pixelRelativeRmsRGB': relative_rms(aa, bb), 'pixelRelativeRmsY': relative_rms(ay, by),
            'block8RelativeRmsY': relative_rms(block(ay, 8), block(by, 8)),
            'block16RelativeRmsY': relative_rms(block(ay, 16), block(by, 16)),
            'block16AlbedoNormalizedRgRms': float(np.sqrt(np.mean((block(arg, 16)-block(brg, 16))**2))),
            'zeroFraction': float(np.all(aa <= 0, axis=-1).mean()),
            'displayClippedFraction': float(np.any(aa > 1, axis=-1).mean()),
        }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--comparison', nargs='+', required=True, help='name=absolute EXR path')
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ref = read(args.reference)
    files = {'reference': args.reference, **{name: Path(path) for name, path in (v.split('=', 1) for v in args.comparison)}}
    result = {'reference': str(args.reference.resolve()), 'referenceConverged': False,
              'scope': '单帧高采样离线参考；是否足够稳定由独立采样和深度核对另行判断。',
              'roiXYXY': REGIONS, 'exposureFit': False, 'denoising': False, 'comparisons': {}, 'files': {}}
    for name, path in files.items():
        rgb = ref if name == 'reference' else read(path)
        result['files'][name] = {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        result['comparisons'][name] = metrics(rgb, ref)
        Image.fromarray(srgb(rgb)).save(out/(name+'.jpg'), quality=95, subsampling=0)
        Image.fromarray(srgb(rgb*.5)).save(out/(name+'-minus1ev.jpg'), quality=95, subsampling=0)
    (out/'comparison.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({k: {r: {'meanY': v['meanYRelativeDifference'], 'rmsY': v['pixelRelativeRmsY']}
                         for r, v in value.items()} for k, value in result['comparisons'].items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
