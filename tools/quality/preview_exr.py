"""Display scene-linear EXR with the renderer's fixed sRGB output transform."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'build/sspm-quality/python-deps'))
import OpenEXR
import numpy as np
from PIL import Image


def read_rgb(path):
    with OpenEXR.File(str(path), separate_channels=True) as image:
        channels = image.channels()
        return np.stack([channels[c].pixels for c in ['R', 'G', 'B']], axis=-1).astype(np.float32)


def srgb(rgb):
    value = np.maximum(rgb, 0)
    display = np.where(value <= .0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - .055)
    return np.rint(np.clip(display, 0, 1) * 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    output = args.output or args.input.with_suffix('.png')
    assert not output.exists(), 'Preserve original previews'
    rgb = read_rgb(args.input)
    assert rgb.shape == (1080, 1920, 3) and np.isfinite(rgb).all()
    Image.fromarray(srgb(rgb)).save(output)
    data = {'source': str(args.input.resolve()), 'sourceSha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
        'output': str(output.resolve()), 'resolution': [1920, 1080], 'displayTransform': 'sRGB OETF, exposure 0, no auto exposure or per-image normalization',
        'linearMeanRgb': rgb.mean(axis=(0, 1), dtype=np.float64).tolist(), 'linearMaximum': float(rgb.max())}
    output.with_suffix('.preview.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(data))


if __name__ == '__main__':
    main()
