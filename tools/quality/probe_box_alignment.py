"""固定机位的 SSPM 参数诊断；每个输出都是单帧，不改变默认配置。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tests/hrender'))
from run_caustic_footprint_d import box, settings
from run_surface_flux_c1 import run, save, sha, RUNTIME
from run_surface_boundary_c2 import clear_rolling
from analyze_images import read, srgb


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    scene = box(out)
    provenance = json.loads(Path('E:/HRenderResults/SSPM-Box-RT-20261104/provenance.json').read_text(encoding='utf-8'))
    assert sha(RUNTIME/'HRenderNew.exe') == provenance['executableSha256']
    assert all(sha(ROOT/name) == digest for name, digest in provenance['sourceHashes'].items())
    results = {}
    for name, photons, bounces in [('D-depth24', 2600000, 24), ('D-budget4x-depth24', 10400000, 24)]:
        flags = settings('D')
        flags[flags.index('--photon-max-bounces')+1] = str(bounces)
        report, temp = run(out, name, scene=scene, photons=photons, extra=flags)
        assert report['gameS2']['causticFootprint'] and report['gameS2']['surfaceGlobal']
        assert report['photonMaxBounces'] == bounces and report['frames'] == 1
        assert not report['referenceFilmMean']['enabled']
        rgb = read(temp/'finalOutput.exr')
        shutil.copy2(temp/'finalOutput.exr', out/(name+'.exr'))
        Image.fromarray(srgb(rgb)).save(out/(name+'.jpg'), quality=95, subsampling=0)
        results[name] = {'pathsPerFrame': photons, 'maxBounces': bounces,
                         'exrSha256': sha(out/(name+'.exr')), 'nonfinite': int(np.count_nonzero(~np.isfinite(rgb))),
                         'scope': '单帧参数诊断；不是已优化的默认版本，非正式性能测量'}
        clear_rolling(out)
    save(out/'probe.json', results)


if __name__ == '__main__':
    main()
