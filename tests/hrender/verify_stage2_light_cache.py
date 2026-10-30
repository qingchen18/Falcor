"""验证光源布局复用不改变光照，并隔离灯光突变时的应用长帧。"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from run_stage2 import ROOT, RUNTIME, run, save, sha, sources
from run_stage2_acceptance import difference
from summarize_stage2 import distribution
from analyze_images import read


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    parent = a.output.resolve()
    out = parent / 'light-cache'
    assert not out.exists()
    out.mkdir()
    (out / 'final').mkdir()
    before = json.loads((parent / 'final-source.json').read_text(encoding='utf-8'))
    frozen, executable = sources(), sha(RUNTIME / 'HRenderNew.exe')
    # 本次只修改 CPU 布局分配与入口；所有被测数学着色器保持原字节。
    for name, digest in frozen.items():
        if '/Shaders/' in name:
            assert digest == before['sourceHashes'][name], name
    save(out / 'source.json', {'sourceHashes': frozen, 'executableSha256': executable,
                             'changedSourceFiles': [k for k, v in frozen.items() if before['sourceHashes'].get(k) != v]})
    with zipfile.ZipFile(out / 'source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in frozen:
            archive.write(ROOT / name, name)
    shutil.copy2(RUNTIME / 'HRenderNew.exe', out / 'renderer.exe')
    variants = json.loads((parent / 'final-variants.json').read_text(encoding='utf-8'))
    control = variants['stage2']
    cached = dict(control, args=control['args'] + ['--game-cache-light-layout'])
    save(parent / 'delivery-variants.json', dict(variants, stage2=cached))
    save(parent / 'delivery-selected.json', cached)
    proofs = {}
    for name, extra, reference in [
        ('composite', [], 'stage2-composite.exr'),
        ('global', ['--global-only'], 'final-quality-stage2.exr'),
        ('caustic', ['--caustic-only'], 'final-caustic-stage2.exr')]:
        r = run(out, 'parity-' + name, cached, capture=True, extra=extra)
        assert r['lightLayout']['builds'] == 1 and r['lightLayout']['reuses'] == 0
        proofs[name] = difference(read(out / 'rolling/finalOutput.exr'), read(parent / 'final' / reference))
        assert proofs[name]['relativeL2'] < 2e-6, proofs[name]
        shutil.copy2(out / 'rolling/desktop-preview.png', out / 'final' / (name + '.png'))
        if name == 'composite':
            shutil.copy2(out / 'rolling/finalOutput.exr', out / 'final/composite.exr')
    images = {}
    for name, config in [('uncached', control), ('cached', cached)]:
        r = run(out, 'step-' + name, config, frames=2, capture=True,
                extra=['--light-change-at-frame', '2', '--light-scale', '.7'])
        images[name] = read(out / 'rolling/finalOutput.exr')
        assert r['lightLayout']['builds'] == (1 if name == 'cached' else 2)
        assert r['lightLayout']['reuses'] == (1 if name == 'cached' else 0)
        shutil.copy2(out / 'rolling/finalOutput.exr', out / 'final' / ('step-' + name + '.exr'))
    proofs['lightStep'] = difference(images['cached'], images['uncached'])
    assert proofs['lightStep']['relativeL2'] < 2e-6
    r = run(out, 'zero-intensity', cached, frames=2, extra=['--light-change-at-frame', '2', '--light-scale', '0'])
    assert r['lightLayout']['builds'] == 2 and r['lightLayout']['reuses'] == 0
    assert r['sspm']['allocatedPhotons'] == 0
    run(out, 'lifecycle', cached, frames=6, extra=['--exercise-lifecycle'])
    timings = {}
    for name, config in [('uncached', control), ('cached', cached)]:
        r = run(out, 'window-' + name, config, frames=384, window=True,
                extra=['--light-change-at-frame', '192', '--light-scale', '.7'])
        frames = r['performance']['appFrameIntervals']
        timings[name] = {'appFrameMs': distribution([f['appFrameMs'] for f in frames if f['completedFrame'] > 48]),
                         'changeFrameMs': next(f['appFrameMs'] for f in frames if f['completedFrame'] == 192),
                         'lightLayout': r['lightLayout']}
    save(out / 'bridge.json', {'passed': True, 'imageChecks': proofs, 'timing': timings,
         'scope': 'Static quality/performance and camera videos retain the measured-source version. All shader bytes unchanged; HDR bridge verifies CPU-only layout reuse. Light-step window measurements above are the delivery version.'})
    save(parent / 'delivery-source.json', json.loads((out / 'source.json').read_text(encoding='utf-8')))
    assert sources() == frozen and sha(RUNTIME / 'HRenderNew.exe') == executable
    print(json.dumps(timings, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
