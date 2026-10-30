"""Stage 2：有界的单帧实验；渲染结果不读取历史光照。"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from run_surface_ab import ROOT, RUNTIME, command

sys.path.insert(0, str(ROOT / 'tools/quality'))
from analyze_images import read, ROIS


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in (ROOT / 'Source/HRender').rglob('*') if p.is_file()}


def check_storage(out):
    scope = out.parent if (out.parent / 'first-candidate-rejection.json').is_file() else out
    size = sum(p.stat().st_size for p in scope.rglob('*') if p.is_file())
    assert size < 500 * 2**20, f'阶段存储超限：{size / 2**20:.1f} MiB'
    assert shutil.disk_usage(out.anchor).free > 8 * 2**30
    return size


def run(out, name, config, *, frames=1, seed=1337, capture=False, extra=(), window=False):
    check_storage(out)
    directory = out / name
    directory.mkdir()
    args = list(config.get('args', [])) + list(extra)
    cmd = command(directory, frames=frames, seed=seed, photons=config.get('photons', 2600000),
                  scene=config.get('scene'), capture=False, extra=args)
    if window:
        assert cmd.count('--headless') == 1
        cmd.remove('--headless')
    if capture:
        rolling = out / 'rolling'
        rolling.mkdir(exist_ok=True)
        cmd += ['--capture-no-raw', '--capture-channels', 'finalOutput', '--capture-dir', str(rolling)]
    save(directory / 'command.json', cmd)
    print('START ' + name, flush=True)
    with (directory / 'console.log').open('w', encoding='utf-8') as log:
        process = subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, timeout=300)
    assert process.returncode == 0, directory
    report = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    assert report['success'] and not report['denoise'] and not report['vrEnabled']
    expected = (317, 191) if '--exercise-lifecycle' in cmd else (1920, 1080)
    assert (report['width'], report['height']) == expected
    assert not report['photonNoiseReduction']['imageDenoising']
    assert not report['photonNoiseReduction']['radianceHistory']
    if window:
        assert report['photonCount'] == config.get('photons', 2600000), '窗口运行的光子数被改变。'
        for flag, field, default in [('--game-trace-mode', 'traceMode', 0),
                                      ('--game-density-mode', 'densityMode', 0),
                                      ('--game-roulette-mode', 'rouletteMode', 1)]:
            values = [int(args[i + 1]) for i, value in enumerate(args[:-1]) if value == flag]
            selected = values[-1] if values else default
            assert report['photonNoiseReduction'][field] == selected, field
    if '--reference-film-mean' not in cmd:
        assert not report['referenceFilmMean']['enabled']
    print('DONE ' + name, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variants', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--phase', choices=['quality', 'performance', 'app'], required=True)
    parser.add_argument('--seeds', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--frames', type=int, default=144)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--secondary-reference', type=Path)
    parser.add_argument('--component', choices=['global', 'caustic', 'composite'], default='global')
    parser.add_argument('--keep-cold-proof', action='store_true')
    parser.add_argument('--batch', action='store_true', help='快速筛选使用同一次进程的独立本帧随机流；正式验收仍用独立种子。')
    parser.add_argument('--sequence', action='store_true', help='逐帧注入独立种子并重置光子帧索引，与冷启动单帧对照。')
    a = parser.parse_args()
    assert not (a.batch and a.sequence)
    out = a.output.resolve()
    assert (out / 'before.json').is_file()
    variants = json.loads(a.variants.read_text(encoding='utf-8'))
    frozen = sources()
    exe = sha(RUNTIME / 'HRenderNew.exe')
    provenance = out / (a.label + '-provenance.json')
    assert not provenance.exists()
    save(provenance, {'sourceHashes': frozen, 'executableSha256': exe, 'variants': variants})
    if a.phase in ['performance', 'app']:
        names = list(variants)
        for repeat in range(a.repeats):
            order = names[repeat % len(names):] + names[:repeat % len(names)]
            for name in order:
                extra = ['--camera-step-z', '.001']
                if a.phase == 'performance':
                    extra += ['--profile-gpu', '--benchmark-warmup', '48']
                run(out, f'{a.label}-r{repeat}-{name}', variants[name], frames=a.frames, extra=extra)
    else:
        seeds = [1337, 2112, 4099, 7301, 104729, 65537, 8191, 12289]
        seeds += [1664525 * i + 1013904223 for i in range(56)]
        assert 1 <= a.seeds <= len(seeds)
        reference = read(a.reference).astype('f8') if a.reference else None
        secondary = read(a.secondary_reference).astype('f8') if a.secondary_reference else None
        component_flags = {'global': ['--global-only'], 'caustic': ['--caustic-only'], 'composite': []}[a.component]
        stats = {}
        final = out / 'final'
        final.mkdir(exist_ok=True)
        samples = []
        for name, config in variants.items():
            mean = np.zeros((1080, 1920, 3), dtype='f8')
            m2 = np.zeros_like(mean)
            if a.batch or a.sequence:
                extra = component_flags + ['--capture-frames', ','.join(str(i) for i in range(1, a.seeds))]
                if a.sequence:
                    extra += ['--game-evidence-seeds', ','.join(str(s) for s in seeds[:a.seeds])]
                run(out, f'{a.label}-{name}-batch', config, frames=a.seeds, capture=True,
                    extra=extra)
            for index, seed in enumerate(seeds[:a.seeds]):
                if not (a.batch or a.sequence):
                    run(out, f'{a.label}-{name}-s{seed}', config, seed=seed, capture=True, extra=component_flags)
                capture_dir = out / 'rolling'
                if (a.batch or a.sequence) and index + 1 < a.seeds:
                    capture_dir = capture_dir / f'frame-{index + 1}'
                image_path = capture_dir / 'finalOutput.exr'
                if a.sequence:
                    report_path = capture_dir / 'result.json' if index + 1 < a.seeds else out / f'{a.label}-{name}-batch/result.json'
                    report = json.loads(report_path.read_text(encoding='utf-8'))
                    assert report['photonNoiseReduction']['photonSeed'] == seed
                    assert report['sspm']['frameSinceReset'] == 1
                image = read(image_path).astype('f8')
                delta = image - mean
                mean += delta / (index + 1)
                m2 += delta * (image - mean)
                sample = {'variant': name, 'seed': 1337 if a.batch else seed,
                                'frame': index + 1 if a.batch else 1,
                                'renderedFrame': index + 1 if a.batch or a.sequence else 1,
                                'photonFrameIndex': index if a.batch else 0, 'sha256': sha(image_path), 'roi': {}}
                for region_name, (x0, y0, x1, y1) in ROIS.items():
                    region = np.s_[y0:y1, x0:x1, :]
                    values = image[region]
                    row = {'meanRGB': values.mean((0, 1)).tolist(), 'meanSquare': float(np.mean(values * values))}
                    if reference is not None:
                        row['mseToReference'] = float(np.mean((values - reference[region])**2))
                    if secondary is not None:
                        row['mseToSecondaryReference'] = float(np.mean((values - secondary[region])**2))
                    sample['roi'][region_name] = row
                samples.append(sample)
                if index == 0:
                    shutil.copy2(capture_dir / 'desktop-preview.png', final / f'{a.label}-{name}.png')
                    shutil.copy2(image_path, final / f'{a.label}-{name}.exr')
                if a.keep_cold_proof and seed == 2112:
                    shutil.copy2(image_path, final / f'{a.label}-{name}-cold-s2112.exr')
                if capture_dir != out / 'rolling':
                    assert capture_dir.resolve().parent == (out / 'rolling').resolve()
                    shutil.rmtree(capture_dir)
            # CPU 统计均值仅作误差参考，绝不反馈给实时渲染器。
            np.save(out / 'rolling' / (name + '-mean.npy'), mean.astype('f4'))
            stats[name] = {}
            variance = m2 / max(a.seeds - 1, 1)
            for label, (x0, y0, x1, y1) in ROIS.items():
                region = np.s_[y0:y1, x0:x1, :]
                m, v = mean[region], variance[region]
                row = {'meanRGB': m.mean((0, 1)).tolist(), 'variance': float(v.mean()),
                       'meanImageSquare': float(np.mean(m * m))}
                if reference is not None:
                    ref = reference[region]
                    row['referenceMeanSquare'] = float(np.mean(ref * ref))
                    bias2 = float(np.mean((m - ref)**2))
                    # 样本均值误差扣除自身有限样本噪声；参考噪声仍单独报告。
                    row['meanMseToReference'] = bias2
                    row['singleFrameNrmse'] = float(np.sqrt((bias2 + v.mean() * (a.seeds - 1) / a.seeds) /
                                                          max(np.mean(ref * ref), 1e-30)))
                if secondary is not None:
                    ref = secondary[region]
                    mse = np.mean([s['roi'][label]['mseToSecondaryReference'] for s in samples if s['variant'] == name])
                    row['secondaryReferenceMeanSquare'] = float(np.mean(ref * ref))
                    row['singleFrameNrmseSecondary'] = float(np.sqrt(mse / max(row['secondaryReferenceMeanSquare'], 1e-30)))
                stats[name][label] = row
        save(out / (a.label + '-statistics.json'), {'seeds': [1337] if a.batch else seeds[:a.seeds],
              'component': a.component,
              'reference': {'path': str(a.reference), 'sha256': sha(a.reference)} if a.reference else None,
              'secondaryReference': {'path': str(a.secondary_reference), 'sha256': sha(a.secondary_reference)} if a.secondary_reference else None,
              'scope': 'independent per-frame streams, screening only' if a.batch else 'independent seeds',
              'regions': stats, 'samples': samples})
    assert sources() == frozen and sha(RUNTIME / 'HRenderNew.exe') == exe
    check_storage(out)


if __name__ == '__main__':
    main()
