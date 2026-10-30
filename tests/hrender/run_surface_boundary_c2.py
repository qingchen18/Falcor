"""C2 方块边界的当前帧验收；复用 C1 的启动和有界存储约定。"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from statistics import median

import numpy as np
from PIL import Image, ImageFilter

from run_surface_flux_c1 import ROOT, RUNTIME, SEEDS, OpenEXR, run, rgba, save, sha, storage, fixture
from verify_realtime_evidence import percentile


def provenance(out, phase):
    save(out / (phase + '-source.json'), {
        'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'rendererSources': {p.relative_to(ROOT).as_posix(): sha(p)
                            for p in (ROOT / 'Source/HRender').rglob('*') if p.is_file()},
        'executableSha256': sha(RUNTIME / 'HRenderNew.exe'),
    })


def clear_rolling(out):
    rolling = (out / 'rolling').resolve()
    assert rolling.parent == out.resolve() and rolling.name == 'rolling'
    assert out.resolve().is_relative_to(Path('E:/HRenderResults').resolve())
    if not rolling.exists():
        return
    records = [{'path': p.relative_to(out).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)}
               for p in rolling.rglob('*') if p.is_file()]
    with (out / 'retention-events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'action': 'remove evaluated temporary captures; final pictures/HDR and metrics retained',
                                 'files': records}) + '\n')
    shutil.rmtree(rolling)


def prune_development_hdr(out):
    assert out.resolve().is_relative_to(Path('E:/HRenderResults').resolve())
    records = []
    for prefix in ['strict', 'sparse', 'sparse-r2', 'sparse-r3', 'candidate-r4', 'candidate-r5']:
        for scene in ['water', 'plane', 'occlusion']:
            directory = (out / (prefix + '-' + scene)).resolve()
            path = directory / 'finalOutput.exr'
            if not path.exists():
                continue
            assert directory.parent == out.resolve()
            assert (directory / 'desktop-preview.png').is_file() and (directory / 'coverage.json').is_file()
            records.append({'path': path.relative_to(out).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha(path)})
            path.unlink()
    with (out / 'retention-events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'action': 'remove superseded smoke HDR; screenshots, geometry, coverage, commands and provenance retained',
                                 'files': records}) + '\n')
    contracts_path = out / 'contracts.json'
    if contracts_path.is_file():
        contracts = json.loads(contracts_path.read_text(encoding='utf-8'))
        records = []
        for scene in ['water', 'plane']:
            assert contracts['controlParity'][scene]['relativeL2'] < 3e-6
            path = (out / ('final-c1-' + scene) / 'finalOutput.exr').resolve()
            if path.exists():
                assert path.parent.parent == out.resolve() and (out / ('c1-' + scene) / 'finalOutput.exr').is_file()
                records.append({'path': path.relative_to(out).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha(path)})
                path.unlink()
        with (out / 'retention-events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'action': 'remove verified duplicate C1 HDR; original control HDR and parity data retained', 'files': records}) + '\n')


def geometry(folder, report):
    terminal = rgba(folder / 'gPosW.exr')
    normal = rgba(folder / 'sspmTerminalNormal.exr')
    receiver = rgba(folder / 'gDiffuseDepth.exr')
    receiver_normal = rgba(folder / 'sspmReceiverNormalArea.exr')
    surface = np.fromfile(folder / 'sspmTerminalSurface.bin', dtype='<u4').reshape(1080, 1920, 2)
    receiver_surface = np.fromfile(folder / 'sspmReceiverSurface.bin', dtype='<u4').reshape(1080, 1920, 2)
    matrix = np.array(report['camera']['viewProjectionIndexedRows'], dtype='f8')
    homogeneous = np.concatenate([terminal[..., :3], np.ones((1080, 1920, 1))], axis=-1) @ matrix.T
    ndc = homogeneous[..., :3] / np.maximum(homogeneous[..., 3:], 1e-20)
    texel = (ndc[..., :2] * [.5, -.5] + .5) * [1920, 1080] - .5
    base = np.floor(texel).astype('i4')
    fraction = texel - base
    valid = ((terminal[..., 3] > .5) & (normal[..., 3] > 0) & (homogeneous[..., 3] > 0)
             & (ndc[..., 2] >= 0) & (ndc[..., 2] <= 1)
             & (texel[..., 0] >= -.5) & (texel[..., 0] <= 1919.5)
             & (texel[..., 1] >= -.5) & (texel[..., 1] <= 1079.5))
    weight = np.zeros((1080, 1920), dtype='f8')
    for y in [0, 1]:
        for x in [0, 1]:
            qx = np.clip(base[..., 0] + x, 0, 1919)
            qy = np.clip(base[..., 1] + y, 0, 1079)
            n = receiver_normal[qy, qx]
            delta = receiver[qy, qx, :3] - terminal[..., :3]
            epsilon = np.maximum(2e-5, normal[..., 3] * .15)
            same = ((surface[..., 0] == receiver_surface[qy, qx, 0]) & (n[..., 3] > 0)
                    & (np.sum(n[..., :3] * normal[..., :3], axis=-1) >= .95)
                    & (np.abs(np.sum(delta * n[..., :3], axis=-1)) <= epsilon)
                    & (np.abs(np.sum(delta * normal[..., :3], axis=-1)) <= epsilon)
                    & (np.sum(delta * delta, axis=-1) <= normal[..., 3] ** 2 * 1.5 ** 2))
            w = (fraction[..., 0] if x else 1 - fraction[..., 0]) * (fraction[..., 1] if y else 1 - fraction[..., 1])
            weight += np.where(same, w, 0)
    partial = valid & (weight > 1e-6) & (weight < 1 - 1e-5)
    missing = valid & (weight <= 1e-6)
    groups = {}
    for instance in np.unique(surface[..., 0][missing]):
        mask = missing & (surface[..., 0] == instance)
        points = terminal[..., :3][mask]
        groups[str(int(instance))] = {'pixels': int(mask.sum()), 'minPosition': points.min(0).tolist(),
                                     'maxPosition': points.max(0).tolist()}
    return {'validTerminalPixels': int(valid.sum()), 'fullyMatchedPixels': int((valid & ~partial & ~missing).sum()),
            'partiallyMatchedPixels': int(partial.sum()), 'missingReceiverPixels': int(missing.sum()),
            'missingByInstance': groups,
            'scope': 'Geometry only, four bilinear receiver taps; no photon/color thresholds.'}, missing, partial


def capture(out, name, *, boundary=0, diagnostics=False, scene=None, extra=(), seeds=False, channels=(), keep_rolling=False):
    flags = ['--game-surface-boundary', str(boundary)] if boundary else []
    channels = ['finalOutput', *channels]
    if boundary:
        channels += ['gPhotonImage']
    if diagnostics:
        channels += ['gPosW', 'gDiffuseDepth', 'sspmTerminalNormal', 'sspmReceiverNormalArea',
                     'sspmTerminalSurface', 'sspmReceiverSurface']
    report, rolling = run(out, name, scene=scene, frames=len(SEEDS) if seeds else 1,
                          channels=channels, seeds=seeds, extra=[*flags, *extra])
    target = out / name
    assert report['photonNoiseReduction'].get('surfaceBoundary', 0) == boundary
    for filename in ['finalOutput.exr', 'desktop-preview.png']:
        shutil.copy2(rolling / filename, target / filename)
    if diagnostics:
        result, missing, partial = geometry(rolling, report)
        save(target / 'geometry.json', result)
        np.savez_compressed(target / 'geometry-masks.npz', missing=missing, partial=partial)
        print(json.dumps(result), flush=True)
    if boundary:
        status = rgba(rolling / 'gPhotonImage.exr')[..., 3].astype('u4')
        image = rgba(rolling / 'finalOutput.exr')[..., :3]
        result = {'statusCounts': {str(int(v)): int((status == v).sum()) for v in np.unique(status)},
                  'missingSurfacePixels': int((status == 2).sum()),
                  'representedPixels': int(((status & 1) != 0).sum()),
                  'sparseRepresentedPixels': int(((status & 16) != 0).sum()),
                  'representedZeroRGB': int((((status & 1) != 0) & np.all(image == 0, axis=-1)).sum()),
                  'allocation': report['surfaceBoundary']}
        save(target / 'coverage.json', result)
        np.savez_compressed(target / 'projection-status.npz', status=status)
        print(json.dumps(result), flush=True)
    if not keep_rolling:
        clear_rolling(out)
    storage(out)
    return report


def analytic(out):
    scene = 'tests/hrender/fixtures/SurfaceBoundaryRefracted.pyscene'
    extra = ['--global-only', '--game-global-component', '1']
    capture(out, 'analytic-geometry-direct', scene=scene, diagnostics=True, extra=extra, channels=['gThp'], keep_rolling=True)
    rolling = out / 'rolling'
    p = rgba(rolling / 'gPosW.exr')
    throughput = rgba(rolling / 'gThp.exr')[..., :3]
    delta = np.array([-.8, 2, .4]) - p[..., :3].astype('f8')
    distances = np.linalg.norm(delta, axis=-1)
    plane = (p[..., 3] > .5) & (np.abs(p[..., 1]) < 1e-5)
    # 线段与闭 AABB 的 slab 相交法，独立于光子沉积、屏幕核和受光结果。
    lower, upper = np.array([.025, .55, -.3]), np.array([.475, .85, .3])
    inverse = np.divide(1., delta, out=np.full_like(delta, np.inf), where=np.abs(delta) > 1e-20)
    a, b = (lower - p[..., :3]) * inverse, (upper - p[..., :3]) * inverse
    entry, exit = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
    shadow = plane & (exit > np.maximum(entry, 1e-5)) & (entry < 1 - 1e-5)
    reference = (np.maximum(delta[..., 1], 0) / np.maximum(distances, 1e-20) ** 3)[..., None]
    reference = reference * np.array([16, 12, 8]) * np.array([.6, .4, .2]) / np.pi * throughput
    reference[~plane | shadow] = 0
    reference = reference.astype('f4')
    masks = np.load(out / 'analytic-geometry-direct/geometry-masks.npz')
    mismatch = masks['missing'] | masks['partial']
    band = np.array(Image.fromarray(mismatch.astype('u1') * 255).filter(ImageFilter.MaxFilter(17))) > 0
    band &= p[..., 3] > .5
    assert band.sum() > 100, 'Fixture must actually exercise mismatched receivers.'
    lit = plane & ~shadow
    OpenEXR.File({}, {c: np.ascontiguousarray(reference[..., i]) for i, c in enumerate('RGB')}).write(str(out / 'analytic-reference.exr'))
    np.savez_compressed(out / 'analytic-masks.npz', band=band, lit=lit, shadow=shadow, plane=plane)
    save(out / 'analytic-reference.json', {'scene': scene, 'sceneSha256': sha(ROOT / scene),
        'method': 'Exact direct Lambert at terminal world position, camera throughput, segment/AABB visibility.',
        'lightPosition': [-.8, 2, .4], 'occluderBounds': [lower.tolist(), upper.tolist()],
        'bands': {k: int(v.sum()) for k, v in [('band', band), ('lit', lit), ('shadow', shadow)]},
        'seeds': SEEDS, 'collectedGlobalBounces': [0], 'causticEnabled': False,
        'exposureFit': False, 'referenceSha256': sha(out / 'analytic-reference.exr')})
    clear_rolling(out)
    results = {}
    for name, boundary in [('c1', 0), ('strict', 1), ('c2', 2)]:
        flags = ['--game-surface-boundary', str(boundary)] if boundary else []
        destination = out / ('analytic-' + name)
        destination.mkdir()
        statistics = []; average = np.zeros_like(reference, dtype='f8'); zeros = []
        for i, seed, directory, report in seeded_images(out, 'analytic-' + name, scene, [*flags, *extra]):
            image = rgba(directory / 'finalOutput.exr')[..., :3].astype('f8')
            assert np.isfinite(image).all()
            average += image / len(SEEDS)
            statistics.append({'seed': seed, **{region: float(np.sqrt(np.mean((image[mask] - reference[mask]) ** 2)
                / max(np.mean(reference[mask].astype('f8') ** 2), 1e-30)))
                for region, mask in [('boundaryNRMSE', band), ('litNRMSE', lit)]},
                'litZeroPixels': int((lit & np.all(image == 0, axis=-1)).sum()),
                'shadowMeanRGB': image[shadow].mean(0).tolist()})
            zeros.append(lit & np.all(image == 0, axis=-1))
            if i == 0:
                for filename in (['desktop-preview.png'] if name == 'strict' else ['finalOutput.exr', 'desktop-preview.png']):
                    shutil.copy2(directory / filename, destination / filename)
        np.savez_compressed(out / ('analytic-' + name) / 'lit-zero-masks.npz', zeros=np.stack(zeros))
        results[name] = {'singleFrames': statistics, 'boundaryNRMSEMean': float(np.mean([s['boundaryNRMSE'] for s in statistics])),
                         'meanImageBoundaryNRMSE': float(np.sqrt(np.mean((average[band] - reference[band]) ** 2)
                            / np.mean(reference[band].astype('f8') ** 2))), 'allocation': report['surfaceBoundary']}
    old = np.load(out / 'analytic-c1/lit-zero-masks.npz')['zeros']
    for name in ['strict', 'c2']:
        new = np.load(out / ('analytic-' + name) / 'lit-zero-masks.npz')['zeros']
        results[name]['newLitZeroPixelsPerSeed'] = np.sum(new & ~old, axis=(1, 2)).tolist()
    results['boundaryImprovement'] = 1 - results['c2']['boundaryNRMSEMean'] / results['c1']['boundaryNRMSEMean']
    save(out / 'analytic-quality.json', results)
    print(json.dumps({k: v['boundaryNRMSEMean'] for k, v in results.items() if isinstance(v, dict)}), flush=True)
    clear_rolling(out)
    storage(out)


def seeded_images(out, name, scene, extra):
    """固定八种子分批采集；批次只影响磁盘峰值，不改变每帧的随机状态。"""
    index = 0; batch_id = 0
    while index < len(SEEDS):
        available = 240 * 2**20 - storage(out)
        # 本阶段实际 HDR/PNG 小于 24 MiB/帧；保守预留后再启动批次。
        count = min(4, int(available // (24 * 2**20)), len(SEEDS) - index)
        assert count >= 1, 'Please curate superseded captures before continuing.'
        batch = SEEDS[index:index + count]
        flags = [*extra, '--game-evidence-seeds', ','.join(map(str, batch))]
        if count > 1:
            flags += ['--capture-frames', ','.join(map(str, range(1, count)))]
        report, rolling = run(out, name + '-batch-' + str(batch_id), scene=scene, frames=count,
                              channels=['finalOutput'], extra=flags)
        assert report['photonNoiseReduction']['photonSeed'] == batch[-1] and report['sspm']['frameSinceReset'] == 1
        for local, seed in enumerate(batch):
            directory = rolling / f'frame-{local+1}' if local + 1 < count else rolling
            yield index + local, seed, directory, report
        clear_rolling(out)
        index += count; batch_id += 1


def performance(out, quick=False, window=False, label=''):
    repeats = 1 if quick or window else 3
    frames = 960 if window else (96 if quick else 192)
    warmup = 32 if quick else 48
    groups = {'c1': [], 'c2': []}
    for repeat in range(repeats):
        order = [('c1', 0), ('c2', 2)] if repeat % 2 == 0 else [('c2', 2), ('c1', 0)]
        for name, boundary in order:
            run_name = ('window' if window else 'probe' if quick else 'perf') + ('-' + label if label else '') + f'-r{repeat}-' + name
            extra = ['--camera-step-z', '.001']
            if boundary:
                extra += ['--game-surface-boundary', str(boundary)]
            if not window:
                extra += ['--profile-gpu', '--benchmark-warmup', str(warmup)]
            report, _ = run(out, run_name, frames=frames, capture=False, window=window, extra=extra)
            assert report['photonNoiseReduction']['surfaceBoundary'] == boundary
            if window:
                values = [row['appFrameMs'] for row in report['performance']['appFrameIntervals'] if row['completedFrame'] > warmup]
            else:
                values = [row['pipelineGpuMs'] for row in report['performance']['timingFrames'] if row['frame'] > warmup]
            groups[name].append({'run': run_name, 'samples': len(values), 'p50': percentile(values, .5),
                                  'p95': percentile(values, .95), 'max': max(values),
                                  'meanFps': 1000 / np.mean(values) if window else None,
                                  'resourcePayloadBytes': report['sspmSurfaceResources']['payloadBytes'],
                                  'allocation': report['surfaceBoundary']})
    summary = {name: {'runs': rows, 'p50': median(row['p50'] for row in rows),
                      'p95': median(row['p95'] for row in rows)} for name, rows in groups.items()}
    summary['extraP50Ms'] = summary['c2']['p50'] - summary['c1']['p50']
    filename = 'window' if window else 'performance-probe' if quick else 'performance'
    save(out / (filename + ('-' + label if label else '') + '.json'), summary)
    print(json.dumps(summary), flush=True)
    storage(out)


def plane_positions(report):
    inverse = np.linalg.inv(np.array(report['camera']['viewProjectionIndexedRows'], dtype='f8'))
    camera = np.array(report['camera']['position'])
    yy, xx = np.mgrid[:1080, :1920]
    clip = np.stack([(xx + .5) / 1920 * 2 - 1, 1 - (yy + .5) / 1080 * 2,
                     np.full_like(xx, .5, dtype='f8'), np.ones_like(xx)], axis=-1)
    world = clip @ inverse.T
    direction = world[..., :3] / world[..., 3:] - camera
    return camera - (camera[1] / direction[..., 1])[..., None] * direction


def contracts(out, candidate, run_label):
    results = {'controlParity': {}, 'distanceCalibration': {}}
    for scene, path in [('water', None), ('plane', 'tests/hrender/fixtures/QualityLambertPlane.pyscene')]:
        if not (out / ('final-c1-' + scene) / 'finalOutput.exr').exists():
            capture(out, 'final-c1-' + scene, scene=path)
        before = rgba(out / ('c1-' + scene) / 'finalOutput.exr')[..., :3].astype('f8')
        after = rgba(out / ('final-c1-' + scene) / 'finalOutput.exr')[..., :3].astype('f8')
        relative = float(np.linalg.norm(after - before) / np.linalg.norm(before))
        assert relative < 3e-6, ('C1 control changed', scene, relative)
        results['controlParity'][scene] = {'relativeL2': relative, 'maxAbs': float(np.max(np.abs(after - before)))}
        save(out / 'contracts-progress.json', results)
    for distance in [3, 5, 8]:
        name = 'distance-' + run_label + '-' + str(distance)
        scene, _ = fixture(out, 'c2-' + name, distance=distance)
        means = []; zeros = []
        destination = out / name; destination.mkdir()
        for i, seed, directory, report in seeded_images(out, name, scene, ['--game-surface-boundary', '2']):
            if i == 0:
                points = plane_positions(report)
                mask = (np.abs(points[..., 0]) <= .3) & (np.abs(points[..., 2]) <= .3)
                delta = np.array([0, 2, 0]) - points[mask]
                expected = (delta[:, 1] / np.linalg.norm(delta, axis=1) ** 3)[:, None]
                expected = expected * np.array([16, 12, 8]) * np.array([.6, .4, .2]) / np.pi
            values = rgba(directory / 'finalOutput.exr')[..., :3][mask].astype('f8')
            means.append(values.mean(0)); zeros.append(int(np.all(values == 0, axis=-1).sum()))
            if i == 0 and distance == 5:
                shutil.copy2(directory / 'desktop-preview.png', destination / 'single-frame.png')
        means = np.array(means); average = means.mean(0); reference = expected.mean(0)
        results['distanceCalibration'][str(distance)] = {'seeds': SEEDS, 'pixels': int(mask.sum()),
            'seedMeanRGB': means.tolist(), 'meanRGB': average.tolist(), 'referenceMeanRGB': reference.tolist(),
            'relativeMeanErrorRGB': (average / reference - 1).tolist(), 'litZeroPixelsPerSeed': zeros,
            'mean95HalfWidthRGB': (2.365 * means.std(0, ddof=1) / np.sqrt(len(SEEDS))).tolist()}
        save(out / 'contracts-progress.json', results)
        clear_rolling(out)
    reference = np.array(results['distanceCalibration']['5']['meanRGB'])
    results['distanceMeanRelativeDriftRGB'] = {str(d): (np.array(results['distanceCalibration'][str(d)]['meanRGB']) / reference - 1).tolist()
                                              for d in [3, 8]}
    results['worstDistanceDrift'] = max(abs(v) for row in results['distanceMeanRelativeDriftRGB'].values() for v in row)
    results['worstAnalyticMeanError'] = max(abs(v) for row in results['distanceCalibration'].values() for v in row['relativeMeanErrorRGB'])
    assert results['worstDistanceDrift'] <= .02 and results['worstAnalyticMeanError'] <= .05
    if not (out / 'c2-backlit/finalOutput.exr').exists():
        capture(out, 'c2-backlit', boundary=2, scene='tests/hrender/fixtures/AdaptiveThinSheetBacklight.pyscene')
    image = rgba(out / 'c2-backlit/finalOutput.exr')[..., :3]
    results['backlit'] = {'maxAbs': float(np.max(np.abs(image))), 'nonzeroRGBPixels': int(np.any(image != 0, axis=-1).sum())}
    assert results['backlit']['maxAbs'] == 0
    if not (out / 'c2-tessellated/finalOutput.exr').exists():
        capture(out, 'c2-tessellated', boundary=2, scene='tests/hrender/fixtures/RealtimeLambertTessellated.pyscene')
    a = rgba(out / (candidate + '-plane') / 'finalOutput.exr')[..., :3].astype('f8')
    b = rgba(out / 'c2-tessellated/finalOutput.exr')[..., :3].astype('f8')
    results['tessellation'] = {'relativeL2': float(np.linalg.norm(a - b) / np.linalg.norm(a)),
                               'relativeMeanRGB': (b.mean((0, 1)) / a.mean((0, 1)) - 1).tolist()}
    results['tessellation']['pixelAgreement0p2PercentMet'] = results['tessellation']['relativeL2'] < .002
    report = json.loads((out / 'c2-tessellated/result.json').read_text(encoding='utf-8'))
    points = plane_positions(report)
    delta = np.array([0, 2, 0]) - points
    reference = (delta[..., 1] / np.linalg.norm(delta, axis=-1) ** 3)[..., None]
    reference = reference * np.array([16, 12, 8]) * np.array([.6, .4, .2]) / np.pi
    u, v = (points[..., 0] + 2) / .25, (points[..., 2] + 2) / .25
    edge = np.minimum(np.abs(u - np.round(u)), np.abs(v - np.round(v)))
    edge = np.minimum(edge, np.abs((u % 1) + (v % 1) - 1) / np.sqrt(2)) * .25
    pixel = np.linalg.norm(points[540, 961] - points[540, 960])
    seam, interior = edge < pixel, edge > 3 * pixel
    scales = {}
    for label, mask in [('meshEdge', seam), ('interior', interior)]:
        scales[label] = {'pixels': int(mask.sum()),
            'linearLeastSquaresScaleToAnalytic': float(np.sum(b[mask] * reference[mask]) / np.sum(reference[mask] ** 2))}
    gap = abs(scales['meshEdge']['linearLeastSquaresScaleToAnalytic'] - scales['interior']['linearLeastSquaresScaleToAnalytic'])
    results['tessellation']['geometryBandDiagnostic'] = {'bands': scales, 'scaleGap': gap,
        'scope': 'Mean brightness diagnostic on geometry-selected mesh edges and interior; never rescales renderer/image.'}
    save(out / 'contracts-progress.json', results)
    assert gap < .02 and abs(scales['meshEdge']['linearLeastSquaresScaleToAnalytic'] - 1) < .05
    report, _ = run(out, 'c2-lifecycle', frames=6, capture=False,
                    extra=['--game-surface-boundary', '2', '--exercise-lifecycle'])
    results['lifecycle'] = {'success': report['success'], 'resolution': [report['width'], report['height']],
                             'allocation': report['surfaceBoundary']}
    save(out / 'contracts.json', results)
    print(json.dumps({k: results[k] for k in ['worstDistanceDrift', 'worstAnalyticMeanError', 'backlit', 'tessellation']}), flush=True)
    storage(out)


def views(out):
    result = {}
    for name, offset in [('near', -.4), ('far', .4)]:
        for variant, boundary in [('c1', 0), ('c2', 2)]:
            capture(out, 'view-' + name + '-' + variant, boundary=boundary,
                    extra=['--camera-offset-z', str(offset)])
        a = rgba(out / ('view-' + name + '-c1/finalOutput.exr'))[..., :3]
        b = rgba(out / ('view-' + name + '-c2/finalOutput.exr'))[..., :3]
        coverage = json.loads((out / ('view-' + name + '-c2/coverage.json')).read_text(encoding='utf-8'))
        result[name] = {'cameraOffsetZ': offset, 'coverage': coverage,
            'newAllZeroPixels': int((np.all(b == 0, axis=-1) & np.any(a > 0, axis=-1)).sum()),
            'scope': 'Same-pose comparison. Whole-image means across camera distances are not an energy invariant.'}
        assert coverage['missingSurfacePixels'] == 0 and result[name]['newAllZeroPixels'] == 0
        assert coverage['allocation']['capacityOverflow'] == coverage['allocation']['planeSlotCollisions'] == 0
        save(out / 'views.json', result)
        # 最终视角 PNG、命令与覆盖数据保留；两个临时视角 HDR 已完成配对检查。
        records = []
        for variant in ['c1', 'c2']:
            path = (out / ('view-' + name + '-' + variant) / 'finalOutput.exr').resolve()
            assert path.parent.parent == out.resolve()
            records.append({'path': path.relative_to(out).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha(path)})
            path.unlink()
        with (out / 'retention-events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'action': 'paired dolly-pose HDR evaluated; final PNG and coverage retained', 'files': records}) + '\n')
    storage(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=['prepare', 'strict-smoke', 'sparse-smoke', 'sparse-r2', 'sparse-r3',
                        'analytic', 'performance-probe', 'performance', 'window', 'cleanup', 'candidate', 'contracts', 'views'], required=True)
    parser.add_argument('--label', default='')
    parser.add_argument('--run-label', default='verify')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert all(c in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in args.label)
    assert all(c in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in args.run_label)
    provenance(out, args.phase + ('-' + args.label if args.label else ''))
    if args.phase == 'cleanup':
        clear_rolling(out)
        prune_development_hdr(out)
    elif args.phase == 'prepare':
        capture(out, 'c1-water', diagnostics=True)
        capture(out, 'c1-plane', scene='tests/hrender/fixtures/QualityLambertPlane.pyscene')
        capture(out, 'c1-occlusion', scene='tests/hrender/fixtures/RealtimeLambertOcclusion.pyscene')
    elif args.phase == 'analytic':
        analytic(out)
    elif args.phase == 'contracts':
        contracts(out, 'candidate-' + args.label, args.run_label)
    elif args.phase == 'views':
        views(out)
    elif args.phase in ['performance-probe', 'performance', 'window']:
        performance(out, quick=args.phase == 'performance-probe', window=args.phase == 'window', label=args.label)
    else:
        name = args.phase if args.phase in ['sparse-r2', 'sparse-r3'] else args.phase.split('-')[0]
        name += '-' + args.label if args.label else ''
        boundary = 1 if name == 'strict' else 2
        capture(out, name + '-water', boundary=boundary, diagnostics=True)
        capture(out, name + '-plane', boundary=boundary, scene='tests/hrender/fixtures/QualityLambertPlane.pyscene')
        capture(out, name + '-occlusion', boundary=boundary, scene='tests/hrender/fixtures/RealtimeLambertOcclusion.pyscene')


if __name__ == '__main__':
    main()
