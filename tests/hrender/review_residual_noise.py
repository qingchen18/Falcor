"""只读诊断V3残留彩噪；不修改着色器，不向渲染器提供多帧均值。"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image

from run_surface_flux_c1 import ROOT, SEEDS, run, rgba, save, sha, storage
from run_surface_boundary_c2 import clear_rolling
from run_view_stability_v1 import identity
from analyze_photon_color_noise import fluctuations


POSES = {
    'wall': {'position': [0, .9909, 4.3153], 'target': [0, .9909, 3.3153],
             'rois': {'wall': [880, 440, 1200, 760]}},
    'block': {'position': [1.0259, .5755, .0405], 'target': [.0607, .5352, -.2179],
              'rois': {'block': [880, 420, 1200, 740], 'wall': [1710, 420, 1910, 820]}},
}
FLAGS = ['--game-surface-boundary', '7', '--game-photon-sequence', '2',
         '--game-smooth-global', '--game-roulette-mode', '3', '--photon-max-bounces', '10']


def crop(array, box):
    x0, y0, x1, y1 = box
    return array[y0:y1, x0:x1]


def preview(folder, destination, rois):
    with Image.open(folder/'desktop-preview.png') as im:
        im.convert('RGB').save(destination.with_suffix('.jpg'), quality=93)
        for name, box in rois.items():
            im.crop(box).convert('RGB').save(destination.parent/(destination.name+'-'+name+'.jpg'), quality=97)


def prepare(out):
    assert not (out/'source.json').exists()
    save(out/'source.json', identity())
    save(out/'scope.json', {
        'purpose': 'Diagnose user-reported residual noise; no renderer implementation changes',
        'resolution': [1920, 1080], 'photons': 2600000, 'bounces': 10,
        'seeds': SEEDS, 'poses': POSES, 'flags': FLAGS,
        'limits': ['GUI screenshot does not expose all current settings; reproduce with frozen launcher defaults.',
                   'Eight independent seeds are offline evaluation only; no radiance history or image denoising.',
                   'Timing from capture runs is not a formal performance measurement.',
                   'Geometric near weight can be disabled by primary-receiver acceptance; report status separately.'],
    })
    fixtures = out/'fixtures'
    fixtures.mkdir()
    source = (ROOT/'data/HRender/scenes/water-caustic/waterCaustic.pyscene').as_posix()
    for name, description in POSES.items():
        lines = ['from falcor import *', f'sceneBuilder.importScene({source!r})', 'camera=Camera()']
        for field in ['position', 'target']:
            lines.append(f'camera.{field}=float3({",".join(map(str,description[field]))})')
        lines += ['camera.up=float3(0,1,0)', 'camera.focalLength=66.0',
                  'sceneBuilder.addCamera(camera)', 'sceneBuilder.selectedCamera=camera']
        (fixtures/(name+'.pyscene')).write_text('\n'.join(lines)+'\n', encoding='utf-8')
    for name, file in [('wall', 'codex-clipboard-c62bdbd2-daf0-405c-8c84-4483bbe25fdd.png'),
                       ('block', 'codex-clipboard-ef2d1319-274f-4cd8-8904-9bed4a992a08.png')]:
        shutil.copy2(Path('E:/BuildTmp')/file, out/('user-'+name+'.png'))


def geometry(out, pose):
    name = pose+'-geometry'
    report, rolling = run(out, name, scene=out/'fixtures'/(pose+'.pyscene'),
        channels=['finalOutput', 'gPhotonImage', 'gPosW', 'sspmTerminalNormal',
                  'sspmTerminalSurface', 'gPathInfo'], extra=FLAGS)
    assert np.allclose(report['camera']['position'], POSES[pose]['position'], atol=1e-5, rtol=0)
    p, n, info, rgb, diagnostic = [rgba(rolling/(channel+'.exr')) for channel in
        ['gPosW', 'sspmTerminalNormal', 'gPathInfo', 'finalOutput', 'gPhotonImage']]
    status = diagnostic[..., 3].astype('u1')
    instance = np.fromfile(rolling/'sspmTerminalSurface.bin', dtype='<u4').reshape(1080, 1920, 2)[..., 0]
    side = report['surfaceBoundary']['chartSideWorld']
    chart = np.sqrt(2)*side/(512*np.maximum(np.max(np.abs(n[..., :3]), axis=-1), 1e-6))
    ratio = n[..., 3]/chart
    t = np.clip((ratio-.2)/.3, 0, 1)
    weight = 1-t*t*(3-2*t)
    clip = np.concatenate([p[..., :3], np.ones_like(p[..., :1])], -1) @ np.array(report['camera']['viewProjectionIndexedRows']).T
    weight[(clip[..., 3] <= 0) | (info[..., 0] >= 1.5) | (p[..., 3] <= .5)] = 0
    valid = p[..., 3] > .5
    result = {'chartSide': side, 'valid': int(valid.sum()),
              'zeroRgbValid': int((valid & np.all(rgb[..., :3] == 0, -1)).sum()), 'rois': {}}
    buffers = {}
    for region, box in POSES[pose]['rois'].items():
        rp, rn, ri, rw, rs, rpath = [crop(v, box) for v in [p, n, instance, weight, status, info]]
        rv = rp[..., 3] > .5
        groups = {}
        for index in np.unique(ri[rv]):
            mask = rv & (ri == index)
            groups[str(int(index))] = {'pixels': int(mask.sum()), 'normalMean': rn[..., :3][mask].mean(0).tolist(),
                'positionMin': rp[..., :3][mask].min(0).tolist(), 'positionMax': rp[..., :3][mask].max(0).tolist()}
        result['rois'][region] = {'box': box, 'validFraction': float(rv.mean()), 'byInstance': groups,
            'footprintQuantiles': np.quantile(rn[..., 3][rv], [.05, .5, .95]).tolist(),
            'geometricNearWeightQuantiles': np.quantile(rw[rv], [.05, .5, .95]).tolist(),
            'statusNearFraction': float(((rs[rv] & 64) != 0).mean()),
            'statusFallbackFraction': float(((rs[rv] & 128) != 0).mean()),
            'pathLengthQuantiles': np.quantile(rpath[..., 0][rv], [.05, .5, .95]).tolist()}
        buffers.update({region+'-position': rp, region+'-normal': rn, region+'-instance': ri,
                        region+'-nearWeight': rw, region+'-status': rs,
                        region+'-combined': crop(rgb[..., :3], box)})
    np.savez_compressed(out/(pose+'-geometry.npz'), **buffers)
    save(out/(pose+'-geometry.json'), result)
    preview(rolling, out/(pose+'-combined-single'), POSES[pose]['rois'])
    clear_rolling(out)
    print(json.dumps(result), flush=True)


def measure(out, pose, component, photons=2600000):
    key = f'{pose}-{component}-{photons}'
    rois = POSES[pose]['rois']
    frames = {region: [] for region in rois}
    options = {'global': ['--global-only'], 'caustic': ['--caustic-only'],
               'direct': ['--global-only', '--game-global-component', '1'],
               'indirect': ['--global-only', '--game-global-component', '2']}[component]
    start, batch = 0, 0
    while start < len(SEEDS):
        count = min(4, len(SEEDS)-start, int((240*2**20-storage(out))//(36*2**20)))
        assert count >= 1, '先清理已评价的过程捕获，再继续诊断。'
        selected = SEEDS[start:start+count]
        flags = [*FLAGS, *options, '--game-evidence-seeds', ','.join(map(str, selected))]
        if count > 1:
            flags += ['--capture-frames', ','.join(map(str, range(1, count)))]
        report, rolling = run(out, key+f'-b{batch}', scene=out/'fixtures'/(pose+'.pyscene'),
                              photons=photons, frames=count, channels=['finalOutput'], extra=flags)
        assert report['sspm']['generatedFrames'] == count and report['photonMaxBounces'] == 10
        assert report['photonNoiseReduction']['photonSeed'] == selected[-1]
        for local in range(count):
            directory = rolling/f'frame-{local+1}' if local+1 < count else rolling
            rgb = rgba(directory/'finalOutput.exr')[..., :3]
            assert np.isfinite(rgb).all() and np.min(rgb) >= 0
            for region, box in rois.items():
                frames[region].append(crop(rgb, box).copy())
            if batch == 0 and local == 0:
                preview(directory, out/(key+'-single'), rois)
        clear_rolling(out)
        storage(out)
        start += count
        batch += 1
    result = {'pose': pose, 'component': component, 'photons': photons, 'seeds': SEEDS, 'rois': {}}
    for region, values in frames.items():
        values = np.asarray(values)
        np.savez_compressed(out/(key+'-'+region+'.npz'), singleFrames=values)
        stats = fluctuations(values) if np.any(values) else {
            'undefinedZeroMean': True, 'roiMeanRgb': [0., 0., 0.]}
        # 区域RGB均值波动；不能用它代替逐像素噪声或真实色偏。
        stats['seedMeanRgb'] = values.mean((1, 2), dtype='f8').tolist()
        stats['zeroRgbPerSeed'] = np.all(values == 0, -1).sum((1, 2)).tolist()
        result['rois'][region] = stats
    save(out/(key+'.json'), result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=['prepare', 'geometry', 'components', 'tails', 'high', 'optics'], required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    assert out.is_relative_to(Path('E:/HRenderResults').resolve())
    out.mkdir(exist_ok=True, parents=True)
    if args.phase == 'prepare':
        prepare(out)
    else:
        assert identity() == json.loads((out/'source.json').read_text(encoding='utf-8'))
        if args.phase == 'geometry':
            for pose in POSES:
                geometry(out, pose)
        elif args.phase == 'components':
            for pose in POSES:
                for component in ['global', 'caustic']:
                    measure(out, pose, component)
        elif args.phase == 'tails':
            for component in ['direct', 'indirect']:
                measure(out, 'block', component)
        elif args.phase == 'high':
            for pose, component in [('block', 'global'), ('wall', 'caustic')]:
                measure(out, pose, component, 10400000)
        elif args.phase == 'optics':
            report, rolling = run(out, 'wall-optics', scene=out/'fixtures/wall.pyscene',
                                  channels=['gPathInfo'], extra=FLAGS)
            info = crop(rgba(rolling/'gPathInfo.exr'), POSES['wall']['rois']['wall'])
            save(out/'wall-optics.json', {'pathLength': np.unique(info[..., 0]).tolist(),
                'transmissions': np.unique(info[..., 2]).tolist(), 'material': np.unique(info[..., 3]).tolist()})
            clear_rolling(out)
    save(out/'research-storage.json', {'retainedBytes': storage(out), 'rendererIdentityUnchanged': identity() ==
                                     json.loads((out/'source.json').read_text(encoding='utf-8'))})


if __name__ == '__main__':
    main()
