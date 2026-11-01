"""近景覆盖研究：冻结V2，独立单帧评价，过程捕获立即压缩清理。"""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image

from run_surface_flux_c1 import ROOT, RUNTIME, SEEDS, run, rgba, save, sha, storage
from run_surface_boundary_c2 import clear_rolling
from run_view_stability_v1 import identity, write_fixtures, POSES as STRESS_POSES


POSES = {'far': 6.83879, 'transition-a': 4.5, 'transition-b': 3.5,
         'transition-c': 2.5, 'mid': 2.0, 'near': .5969, 'close': -.6087}
ROI = (780, 420, 1100, 740)
FLAGS = ['--game-surface-boundary', '4', '--game-photon-sequence', '2',
         '--game-smooth-global', '--game-roulette-mode', '3', '--photon-max-bounces', '10']


def prepare(out):
    assert not (out/'before.json').exists()
    current = identity()
    frozen = json.loads((ROOT/'docs/delivery/sspm-color-visibility-v2/source-after.json').read_text(encoding='utf-8'))
    assert current['rendererSources'] == frozen['rendererSources']
    assert current['executableSha256'] == frozen['executableSha256']
    save(out/'before.json', current)
    shutil.copy2(RUNTIME/'HRenderNew.exe', out/'HRenderNew-V2.exe')
    names = list(current['rendererSources']) + ['tools/run-sspm-game.ps1', '启动HRender-最新版.bat']
    with zipfile.ZipFile(out/'source-before.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(ROOT/name, name)
    save(out/'source-format.json', {name: {'bom': (b := (ROOT/name).read_bytes()).startswith(b'\xef\xbb\xbf'),
                                          'lf': b.count(b'\n'), 'crlf': b.count(b'\r\n')} for name in names})
    write_distance_fixtures(out)
    save(out/'poses.json', {'positionsZ': POSES, 'y': .9909, 'direction': [0, 0, -1], 'roi': ROI,
                           'scope': 'near/close copied from user camera panel; far/mid matched direction'})
    print('Frozen V2; archive MiB', round(storage(out)/2**20, 2), flush=True)


def write_distance_fixtures(out):
    fixtures = out/'fixtures'
    fixtures.mkdir(exist_ok=True)
    source = (ROOT/'data/HRender/scenes/water-caustic/waterCaustic.pyscene').as_posix()
    for name, z in POSES.items():
        text = ['from falcor import *', f'sceneBuilder.importScene({source!r})', 'camera=Camera()',
                f'camera.position=float3(0,.9909,{z})', f'camera.target=float3(0,.9909,{z-1})',
                'camera.up=float3(0,1,0)', 'camera.focalLength=66.0',
                'sceneBuilder.addCamera(camera)', 'sceneBuilder.selectedCamera=camera']
        path=fixtures/(name+'.pyscene')
        data='\n'.join(text)+'\n'
        if path.exists():assert path.read_text(encoding='utf-8')==data
        else:path.write_text(data,encoding='utf-8')


def view(out, label, pose, component, flags):
    component_flags = {'combined': [], 'global': ['--global-only'], 'caustic': ['--caustic-only']}[component]
    name = f'{label}-{pose}-{component}'
    report, rolling = run(out, name, scene=out/'fixtures'/(pose+'.pyscene'),
        channels=['finalOutput', 'gPhotonImage', 'gPosW', 'sspmTerminalNormal', 'sspmTerminalSurface',
                  'gPathInfo', 'gPhotonRadiance'], extra=[*FLAGS, *flags, *component_flags])
    folder = out/name
    rgb, p, n, info, raw = [rgba(rolling/(c+'.exr')) for c in
        ['finalOutput', 'gPosW', 'sspmTerminalNormal', 'gPathInfo', 'gPhotonRadiance']]
    rgb = rgb[..., :3]
    status = rgba(rolling/'gPhotonImage.exr')[..., 3].astype('u1')
    instance = np.fromfile(rolling/'sspmTerminalSurface.bin', dtype='<u4').reshape(1080,1920,2)[..., 0]
    valid = p[..., 3] > .5
    represented = (status & 1) != 0
    black = valid & np.all(rgb == 0, -1)
    expected = [0, .9909, POSES[pose]] if pose in POSES else STRESS_POSES[pose][0]
    assert np.allclose(report['camera']['position'], expected, rtol=0, atol=1e-5)
    assert np.isfinite(rgb).all() and (rgb >= 0).all()
    groups = {}
    for value in np.unique(instance[valid]):
        mask = valid & (instance == value)
        groups[str(int(value))] = {'pixels': int(mask.sum()), 'zeroRgb': int((mask & black).sum()),
            'meanRgb': rgb[mask].mean(0, dtype='f8').tolist(),
            'positionMin': p[..., :3][mask].min(0).tolist(), 'positionMax': p[..., :3][mask].max(0).tolist(),
            'normalMean': n[..., :3][mask].mean(0).tolist()}
    positive_area = raw[..., 3][raw[..., 3] > 0]
    stats = {'pose': pose, 'component': component, 'valid': int(valid.sum()),
        'unrepresented': int((valid & ~represented).sum()), 'zeroRgb': int(black.sum()),
        'representedZeroRgb': int((black & represented).sum()),
        'nearChartPixels': int(((status & 64) != 0).sum()),
        'nearChartFallbacks': int(((status & 128) != 0).sum()),
        'cameraTerminalFailures': {str(int(v)): int((~valid & (info[...,3] == v)).sum())
                                   for v in np.unique(info[...,3][~valid])},
        'primaryRawNarrowNonzero': int(np.any(raw[..., :3] != 0, -1).sum()),
        'primaryAreaQuantiles': np.quantile(positive_area, [.05, .5, .95]).tolist() if len(positive_area) else [],
        'boundary': report['surfaceBoundary'], 'vbuffer': report['vbuffer'], 'byInstance': groups}
    save(folder/'analysis.json', stats)
    Image.open(rolling/'desktop-preview.png').convert('RGB').save(folder/'final.jpg', quality=93)
    x0,y0,x1,y1 = ROI
    Image.open(rolling/'desktop-preview.png').crop(ROI).convert('RGB').save(folder/'crop.jpg', quality=97)
    probes = np.flatnonzero(valid)[::max(1,int(valid.sum())//4096)][:4096]
    np.savez_compressed(folder/'probes.npz', positions=p.reshape(-1,4)[probes],
        normals=n.reshape(-1,4)[probes], pixels=probes, status=status, instance=instance,
        linearRgb=rgb[y0:y1,x0:x1])
    # 每个配置只留一张代表图与精确ROI；密集几何/原始HDR仅作过程文件。
    clear_rolling(out)
    storage(out)
    print(json.dumps({k:stats[k] for k in ['pose','component','valid','unrepresented','zeroRgb','primaryAreaQuantiles']}) , flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['prepare', 'fixtures', 'baseline', 'view'], required=True)
    p.add_argument('--label', default='candidate')
    p.add_argument('--pose', choices=[*POSES,*STRESS_POSES])
    p.add_argument('--component', choices=['combined', 'global', 'caustic'], default='combined')
    p.add_argument('--boundary', type=int, default=4)
    a = p.parse_args()
    out = a.output.resolve()
    assert out.is_relative_to(Path('E:/HRenderResults').resolve())
    out.mkdir(parents=True, exist_ok=True)
    if a.phase == 'prepare':
        prepare(out)
    elif a.phase == 'fixtures':
        write_distance_fixtures(out)
        write_fixtures(out)
    elif a.phase == 'baseline':
        for pose in POSES:
            view(out, 'v2', pose, 'combined', [])
        for pose in ['near', 'close']:
            for component in ['global', 'caustic']:
                view(out, 'v2', pose, component, [])
    else:
        assert a.pose
        view(out, a.label, a.pose, a.component, ['--game-surface-boundary', str(a.boundary)])


if __name__ == '__main__':
    main()
