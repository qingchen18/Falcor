"""配对分量归因；高光子数仅为采样控制，不冒充物理真值。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests/hrender'))
from run_surface_flux_c1 import save, sha, storage
from run_view_stability_v1 import identity
from analyze_photon_color_noise import fluctuations


def samples(out, pose, component, region, photons=2600000):
    with np.load(out/f'{pose}-{component}-{photons}-{region}.npz') as data:
        return data['singleFrames'].astype('f8')


def project(delta, mean):
    return delta-(delta*mean).sum(-1, keepdims=True)/np.maximum((mean*mean).sum(-1, keepdims=True), 1e-30)*mean


def attribute(global_frames, caustic_frames):
    combined = global_frames+caustic_frames
    mean = combined.mean(0)
    dg = global_frames-global_frames.mean(0)
    dc = caustic_frames-caustic_frames.mean(0)
    pg, pc = project(dg, mean), project(dc, mean)
    denominator = np.square(mean).sum()*len(combined)
    total = float(np.square(pg+pc).sum()/denominator)
    g = float(np.square(pg).sum()/denominator)
    c = float(np.square(pc).sum()/denominator)
    covariance = float(2*(pg*pc).sum()/denominator)
    assert np.isclose(total, g+c+covariance, rtol=1e-10, atol=1e-14)
    return {'combined': fluctuations(combined), 'colorVarianceCommonCombinedMean': {
        'global': g, 'caustic': c, 'twiceCovariance': covariance, 'total': total},
        'interpretation': 'Caustic alone has fixed RGB direction, but its brightness fluctuations can change the hue of the combined image.'}


def main(out):
    summary = {'scope': 'Read-only renderer diagnosis, eight independent fresh photon seeds at 1920x1080.',
               'productionRendererChanged': False, 'rois': {}, 'highCountControls': {}, 'tailControls': {}}
    for pose, regions in [('wall', ['wall']), ('block', ['block', 'wall'])]:
        geometry = json.loads((out/f'{pose}-geometry.json').read_text(encoding='utf-8'))
        report = json.loads((out/f'{pose}-geometry/result.json').read_text(encoding='utf-8'))
        summary[pose+'Guiding'] = report['sspmNearGuiding']
        if pose == 'block':
            camera = report['camera']
            origin = np.asarray(camera['position'])
            direction = np.asarray(camera['target'])-origin
            direction /= np.linalg.norm(direction)
            matrix = np.asarray(camera['viewProjectionIndexedRows'])
            near = -(matrix[2, :3]@origin+matrix[2, 3])/(matrix[2, :3]@direction)
            wall_distance = (1-origin[0])/direction[0]
            assert 0 < wall_distance < near
            summary['blockCameraClipping'] = {'cameraX': float(origin[0]), 'rightWallX': 1.,
                'centerRayRightWallDistance': float(wall_distance), 'nearDistanceDerivedFromProjection': float(near),
                'cutawayCamera': report['cutawayCamera'],
                'scope': 'Source scene has right wall x=1. Pinhole rays use nearZ/cos as tMin. This reproduces a near-plane cut-through pose, not proof of wall material transparency. Add an inside-wall view for correctness acceptance.'}
        with np.load(out/f'{pose}-geometry.npz') as geo:
            for region in regions:
                g = samples(out, pose, 'global', region)
                c = samples(out, pose, 'caustic', region)
                reference = geo[region+'-combined'].astype('f8')
                parity = float(np.linalg.norm(g[0]+c[0]-reference)/np.linalg.norm(reference))
                assert parity < 5e-6, parity
                data = attribute(g, c)
                data.update({'geometry': geometry['rois'][region], 'global': fluctuations(g),
                             'caustic': fluctuations(c), 'componentSumFirstSeedRelativeL2': parity})
                normal = geo[region+'-normal']
                chart = np.sqrt(2)*geometry['chartSide']/(512*np.max(np.abs(normal[..., :3]), -1))
                data['geometry']['footprintTo512ChartRatioQuantiles'] = np.quantile(normal[..., 3]/chart, [.05, .5, .95]).tolist()
                summary['rois'][pose+'-'+region] = data
    for pose, component, region in [('block', 'global', 'block'), ('block', 'global', 'wall'),
                                     ('wall', 'caustic', 'wall')]:
        path = out/f'{pose}-{component}-10400000-{region}.npz'
        if not path.exists():
            continue
        low, high = samples(out, pose, component, region), samples(out, pose, component, region, 10400000)
        a, b = fluctuations(low), fluctuations(high)
        result = {'lowPhotons': 2600000, 'highPhotons': 10400000, 'low': a, 'high': b,
            'luminanceVarianceReduction': 1-b['normalizedLuminanceVariance']/a['normalizedLuminanceVariance'],
            'meanRgbRelativeChange': (np.array(b['roiMeanRgb'])/a['roiMeanRgb']-1).tolist(),
            'scope': 'Matched seed budget-control with unchanged kernels. Pilot count also scales and rebuilds the proposal CDF; not a fixed-proposal main-count ablation, real-time preset, or offline physical reference.'}
        if a['normalizedColorDirectionVariance'] > 1e-12:
            result['colorDirectionVarianceReduction'] = 1-b['normalizedColorDirectionVariance']/a['normalizedColorDirectionVariance']
        summary['highCountControls'][pose+'-'+component+'-'+region] = result
    if (out/'block-indirect-2600000-block.npz').exists():
        for region in ['block', 'wall']:
            direct, indirect, whole = [samples(out, 'block', comp, region) for comp in ['direct', 'indirect', 'global']]
            parity = float(np.linalg.norm(direct+indirect-whole)/np.linalg.norm(whole))
            assert parity < 5e-6, parity
            # 单独direct为零时不定义其相对颜色方差。
            summary['tailControls'][region] = {
                'directMeanRgb': direct.mean((0, 1, 2)).tolist(),
                'indirectMeanRgb': indirect.mean((0, 1, 2)).tolist(),
                'directNonzeroFraction': float(np.any(direct != 0, -1).mean()),
                'indirect': fluctuations(indirect), 'sumRelativeL2': parity}
    summary['sourceIdentityUnchanged'] = identity() == json.loads((out/'source.json').read_text(encoding='utf-8'))
    assert summary['sourceIdentityUnchanged']
    summary['limitations'] = [
        'Eight-seed mean direction is estimated from the same finite samples; RMS measures are diagnostics, not exact color error.',
        'A nonzero stable green mean may be legitimate bleeding or transport/model bias; same-estimator high photon count cannot separate them.',
        'Guiding preference and receiver exclusions are source facts; their causal variance cost needs a same-kernel proposal-only ablation.',
        'Capture-run CPU/GPU times are not used as formal game performance.',
    ]
    save(out/'summary.json', summary)
    save(out/'manifest.json', {'files': {p.relative_to(out).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)}
        for p in out.rglob('*') if p.is_file() and p.name not in ['manifest.json', 'research-storage.json']},
        'retainedBytes': storage(out)})
    print(json.dumps({key: {'globalColorRms': data['global']['colorDirectionRms'],
                           'causticLumaRms': np.sqrt(data['caustic']['normalizedLuminanceVariance']),
                           'combinedColorRms': data['combined']['colorDirectionRms'],
                           'sumParity': data['componentSumFirstSeedRelativeL2']}
                      for key, data in summary['rois'].items()}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    main(parser.parse_args().archive.resolve())
