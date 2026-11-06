"""固定世界点的远近及盒内运动回归，逐帧估计，不在渲染端复用光照。"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from run_adaptive_guiding import fixture
from run_caustic_footprint_d import POSE, REGIONS, settings, verify
from run_surface_boundary_c2 import clear_rolling
from run_surface_flux_c1 import RUNTIME, rgba, run, save, sha
from run_surface_global_c import Y, dilate, reproject, scene


FRAMES = [1, 2, 17, 33, 41]
ROUTES = {
    'inside-turn': ['--camera-step-yaw', '.003'],
    'inside-translate': ['--camera-step-x', '.002', '--camera-step-z', '-.003'],
    'far-to-near': ['--camera-step-z', '-.17'],
}


def capture(out, label, routes, reuse=False, settings_override=None, verify_override=None):
    provenance = {'label': label, 'executableSha256': sha(RUNTIME/'HRenderNew.exe'),
                  'deployedShaders': {p.name: sha(p) for p in (RUNTIME/'shaders/HRender/Shaders/SSPM').glob('*') if p.is_file()}}
    if not reuse:
        save(out/(label+'-provenance.json'), provenance)
    result_path = out/(label+'-motion.json')
    results = json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else {}
    for route in routes:
        frames = [1, 2, 3, 9, 17, 25] if route == 'inside-turn' else FRAMES
        view = fixture(out, route, (0., .9909, 6.199), (0., .9909, 5.199)) if route == 'far-to-near' else fixture(
            out, route, tuple(POSE['position']), tuple(POSE['target']), up=tuple(POSE['up']))
        args = (settings('D') if settings_override is None else settings_override) + ROUTES[route] + ['--camera-motion-start-frame', '2', '--camera-motion-end-frame', '33',
            '--capture-frames', ','.join(map(str, frames[:-1]))]
        if reuse:
            temp = out/'rolling'
            completed = out/(label+'-'+route)/'result.json'
            report = json.loads((completed if completed.exists() else temp/f'frame-{frames[-1]}'/'result.json').read_text(encoding='utf-8'))
        else:
            report, temp = run(out, label+'-'+route, scene=view, frames=frames[-1], extra=args,
                               channels=['finalOutput', 'gPosW', 'gPathInfo'], timeout=600)
        (verify if verify_override is None else verify_override)(report, 'D')
        anchors, values, guides, cameras = {}, {}, [], []
        for frame in frames:
            folder = temp if frame == frames[-1] and (temp/'finalOutput.exr').exists() else temp/f'frame-{frame}'
            snap = report if frame == frames[-1] else json.loads((folder/'result.json').read_text(encoding='utf-8'))
            color = rgba(folder/'finalOutput.exr')[..., :3]
            position = rgba(folder/'gPosW.exr')
            primary = (rgba(folder/'gPathInfo.exr')[..., 0] == 1) & (position[..., 3] > .5)
            matrix = np.asarray(snap['camera']['viewProjectionIndexedRows'])
            cameras.append(snap['camera'])
            guides.append(snap['sspmNearGuiding'])
            if frame == frames[0]:
                if route == 'far-to-near':
                    masks = {'wall': primary & (np.abs(position[..., 2]+1) < .0005)}
                else:
                    masks = {}
                    for name, (x, y, right, bottom) in REGIONS.items():
                        mask = np.zeros(primary.shape, bool)
                        mask[y:bottom, x:right] = True
                        masks[name] = mask & primary
                for name, mask in masks.items():
                    points = position[mask][::8].copy()
                    assert len(points) > 500, (route, name, len(points))
                    points[:, 3] = 1
                    anchors[name] = points
                    values[name] = []
            for name, points in anchors.items():
                values[name].append(reproject(points, position, color, matrix))
            if frame in [1, frames[-1]]:
                with Image.open(folder/'desktop-preview.png') as image:
                    image.convert('RGB').save(out/f'{label}-{route}-{frame}.jpg', quality=94, subsampling=0)
        regions, arrays = {}, {}
        for name, samples in values.items():
            data = np.stack(samples)
            valid = np.isfinite(data).all(axis=(0, 2))
            data = data[:, valid]
            if route == 'far-to-near' and data.shape[1] <= 200:
                regions[name] = {'points': data.shape[1], 'reason': 'Refraction changes visible world points during the dolly. No full-route pinhole error is claimed.'}
                continue
            assert data.shape[1] > 200, (route, name, data.shape)
            moving = np.asarray(frames) <= 33
            delta = np.diff(data[moving], axis=0)
            dy = delta @ Y
            drg = delta[..., 0]-delta[..., 1]
            regions[name] = {'points': data.shape[1], 'meanY': (data @ Y).mean(axis=1).tolist(),
                'motionRmsY': float(np.sqrt(np.mean(dy**2))), 'motionRmsRG': float(np.sqrt(np.mean(drg**2))),
                'perStepRmsY': np.sqrt(np.mean(dy**2, axis=1)).tolist(),
                'p95AbsY': float(np.quantile(np.abs(dy), .95)), 'p99AbsY': float(np.quantile(np.abs(dy), .99)),
                'heldMaxRGB': float(np.abs(data[-1]-data[-2]).max()) if frames[-1] > 33 else None}
            arrays[name] = data.astype('f4')
            arrays[name+'World'] = anchors[name][valid]
        np.savez_compressed(out/f'{label}-{route}-samples.npz', **arrays)
        if guides[0].get('viewIndependentProposal'):
            fingerprints = [tuple(light['cdfFingerprint'] for light in guide['lights']) for guide in guides]
            assert len(set(fingerprints)) == 1, (route, 'camera changed the emission proposal')
        results[route] = {'frames': frames, 'camera': cameras, 'guides': guides, 'regions': regions,
                         'scope': 'Same visible first-diffuse world points. Refraction is excluded from pinhole registration.'}
        save(result_path, results)
        clear_rolling(out)
        print(json.dumps({route: regions}, ensure_ascii=False), flush=True)


def dynamic_scene(out, settings_override=None, verify_override=None):
    view = fixture(out, 'dynamic-box', tuple(POSE['position']), tuple(POSE['target']), up=tuple(POSE['up']))
    results = {}
    for name, change in [('light', ['--light-change-at-frame', '2', '--light-scale', '2']),
                         ('water', ['--water-change-at-frame', '2', '--water-deformation', '.02'])]:
        report, temp = run(out, 'dynamic-'+name, scene=view, frames=2,
                           extra=(settings('D') if settings_override is None else settings_override)+change+['--capture-frames', '1'])
        (verify if verify_override is None else verify_override)(report, 'D')
        before = json.loads((temp/'frame-1/result.json').read_text(encoding='utf-8'))
        a, b = [rgba(p/'finalOutput.exr')[..., :3] for p in [temp/'frame-1', temp]]
        valid = a.max(axis=-1) > .1
        fingerprints = [r['sspmNearGuiding']['lights'][0]['cdfFingerprint'] for r in [before, report]]
        ratio = float(b[valid].mean(dtype='f8')/a[valid].mean(dtype='f8'))
        if name == 'light':
            assert abs(ratio-2.) < .005, ratio
        else:
            assert fingerprints[0] != fingerprints[1], fingerprints
            assert float(np.abs(a-b).mean()) > .001
        results[name] = {'meanRatio': ratio, 'cdfFingerprints': fingerprints,
                         'meanAbsoluteRGBChange': float(np.abs(a-b).mean())}
        clear_rolling(out)
        save(out/'dynamic-scene.json', results)


def contact_energy(out):
    view = scene(out, 'contact')
    report, temp = run(out, 'contact-energy-geometry', scene=view, extra=settings('D'),
                       channels=['gPosW', 'sspmTerminalNormal', 'sspmTerminalSurface'])
    verify(report, 'D')
    positions = rgba(temp/'gPosW.exr')
    normals = rgba(temp/'sspmTerminalNormal.exr')
    instances = np.fromfile(temp/'sspmTerminalSurface.bin', '<u4').reshape(1080, 1920, 2)[..., 0]
    target = (instances == 6) & (positions[..., 3] > .5)
    for _ in range(16):
        target = dilate(target)
    mask = target & (normals[..., 1] > .99) & (np.abs(positions[..., 1]) < .0005)
    assert mask.sum() > 1000
    clear_rolling(out)
    results = {'pixels': int(mask.sum())}
    for label in ['reference', 'C', 'D']:
        reference = label == 'reference'
        version = 'C' if reference else label
        seeds = [40009, 50021, 60013, 70001] if reference else [1337, 2112, 4099, 7301]
        report, temp = run(out, 'contact-energy-'+label, scene=view, photons=10400000 if reference else 2600000,
                           frames=4, extra=settings(version)+['--game-evidence-seeds', ','.join(map(str, seeds)),
                           '--capture-frames', '1,2,3'])
        verify(report, version)
        means = [float((rgba((temp if frame == 4 else temp/f'frame-{frame}')/'finalOutput.exr')[mask, :3] @ Y).mean())
                 for frame in range(1, 5)]
        results[label] = {'meanY': float(np.mean(means)), 'frameMeanY': means}
        clear_rolling(out)
    save(out/'contact-energy.json', results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--dynamic-scene', action='store_true')
    parser.add_argument('--contact-energy', action='store_true')
    parser.add_argument('--routes', nargs='+', choices=list(ROUTES), default=list(ROUTES))
    parser.add_argument('--reuse-captures', action='store_true', help='Analyze the complete saved prefix of an interrupted turn capture.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.contact_energy:
        contact_energy(args.output)
    elif args.dynamic_scene:
        dynamic_scene(args.output)
    else:
        capture(args.output, args.label, args.routes, args.reuse_captures)


if __name__ == '__main__':
    main()
