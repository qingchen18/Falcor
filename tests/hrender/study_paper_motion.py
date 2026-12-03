"""Compare the exterior Cornell launchers on the same diffuse points during motion."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from compare_surface_scatter import LUMA, read, rgba
from run_adaptive_guiding import fixture
from run_caustic_scanline import MODES, SIZE, check_camera, command
from run_fixed_budget_density import OUTPUT, RUNTIME, read_json, save_json
from run_surface_scatter import scene_for, verify_game_settings


REGIONS = {'wall': (850, 435, 1280, 830), 'box': (690, 709, 807, 971), 'floor': (849, 983, 1080, 1032)}
FRAMES = (1, 6, 7, 8, 13, 14, 15, 16, 32)
PARTS = {'combined': [], 'global': ['--global-only'], 'caustic': ['--caustic-only']}


def render(directory, scratch, scene, mode, part, moving, transport):
    cmd = command(scene, '66', mode, 1., 1337, 'front', *transport)
    frames = FRAMES[-1] if moving else 1
    cmd += [*PARTS[part], '--headless', '--frames', str(frames), '--report', str(directory/'result.json'),
            '--capture-dir', str(scratch), '--capture-no-raw', '--capture-channels', 'finalOutput,gPosW,gPhotonImage,gPathInfo,gThp']
    if moving:
        cmd += ['--capture-frames', ','.join(map(str, FRAMES[:-1])), '--camera-motion-start-frame', '2',
                '--camera-motion-end-frame', '15', '--camera-step-x', '.009', '--camera-step-yaw', '.002']
    save_json(directory/'command.json', cmd)
    with (directory/'console.log').open('wb') as log:
        subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
    report = read_json(directory/'result.json')
    game = report['gameS2']
    if (not report['success'] or (report['width'], report['height']) != SIZE or report['sspmNearGuiding']['actualTotalRays'] != 2600000
            or report['photonMaxBounces'] != 24 or report['denoise'] or game['radianceHistory']
            or not game['freshPhotonsEveryFrame'] or report['enableGlobal'] != (part != 'caustic')
            or report['enableCaustic'] != (part != 'global')):
        raise ValueError('Unexpected render settings')
    if mode == 'o256':
        verify_game_settings(report, mode)
    elif game['causticScanline'] != MODES[mode] or game['terminalFluxField'] or (
            game['photonWorkMode'],game['photonSplitDepth'],report['photonNoiseReduction']['rouletteMode']) != transport:
        raise ValueError(f'Unexpected screen estimator or transport in {mode}')
    return report


def sample_plane(anchors, normal, signature, previous, position, path, image):
    # Invert the measured screen-to-terminal map. A straight camera projection
    # maps to a different point behind the glass front even inside one flat face.
    pixel = previous.copy()
    valid = np.ones(len(pixel), dtype=bool)
    for iteration in range(7):
        xy = np.floor(pixel).astype(int)
        valid &= (xy >= 0).all(axis=1) & (xy < np.array(SIZE)-1).all(axis=1)
        u, v = np.clip(xy, 0, np.array(SIZE)-2).T
        fx, fy = (pixel - xy).T[:, :, None]
        taps = [(v, u), (v, u+1), (v+1, u), (v+1, u+1)]
        p00, p10, p01, p11 = (position[i, j, :3].astype('f8') for i, j in taps)
        cross = p11 - p10 - p01 + p00
        du, dv = p10 - p00 + fy*cross, p01 - p00 + fx*cross
        error = p00 + fx*(p10-p00) + fy*dv - anchors
        for i, j in taps:
            valid &= ((position[i, j, 3] > .5) & (np.abs((position[i, j, :3]-anchors) @ normal) < .001)
                      & (path[i, j, 0] == signature[:, 0]) & (path[i, j, 2] == signature[:, 1])
                      & (path[i, j, 3] == signature[:, 2]))
        dot = lambda a, b: np.einsum('ij,ij->i', a, b)
        xx, xy_term, yy = dot(du, du), dot(du, dv), dot(dv, dv)
        determinant = xx*yy - xy_term**2
        valid &= determinant > 1e-20
        if iteration == 6 or not valid.any() or np.max(np.linalg.norm(error[valid], axis=1)) < 1e-7:
            break
        ex, ey = dot(du, error), dot(dv, error)
        step = np.column_stack((yy*ex-xy_term*ey, xx*ey-xy_term*ex))
        pixel[valid] -= np.clip(step[valid]/determinant[valid, None], -24, 24)
    valid &= np.linalg.norm(error, axis=1) < 2e-6
    colors = [image[i, j] for i, j in taps]
    color = (1-fy)*((1-fx)*colors[0]+fx*colors[1]) + fy*((1-fx)*colors[2]+fx*colors[3])
    color[~valid] = np.nan
    return color, np.where(valid[:, None], pixel, previous)


def capture(root, mode, part, transport):
    directory = root / f'{mode}-{part}'
    directory.mkdir(exist_ok=True)
    scene, _ = scene_for('front', directory)
    anchors, normals, signatures, coordinates = {}, {}, {}, {}
    samples, cameras, status, paths = {}, [], {}, {}
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        scratch = Path(tmp)
        report = render(directory, scratch, scene, mode, part, True, transport)
        for frame in FRAMES:
            folder = scratch if frame == FRAMES[-1] else scratch/f'frame-{frame}'
            camera = (report if frame == FRAMES[-1] else read_json(folder/'result.json'))['camera']
            cameras.append(camera)
            image = read(folder/'finalOutput.exr')
            position = rgba(folder/'gPosW.exr')
            path = rgba(folder/'gPathInfo.exr')
            if frame == 1:
                route = rgba(folder/'gPhotonImage.exr')[:, :, 3]
                throughput = read(folder/'gThp.exr')
                crops = {}
                for name, (x0, y0, x1, y1) in REGIONS.items():
                    points = position[y0:y1:3, x0:x1:3].reshape(-1, 4)
                    assert np.all(points[:, 3] > .5)
                    positions = points[:, :3].astype('f8')
                    offsets = positions - positions.mean(axis=0)
                    normal = np.linalg.svd(offsets, full_matrices=False)[2][-1]
                    if np.ptp(offsets @ normal) >= .001:
                        raise ValueError(f'{name} spans more than one receiver plane')
                    normals[name] = normal
                    anchors[name] = positions
                    yy, xx = np.mgrid[y0:y1:3, x0:x1:3]
                    coordinates[name] = np.column_stack((xx.ravel(), yy.ravel())).astype('f8')
                    signatures[name] = path[yy, xx].reshape(-1, 4)[:, [0, 2, 3]]
                    types, count = np.unique(signatures[name], axis=0, return_counts=True)
                    paths[name] = [{'length': int(s[0]), 'transmissions': int(s[1]), 'material': int(s[2]),
                                    'points': int(n)} for s, n in zip(types, count)]
                    crops[name+'Color'] = image[y0:y1, x0:x1]
                    if mode == 'receiver-field-active' and part == 'combined':
                        crops[name+'World'] = position[y0:y1, x0:x1, :3]
                        crops[name+'CameraWeight'] = throughput[y0:y1, x0:x1]
                    values, counts = np.unique(route[y0:y1, x0:x1].astype(int), return_counts=True)
                    status[name] = dict(zip(map(str, values), map(int, counts)))
                np.savez_compressed(directory/'first-frame-crops.npz', **crops)
            if frame in (1, 13, 14, 15) and part == 'combined':
                # Retain the actual display response alongside the world-aligned measurements.
                shutil.copyfile(folder/'desktop-preview.png', directory/f'frame-{frame}.png')
            for name in REGIONS:
                colors, coordinates[name] = sample_plane(anchors[name], normals[name], signatures[name],
                                                         coordinates[name], position, path, image)
                samples.setdefault(name, []).append(colors)
        stop_image = image
    cold_dir = directory/'fresh'
    cold_dir.mkdir(exist_ok=True)
    cold_scene = fixture(directory, 'same-camera', tuple(camera['position']), tuple(camera['target']))
    with tempfile.TemporaryDirectory(dir=cold_dir) as tmp:
        scratch = Path(tmp)
        fresh = render(cold_dir, scratch, cold_scene, mode, part, False, transport)
        check_camera(fresh['camera'], camera)
        cold_image = read(scratch/'finalOutput.exr')
        cold_position = rgba(scratch/'gPosW.exr')
        cold_path = rgba(scratch/'gPathInfo.exr')
        cold_samples = {name: sample_plane(anchors[name], normals[name], signatures[name], coordinates[name],
                                           cold_position, cold_path, cold_image)[0]
                        for name in REGIONS}
        relative = np.linalg.norm(stop_image-cold_image) / max(np.linalg.norm(cold_image), 1e-12)
    for last in (6, 7):
        check_camera(cameras[last], cameras[-1])
    np.savez_compressed(directory/'samples.npz', **{k: np.stack(v).astype('f4') for k, v in samples.items()},
                        **{k+'Cold': v.astype('f4') for k, v in cold_samples.items()})
    save_json(directory/'motion.json', dict(cameras=cameras, status=status, paths=paths,
              alignment='inverse-terminal-v1', coldFullRelativeL2=float(relative)))


def metrics(root, modes, parts, summary):
    cases = [f'{m}-{p}' for m in modes for p in parts]
    data = {case: np.load(root/case/'samples.npz') for case in cases}
    evidence = {case: read_json(root/case/'motion.json') for case in cases}
    for record in evidence.values():
        if record.get('alignment') != 'inverse-terminal-v1':
            raise ValueError('Choose a new output directory for refracted-terminal tracking')
        for a, b in zip(record['cameras'], evidence[cases[0]]['cameras']):
            check_camera(a, b)
    result = {case: {'coldFullRelativeL2': evidence[case]['coldFullRelativeL2'], 'regions': {}} for case in cases}
    pairs = [(a, a+1) for a, f in enumerate(FRAMES[:-1]) if FRAMES[a+1] == f+1 and f < 15]
    for name, (x0, y0, x1, y1) in REGIONS.items():
        valid = np.logical_and.reduce([np.isfinite(d[name]).all(axis=(0, 2)) &
                    np.isfinite(d[name+'Cold']).all(axis=1) for d in data.values()])
        if valid.sum() < 200:
            raise ValueError(f'Too few matched points on {name}')
        for case, d in data.items():
            y = d[name][:, valid] @ LUMA
            delta = np.stack([y[b]-y[a] for a, b in pairs])
            cold = d[name+'Cold'][valid] @ LUMA
            p95 = lambda a: float(np.quantile(np.abs(a), .95))
            region = dict(points=int(valid.sum()),meanY=float(y.mean()),movingP95=p95(delta),
                stoppedP95=p95(y[-1]-y[6]),freshPoseP95=p95(cold-y[6]),movingRms=float(np.mean(delta**2)**.5),
                firstStatus=evidence[case]['status'][name])
            # Average signed differences before taking the absolute value to measure
            # coherent changes on a surface patch, including away from silhouettes.
            rows, cols = len(range(y0, y1, 3)), len(range(x0, x1, 3))
            changes = np.full((len(pairs), rows * cols), np.nan)
            changes[:, valid] = delta
            grid = changes.reshape(len(pairs), rows, cols)
            for side in (3, 6):
                ny, nx = rows // side, cols // side
                blocks = grid[:, :ny*side, :nx*side].reshape(len(pairs), ny, side, nx, side)
                averages = blocks.mean(axis=(2, 4))
                region[f'patch{3*side}MovingP95'] = p95(averages[np.isfinite(averages)])
            result[case]['regions'][name] = region
    for d in data.values():
        d.close()
    save_json(root/summary, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--modes', nargs='+', choices=(*MODES, 'o256'), default=['receiver-field-active', 'o256'])
    parser.add_argument('--work-mode', type=int, default=48)
    parser.add_argument('--split-depth', type=int, default=6)
    parser.add_argument('--roulette', type=int, default=3)
    parser.add_argument('--parts', nargs='+', choices=PARTS, default=list(PARTS))
    parser.add_argument('--summary', default='motion-comparison.json', choices=(
        'motion-comparison.json', 'motion-ablations.json'))
    args = parser.parse_args()
    root = args.output.resolve()
    if not root.is_relative_to(OUTPUT) or root == OUTPUT:
        parser.error('Use a subdirectory under project output')
    root.mkdir(exist_ok=True, parents=True)
    transport = (args.work_mode, args.split_depth, args.roulette)
    for mode in args.modes:
        for part in args.parts:
            directory = root/f'{mode}-{part}'
            if (directory/'motion.json').is_file():
                existing = read_json(directory/'result.json')
                settings = existing['gameS2']
                if mode != 'o256' and (settings['photonWorkMode'], settings['photonSplitDepth'],
                                       existing['photonNoiseReduction']['rouletteMode']) != transport:
                    parser.error('Existing capture used another transport configuration')
            else:
                print(mode, part, flush=True)
                capture(root, mode, part, transport)
    metrics(root, args.modes, args.parts, args.summary)
