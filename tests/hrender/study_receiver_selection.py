"""Measure the error and positive raster work of receiver-sharing decisions on the same film."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from compare_surface_scatter import read, rgba
from run_caustic_scanline import SIZE, check_camera, command, fixture, run
from run_fixed_budget_density import OUTPUT, RUNTIME, save_json, sha256
from study_receiver_field_sampling import sample_grid


TILE = 8
TOLERANCES = (.02, .05, .10)
CONTROL = 'held-out-hits'
CURRENT = 'receiver-field8'
POSES = {'entry': ((0., .99, 3.88), (0., .99, 2.88)), 'floor': ((.65, .24, .8), (0., -.03, .15))}


def scene_for_view(case, directory):
    if case not in POSES:
        return fixture(case, directory)
    base, focal = fixture('front', directory)
    position, target = POSES[case]
    path = directory / (case+'.pyscene')
    path.write_text(f"sceneBuilder.importScene({str(base)!r})\n"
                    f"camera = Camera()\ncamera.position = float3{position}\ncamera.target = float3{target}\n"
                    "camera.up = float3(0,1,0)\ncamera.nearPlane = .1\ncamera.focalLength = 66\n"
                    "sceneBuilder.addCamera(camera)\nsceneBuilder.selectedCamera = camera\n", encoding='utf-8')
    return path, focal


def blocks(a):
    h, w = a.shape
    return a.reshape(h//TILE, TILE, w//TILE, TILE).transpose(0, 2, 1, 3)


def positive_visits(stats):
    counts = np.asarray(stats['positiveFragments8pxByLevel'], dtype='int64').reshape(7,SIZE[1]//TILE,SIZE[0]//TILE)
    total = sum(stats['positiveFragments'].values())
    if counts.sum() + stats['positiveFragmentsOutsideFilm'] != total or not total:
        raise ValueError('Film work map does not sum to the independent fragment counters')
    return counts, total


def sharing_error(optical, coarse, compatible, levels, total, probe_seed, stride):
    visits = levels.sum(axis=0)
    error = blocks(np.square(coarse-optical).sum(axis=2))
    power = blocks(np.square(optical).sum(axis=2))
    energy = power.sum(axis=(2, 3), dtype='f8')
    squared = error.sum(axis=(2, 3), dtype='f8')
    allowed = blocks(compatible).all(axis=(2, 3)) & (energy > 0) & (visits > 0)
    whole = float(energy.sum())
    result = {}
    for tol in TOLERANCES:
        ideal = allowed & (squared <= tol*tol*energy)
        fine_cost = sum(levels[k,ideal].sum() for k in range(7) if 2**k < stride)
        result[str(tol)] = dict(eligibleTiles=int(ideal.sum()), positiveVisitFraction=float(visits[ideal].sum()/total),
            finerVisitsFraction=float(fine_cost/total), mixtureRelativeL2=float(np.sqrt(squared[ideal].sum()/whole)))
    # Optimistic probes: both optical and shared values are known exactly at the
    # probe. The other film sites are never inspected when making that decision.
    rng = np.random.default_rng(probe_seed)
    by, bx = np.indices(energy.shape)
    probe_results = {}
    for side in (1, 2, 4):
        step = TILE // side
        observed_error, observed_power = np.zeros_like(energy), np.zeros_like(energy)
        for y in range(side):
            for x in range(side):
                py = y*step + rng.integers(step, size=energy.shape)
                px = x*step + rng.integers(step, size=energy.shape)
                observed_error += error[by,bx,py,px]
                observed_power += power[by,bx,py,px]
        tol = .05
        select = allowed & (observed_power > 0) & (observed_error <= tol*tol*observed_power)
        wrong = select & (squared > tol*tol*energy)
        selected_work = int(visits[select].sum())
        probe_results[str(side*side)] = dict(positiveVisitFraction=selected_work/total,
            incorrectlyAcceptedWorkFraction=float(visits[wrong].sum()/max(1, selected_work)),
            mixtureRelativeL2=float(np.sqrt(squared[select].sum()/whole)))
    return dict(oracle=result, exactProbe=probe_results)


def crossfit(folds, baseline, owners, valid, maps, totals, stride, seed):
    estimates = [sample_grid(f, owners, stride) for f in folds]
    compatible = blocks(valid & estimates[0][1]).all(axis=(2,3))
    energies = [blocks(np.square(f).sum(axis=2)) for f in folds]
    errors = [blocks(np.square(e[0]-f).sum(axis=2)) for e,f in zip(estimates,folds)]
    by,bx = np.indices(compatible.shape)
    results = {}
    for side in (1,2,4):
        # Fixed stratified film positions, chosen without looking at either fold.
        rng = np.random.default_rng(seed)
        selections = []
        for pilot in (1,0):
            observed_error = np.zeros(compatible.shape)
            observed_power = np.zeros(compatible.shape)
            for y in range(side):
                for x in range(side):
                    py = (y+rng.random(compatible.shape))*(TILE/side)
                    px = (x+rng.random(compatible.shape))*(TILE/side)
                    where = (by,bx,py.astype(int),px.astype(int))
                    observed_error += errors[pilot][where]
                    observed_power += energies[pilot][where]
            selections.append(compatible & (observed_power > 0) & (observed_error <= .05**2*observed_power))
        work, wrong, fine_work = 0, 0, 0
        image = np.zeros_like(baseline)
        for i, mask in enumerate(selections):
            incompatible = errors[i].sum(axis=(2,3)) > .05**2*energies[i].sum(axis=(2,3))
            work += int(maps[i][:,mask].sum())
            wrong += int(maps[i][:,mask & incompatible].sum())
            fine_work += int(maps[i][:int(np.log2(stride)),mask].sum())
            pixels = np.repeat(np.repeat(mask,TILE,axis=0),TILE,axis=1)
            image += np.where(pixels[...,None],estimates[i][0],folds[i])
        results[str(side*side)] = dict(selectedVisitFraction=work/sum(totals),
            finerVisitsFraction=fine_work/sum(totals), incorrectlyAcceptedWorkFraction=wrong/max(1,work),
            mixtureVsUnsplitRelativeL2=float(np.linalg.norm(image-baseline)/np.linalg.norm(baseline)))
    return results


def measure(directory, case, seed):
    directory.mkdir()
    scene, focal = scene_for_view(case, directory)
    flux, visits, totals, rows = {}, {}, {}, {}
    fold_modes = ('optical-fold-a','optical-fold-b')
    for mode in (CONTROL, CURRENT, *fold_modes):
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            path = Path(temp)
            channels = ('sspmReceiverSurface', 'sspmReceiverNormalArea') if mode == CONTROL else ()
            row, _ = run(directory/mode, command(scene, focal, mode, 1., seed), mode, 1, 'quality', path,
                         extra_channels=channels, fragment_map=True)
            rows[mode] = row
            if case in POSES:
                np.testing.assert_allclose(row['camera']['position'], POSES[case][0], rtol=0, atol=1e-5)
                np.testing.assert_allclose(row['camera']['target'], POSES[case][1], rtol=0, atol=1e-5)
            visits[mode], totals[mode] = positive_visits(row['scanline'])
            flux[mode] = read(path/'sspmGameIndirectHorizontal.exr').astype('f4')
            if not np.isfinite(flux[mode]).all():
                raise ValueError('Non-finite film')
            if mode == CONTROL:
                raw = np.fromfile(path/'sspmReceiverSurface.bin','<u4').reshape(*SIZE[::-1],2)
                normal = rgba(path/'sspmReceiverNormalArea.exr')
                valid = normal[...,3] > 0
                key = np.concatenate((raw[...,:1], np.rint(normal[...,:3]*4096).astype('i4').view('u4')),axis=2)
                _, labels = np.unique(np.ascontiguousarray(key).reshape(-1,4).view('V16'), return_inverse=True)
                owners = labels.reshape(*SIZE[::-1])

    finger = rows[CONTROL]['scanline']['inputFingerprint']
    for mode in (CURRENT, *fold_modes):
        check_camera(rows[CONTROL]['camera'], rows[mode]['camera'])
        if finger != rows[mode]['scanline']['inputFingerprint']:
            raise ValueError('Optical records differ')
    result = dict(fingerprint=finger, seed=seed, positiveVisits=totals, grids={})
    fold_flux = [flux[m] for m in fold_modes]
    result['foldSumRelativeL2'] = float(np.linalg.norm(sum(fold_flux)-flux[CONTROL])/np.linalg.norm(flux[CONTROL]))
    if sum(totals[m] for m in fold_modes) != totals[CONTROL]:
        raise ValueError('Replaying both folds must cover every positive optical visit')
    for stride in (2, 4, 8):
        estimate, same = sample_grid(flux[CONTROL], owners, stride)
        result['grids'][str(stride)] = sharing_error(flux[CONTROL], estimate, valid & same,
                                                    visits[CURRENT], totals[CURRENT], seed+stride, stride)
        result['grids'][str(stride)]['heldOutProbe'] = crossfit(fold_flux,flux[CONTROL],owners,valid,
            [visits[m] for m in fold_modes],[totals[m] for m in fold_modes],stride,seed+stride)
    # Actual production blend versus optical baseline also includes centers and
    # tent support crossing a destination tile. This is an image-space bound only.
    result['actualBlend'] = sharing_error(flux[CONTROL], flux[CURRENT], valid,
                                         visits[CONTROL], totals[CONTROL], seed, TILE)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cases', nargs='+', default=('front','entry','near','floor','ring-mixed','lens'))
    p.add_argument('--seed', type=int, default=1337)
    args = p.parse_args()
    path = args.output.resolve()
    if not path.is_relative_to(OUTPUT) or path == OUTPUT:
        p.error('Choose a fresh subdirectory in project output')
    path.mkdir(parents=True, exist_ok=False)
    report = dict(executable=sha256(RUNTIME/'HRenderNew.exe'), resolution=SIZE, emitted=2600000, maxBounces=24, cases={})
    for case in args.cases:
        report['cases'][case] = measure(path/case, case, args.seed)
        save_json(path/'selection.json',report)
        print(case, report['cases'][case]['grids']['8']['oracle']['0.05'], flush=True)
