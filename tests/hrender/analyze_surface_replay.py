"""Compare frozen-beam reconstruction with independent offline radiance references."""

import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from fixed_budget_density import LUMA
from run_fixed_budget_density import CASES, DIMENSIONS, ROOT, read_json, save_json, sha256
from run_surface_replay import CURVED_ROI, REFERENCE_BOX, REFERENCE_LENS
from surface_replay_kernel import BEAM, TILE_SIDE, evaluate, footprint_corners, verify_kernel

sys.path.insert(0, str(ROOT / 'tools/quality'))
from analyze_images import OpenEXR, srgb


def exr(path, channels='RGB', region=None):
    with OpenEXR.File(str(path), separate_channels=True) as source:
        values = source.channels()
        return np.stack([values[key].pixels if region is None else values[key].pixels[region] for key in channels], axis=-1).astype('f8')


def assert_camera(camera, reference):
    for key in ('position', 'target', 'focalLength', 'aspectRatio', 'viewProjectionIndexedRows'):
        np.testing.assert_allclose(camera[key], reference[key], rtol=1e-6, atol=1e-6, err_msg=f'Unmatched camera {key}')


def relative_l2(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-20))


def reference_data(case, directory, report):
    if case == 'near':
        path = REFERENCE_BOX
        manifest = path.with_name('execution.json')
        validation = read_json(path.parent.parent / 'reference-validation.json')
        meta = read_json(manifest)
        assert_camera(report['camera'], meta['camera'])
        digest = sha256(path)
        scene_manifest = Path(meta['sourceManifest'])
        scene = read_json(scene_manifest)
        if meta['resolution'] != list(DIMENSIONS) or digest != validation['referenceSha256'] or meta['completedSpp'] != 65536:
            raise ValueError('Unverified Cornell reference')
        if (sha256(scene_manifest) != meta['sourceManifestSha256'] or sha256(Path(scene['source'])) != scene['sourceSha256'] or
                report['runtimeMaterials'] != meta['runtimeMaterials'] or report['runtimeLights'] != [meta['runtimeLight']]):
            raise ValueError('Cornell reference differs from the runtime scene or transport inputs')
        return path, CASES['cornell'], {'metadata': str(manifest), 'spp': meta['completedSpp'], 'sha256': digest,
                                         'globalConvergenceFlag': meta['referenceConverged'], 'integrator': meta['integrator']}

    manifest = REFERENCE_LENS if case == 'lens' else directory / 'curved-reference/reference.json'
    meta = read_json(manifest)
    assert_camera(report['camera'], meta['camera'])
    if meta['resolution'] != list(DIMENSIONS) or meta['sceneSha256'] != sha256(Path(report['scene'])):
        raise ValueError('Unmatched offline scene or film')
    region = meta['regions']['focus']
    path = manifest.with_name(region['image'])
    if sha256(path) != region['sha256']:
        raise ValueError('Offline image hash differs from the reference manifest')
    roi = CASES['lens']['focus'] if case == 'lens' else CURVED_ROI
    if list(roi) != region['roi']:
        raise ValueError('Unmatched reference crop')
    return path, {'focus' if case == 'lens' else 'sphere': roi}, dict(region, metadata=str(manifest), spp=meta['spp'],
                                                                         integrator=meta['integrator'])


def read_beams(directory, report):
    path = directory / 'surface-replay-beams.bin'
    info = report['surfaceReplayInputs']
    if info['recordCount'] != info['requestedRecords'] or info['recordStride'] != BEAM.itemsize or (
            path.stat().st_size != info['recordCount'] * BEAM.itemsize):
        raise ValueError('Incomplete recorded beam set')
    return np.memmap(path, mode='r', dtype=BEAM)


def beam_multiset_hash(beams):
    # GPU append order is immaterial. Include every bit of each recorded beam and its multiplicity.
    return hashlib.sha256(np.sort(beams.view(f'V{BEAM.itemsize}')).view('u1')).hexdigest()


def geometry_mask(position, normal, primary, owners):
    distance = np.linalg.norm(position[..., :3] - primary[..., :3], axis=-1)
    valid = (position[..., 3] > .5) & (normal[..., 3] > 0.) & (distance <= 2e-5)
    # Evaluate directly visible diffuse interiors, eroding the geometric silhouette by one pixel.
    padded = np.pad(owners, 1, mode='edge')
    for axis in (0, 1):
        for shift in (-1, 1):
            i, j = ((shift, 0) if axis == 0 else (0, shift))
            h, w = owners.shape
            valid &= owners == padded[1+i:1+i+h, 1+j:1+j+w]
    return valid


def tile_oracle(baseline, oracle, reference, mask, tile, costs):
    old_sse = np.sum((baseline[mask] - reference[mask])**2, axis=-1)
    new_sse = np.sum((oracle[mask] - reference[mask])**2, axis=-1)
    tile_error = np.bincount(tile, weights=old_sse, minlength=len(costs))
    benefit = np.bincount(tile, weights=old_sse - new_sse, minlength=len(costs))
    active = np.unique(tile)
    order = active[np.argsort(-benefit[active], kind='stable')]
    order = order[benefit[order] > 0.]
    base_sse = old_sse.sum()
    points = []
    for share in (.05, .1, .2, .5, 1.):
        selected = order[:int(share * len(active))]
        points.append({'tileBudget': share, 'selectedTiles': len(selected), 'validTiles': len(active),
                       'removedBaselineSSE': float(benefit[selected].sum() / base_sse),
                       'candidateWorkShare': float(costs[selected, 0].sum() / max(costs[:, 0].sum(), 1))})
    return {'budgetCurve': points, 'positiveTiles': len(order), 'tileDeltaSSE': benefit.tolist(),
            'tileBaselineSSE': tile_error.tolist(), 'tileCosts': costs.tolist(),
            'allTilesDeltaSSE': float(1. - new_sse.sum() / base_sse)}


def facet_jumps(normal, mask, images):
    boundaries = []
    jumps = {name: [] for name in images}
    luminance = {name: image @ LUMA for name, image in images.items()}
    for left, right in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        valid = mask[left] & mask[right]
        boundaries.append((np.sum(normal[left] * normal[right], axis=-1) < .99999)[valid])
        for name, values in luminance.items():
            jumps[name].append(np.abs(values[left] - values[right])[valid])
    boundaries = np.concatenate(boundaries)
    metrics = {}
    for name, parts in jumps.items():
        values = np.concatenate(parts)
        strongest = np.argsort(-values, kind='stable')[:len(values) // 20]
        metrics[name] = {'boundaryShareOfTop5PercentJumps': float(boundaries[strongest].mean()),
                         'p95BoundaryDeltaY': float(np.percentile(values[boundaries], 95)),
                         'p95InteriorDeltaY': float(np.percentile(values[~boundaries], 95))}
    return {'validAdjacentPairs': len(boundaries), 'boundaryPairs': int(boundaries.sum()),
            'boundaryShare': float(boundaries.mean()), 'images': metrics}


def analyze_region(case, label, rectangle, report, root, reference_path, beams, field, sphere_owner, output):
    x0, y0, x1, y1 = rectangle
    region = np.s_[y0:y1, x0:x1]
    combined = root / 'combined'
    owner_path = combined / 'sspmTerminalSurface.bin'
    owner = np.memmap(owner_path, dtype='<u4', mode='r', shape=(*DIMENSIONS[::-1], 2))[region][..., 0]
    position = exr(combined / 'gPosW.exr', 'RGBA', region)
    primary = exr(combined / 'gDiffuseDepth.exr', 'RGBA', region)
    normal = exr(combined / 'sspmTerminalNormal.exr', 'RGBA', region)
    albedo = exr(combined / 'gDiffuseRadianceHitDist.exr', 'RGBA', region)
    throughput = exr(combined / 'gThp.exr', 'RGBA', region)
    baseline = exr(combined / 'finalOutput.exr', region=region)
    mask = geometry_mask(position, normal, primary, owner)
    mask &= np.isfinite(albedo[..., 3]) & (np.abs(albedo[..., 3]) < 10000.) & (np.linalg.norm(albedo[..., :3], axis=-1) > 0.)
    if case == 'curved':
        mask &= owner == sphere_owner
    if np.count_nonzero(mask) < .5 * mask.size:
        raise ValueError(f'Too few geometrically comparable primary receivers in {label}')

    weight = albedo[..., :3] * throughput[..., :3] / np.pi
    component_closure = None
    if field is not None:
        scalar_flux = field[region]
        if np.any(scalar_flux[mask] < 0.):
            raise ValueError('A primary receiver unexpectedly lacks a terminal-field value')
        old_caustic = weight * scalar_flux[..., None]
    else:
        for component in ('caustic', 'global'):
            for channel, image in (('gPosW', position), ('sspmTerminalNormal', normal),
                                   ('gDiffuseRadianceHitDist', albedo), ('gThp', throughput)):
                paired = exr(root / component / f'{channel}.exr', 'RGBA', region)
                np.testing.assert_array_equal(paired[mask], image[mask], err_msg=f'{component} changed {channel}')
        emissive = exr(combined / 'gEmissive.exr', region=region)
        old_caustic = exr(root / 'caustic/finalOutput.exr', region=region) - emissive
        global_frame = exr(root / 'global/finalOutput.exr', region=region)
        component_closure = relative_l2((global_frame + old_caustic)[mask], baseline[mask])
        if component_closure > .001:
            raise ValueError(f'Caustic and Global components do not close: {component_closure}')
    if np.any((baseline - old_caustic)[mask] < -1e-4):
        raise ValueError('Caustic subtraction produced negative non-caustic radiance')

    py, px = np.nonzero(mask)
    pixel = np.column_stack((x0 + px + .5, y0 + py + .5))
    p, n = position[mask][:, :3], normal[mask][:, :3]
    corners = footprint_corners(p, n, pixel, report['camera'], DIMENSIONS)
    tile_width = (mask.shape[1] + TILE_SIDE - 1) // TILE_SIDE
    tile = (py // TILE_SIDE) * tile_width + px // TILE_SIDE
    started = time.perf_counter()
    flux, costs = evaluate(beams, p, n, owner[mask], np.maximum(2e-5, .15 * normal[mask][:, 3]), corners, tile)
    elapsed = time.perf_counter() - started
    caustic = flux * weight[mask]
    oracle = baseline.copy()
    oracle[mask] += caustic - old_caustic[mask]
    reference = exr(reference_path, region=region if case == 'near' else None)
    independent_floor = None
    half_errors = None
    if case == 'near':
        first, second = (exr(reference_path.with_name(f'independent-{i}.exr'), region=region)[mask] for i in (0, 1))
        independent_floor = float(.5 * np.linalg.norm(first - second) / np.linalg.norm(reference[mask]))
        np.testing.assert_allclose((first + second) * .5, reference[mask], rtol=2e-5, atol=1e-6)
        half_errors = [{'o256': relative_l2(baseline[mask], half), 'replay': relative_l2(oracle[mask], half)}
                       for half in (first, second)]
    panels = [baseline, oracle, reference]
    exposure = min(1., .90 / max(np.percentile(reference[mask] @ LUMA, 99.), 1e-10))
    for name, image in zip(('o256', 'replay', 'reference'), panels):
        Image.fromarray(srgb(image * exposure)).save(output / f'{case}-{label}-{name}.png')
    error_gain = np.zeros(mask.shape)
    error_gain[mask] = np.sum((baseline[mask] - reference[mask])**2 - (oracle[mask] - reference[mask])**2, axis=-1)
    scale = max(np.percentile(np.abs(error_gain[mask]), 98), 1e-20)
    color = np.clip(error_gain / scale, -1., 1.)
    rgb = np.stack((np.maximum(-color, 0.), .8 * np.maximum(color, 0.), np.maximum(color, 0.)), axis=-1)
    Image.fromarray(np.uint8(rgb * 255)).save(output / f'{case}-{label}-gain.png')
    scores = {'roi': rectangle, 'evaluatedPixels': int(mask.sum()), 'cropPixels': mask.size,
              'instances': {int(k): int(v) for k, v in zip(*np.unique(owner[mask], return_counts=True))},
              'displayExposureScale': exposure, 'secondsOfflineReplay': elapsed, 'pairedComponentClosureRelativeL2': component_closure,
              'referenceHalfDifferenceOverTwo': independent_floor, 'referenceHalfErrors': half_errors,
              'beamPixelContributions': int(costs[:, 1].sum()),
              'relativeL2': {'o256': relative_l2(baseline[mask], reference[mask]), 'replay': relative_l2(oracle[mask], reference[mask]),
                             'replayVsO256': relative_l2(oracle[mask], baseline[mask])},
              'meanY': dict(zip(('o256', 'replay', 'reference'), [float((a[mask] @ LUMA).mean()) for a in panels])),
              'causticMeanY': {'o256': float((old_caustic[mask] @ LUMA).mean()), 'replay': float((caustic @ LUMA).mean())},
              'tileOracle': tile_oracle(baseline, oracle, reference, mask, tile, costs)}
    if case == 'curved':
        scores['facetJumps'] = facet_jumps(normal[..., :3], mask, {'o256': baseline, 'reference': reference,
            'residual': baseline - reference, 'caustic': old_caustic, 'global': global_frame - emissive})
    print(f'{case}/{label}: RGB nRMSE {scores["relativeL2"]["o256"]:.4f} -> {scores["relativeL2"]["replay"]:.4f}; {elapsed:.1f}s', flush=True)
    return scores


def analyze_case(case, capture, output):
    root = capture / case
    combined = root / 'combined'
    report = read_json(combined / 'runtime.json')
    beams = read_beams(combined, report)
    field_stats = report['surfaceBoundary']['fluxField']
    reference_path, regions, reference_meta = reference_data(case, output, report)
    beam_hash = beam_multiset_hash(beams)
    field, sphere_owner = None, None
    if field_stats['terminalComplete']:
        if report['surfaceReplayInputs']['terminalFormat'] != 'R32Float':
            raise ValueError('Expected scalar O256 terminal field')
        field = np.memmap(combined / 'surface-replay-terminal.bin', dtype='<f4', mode='r', shape=DIMENSIONS[::-1])
    elif case == 'curved':
        paired = read_json(root / 'caustic/runtime.json')
        assert_camera(paired['camera'], report['camera'])
        if beam_multiset_hash(read_beams(root / 'caustic', paired)) != beam_hash:
            raise ValueError('Caustic-only control changed the recorded beam multiset')
        assert_camera(read_json(root / 'global/runtime.json')['camera'], report['camera'])
        owners = np.memmap(combined / 'sspmTerminalSurface.bin', dtype='<u4', mode='r', shape=(*DIMENSIONS[::-1], 2))
        # The center ray is fixed by the sphere location before measuring image error.
        sphere_owner = int(owners[651, 1111, 0])
    else:
        raise ValueError('Unexpected fallback in a planar control')
    results = {}
    for name, region in regions.items():
        results[name] = analyze_region(case, name, region, report, root, reference_path, beams, field, sphere_owner, output)
    return {'capture': read_json(root / 'capture.json'), 'camera': report['camera'], 'gameSettings': report['gameS2'],
            'paths': report['sspmNearGuiding'], 'runtimeLights': report['runtimeLights'],
            'beamMultisetSha256': beam_hash, 'beamExport': report['surfaceReplayInputs'], 'field': field_stats,
            'command': read_json(combined / 'command.json'), 'reference': reference_meta, 'regions': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('lens', 'near', 'curved'))
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    verify_kernel()
    result = analyze_case(args.case, args.capture, args.output)
    save_json(args.output / f'{args.case}.json', result)


if __name__ == '__main__':
    main()
