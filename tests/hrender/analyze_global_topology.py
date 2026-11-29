"""Replay the same incoming Global photons with and without smooth-face connectivity."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
from PIL import Image

from analyze_surface_replay import (assert_camera, beam_multiset_hash, exr, facet_jumps, geometry_mask, read_beams,
                                    reference_data, relative_l2, srgb)
from fixed_budget_density import LUMA
from run_fixed_budget_density import DIMENSIONS, OUTPUT, read_json, save_json, sha256
from surface_topology_kernel import TriangleSurface, replay, verify_support


PREVIOUS = OUTPUT / 'SSPM-Surface-Replay-20261112'
DEPOSIT = np.dtype([('position', '<f4', 3), ('primitive', '<u4'), ('normal', '<f4', 3), ('bounce', '<u4'),
                    ('flux', '<f4', 3), ('reserved', '<u4')])


def load_deposits(directory, report):
    info = report['globalReplayInputs']
    path = directory / 'global-replay-deposits.bin'
    if info['stride'] != DEPOSIT.itemsize or path.stat().st_size != info['records']*DEPOSIT.itemsize:
        raise ValueError('Invalid Global replay buffer')
    deposits = np.fromfile(path, dtype=DEPOSIT)
    # Canonicalize append order before hashing and accumulation.
    deposits = np.sort(deposits.view(f'V{DEPOSIT.itemsize}')).view(DEPOSIT)
    digest = hashlib.sha256(deposits.view('u1')).hexdigest()
    if not all(np.isfinite(deposits[k]).all() for k in ('position', 'normal', 'flux')) or np.any(deposits['flux'] < 0.):
        raise ValueError('Invalid recorded Global sample')
    return deposits, digest


def analyze(capture, output):
    checks = verify_support()
    combined = capture / 'combined'
    global_only = capture / 'global'
    caustic_only = capture / 'caustic'
    report, global_report, caustic_report = (read_json(p / 'runtime.json') for p in (combined, global_only, caustic_only))
    assert_camera(report['camera'], global_report['camera'])
    assert_camera(report['camera'], caustic_report['camera'])
    beams = beam_multiset_hash(read_beams(combined, report))
    if beams != beam_multiset_hash(read_beams(caustic_only, caustic_report)):
        raise ValueError('Caustic-only control changed the beam set')
    records, digest = load_deposits(combined, report)
    _, global_digest = load_deposits(global_only, global_report)
    if digest != global_digest:
        raise ValueError('Global-only control changed the incoming Global deposits')
    ref_path, regions, reference_metadata = reference_data('curved', PREVIOUS, report)
    x0, y0, x1, y1 = regions['sphere']
    roi = np.s_[y0:y1, x0:x1]
    reference = exr(ref_path)
    position = exr(combined / 'gPosW.exr', 'RGBA', roi)
    primary = exr(combined / 'gDiffuseDepth.exr', 'RGBA', roi)
    normal = exr(combined / 'sspmTerminalNormal.exr', 'RGBA', roi)
    for directory in (global_only, caustic_only):
        np.testing.assert_array_equal(position, exr(directory / 'gPosW.exr', 'RGBA', roi))
        np.testing.assert_array_equal(normal, exr(directory / 'sspmTerminalNormal.exr', 'RGBA', roi))
    owners = np.memmap(combined / 'sspmTerminalSurface.bin', mode='r', dtype='<u4', shape=(*DIMENSIONS[::-1], 2))[roi][..., 0]
    mask = geometry_mask(position, normal, primary, owners) & (owners == report['globalReplayInputs']['instance'])
    if np.count_nonzero(mask) < .5*mask.size:
        raise ValueError('Curved probe does not fill the agreed primary receiver region')
    p, n = position[mask][:, :3], normal[mask][:, :3]
    weight = (exr(combined / 'gDiffuseRadianceHitDist.exr', region=roi) * exr(combined / 'gThp.exr', region=roi) / np.pi)
    full, global_frame, caustic_frame = (exr(d / 'finalOutput.exr', region=roi) for d in (combined, global_only, caustic_only))
    emissive = exr(combined / 'gEmissive.exr', region=roi)
    closure = relative_l2((global_frame + caustic_frame - emissive)[mask], full[mask])
    if closure > .001:
        raise ValueError('Captured Global and caustic components do not close')
    old_global = global_frame - emissive
    primary_global = exr(global_only / 'gPhotonRadianceFinal.exr', region=roi)*weight
    source = PREVIOUS / 'curved-reference/lens-inputs.json'
    sphere, = (m for m in read_json(source)['meshes'] if m['name'] == 'Curved probe')
    # Match Falcor's FP32 translation before reconstructing geometry in FP64.
    vertices = (np.array(sphere['positions'], dtype='f4') + np.array(sphere['translation'], dtype='f4')).astype('f8')
    surface = TriangleSurface(vertices, np.array(sphere['indices']).reshape(-1, 3))
    faces = surface.faces_at(p, n)
    light_pos, light_n, light_face, light_flux = (records['position'].astype('f8'), records['normal'].astype('f8'),
                                                   records['primitive'].astype('i8'), records['flux'].astype('f8'))
    if light_face.max() >= len(surface.triangles) or not np.all(surface.contains(light_pos, light_face)):
        raise ValueError('Recorded DXR primitive IDs do not match the exported Falcor mesh')
    alignment = np.abs(np.einsum('ij,ij->i', light_n, surface.normal[light_face]))
    if alignment.min() < .999999:
        raise ValueError('Recorded photon normals do not match the primitive planes')
    boundary = report['surfaceBoundary']
    chart_block_side = 8.*boundary['chartSideWorld']/boundary['nearDirectionResolution']
    base_radius = chart_block_side / np.sqrt(2.)
    panels = {'o256': full, 'reference': reference}
    contributions = {'o256': old_global, 'screenBeforeChart': primary_global, 'referenceBeauty': reference}
    results = {}
    fields = {}
    for label, radius in (('matched', base_radius), ('wider', chart_block_side)):
        start = time.perf_counter()
        strict, connected, support = replay(surface, radius, p, n, faces, light_pos, light_n, light_face, light_flux)
        results[label] = {'worldRadius': float(radius), 'secondsCPU': time.perf_counter()-start,
                          'photonSupportPercentiles': np.percentile(support, (5, 50, 95), axis=0).tolist()}
        for name, flux in (('oneFace', strict), ('connected', connected)):
            key = f'{name}-{label}'
            global_radiance = old_global.copy()
            global_radiance[mask] = weight[mask]*flux
            contributions[key] = global_radiance
            beauty = full + global_radiance - old_global
            panels[key] = beauty
            fields[key] = flux
            results[label][name] = {'rgbNRMSE': relative_l2(beauty[mask], reference[mask]),
                                    'globalMeanY': float((global_radiance[mask]@LUMA).mean()),
                                    'beautyMeanY': float((beauty[mask]@LUMA).mean())}
            print(f'{key}: RGB nRMSE {results[label][name]["rgbNRMSE"]:.5f}', flush=True)
    result = {'depositMultisetSha256': digest, 'causticBeamMultisetSha256': beams, 'depositRecords': len(records),
              'directDeposits': int(np.count_nonzero(records['bounce'] == 0)), 'sceneGeometrySha256': sha256(source),
              'reference': reference_metadata, 'camera': report['camera'], 'roi': regions['sphere'], 'validPixels': int(mask.sum()),
              'componentClosureRelativeL2': closure, 'meshTriangles': int(surface.valid.sum()), 'supportChecks': checks,
              'baselineRgbNRMSE': relative_l2(full[mask], reference[mask]), 'chartBlockSideWorld': chart_block_side,
              'baselineGlobalMeanY': float((old_global[mask]@LUMA).mean()),
              'beforeChartVsFinalRelativeL2': relative_l2(primary_global[mask], old_global[mask]),
              'globalFacetJumps': facet_jumps(normal[..., :3], mask, contributions), 'replay': results}
    save_json(output / 'curved-global.json', result)
    np.savez_compressed(output / 'curved-linear-fields.npz', mask=mask, o256=full, reference=reference,
                        o256Global=old_global, weight=weight[mask], **fields)
    for name, image in panels.items():
        Image.fromarray(srgb(image)).save(output / f'beauty-{name}.png')
    # Identical display scale across Global-only comparisons; linear HDR is retained separately.
    gain = .8 / max(np.percentile(old_global[mask]@LUMA, 99), 1e-6)
    for name, image in contributions.items():
        if name != 'referenceBeauty':
            Image.fromarray(srgb(image*gain)).save(output / f'global-{name}.png')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    analyze(args.capture, args.output)


if __name__ == '__main__':
    main()
