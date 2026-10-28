"""Independent raw-data audits for the NRD-free SSPM implementation.

CPU formula agreement checks implementation only. Analytic Lambert illumination,
constant-field conservation, surface isolation and separate legacy comparisons
are required to assess correctness; a high-budget SSPM image is not ground truth.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def query_minimum_weight(width, height, version=1):
    if version == 1:
        return 1e-4
    require(version == 2, 'Unsupported query-stability contract')
    return float(np.maximum(np.float32(1e-4), np.float32(16 * 2 ** -23) * np.float32(max(width, height))))


def stabilize_primary_texel(texel, path_info):
    yy, xx = np.mgrid[:texel.shape[0], :texel.shape[1]]
    primary_pixel = np.stack((xx, yy), axis=-1).astype(np.float32)
    return np.where((path_info[..., 0] == 1)[..., None], primary_pixel, texel)


def normalize_query_irradiance(weighted, weights, minimum_weight=1e-4):
    # This is part of the production estimator, not the audit error tolerance.
    # Unsupported near-zero bilinear mass may not be amplified to unit strength.
    supported = weights > minimum_weight
    return np.where(supported[..., None], weighted / np.where(supported, weights, 1)[..., None], 0)


def read_captures(report_path, names=None):
    report_path = Path(report_path)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    images = {}
    for item in report['captures']:
        if names is not None and item['name'] not in names:
            continue
        fmt = item['format']
        channels = 4 if fmt.startswith('RGBA') else 3 if fmt.startswith('RGB') else 2 if fmt.startswith('RG') else 1
        bits = 16 if '16' in fmt else 32
        kind = 'f' if 'Float' in fmt else 'u' if 'Uint' in fmt else 'i' if 'Int' in fmt else None
        require(kind is not None, 'Unsupported capture format: ' + fmt)
        path = report_path.parent / (item['name'] + '.bin')
        data = np.fromfile(path, dtype=f'<{kind}{bits // 8}')
        require(data.nbytes == item['bytes'], f"Invalid raw byte count: {item['name']}")
        data = data.reshape(item['height'], item['width'], channels)
        require(np.isfinite(data).all(), f"Non-finite capture: {item['name']}")
        images[item['name']] = data.astype(np.float64) if kind == 'f' else data
    return report, images


def estimate_pixel(position, normal_area, surface, caustic, global_flux, x, y,
                   min_radius=1, max_radius=7, target_caustic=24, target_global=24,
                   normal_threshold=.9, plane_tolerance=.25):
    """Recompute complete square supports independently, not incremental rings."""
    center_p = position[y, x]
    center_n = normal_area[y, x]
    if center_p[3] <= .5 or center_n[3] <= 0:
        return np.zeros(4), {'valid': False}
    height, width = position.shape[:2]
    maximum = min(int(max_radius), 7)
    y0, y1 = max(0, y - maximum), min(height, y + maximum + 1)
    x0, x1 = max(0, x - maximum), min(width, x + maximum + 1)
    p = position[y0:y1, x0:x1]
    n = normal_area[y0:y1, x0:x1]
    ids = surface[y0:y1, x0:x1]
    c = caustic[y0:y1, x0:x1]
    g = global_flux[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    chebyshev = np.maximum(abs(yy - y), abs(xx - x))
    displacement = p[..., :3] - center_p[:3]
    accepted = (p[..., 3] > .5) & (n[..., 3] > 0)
    accepted &= np.all(ids == surface[y, x], axis=-1)
    accepted &= np.sum(n[..., :3] * center_n[:3], axis=-1) >= normal_threshold
    accepted &= np.abs(displacement @ center_n[:3]) <= max(1e-6, plane_tolerance * np.sqrt(center_n[3]))
    accepted &= np.isfinite(c).all(axis=-1) & np.isfinite(g).all(axis=-1)
    accepted &= (c >= 0).all(axis=-1) & (g >= 0).all(axis=-1)
    values = []
    radii = []
    totals = []
    for flux, target in ((c, target_caustic), (g, target_global)):
        for radius in range(maximum + 1):
            mask = accepted & (chebyshev <= radius)
            count = float(flux[..., 3][mask].sum())
            if radius >= min_radius and count >= target or radius == maximum:
                area = float(n[..., 3][mask].sum())
                power = flux[..., :3][mask].sum(axis=0)
                values.append(power / area if area > 0 else np.zeros(3))
                radii.append(radius)
                totals.append({'area': area, 'count': count, 'power': power.tolist()})
                break
    return np.r_[values[0] + values[1], max(radii)], {'valid': True, 'radii': radii, 'totals': totals}


def estimator_version(report):
    return int(report.get('adaptiveSettings', {}).get('estimatorVersion', report.get('estimatorVersion', 1)))


def crossfit_enabled(report):
    return estimator_version(report) == 2 and report.get('adaptiveSettings', {}).get('bandwidthSelection') == 'two-fold-crossfit'


def estimate_crossfit_pixel(position, normal_area, surface, caustic0, caustic1,
                           global0, global1, x, y, min_radius=1, max_radius=7,
                           target_caustic=24, target_global=24,
                           normal_threshold=.9, plane_tolerance=.25):
    """Independent full-support cross-fit reference, without shader ring sums.

    Both folds represent the full source power, using each source's exact fold
    quota. The selector's opposite fold estimates power. Four independently
    selected supports are averaged by 1/2, never by their observed counts.
    """
    center_p, center_n = position[y, x], normal_area[y, x]
    if center_p[3] <= .5 or center_n[3] <= 0:
        return np.zeros(4), {'valid': False}
    height, width = position.shape[:2]
    maximum = min(int(max_radius), 7)
    y0, y1 = max(0, y - maximum), min(height, y + maximum + 1)
    x0, x1 = max(0, x - maximum), min(width, x + maximum + 1)
    p, n = position[y0:y1, x0:x1], normal_area[y0:y1, x0:x1]
    ids = surface[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    chebyshev = np.maximum(abs(yy - y), abs(xx - x))
    accepted = (p[..., 3] > .5) & (n[..., 3] > 0)
    accepted &= np.all(ids == surface[y, x], axis=-1)
    accepted &= np.sum(n[..., :3] * center_n[:3], axis=-1) >= normal_threshold
    accepted &= abs((p[..., :3] - center_p[:3]) @ center_n[:3]) <= max(1e-6, plane_tolerance * np.sqrt(center_n[3]))
    folds = [value[y0:y1, x0:x1] for value in (caustic0, caustic1, global0, global1)]
    for value in folds:
        require(np.isfinite(value).all() and (value >= 0).all(), 'Invalid fold power/count must fail, not alter accepted geometry')
    values, radii, totals = [], [], []
    for class_index, target in enumerate((target_caustic, target_global)):
        for pilot_fold in (0, 1):
            pilot = folds[2 * class_index + pilot_fold]
            estimate = folds[2 * class_index + 1 - pilot_fold]
            for radius in range(maximum + 1):
                mask = accepted & (chebyshev <= radius)
                pilot_count = float(pilot[..., 3][mask].sum())
                if radius >= min_radius and pilot_count >= .5 * target or radius == maximum:
                    area = float(n[..., 3][mask].sum())
                    power = estimate[..., :3][mask].sum(axis=0)
                    values.append(power / area if area > 0 else np.zeros(3))
                    radii.append(radius)
                    totals.append({'pilotFold': pilot_fold, 'estimationFold': 1 - pilot_fold,
                                   'class': 'caustic' if class_index == 0 else 'global',
                                   'area': area, 'pilotCount': pilot_count,
                                   'count': float(estimate[..., 3][mask].sum()), 'power': power.tolist()})
                    break
    return np.r_[.5 * np.sum(values, axis=0), max(radii)], {'valid': True, 'radii': radii, 'totals': totals}


def estimate_report_pixel(report, images, x, y, settings=None):
    settings = settings or settings_from_report(report)
    geometry = (images['sspmReceiverPosition'], images['sspmReceiverNormalArea'], images['sspmReceiverSurface'])
    if crossfit_enabled(report):
        return estimate_crossfit_pixel(*geometry,
            *(images[f'sspm{kind}FluxFold{fold}'] for kind in ('Caustic', 'Global') for fold in (0, 1)),
            x, y, **settings)
    require(estimator_version(report) in (1, 2), 'Unsupported estimator version')
    return estimate_pixel(*geometry, images['sspmCausticFlux'], images['sspmGlobalFlux'], x, y, **settings)


def crossfit_self_test():
    position = np.array([[[0, 0, 0, 1], [.1, 0, 0, 1]]], dtype=float)
    area = np.array([[[0, 1, 0, 1], [0, 1, 0, 1]]], dtype=float)
    surface = np.zeros((1, 2, 2), dtype=np.uint32)
    empty = np.zeros((1, 2, 4))
    probability = .25
    crossfit_mean, same_sample_mean, probability_sum = 0., 0., 0.
    # Exhaustively enumerate the four independent Bernoulli arrivals. This is
    # an exact finite probability space, not a noisy Monte Carlo test.
    for state in range(16):
        bits = np.array([(state >> bit) & 1 for bit in range(4)])
        mass = float(np.prod(np.where(bits, probability, 1 - probability)))
        a, b = empty.copy(), empty.copy()
        a[0, :, 0] = a[0, :, 3] = bits[:2]
        b[0, :, 0] = b[0, :, 3] = bits[2:]
        actual, _ = estimate_crossfit_pixel(position, area, surface, empty, empty, a, b, 0, 0,
                                            min_radius=0, max_radius=1, target_global=2)
        swapped, _ = estimate_crossfit_pixel(position, area, surface, empty, empty, b, a, 0, 0,
                                             min_radius=0, max_radius=1, target_global=2)
        require(np.array_equal(actual, swapped), 'Cross-fit result depends on fold labeling')
        coupled, _ = estimate_pixel(position, area, surface, empty, a, 0, 0,
                                    min_radius=0, max_radius=1, target_global=1)
        crossfit_mean += mass * actual[0]
        same_sample_mean += mass * coupled[0]
        probability_sum += mass
    require(abs(probability_sum - 1) < 1e-14, 'Bernoulli enumeration is incomplete')
    require(abs(crossfit_mean - probability) < 1e-14, 'Opposite-fold selection does not conserve expectation')
    require(abs(same_sample_mean - .34375) < 1e-14, 'Coupled selection diagnostic changed')
    constant = np.zeros_like(empty)
    constant[..., :3] = [2., 3., 4.]
    constant[..., 3] = 1
    actual, _ = estimate_crossfit_pixel(position, area, surface, empty, empty, constant, constant, 0, 0)
    require(np.array_equal(actual[:3], [2., 3., 4.]), 'Cross-fit constant field changed at the boundary')
    other = constant.copy()
    other[0, 1, :3] = 1e6
    surface[0, 1, 0] = 1
    actual, _ = estimate_crossfit_pixel(position, area, surface, empty, empty, other, other, 0, 0)
    require(np.array_equal(actual[:3], [2., 3., 4.]), 'Cross-fit leaked across a surface boundary')
    surface[:] = 0
    area[0, 1, :3] = [0, -1, 0]
    actual, _ = estimate_crossfit_pixel(position, area, surface, empty, empty, other, other, 0, 0)
    require(np.array_equal(actual[:3], [2., 3., 4.]), 'Cross-fit leaked across opposite sides of a sheet')
    return {'passed': True, 'finiteStates': 16, 'bernoulliArrivalProbability': probability,
            'exactCrossfitExpectation': crossfit_mean, 'exactSameSampleExpectation': same_sample_mean,
            'foldExchangeSymmetry': True, 'constantField': True, 'surfaceAndThinSheetIsolation': True,
            'scope': 'Exact estimator-structure test, not a proof of all-scene consistency or GPU correctness'}


def self_test():
    size = 17
    yy, xx = np.mgrid[:size, :size]
    position = np.stack((xx * .1, np.zeros_like(xx), yy * .1, np.ones_like(xx)), axis=-1)
    area = np.zeros((size, size, 4), dtype=float)
    area[..., 1] = 1
    area[..., 3] = .01
    ids = np.zeros((size, size, 2), dtype=np.uint32)
    caustic = np.zeros_like(area)
    global_flux = np.zeros_like(area)
    expected = np.array([2., 3., 4.])
    global_flux[..., :3] = expected * area[..., 3, None]
    global_flux[..., 3] = 1
    constant_checks = []
    for x, y in ((8, 8), (0, 0), (16, 3), (1, 8)):
        actual, info = estimate_pixel(position, area, ids, caustic, global_flux, x, y)
        require(np.allclose(actual[:3], expected, atol=1e-12), 'Constant field changed at boundary')
        constant_checks.append({'pixel': [x, y], 'irradiance': actual[:3].tolist(), **info})
    # A zero-photon bin retains its receive area. Removing area would estimate 2
    # instead of the physically conservative average 1 at this two-bin support.
    sparse = np.zeros((1, 2, 4))
    sparse[0, 0] = (2., 0., 0., 1.)
    sparse_p = np.array([[[0, 0, 0, 1], [.1, 0, 0, 1]]], dtype=float)
    sparse_a = np.array([[[0, 1, 0, 1], [0, 1, 0, 1]]], dtype=float)
    actual, _ = estimate_pixel(sparse_p, sparse_a, np.zeros((1, 2, 2), dtype=np.uint32),
                               np.zeros_like(sparse), sparse, 0, 0, max_radius=1)
    require(actual[0] == 1, 'Zero-photon bin area omitted from denominator')
    # Equal depth and normals, but a separate receiver instance: its huge power
    # must have exactly zero influence on the neighboring dark surface.
    ids[:, 9:, 0] = 1
    global_flux[:, :9] = 0
    global_flux[:, 9:, :3] = 1e6
    actual, _ = estimate_pixel(position, area, ids, caustic, global_flux, 8, 8)
    require(np.array_equal(actual[:3], np.zeros(3)), 'Cross-surface energy leak')
    # Separate geometric plane and normal gates also isolate same-ID folds.
    ids[:] = 0
    position[:, 9:, 1] = .3
    actual, _ = estimate_pixel(position, area, ids, caustic, global_flux, 8, 8)
    require(np.array_equal(actual[:3], np.zeros(3)), 'Cross-plane energy leak')
    position[:, 9:, 1] = 0
    area[:, 9:, :3] = (1, 0, 0)
    actual, _ = estimate_pixel(position, area, ids, caustic, global_flux, 8, 8)
    require(np.array_equal(actual[:3], np.zeros(3)), 'Cross-normal energy leak')
    area[:, 9:, :3] = (0, -1, 0)
    actual, _ = estimate_pixel(position, area, ids, caustic, global_flux, 8, 8)
    require(np.array_equal(actual[:3], np.zeros(3)), 'Back-side power crossed a thin sheet with the same ID')
    # This is an analytic composition oracle, not execution of the shader.
    throughput = np.array([.25, .5, .75])
    albedo = np.array([.8, .4, .2])
    irradiance = np.array([np.pi, 2 * np.pi, 3 * np.pi])
    emission = np.array([.01, .02, .03])
    result = throughput * albedo * irradiance / np.pi + emission
    require(np.allclose(result, [.21, .42, .48], atol=1e-14), 'Composition reference error')
    weights = np.array([0, 1e-6, 1e-4, 1.01e-4, 1.])
    weighted = weights[:, None] * np.array([[2., 3., 4.]])
    stabilized = normalize_query_irradiance(weighted, weights)
    require(np.array_equal(stabilized[:3], np.zeros((3, 3))), 'Tiny unsupported bilinear mass was amplified')
    require(np.allclose(stabilized[3:], [[2., 3., 4.], [2., 3., 4.]], atol=1e-14), 'Supported bilinear normalization changed')
    require(query_minimum_weight(640, 640, 2) == .001220703125, '640-pixel FMA budget is incorrect')
    require(query_minimum_weight(1322, 1362, 2) == .002597808837890625, 'Original-resolution FMA budget is incorrect')
    require(query_minimum_weight(1322, 1362, 1) == 1e-4, 'Old captures changed to the new query contract')
    texels = np.array([[[.000061, -.000061], [1.000061, -.000061], [2.000061, -.000061]]], dtype=np.float32)
    path_info = np.array([[[1], [2], [1]]], dtype=np.float32)
    stable_texels = stabilize_primary_texel(texels, path_info)
    require(np.array_equal(stable_texels[0, 0], [0, 0]) and np.array_equal(stable_texels[0, 2], [2, 0]), 'Primary texel did not use its exact original pixel')
    require(np.array_equal(stable_texels[0, 1], texels[0, 1]), 'Folded optical path lost its world projection')
    large_minimum = query_minimum_weight(1322, 1362, 2)
    weights_large = np.array([1e-4, .002, large_minimum, .003, 1.])
    stable_large = normalize_query_irradiance(weights_large[:, None] * [[2., 3., 4.]], weights_large, large_minimum)
    require(np.array_equal(stable_large[:3], np.zeros((3, 3))), 'Large-resolution tiny query mass was amplified')
    require(np.allclose(stable_large[3:], [[2., 3., 4.], [2., 3., 4.]], atol=1e-14), 'Valid large-resolution query changed')
    camera = {'camera': {'position': [0, 5, 0], 'viewProjectionIndexedRows':
                         [[1, 0, 0, 0], [0, 0, -1, 0], [0, -1.001001001, 0, 4.904904905], [0, -1, 0, 5]]}}
    roi, plane = analytic_world_roi(camera, 11, 11)
    require(int(roi.sum()) == 1 and roi[5, 5], 'Independent world-ROI projection is incorrect')
    require(np.allclose(plane[5, 5], [0, 0, 0], atol=1e-12), 'Analytic plane ray did not reach its known center')
    require(abs(plane[5, 6, 0] - 10 / 11) < 1e-12, 'Analytic plane ray footprint is incorrect')
    return {'passed': True, 'scope': 'CPU oracle sanity only; GPU captures and analytic illumination remain separate requirements',
            'constantField': constant_checks, 'emptyBinAreaIncluded': True,
            'surfacePlaneNormalIsolation': True, 'orientedThinSheetIsolation': True,
            'tinyQueryMassRejected': True, 'resolutionAwareQueryThreshold': True,
            'primaryPixelQuery': True, 'foldedPathProjectionPreserved': True,
            'independentWorldROI': True, 'compositionOracle': result.tolist(),
            'crossfit': crossfit_self_test(), 'coverage': coverage_self_test()}


def analytic_world_roi(report, width, height):
    """Define the known y=0 world ROI from camera rays, independent of hits."""
    yy, xx = np.mgrid[:height, :width]
    clip_near = np.stack(((xx + .5) * (2. / width) - 1,
                          1 - (yy + .5) * (2. / height),
                          np.zeros_like(xx), np.ones_like(xx)), axis=-1)
    matrix = np.array(report['camera']['viewProjectionIndexedRows'], dtype=float)
    world_h = clip_near @ np.linalg.inv(matrix).T
    near = world_h[..., :3] / world_h[..., 3, None]
    origin = np.array(report['camera']['position'], dtype=float)
    direction = near - origin
    valid_direction = abs(direction[..., 1]) > 1e-20
    distance = -origin[1] / np.where(valid_direction, direction[..., 1], 1)
    world = origin + distance[..., None] * direction
    roi = valid_direction & (distance > 0) & (abs(world[..., 0]) < .5) & (abs(world[..., 2]) < .5)
    return roi, world


def analytic_lambert(report, images, composition_audit=None):
    pos = images['gPosW']
    radiance = images['finalOutput'][..., :3]
    mask, world = analytic_world_roi(report, pos.shape[1], pos.shape[0])
    require(np.count_nonzero(mask) > 32, 'Insufficient independently projected world ROI pixels')
    squared_distance = world[..., 0] ** 2 + world[..., 2] ** 2 + 4
    expected = np.array([.6, .4, .2]) * np.array([16., 12., 8.]) * 2 / (np.pi * squared_distance[..., None] ** 1.5)
    actual_mean = radiance[mask].mean(axis=0)
    expected_mean = expected[mask].mean(axis=0)
    error = radiance[mask] - expected[mask]
    stats = report['adaptiveSspm']
    quota = stats['analyticPhotons']
    require(quota == stats['allocatedPhotons'] == stats['launchedPhotons'], 'Analytic launch quota mismatch')
    require(stats['emissivePhotons'] == 0, 'Analytic fixture has unexpected emissive source')
    global_flux = images['sspmGlobalFlux']
    occupied = global_flux[..., 3] > 0
    require(np.count_nonzero(occupied) > 0, 'No point photons deposited')
    closures = []
    flux_folds = [(global_flux, quota, None)] if estimator_version(report) == 1 else [
        (images[f'sspmGlobalFluxFold{fold}'], stats[f'analyticPhotonsFold{fold}'], fold) for fold in (0, 1)]
    for flux, fold_quota, fold in flux_folds:
        require(fold_quota > 0, 'Analytic source lacks an independent fold quota')
        fold_occupied = flux[..., 3] > 0
        require(fold_occupied.any(), 'No point photons deposited in a fold')
        photon_power = np.array([16., 12., 8.]) * 4 * np.pi / fold_quota
        expected_flux = flux[..., 3, None] * photon_power
        relative_power_error = np.abs(flux[fold_occupied, :3] / expected_flux[fold_occupied] - 1)
        require(float(relative_power_error.max()) <= 1e-4, 'Point-photon fold power depends on padding or has an extra receiving cosine')
        closures.append({'fold': fold, 'quota': fold_quota, 'occupiedBins': int(fold_occupied.sum()),
                         'expectedPerPhotonPower': photon_power.tolist(), 'maxRelativeError': float(relative_power_error.max())})
    require(np.count_nonzero(images['sspmCausticFlux']) == 0, 'Pure Lambert scene generated caustic photons')
    composition_audit = composition_audit or audit_composition(report, images)
    # Alpha stores max(class radii), so it cannot reveal the global radius when
    # the absent caustic class falls back to maxRadius. Recompute each class.
    settings = settings_from_report(report)
    receiver_valid = (images['sspmReceiverPosition'][..., 3] > .5) & (images['sspmReceiverNormalArea'][..., 3] > 0)
    candidates = np.flatnonzero(mask & receiver_valid)
    chosen = np.random.default_rng(701).choice(candidates, min(256, len(candidates)), replace=False)
    class_samples = [[], [], [], []] if crossfit_enabled(report) else [[], []]
    for flat in chosen:
        y, x = divmod(int(flat), pos.shape[1])
        _, info = estimate_report_pixel(report, images, x, y, settings)
        for index in range(len(class_samples)):
            class_samples[index].append({'radius': info['radii'][index], **info['totals'][index]})
    class_statistics = {}
    class_names = ('causticPilot0', 'causticPilot1', 'globalPilot0', 'globalPilot1') if crossfit_enabled(report) else ('caustic', 'global')
    for name, rows in zip(class_names, class_samples):
        radii = np.array([row['radius'] for row in rows])
        counts = np.array([row['count'] for row in rows])
        pilot_counts = np.array([row.get('pilotCount', row['count']) for row in rows])
        target = settings['target_caustic' if name.startswith('caustic') else 'target_global']
        if crossfit_enabled(report):
            target *= .5
        class_statistics[name] = {'samples': len(rows),
                                  'radiusHistogram': {str(radius): int((radii == radius).sum()) for radius in np.unique(radii)},
                                  'atMinimumRadius': int((radii == settings['min_radius']).sum()),
                                  'atMaximumRadius': int((radii == settings['max_radius']).sum()),
                                  'adaptiveTargetBeforeMaximum': int(((radii > settings['min_radius']) & (radii < settings['max_radius']) & (pilot_counts >= target)).sum()),
                                  'maximumWithInsufficientPhotons': int(((radii == settings['max_radius']) & (pilot_counts < target)).sum()),
                                  'countMinMedianMax': [float(counts.min()), float(np.median(counts)), float(counts.max())] if len(rows) else [],
                                  'pilotCountMinMedianMax': [float(pilot_counts.min()), float(np.median(pilot_counts)), float(pilot_counts.max())] if len(rows) else [],
                                  'supportAreaMean': float(np.mean([row['area'] for row in rows])) if rows else None}
    return {'scope': 'Independent point-source Lambert analytic reference; no SSPM formula used',
            'roiDefinition': 'All camera rays intersecting y=0, |x|<.5 and |z|<.5; independent of terminal/atlas/query success',
            'pixels': int(mask.sum()), 'actualMean': actual_mean.tolist(), 'analyticMean': expected_mean.tolist(),
            'meanRelativeError': (actual_mean / expected_mean - 1).tolist(),
            'relativeRMSE': (np.sqrt(np.mean(error ** 2, axis=0)) / expected_mean).tolist(),
            'terminalMissingPixels': int((mask & (pos[..., 3] <= .5)).sum()),
            'atlasInvalidPixels': int((mask & ~receiver_valid).sum()),
            'queryCoverage': composition_audit['analyticROIQueryCoverage'],
            'classKernelSampling': {'alphaLimitation': 'sspmIrradiance.a is max(causticRadius,globalRadius), not either individual class radius',
                                    'sampleSelection': 'Up to 256 geometry-valid full-world-ROI bins, RNG seed 701, independent of flux',
                                    'statistics': class_statistics},
            'pointPhotonPowerClosure': {'passed': True, 'quota': quota, 'occupiedBins': int(occupied.sum()),
                                        'folds': closures,
                                        'maxRelativeError': max(row['maxRelativeError'] for row in closures),
                                        'scope': 'Each source fold has full source power normalized by its exact quota; aggregate power/count is not used for odd fold quotas'}}


def audit_fold_flux(report, images):
    stats = report['adaptiveSspm']
    settings = report['adaptiveSettings']
    require(settings['foldCount'] == 2, 'Wrong fold count')
    for source_class in ('analytic', 'emissive'):
        require(sum(stats[f'{source_class}PhotonsFold{fold}'] for fold in (0, 1)) == stats[f'{source_class}Photons'],
                'Fold allocation does not close for ' + source_class)
    allocations = stats.get('sourceAllocations')
    require(isinstance(allocations, list), 'Exact per-source fold allocations are missing')
    source_ids = [allocation.get('source') for allocation in allocations]
    require(all(isinstance(source, int) and source != 0 for source in source_ids) and len(set(source_ids)) == len(source_ids), 'Source allocations have missing, zero or duplicate IDs')
    for allocation in allocations:
        require(all(isinstance(allocation.get(f'fold{fold}'), int) and allocation[f'fold{fold}'] >= 1 for fold in (0, 1)),
                'Active source lacks a nonempty independent fold')
    require(sum(row['fold0'] + row['fold1'] for row in allocations) == stats['allocatedPhotons'], 'Per-source allocation does not close')
    for source_class, sign in (('analytic', -1), ('emissive', 1)):
        for fold in (0, 1):
            require(sum(row[f'fold{fold}'] for row in allocations if row['source'] * sign > 0) == stats[f'{source_class}PhotonsFold{fold}'], 'Per-source class/fold quota does not close')
    require(stats['launchedPhotons'] == stats['allocatedPhotons'], 'Cross-fit padding changed launch count')
    errors = {}
    counts = 0
    for kind in ('Caustic', 'Global'):
        first, second = [images[f'sspm{kind}FluxFold{fold}'] for fold in (0, 1)]
        aggregate = images[f'sspm{kind}Flux']
        require((first >= 0).all() and (second >= 0).all() and (aggregate >= 0).all(), 'Negative fold/aggregate power or count')
        expected = .5 * (first[..., :3] + second[..., :3])
        error = abs(aggregate[..., :3] - expected)
        require(np.all(error <= 3e-5 + 1e-4 * abs(expected)), 'Cross-fit aggregate power differs from mean fold powers')
        require(np.array_equal(aggregate[..., 3], first[..., 3] + second[..., 3]), 'Cross-fit aggregate counts differ from sum fold counts')
        counts += int(aggregate[..., 3].sum())
        errors[kind.lower()] = float(error.max())
    require(counts == stats['screenDeposits'], 'Fold deposit counts do not close against exact event counter')
    return {'passed': True, 'sourceAllocations': allocations, 'aggregateMaxAbsoluteError': errors,
            'screenDeposits': counts, 'scope': 'Per-source quotas, fold texture/aggregate closure; not a proof of RNG independence'}


def settings_from_report(report):
    settings = report['adaptiveSettings']
    return {'min_radius': settings['minRadius'], 'max_radius': settings['maxRadius'],
            'target_caustic': settings['targetPhotons'], 'target_global': settings['targetPhotons'],
            'normal_threshold': settings['normalThreshold'], 'plane_tolerance': settings['planeTolerance']}


def estimate_terminal_query(report, images, x, y, center):
    """Re-enumerate complete terminal-centered supports, independent of rings."""
    settings = settings_from_report(report)
    maximum = min(int(settings['max_radius']), 7)
    first = min(int(settings['min_radius']), maximum)
    h, w = images['gPosW'].shape[:2]
    cx, cy = (int(value) for value in center)
    x0, x1, y0, y1 = max(0, cx - maximum), min(w, cx + maximum + 1), max(0, cy - maximum), min(h, cy + maximum + 1)
    p = images['sspmReceiverPosition'][y0:y1, x0:x1]
    n = images['sspmReceiverNormalArea'][y0:y1, x0:x1]
    ids = images['sspmReceiverSurface'][y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    radius_map = np.maximum(abs(xx - cx), abs(yy - cy))
    normal = images['sspmTerminalNormal'][y, x, :3]
    terminal = images['gPosW'][y, x, :3]
    accepted = (p[..., 3] > .5) & (n[..., 3] > 0)
    accepted &= np.all(ids == images['sspmTerminalSurface'][y, x], axis=-1)
    accepted &= np.sum(n[..., :3] * normal, axis=-1) >= settings['normal_threshold']
    accepted &= abs(np.sum(n[..., :3] * (terminal - p[..., :3]), axis=-1)) <= np.maximum(1e-6, settings['plane_tolerance'] * np.sqrt(np.maximum(0, n[..., 3])))
    if not accepted.any():
        return None
    values, selected = [], []
    for kind in ('Caustic', 'Global'):
        folds = [images[f'sspm{kind}FluxFold{fold}'][y0:y1, x0:x1] for fold in (0, 1)]
        for pilot_fold in (0, 1):
            for radius in range(first, maximum + 1):
                mask = accepted & (radius_map <= radius)
                area = float(n[..., 3][mask].sum())
                if area <= 0:
                    continue
                count = float(folds[pilot_fold][..., 3][mask].sum())
                target = .5 * settings['target_global']
                if not crossfit_enabled(report):
                    count += float(folds[1 - pilot_fold][..., 3][mask].sum())
                    target *= 2
                if count >= target or radius == maximum:
                    values.append(folds[1 - pilot_fold][..., :3][mask].sum(axis=0) / area)
                    selected.append(radius)
                    break
    require(len(values) == 4, 'Terminal raw query did not select all class/fold supports')
    diagnostic_area = float(n[..., 3][accepted & (radius_map <= max(selected))].sum())
    return .5 * np.sum(values, axis=0), diagnostic_area, min(selected), max(selected)


def clipped_triangle_area(triangle, matrix, width, height, center, radius):
    """Clip a world triangle with homogeneous half-planes, then measure in 3D.

    This uses double precision polygon clipping of paired world/clip vertices;
    it neither trusts the captured area nor copies the shader's fixed arrays.
    """
    cx, cy = (int(value) for value in center)
    lo = np.maximum([cx - radius, cy - radius], [0, 0])
    hi = np.minimum([cx + radius + 1, cy + radius + 1], [width, height])
    left, right = lo[0] / width * 2 - 1, hi[0] / width * 2 - 1
    bottom, top = 1 - hi[1] / height * 2, 1 - lo[1] / height * 2
    vertices = np.asarray(triangle, dtype=np.float64)
    clip = np.c_[vertices, np.ones(3)] @ np.asarray(matrix, dtype=np.float64).T
    polygon = [(world, projected) for world, projected in zip(vertices, clip)]
    planes = [(np.array(coefficients, dtype=float), offset) for coefficients, offset in (
        ((1, 0, 0, -left), 0), ((-1, 0, 0, right), 0),
        ((0, 1, 0, -bottom), 0), ((0, -1, 0, top), 0),
        ((0, 0, 1, 0), 0), ((0, 0, -1, 1), 0), ((0, 0, 0, 1), -1e-6))]
    for coefficients, offset in planes:
        if len(polygon) < 3:
            return 0.
        clipped = []
        previous = polygon[-1]
        previous_distance = float(previous[1] @ coefficients + offset)
        for current in polygon:
            distance = float(current[1] @ coefficients + offset)
            if (previous_distance >= 0) != (distance >= 0):
                t = previous_distance / (previous_distance - distance)
                clipped.append((previous[0] + t * (current[0] - previous[0]),
                                previous[1] + t * (current[1] - previous[1])))
            if distance >= 0:
                clipped.append(current)
            previous, previous_distance = current, distance
        polygon = clipped
    if len(polygon) < 3:
        return 0.
    origin = polygon[0][0]
    return float(sum(.5 * np.linalg.norm(np.cross(polygon[index][0] - origin, polygon[index + 1][0] - origin))
                     for index in range(1, len(polygon) - 1)))


def gamma(operations):
    epsilon = 2 ** -23
    return operations * epsilon / (1 - operations * epsilon)


def audit_query_coordinates(report, images, chunk_pixels=65536):
    """Validate an explicit discrete input boundary before recomputing queries.

    D3D permits fused operations as accurate as the worst unfused expansion;
    those steps can have 1-ULP error. Use epsilon=2^-23 conservatively, dot4
    error gamma(8)*sum(abs(M_ij*p_j)), propagate numerator/denominator errors,
    add gamma(4) for reciprocal/multiply division, and gamma(2) at UV and texel
    stages. This is restricted to finite normal FP32 scene data; an ill-
    conditioned denominator is rejected, never assigned unlimited tolerance.
    https://learn.microsoft.com/en-us/windows/win32/direct3d11/floating-point-rules
    """
    require(report['composition'].get('queryCoordinatesVersion') == 1, 'Unknown explicit query-coordinate contract')
    require('sspmV6QueryCoordinates' in images, 'Missing explicit GPU query coordinates')
    coordinates = images['sspmV6QueryCoordinates']
    h, w = coordinates.shape[:2]
    require(coordinates.shape[-1] == 4, 'Query coordinate capture must be RGBA32Float')
    valid = coordinates[..., 3] == 1
    require(np.isin(coordinates[..., 3], [0, 1]).all(), 'Invalid query projection flag')
    require(np.count_nonzero(coordinates[~valid]) == 0, 'Invalid projection contains stale coordinates or weight')
    require((coordinates[..., 2] >= 0).all(), 'Negative bilinear support weight')
    terminal = (images['gPosW'][..., 3] > .5) & (images['sspmTerminalNormal'][..., 3] > .5)
    require(not (valid & ~terminal).any(), 'Query coordinates claim a nonexistent terminal')
    matrix = np.array(report['camera']['viewProjectionIndexedRows'], dtype=np.float64)
    require(matrix.shape == (4, 4) and np.isfinite(matrix).all(), 'Invalid projection matrix')
    position = images['gPosW'].reshape(-1, 4)
    actual = coordinates.reshape(-1, 4)
    primary = images['gPathInfo'].reshape(-1, 4)[:, 0] == 1
    terminal_flat = terminal.ravel()
    maximum_error, maximum_bound = np.zeros(2), np.zeros(2)
    maximum_ratio, primary_pixels, ambiguous_frustum = 0., 0, 0
    dimensions = np.array([w, h], dtype=np.float64)
    for begin in range(0, h * w, chunk_pixels):
        end = min(h * w, begin + chunk_pixels)
        candidate = terminal_flat[begin:end]
        if not candidate.any():
            continue
        homogeneous = np.c_[position[begin:end, :3], np.ones(end - begin)]
        clip = homogeneous @ matrix.T
        clip_bound = gamma(8) * (abs(homogeneous) @ abs(matrix).T)
        positive = clip[:, 3] > clip_bound[:, 3]
        denominator = np.where(positive, clip[:, 3], 1.)
        minimum_denominator = np.where(positive, clip[:, 3] - clip_bound[:, 3], 1.)
        ndc = clip[:, :3] / denominator[:, None]
        ndc_bound = (clip_bound[:, :3] + abs(ndc) * clip_bound[:, 3, None]) / minimum_denominator[:, None]
        ndc_bound += gamma(4) * (abs(ndc) + ndc_bound)
        uv = ndc[:, :2] * [.5, -.5] + .5
        uv_bound = .5 * ndc_bound[:, :2] + gamma(2) * (.5 * abs(ndc[:, :2]) + .5 + .5 * ndc_bound[:, :2])
        reference = uv * dimensions - .5
        pixel_bound = dimensions * uv_bound + gamma(2) * (abs(uv * dimensions) + dimensions * uv_bound + .5)
        inside_margin = (positive & (uv > uv_bound).all(axis=1) & (uv < 1 - uv_bound).all(axis=1) &
                         (ndc[:, 2] > ndc_bound[:, 2]) & (ndc[:, 2] < 1 - ndc_bound[:, 2]))
        claimed = actual[begin:end, 3] == 1
        require(not (candidate & inside_margin & ~claimed).any(), 'GPU rejected a terminal strictly inside the independent projection bounds')
        require(not (claimed & ~positive).any(), 'GPU coordinate has an ill-conditioned projection denominator')
        require(not (claimed & ((uv < -uv_bound).any(axis=1) | (uv > 1 + uv_bound).any(axis=1) |
                    (ndc[:, 2] < -ndc_bound[:, 2]) | (ndc[:, 2] > 1 + ndc_bound[:, 2]))).any(),
                'GPU accepted coordinates outside the independently bounded frustum')
        ambiguous_frustum += int((candidate & claimed & ~inside_margin).sum())
        direct = claimed & primary[begin:end]
        indices = np.arange(begin, end)
        original = np.c_[indices % w, indices // w]
        require(np.array_equal(actual[begin:end, :2][direct], original[direct]), 'Primary query coordinate is not its exact original pixel')
        primary_pixels += int(direct.sum())
        optical = claimed & ~direct
        error = abs(actual[begin:end, :2] - reference)
        require(np.all(error[optical] <= pixel_bound[optical]), 'Optical terminal projection exceeds the independent FP operation bound')
        if optical.any():
            maximum_error = np.maximum(maximum_error, error[optical].max(axis=0))
            maximum_bound = np.maximum(maximum_bound, pixel_bound[optical].max(axis=0))
            maximum_ratio = max(maximum_ratio, float((error[optical] / np.maximum(pixel_bound[optical], 1e-300)).max()))
    return coordinates[..., :2].astype(np.float32), valid, coordinates[..., 2], {
        'passed': True, 'version': 1, 'source': 'sspmV6QueryCoordinates', 'chunkPixels': chunk_pixels,
        'exactPrimaryPixels': primary_pixels, 'frustumBoundaryAmbiguousPixels': ambiguous_frustum,
        'maximumOpticalCoordinateErrorPixelsXY': maximum_error.tolist(),
        'maximumOpticalCoordinateBoundPixelsXY': maximum_bound.tolist(), 'maximumErrorToBoundRatio': maximum_ratio,
        'bound': {'epsilon': 2 ** -23, 'dot': 'gamma8 * sum(abs(M_ij*p_j))',
                  'division': 'propagated numerator/denominator errors plus gamma4 relative rounding',
                  'uvAndTexel': 'two gamma2 propagation stages', 'weight': 'gamma16 * sum(abs(accepted bilinear tap weights))'},
        'precisionSource': 'https://learn.microsoft.com/en-us/windows/win32/direct3d11/floating-point-rules',
        'scope': 'Validates the captured discrete query input against bounded FP32 projection; never changes the estimator threshold or RGB tolerance'}


def audit_v6_coverage(report, images, texel, valid, irradiance, weights, weighted_area, minimum_weight):
    required = ('sspmV6TerminalTriangle0', 'sspmV6TerminalTriangle1', 'sspmV6TerminalTriangle2',
                'sspmV6TerminalPrimitive', 'sspmV6AuxInfo', 'sspmV6AuxCausticFlux',
                'sspmV6AuxGlobalFlux', 'sspmV6QueryInfo')
    require(all(name in images for name in required), 'Missing v6 coverage audit captures')
    h, w = valid.shape
    enabled = report['adaptiveSettings'].get('coverageEnabled')
    require(isinstance(enabled, bool), 'Missing explicit coverage-enabled contract')
    supported = weights > minimum_weight
    diagnostic = np.zeros((h, w, 4))
    diagnostic[supported, 0] = 1
    diagnostic[supported, 1] = weighted_area[supported] / weights[supported]
    aux_info = images['sspmV6AuxInfo']
    active = aux_info[..., 3] > .5
    require((images['sspmV6AuxCausticFlux'] >= 0).all() and (images['sspmV6AuxGlobalFlux'] >= 0).all(), 'Invalid auxiliary power/count')
    require(np.count_nonzero(aux_info[~active]) == 0, 'Inactive auxiliary patch has stale metadata')
    require(np.count_nonzero(images['sspmV6AuxCausticFlux'][~active]) == 0 and np.count_nonzero(images['sspmV6AuxGlobalFlux'][~active]) == 0, 'Inactive auxiliary patch has stale flux')
    require(len(np.unique(aux_info[active, 1])) == int(active.sum()), 'Auxiliary patch indices alias different terminal pixels')
    expected_active = np.zeros_like(active)
    maximum_area_error = 0.
    matrix = report['camera']['viewProjectionIndexedRows']
    maximum = min(int(report['adaptiveSettings']['maxRadius']), 7)
    if enabled:
        for flat in np.flatnonzero(valid & ~supported):
            y, x = divmod(int(flat), w)
            center = np.floor(texel[y, x] + np.float32(.5)).astype(np.int64)
            query = estimate_terminal_query(report, images, x, y, center)
            if query is not None:
                value, area, minimum_selected, maximum_selected = query
                irradiance[y, x] = value
                diagnostic[y, x] = [2, area, minimum_selected, maximum_selected]
                supported[y, x] = True
                continue
            triangles = [images[f'sspmV6TerminalTriangle{index}'][y, x] for index in range(3)]
            require(all(vertex[3] > .5 for vertex in triangles), 'Unsupported terminal lacks its actual triangle geometry')
            area = clipped_triangle_area([vertex[:3] for vertex in triangles], matrix, w, h, center, maximum)
            if area <= 1e-12:
                continue
            expected_active[y, x] = True
            require(active[y, x], f'Missing sparse auxiliary receiver at ({x},{y})')
            area_error = abs(float(aux_info[y, x, 0]) - area)
            maximum_area_error = max(maximum_area_error, area_error)
            require(area_error <= 5e-9 + 2e-4 * area, f'Independent clipped-triangle area mismatch at ({x},{y})')
            require(aux_info[y, x, 2] == maximum, 'Auxiliary support radius changed')
            irradiance[y, x] = (images['sspmV6AuxCausticFlux'][y, x, :3] + images['sspmV6AuxGlobalFlux'][y, x, :3]) / area
            diagnostic[y, x] = [3, area, maximum, maximum]
            supported[y, x] = True
    require(np.array_equal(active, expected_active), 'Sparse receiver allocation differs from independently classified geometry misses')
    actual_diagnostic = images['sspmV6QueryInfo']
    require(np.array_equal(actual_diagnostic[..., (0, 2, 3)], diagnostic[..., (0, 2, 3)]), 'Query mode or selected radii differ from independent oracle')
    require(np.all(abs(actual_diagnostic[..., 1] - diagnostic[..., 1]) <= 5e-9 + 2e-4 * abs(diagnostic[..., 1])), 'Query support area differs from independent oracle')
    stats = report['adaptiveSspm'].get('auxiliaryReceiver')
    require(isinstance(stats, dict), 'Missing auxiliary receiver counter readback')
    require(stats['patchOverflow'] == stats['nodeOverflow'] == 0, 'Sparse receiver capacity overflow')
    require(stats['activePatches'] == int(active.sum()), 'Auxiliary patch count does not close')
    deposits = int(images['sspmV6AuxCausticFlux'][..., 3].sum() + images['sspmV6AuxGlobalFlux'][..., 3].sum())
    require(stats['auxDeposits'] == deposits, 'Auxiliary flux count does not close against exact deposit counter')
    return irradiance, supported, {'passed': True, 'enabled': enabled,
        'queryModePixels': {str(mode): int((diagnostic[..., 0] == mode).sum()) for mode in range(4)},
        'activeAuxiliaryPatches': int(active.sum()), 'auxiliaryDeposits': deposits,
        'maxIndependentTriangleAreaAbsoluteError': maximum_area_error,
        'independentAreaTolerance': '5e-9 + 2e-4 * reference area',
        'scope': 'Independent complete-support terminal query and world-triangle clipping; raw auxiliary photon-event membership is not reconstructed from all photon paths'}


def coverage_self_test():
    matrix = np.eye(4)
    large = np.array([[-3, -3, .5], [3, -3, .5], [0, 3, .5]])
    full = clipped_triangle_area(large, matrix, 10, 10, [5, 5], 9)
    pixel = clipped_triangle_area(large, matrix, 10, 10, [5, 5], 0)
    require(abs(full - 4) < 1e-12 and abs(pixel - .04) < 1e-12, 'World polygon clipping changed a known rectangular footprint')
    partial = np.array([[0, 0, .5], [.2, 0, .5], [0, .2, .5]])
    partial_area = clipped_triangle_area(partial, matrix, 10, 10, [5, 4], 0)
    require(abs(partial_area - .02) < 1e-12, 'Partial-triangle coverage was treated as a full pixel')
    behind_near = large.copy()
    behind_near[:, 2] = -.1
    require(clipped_triangle_area(behind_near, matrix, 10, 10, [5, 5], 9) == 0, 'Near clip plane admitted a hidden triangle')
    position = np.array([[[0, 0, 0, 1], [.1, 0, 0, 1]]], dtype=float)
    area = np.array([[[0, 1, 0, 1], [0, 1, 0, 1]]], dtype=float)
    surface = np.zeros((1, 2, 2), dtype=np.uint32)
    empty = np.zeros((1, 2, 4))
    sparse = empty.copy()
    sparse[0, 0] = [2, 0, 0, 1]
    report = {'adaptiveSettings': {'estimatorVersion': 2, 'bandwidthSelection': 'two-fold-crossfit',
              'minRadius': 1, 'maxRadius': 1, 'targetPhotons': 2, 'normalThreshold': .9, 'planeTolerance': .25}}
    images = {'gPosW': position, 'sspmTerminalNormal': area, 'sspmTerminalSurface': surface,
              'sspmReceiverPosition': position, 'sspmReceiverNormalArea': area, 'sspmReceiverSurface': surface,
              'sspmCausticFluxFold0': empty, 'sspmCausticFluxFold1': empty,
              'sspmGlobalFluxFold0': sparse, 'sspmGlobalFluxFold1': sparse}
    value, support, _, _ = estimate_terminal_query(report, images, 0, 0, [0, 0])
    require(np.array_equal(value, [1, 0, 0]) and support == 2, 'Terminal query dropped zero-photon area or applied an extra fold mean')
    surface[0, 1] = [1, 0]
    value, support, _, _ = estimate_terminal_query(report, images, 0, 0, [0, 0])
    require(np.array_equal(value, [2, 0, 0]) and support == 1, 'Terminal query crossed an instance boundary')
    synthetic_modes = synthetic_coverage_composition_test()
    return {'passed': True, 'fullWorldRectangleArea': full, 'onePixelWorldArea': pixel,
            'partialTriangleWorldArea': partial_area, 'nearClipReject': True,
            'rawQueryZeroPhotonArea': True, 'rawQuerySurfaceIsolation': True,
            'syntheticCompositionModes': synthetic_modes,
            'scope': 'Independent CPU geometry and algebra sanity only; real GPU coverage captures remain necessary'}


def synthetic_coverage_composition_test():
    """Exercise all query paths and reject a forged auxiliary world area."""
    checked = []
    for mode in (1, 2, 3):
        empty = np.zeros((1, 3, 4))
        ids = np.zeros((1, 3, 2), dtype=np.uint32)
        images = {name: empty.copy() for name in (
            'gPosW', 'gThp', 'gEmissive', 'gDiffuseRadianceHitDist', 'gPathInfo',
            'sspmTerminalNormal', 'sspmReceiverPosition', 'sspmReceiverNormalArea', 'sspmIrradiance',
            'sspmCausticFluxFold0', 'sspmCausticFluxFold1', 'sspmGlobalFluxFold0', 'sspmGlobalFluxFold1',
            'sspmV6TerminalTriangle0', 'sspmV6TerminalTriangle1', 'sspmV6TerminalTriangle2',
            'sspmV6AuxInfo', 'sspmV6AuxCausticFlux', 'sspmV6AuxGlobalFlux', 'sspmV6QueryInfo',
            'sspmV6QueryCoordinates', 'finalOutput')}
        images.update(sspmTerminalSurface=ids.copy(), sspmReceiverSurface=ids.copy(),
                      sspmV6TerminalPrimitive=np.zeros((1, 3, 1), dtype=np.uint32))
        images['gPosW'][0, 1] = [0, 0, .5, 1]
        images['gThp'][0, 1] = [1, 1, 1, 1]
        images['gPathInfo'][0, 1, 0] = 1
        images['gDiffuseRadianceHitDist'][0, 1] = [.5, .5, .5, 1]
        images['sspmTerminalNormal'][0, 1] = [0, 0, 1, 1]
        images['sspmV6QueryCoordinates'][0, 1] = [1, 0, 1 if mode == 1 else 0, 1]
        images['finalOutput'][..., 3] = 1
        images['finalOutput'][0, 1, :3] = np.array([1, 1.5, 2]) / np.pi
        if mode in (1, 2):
            receiver_x = 1 if mode == 1 else 0
            images['sspmReceiverPosition'][0, receiver_x] = [(receiver_x - 1) * 2 / 3, 0, .5, 1]
            images['sspmReceiverNormalArea'][0, receiver_x] = [0, 0, 1, 1]
            images['sspmIrradiance'][0, receiver_x] = [2, 3, 4, 1]
            for fold in (0, 1):
                images[f'sspmGlobalFluxFold{fold}'][0, receiver_x] = [2, 3, 4, 1]
            images['sspmV6QueryInfo'][0, 1] = [mode, 1, 0 if mode == 1 else 1, 0 if mode == 1 else 1]
        else:
            for index, vertex in enumerate(([-3, -3, .5], [3, -3, .5], [0, 3, .5])):
                images[f'sspmV6TerminalTriangle{index}'][0, 1] = [*vertex, 1]
            images['sspmV6AuxInfo'][0, 1] = [4, 1, 1, 1]
            images['sspmV6AuxGlobalFlux'][0, 1] = [8, 12, 16, 4]
            images['sspmV6QueryInfo'][0, 1] = [3, 4, 1, 1]
        report = {'camera': {'viewProjectionIndexedRows': np.eye(4).tolist()},
                  'composition': {'queryStabilityVersion': 2, 'primaryPixelQuery': True,
                      'queryCoordinatesVersion': 1, 'minimumQueryWeight': query_minimum_weight(3, 1, 2)},
                  'adaptiveSettings': {'estimatorVersion': 2, 'bandwidthSelection': 'two-fold-crossfit',
                      'minRadius': 1, 'maxRadius': 1, 'targetPhotons': 2, 'normalThreshold': .9,
                      'planeTolerance': .25, 'coverageEnabled': True},
                  'adaptiveSspm': {'auxiliaryReceiver': {'activePatches': int(mode == 3), 'nodes': 3 if mode == 3 else 0,
                      'patchOverflow': 0, 'nodeOverflow': 0, 'auxDeposits': 4 if mode == 3 else 0, 'invalidPatches': 0}}}
        result = audit_composition(report, images)
        require(result['passed'] and result['queryPixels'] == 1 and result['queryMissTerminalPixels'] == 0,
                'Synthetic composition lost a geometry-supported terminal')
        require(result['queryCoordinateInputAudit']['passed'], 'Synthetic query input boundary was not audited')
        checked.append(mode)
        if mode == 3:
            images['sspmV6AuxInfo'][0, 1, 0] = 5
            rejected = False
            try:
                audit_composition(report, images)
            except AssertionError:
                rejected = True
            require(rejected, 'Forged auxiliary area passed the independent world-geometry oracle')
            images['sspmV6AuxInfo'][0, 1, 0] = 4
            images['sspmV6QueryCoordinates'][0, 1, 0] = 1.01
            rejected = False
            try:
                audit_composition(report, images)
            except AssertionError:
                rejected = True
            require(rejected, 'Forged primary query coordinates passed the exact pixel input boundary')
    return {'passed': True, 'modes': checked, 'explicitQueryCoordinatesAudited': True,
            'forgedAreaRejected': True, 'forgedPrimaryCoordinateRejected': True}


def audit_composition(report, images):
    """Vectorized geometry-checked bilinear query and explicit T/rho/Le audit."""
    # Projection chooses discrete taps, so preserve the shader's float32
    # precision. A float64 texel infinitesimally below an integer may invent a
    # neighboring tap, whose tiny weight becomes full strength after geometry
    # rejection and renormalization. RGB reductions remain float64 references.
    matrix = np.array(report['camera']['viewProjectionIndexedRows'], dtype=np.float32)
    require(matrix.shape == (4, 4), 'Missing unambiguous world-to-clip matrix')
    position = images['gPosW']
    terminal_normal = images['sspmTerminalNormal']
    receiver = images['sspmReceiverPosition']
    normal_area = images['sspmReceiverNormalArea']
    surface = images['sspmReceiverSurface']
    terminal_surface = images['sspmTerminalSurface']
    height, width = position.shape[:2]
    composition = report['composition']
    version = composition.get('queryStabilityVersion', 1)
    minimum_weight = query_minimum_weight(width, height, version)
    if version == 2:
        require(composition.get('primaryPixelQuery') is True, 'Version 2 must preserve exact primary pixel queries')
        require(composition.get('minimumQueryWeight') == minimum_weight, 'Reported query threshold differs from the float32 contract')
    coordinate_audit, captured_weight = None, None
    clip, uv = None, None
    if estimator_version(report) == 2 and 'queryCoordinatesVersion' in composition:
        texel, valid, captured_weight, coordinate_audit = audit_query_coordinates(report, images)
    else:
        homogeneous = np.concatenate((position[..., :3], np.ones((height, width, 1))), axis=-1).astype(np.float32)
        clip = homogeneous @ matrix.T
        safe_w = np.where(abs(clip[..., 3]) > np.float32(1e-30), clip[..., 3], np.float32(1.))
        ndc = clip[..., :3] / safe_w[..., None]
        uv = ndc[..., :2] * np.array([.5, -.5], dtype=np.float32) + np.float32(.5)
        valid = (position[..., 3] > .5) & (terminal_normal[..., 3] > .5) & (clip[..., 3] > 0)
        valid &= (uv >= 0).all(axis=-1) & (uv < 1).all(axis=-1) & (ndc[..., 2] >= 0) & (ndc[..., 2] <= 1)
        texel = uv * np.array([width, height], dtype=np.float32) - np.float32(.5)
        if version == 2:
            texel = stabilize_primary_texel(texel, images['gPathInfo'])
    base = np.floor(texel).astype(np.int64)
    fraction = texel - np.floor(texel)
    if coordinate_audit is not None:
        fraction = fraction.astype(np.float64)
    irradiance = np.zeros((height, width, 3))
    weights = np.zeros((height, width))
    weighted_area = np.zeros((height, width))
    settings = report['adaptiveSettings']
    for dy in range(2):
        for dx in range(2):
            x, y = base[..., 0] + dx, base[..., 1] + dy
            accepted = valid & (x >= 0) & (x < width) & (y >= 0) & (y < height)
            sx, sy = np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)
            candidate_p, candidate_n = receiver[sy, sx], normal_area[sy, sx]
            displacement = position[..., :3] - candidate_p[..., :3]
            accepted &= (candidate_p[..., 3] > .5) & (candidate_n[..., 3] > 0)
            accepted &= (surface[sy, sx] == terminal_surface).all(axis=-1)
            accepted &= np.sum(terminal_normal[..., :3] * candidate_n[..., :3], axis=-1) >= settings['normalThreshold']
            accepted &= abs(np.sum(candidate_n[..., :3] * displacement, axis=-1)) <= np.maximum(1e-6, settings['planeTolerance'] * np.sqrt(np.maximum(0, candidate_n[..., 3])))
            weight = (fraction[..., 0] if dx else 1 - fraction[..., 0]) * (fraction[..., 1] if dy else 1 - fraction[..., 1])
            weight = np.where(accepted, weight, 0)
            irradiance += images['sspmIrradiance'][sy, sx, :3] * weight[..., None]
            weights += weight
            weighted_area += candidate_n[..., 3] * weight
    if captured_weight is not None:
        weight_error = abs(captured_weight - weights)
        weight_bound = gamma(16) * weights
        require(np.all(weight_error <= weight_bound), 'Captured bilinear weight exceeds independent tap-arithmetic rounding bound')
        require(np.all(captured_weight <= 1 + gamma(16)), 'Bilinear geometry weight exceeds unit support')
        coordinate_audit['weightAudit'] = {'passed': True, 'maxAbsoluteError': float(weight_error.max()),
            'maxRoundingBound': float(weight_bound.max()),
            'minimumWeightBoundaryPixels': int((valid & (abs(captured_weight - minimum_weight) <= weight_bound)).sum()),
            'cpuVsGpuMinimumWeightBranchDifferences': int(((captured_weight > minimum_weight) != (weights > minimum_weight)).sum()),
            'branchInput': 'Independently bounded captured GPU total weight; the original strict >minimumQueryWeight threshold is unchanged'}
        weights = captured_weight
    irradiance = normalize_query_irradiance(irradiance, weights, minimum_weight)
    supported = weights > minimum_weight
    coverage_audit = None
    if estimator_version(report) == 2:
        irradiance, supported, coverage_audit = audit_v6_coverage(report, images, texel, valid, irradiance,
                                                               weights, weighted_area, minimum_weight)
    reflected = images['gThp'][..., :3] * images['gDiffuseRadianceHitDist'][..., :3] * irradiance / np.pi
    expected = images['gEmissive'][..., :3] + np.where((position[..., 3] > .5)[..., None], reflected, 0)
    actual = images['finalOutput'][..., :3]
    error = abs(actual - expected)
    if not np.all(error <= 3e-5 + abs(expected) * 2e-4):
        y, x, channel = np.unravel_index(np.argmax(error), error.shape)
        diagnostic_clip = clip[y, x] if clip is not None else matrix @ np.r_[position[y, x, :3], np.float32(1)].astype(np.float32)
        diagnostic_uv = uv[y, x] if uv is not None else diagnostic_clip[:2] / diagnostic_clip[3] * np.array([.5, -.5]) + .5
        diagnostic = {'pixel': [int(x), int(y)], 'channel': int(channel),
                      'actual': actual[y, x].tolist(), 'expected': expected[y, x].tolist(),
                      'position': position[y, x].tolist(), 'normal': terminal_normal[y, x].tolist(),
                      'surface': terminal_surface[y, x].tolist(), 'clip': diagnostic_clip.tolist(),
                      'uv': diagnostic_uv.tolist(), 'texel': texel[y, x].tolist(),
                      'base': base[y, x].tolist(), 'fraction': fraction[y, x].tolist(),
                      'queryIrradiance': irradiance[y, x].tolist(), 'queryWeight': float(weights[y, x]),
                      'throughput': images['gThp'][y, x].tolist(),
                      'albedo': images['gDiffuseRadianceHitDist'][y, x].tolist(),
                      'emission': images['gEmissive'][y, x].tolist(), 'taps': []}
        for dy in range(2):
            for dx in range(2):
                qx, qy = base[y, x] + [dx, dy]
                if 0 <= qx < width and 0 <= qy < height:
                    diagnostic['taps'].append({'pixel': [int(qx), int(qy)],
                                               'position': receiver[qy, qx].tolist(),
                                               'normalArea': normal_area[qy, qx].tolist(),
                                               'surface': surface[qy, qx].tolist(),
                                               'irradiance': images['sspmIrradiance'][qy, qx].tolist()})
        raise AssertionError('Independent final composition mismatch: ' + str(float(error.max())) + '; ' + json.dumps(diagnostic))
    result = {'passed': True, 'pixels': height * width, 'maxAbsoluteError': float(error.max()),
            'queryStabilityVersion': version, 'minimumQueryWeight': minimum_weight,
            'queryPixels': int(supported.sum()), 'queryMissTerminalPixels': int(((position[..., 3] > .5) & ~supported).sum()),
            'rejectedTinyWeightPixels': int(((weights > 0) & (weights <= minimum_weight)).sum()),
            'nonunitThroughputQueryPixels': int((supported & (np.max(abs(images['gThp'][..., :3] - 1), axis=-1) > 1e-3)).sum()),
            'emissiveWithoutTerminalPixels': int(((position[..., 3] <= .5) & np.any(images['gEmissive'][..., :3] > 0, axis=-1)).sum())}
    if str(report.get('scene', '')).endswith('AdaptiveLambertPlane.pyscene'):
        roi, world = analytic_world_roi(report, width, height)
        successful = roi & supported
        expected_analytic = np.array([.6, .4, .2]) * np.array([16., 12., 8.]) * 2 / (np.pi * (world[..., 0] ** 2 + world[..., 2] ** 2 + 4)[..., None] ** 1.5)
        successful_mean = actual[successful].mean(axis=0) if successful.any() else None
        successful_reference = expected_analytic[successful].mean(axis=0) if successful.any() else None
        result['analyticROIQueryCoverage'] = {'allROIPixels': int(roi.sum()), 'successfulQueryPixels': int(successful.sum()),
                                              'missingQueryPixels': int((roi & ~successful).sum()),
                                              'fraction': float(successful.sum() / roi.sum()),
                                              'conditionalSuccessfulMean': successful_mean.tolist() if successful_mean is not None else None,
                                              'conditionalRelativeMeanError': (successful_mean / successful_reference - 1).tolist() if successful_mean is not None else None,
                                              'scope': 'Conditional values are diagnostics only; full ROI is the primary metric'}
    if coverage_audit is not None:
        result['receiverCoverage'] = coverage_audit
    if coordinate_audit is not None:
        result['queryCoordinateInputAudit'] = coordinate_audit
    return result


def compare_reports(first, second):
    first_report, a = read_captures(first)
    second_report, b = read_captures(second)
    require(first_report['scene'] == second_report['scene'], 'Different comparison scenes')
    result = {'first': str(first), 'second': str(second), 'textures': {}}
    for key in ('gPosW', 'gThp', 'gDiffuseRadianceHitDist', 'gPhotonRadiance', 'finalOutput'):
        if key not in a or key not in b:
            continue
        require(a[key].shape == b[key].shape, 'Different comparison dimensions: ' + key)
        difference = a[key] - b[key]
        scale = max(float(np.sqrt(np.mean(a[key] ** 2))), 1e-20)
        result['textures'][key] = {'bitIdentical': bool(np.array_equal(a[key], b[key])),
                                  'maxAbsoluteError': float(abs(difference).max()),
                                  'relativeRMSE': float(np.sqrt(np.mean(difference ** 2)) / scale),
                                  'firstMean': a[key][..., :3].mean(axis=(0, 1)).tolist(),
                                  'secondMean': b[key][..., :3].mean(axis=(0, 1)).tolist()}
    return result


def audit_capture(report_path, settings=None, samples=512, analytic=False):
    report, images = read_captures(report_path)
    require(report.get('success') is True, 'Application did not finish')
    require(report.get('renderer') in ('sspm-adaptive', 'sspm-v6'), 'Not an independent adaptive renderer')
    require(report.get('denoise') is False, 'NRD must be disabled')
    require(report.get('nrdHistoryResets', 0) == 0, 'NRD graph was initialized/executed')
    require(not (report.get('nrdProperties') or {}).get('enabled', False), 'NRD enabled properties')
    composition = report.get('composition', {})
    require(all(composition.get(key) == value for key, value in {'mode': 'surface-irradiance', 'fluxSource': 'sspmIrradiance', 'nrdExecuted': False}.items()), 'Unexpected composition contract')
    settings = settings or settings_from_report(report)
    required = ('sspmReceiverPosition', 'sspmReceiverNormalArea', 'sspmReceiverSurface',
                'sspmCausticFlux', 'sspmGlobalFlux', 'sspmIrradiance', 'finalOutput')
    if estimator_version(report) == 2:
        require(report.get('adaptiveSettings', {}).get('bandwidthSelection') in ('two-fold-crossfit', 'same-sample'), 'Unknown bandwidth selector contract')
        require(report['adaptiveSettings'].get('foldCount') == 2, 'Cross-fit fold count must be two')
        require(report['adaptiveSettings'].get('foldTargetPhotons') == .5 * report['adaptiveSettings']['targetPhotons'], 'Cross-fit target is not full-budget equivalent')
        required += tuple(f'sspm{kind}FluxFold{fold}' for kind in ('Caustic', 'Global') for fold in (0, 1))
    require(all(key in images for key in required), 'Missing adaptive capture: ' + str(set(required) - set(images)))
    position = images['sspmReceiverPosition']
    normal_area = images['sspmReceiverNormalArea']
    valid = (position[..., 3] > .5) & (normal_area[..., 3] > 0)
    surface = images['sspmReceiverSurface']
    boundary = np.zeros_like(valid)
    for axis in (0, 1):
        for direction in (-1, 1):
            boundary |= valid & (~np.roll(valid, direction, axis=axis) |
                                 np.any(surface != np.roll(surface, direction, axis=axis), axis=-1))
    final = images['finalOutput']
    require((final[..., :3] >= 0).all(), 'Negative final radiance')
    require(np.array_equal(final[..., 3], np.ones_like(final[..., 3])), 'Final alpha is not one')
    require(np.count_nonzero(images['sspmIrradiance'][~valid]) == 0, 'Invalid atlas receiver has nonzero irradiance')
    candidates = np.flatnonzero(valid)
    edge_candidates = np.flatnonzero(boundary)
    rng = np.random.default_rng(101)
    edge_chosen = rng.choice(edge_candidates, min(samples // 4, len(edge_candidates)), replace=False)
    random_chosen = rng.choice(candidates, min(samples, len(candidates)), replace=False)
    chosen = np.unique(np.r_[edge_chosen, random_chosen])
    maximum_error = 0.
    for flat in chosen:
        y, x = divmod(int(flat), position.shape[1])
        expected, _ = estimate_report_pixel(report, images, x, y, settings)
        actual = images['sspmIrradiance'][y, x]
        error = abs(actual - expected)
        maximum_error = max(maximum_error, float(error.max()))
        require(np.all(error <= 3e-5 + abs(expected) * 1e-4), f'Independent kernel mismatch at ({x},{y}): {actual}, {expected}')
    result = {'passed': True, 'report': str(report_path), 'scope': 'Implementation contract, not a physical-reference certificate',
              'noNRD': True, 'validAtlasPixels': int(valid.sum()), 'kernelSamples': len(chosen),
              'kernelBoundarySamples': len(edge_chosen),
              'kernelMaxAbsoluteError': maximum_error, 'settings': settings,
              'estimatorVersion': estimator_version(report),
              'finalRadianceSum': images['finalOutput'][..., :3].sum(axis=(0, 1)).tolist()}
    if estimator_version(report) == 2:
        result['crossfitFoldClosure'] = audit_fold_flux(report, images)
    result['finalComposition'] = audit_composition(report, images)
    if analytic:
        result['analyticLambert'] = analytic_lambert(report, images, result['finalComposition'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    cpu = sub.add_parser('self-test')
    cpu.add_argument('--output', type=Path)
    audit = sub.add_parser('capture')
    audit.add_argument('report', type=Path)
    audit.add_argument('--settings-json', type=Path)
    audit.add_argument('--samples', type=int, default=512)
    audit.add_argument('--analytic-lambert', action='store_true')
    audit.add_argument('--output', type=Path, required=True)
    compare = sub.add_parser('compare')
    compare.add_argument('first', type=Path)
    compare.add_argument('second', type=Path)
    compare.add_argument('--legacy-gate', action='store_true')
    compare.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.operation == 'self-test':
        result = self_test()
    elif args.operation == 'capture':
        settings = json.loads(args.settings_json.read_text(encoding='utf-8')) if args.settings_json else None
        result = audit_capture(args.report, settings, args.samples, args.analytic_lambert)
    else:
        result = compare_reports(args.first, args.second)
        if args.legacy_gate:
            require(all(result['textures'][key]['bitIdentical'] for key in ('gPosW', 'gThp', 'gDiffuseRadianceHitDist')), 'Legacy geometry/material changed')
            require(all(result['textures'][key]['relativeRMSE'] <= 1e-5 for key in ('gPhotonRadiance', 'finalOutput')), 'Legacy image changed beyond float atomic tolerance')
            result['legacyGatePassed'] = True
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
