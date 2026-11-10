"""Evaluate current-frame diffuse photon density on frozen screen regions."""

import numpy as np


PHOTON = np.dtype([
    ('position', '<f4', 3), ('nextScreen', '<u4'), ('normal', '<f4', 3), ('nextWorld', '<u4'),
    ('power', '<f4', 3), ('kind', '<u4'), ('incoming', '<f4', 3), ('primitive', '<u4'),
    ('surface', '<u4', 2), ('padding', '<u4', 2),
])
TERMINAL = np.dtype([
    ('position', '<f4', 4), ('normal', '<f4', 4), ('throughput', '<f4', 4), ('albedo', '<f4', 4),
    ('view', '<f4', 4), ('emission', '<f4', 4), ('hit', '<u4', 4), ('key', '<u4', 4),
])
LUMA = np.array([.2126, .7152, .0722])
NORMAL_MIN = .995
WINDOW = 7
BUDGETS = (8, 32, 128)
PREVIEW_BUDGET = 32
METHODS = ('uniformBernoulli', 'importance', 'sharedResidual')


def project(points, matrix, dimensions):
    clip = points @ matrix[:, :3].T + matrix[:, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        ndc = clip[:, :3] / clip[:, 3:4]
    xy = (ndc[:, :2] * [.5, -.5] + .5) * dimensions
    valid = (clip[:, 3] > 0) & (ndc[:, 2] >= 0) & (ndc[:, 2] <= 1)
    valid &= np.all((xy >= 0) & (xy < dimensions), axis=1)
    return xy, valid


def row_square(values):
    return np.einsum('ij,ij->i', values, values)


def row_dot(values, vector):
    return np.einsum('ij,j->i', values, vector)


def unit(vectors):
    length = np.sqrt(row_square(vectors))
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('Invalid captured normal')
    return vectors / length[:, None]


def kernel(distance2, radius):
    return 3 / (np.pi * radius**2) * np.maximum(0, 1 - distance2 / radius**2)**2


def envelope(positions, normals, receiver_positions, receiver_normals, radius, plane_limit):
    lower, upper = receiver_positions.min(0), receiver_positions.max(0)
    nearest = np.maximum(np.maximum(lower - positions, positions - upper), 0)
    farthest = np.maximum(np.abs(lower - positions), np.abs(upper - positions))
    far2 = row_square(farthest)
    # Tangent distance squared is Euclidean distance squared minus plane gap squared.
    maximum = kernel(np.maximum(0, row_square(nearest) - plane_limit**2), radius)
    center = (lower + upper) / 2
    normal = receiver_normals[0]
    normal_spread = np.sqrt(row_square(receiver_normals - normal)).max()
    extent = np.max(np.abs(row_dot(receiver_positions - center, normal)))
    plane_spread = extent + normal_spread * np.sqrt(far2)
    plane_gap = np.abs(row_dot(positions - center, normal))
    alignment = row_dot(normals, normal)
    maximum[(plane_gap - plane_spread > plane_limit) | (alignment + normal_spread < NORMAL_MIN)] = 0
    shared = kernel(far2, radius)
    shared[(plane_gap + plane_spread > plane_limit) | (alignment - normal_spread < NORMAL_MIN)] = 0
    return shared, maximum


def summed(weights, flux):
    return np.einsum('i,ij->j', weights, flux)


def draw(weights, flux, probabilities, cdf, draws):
    if cdf[-1] == 0:
        return np.zeros(3)
    sample = np.searchsorted(cdf, draws * cdf[-1], side='right')
    return np.mean((weights[sample] / probabilities[sample])[:, None] * flux[sample], axis=0)


def probabilities(mass):
    total = mass.sum()
    return mass / total if total > 0 else np.zeros_like(mass)


def variance(weights, flux2, proposal, total):
    if np.any((weights > 0) & (proposal == 0)):
        raise ValueError('Positive contribution has zero sampling probability')
    second = np.divide(weights**2, proposal, out=np.zeros_like(weights), where=proposal > 0)
    return np.maximum(0, summed(second, flux2) - total**2)


def roi_photons(records, receivers, reach):
    lower, upper = receivers.min(0) - reach, receivers.max(0) + reach
    chunks = []
    for start in range(0, len(records), 262144):
        chunk = records[start:start + 262144]
        pos = chunk['position']
        chunks.append(chunk[np.all((pos >= lower) & (pos <= upper), axis=1)])
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=PHOTON)


def analyze_roi(records, region, xyxy, matrix, dimensions, radii, tile_size):
    """Enumerate a conservative candidate set, then compare the estimators on that set."""
    x0, y0, x1, y1 = xyxy
    height, width = y1 - y0, x1 - x0
    valid = region['position'][..., 3] > 0
    if not valid.any():
        raise ValueError(f'No diffuse terminals in ROI {xyxy}')
    active = region['position'][..., :3][valid].astype('f8')
    selected = roi_photons(records, active, max(radii) * 1.001)
    ppos = np.ascontiguousarray(selected['position'], dtype='f8')
    pnorm = unit(selected['normal'].astype('f8'))
    flux = selected['power'].astype('f8') * .5  # Both source folds are independently normalized.
    if not np.all(np.isfinite(flux) & (flux >= 0)):
        raise ValueError('Invalid captured photon power')
    pxy, pin = project(ppos, matrix, dimensions)
    pkey = np.column_stack((selected['surface'], (selected['kind'] >> 2) & 1))
    caustic = (selected['kind'] & 2) != 0
    images = {key: np.zeros((2, height, width, 3)) for key in ('exact', 'projected', 'window', 'shared', *METHODS)}
    var_images = np.zeros((2, len(METHODS), len(BUDGETS), height, width, 3))
    visits = np.zeros((2, height, width), dtype=np.int64)
    group_sizes = [[], []]
    pair_counts = np.zeros(2, dtype=np.int64)
    draws_count = np.zeros((2, len(METHODS), len(BUDGETS)), dtype=np.int64)
    screen_terminal_count = displaced_terminal_count = candidate_pair_tests = 0
    rng = np.random.default_rng(47533)
    keys = region['key'][..., [0, 1, 3]]
    sides = region['albedo'][..., 3].astype('u4') & 1
    for side in np.unique(np.column_stack((keys[valid][:, :2], sides[valid])), axis=0):
        # Receiver optical signature is used for sharing. Photon identity is purely geometric.
        photons = np.flatnonzero(np.all(pkey == side, axis=1))
        pools = []
        for ids in (photons[caustic[photons]], photons[~caustic[photons]]):
            if len(ids):
                axis = int(np.argmax(np.ptp(ppos[ids], axis=0)))
                ids = ids[np.argsort(ppos[ids, axis], kind='stable')]
                pools.append((axis, ppos[ids, axis], ids))
            else:
                pools.append((0, np.empty(0), ids))
        hits = valid & np.all(keys[..., :2] == side[:2], axis=-1) & (sides == side[2])
        branch, y, x = np.nonzero(hits)
        group_keys = np.column_stack((branch, (x + x0) // tile_size, (y + y0) // tile_size, keys[hits][:, 2]))
        _, grouping = np.unique(group_keys, axis=0, return_inverse=True)
        order = np.argsort(grouping, kind='stable')
        groups = np.split(order, np.flatnonzero(np.diff(grouping[order])) + 1)
        for group in groups:
            gy, gx = y[group], x[group]
            terminal = region[branch[group], gy, gx]
            pos = terminal['position'][:, :3].astype('f8')
            normals = unit(terminal['normal'][:, :3].astype('f8'))
            factor = terminal['throughput'][:, :3].astype('f8') * terminal['albedo'][:, :3] / np.pi
            txy, tin = project(pos, matrix, dimensions)
            screen_terminal_count += int(tin.sum())
            nominal = np.column_stack((gx + x0 + .5, gy + y0 + .5))
            displaced_terminal_count += int(np.sum(~tin | np.any(np.abs(txy - nominal) > 1, axis=1)))
            for component, (radius, (axis, sorted_axis, ids)) in enumerate(zip(radii, pools)):
                reach = radius * 1.001
                start = np.searchsorted(sorted_axis, pos[:, axis].min() - reach)
                stop = np.searchsorted(sorted_axis, pos[:, axis].max() + reach, side='right')
                pool = ids[start:stop]
                if not len(pool):
                    continue
                plane = radius * .01
                candidate_pair_tests += len(pool)
                shared, upper = envelope(ppos[pool], pnorm[pool], pos, normals, radius, plane)
                useful = upper > 0
                indices = pool[useful]
                count = len(indices)
                if not count:
                    continue
                shared, upper = shared[useful], upper[useful]
                values = flux[indices]
                values2 = values**2
                flux_y = row_dot(values, LUMA)
                direct = probabilities(flux_y * upper)
                residual = probabilities(flux_y * np.maximum(upper - shared, 0))
                direct_cdf, residual_cdf = np.cumsum(direct), np.cumsum(residual)
                base = summed(shared, values)
                p, n = ppos[indices], pnorm[indices]
                group_sizes[component].append(count)
                pair_counts[component] += len(group) * count
                budgets = np.array(BUDGETS)
                draws_count[component, :, :] += len(group) * np.minimum(count, budgets)
                for j, (yy, xx) in enumerate(zip(gy, gx)):
                    pixel = (component, yy, xx)
                    delta = p - pos[j]
                    gap = row_dot(delta, normals[j])
                    weights = kernel(np.maximum(0, row_square(delta) - gap**2), radius)
                    weights[(np.abs(gap) > plane) | (row_dot(n, normals[j]) < NORMAL_MIN)] = 0
                    tolerance = 1e-9 / radius**2
                    if np.any(weights < shared - tolerance) or np.any(weights > upper + tolerance):
                        raise ValueError('Receiver group violates the kernel envelope')
                    residual_weights = np.maximum(0, weights - shared)
                    true = summed(weights, values)
                    visits[pixel] += np.count_nonzero(weights)
                    images['exact'][pixel] += true * factor[j]
                    images['shared'][pixel] += base * factor[j]
                    if tin[j]:
                        on_screen = pin[indices]
                        in_window = on_screen & np.all(np.abs(pxy[indices] - txy[j]) <= WINDOW, axis=1)
                        images['projected'][pixel] += summed(weights * on_screen, values) * factor[j]
                        images['window'][pixel] += summed(weights * in_window, values) * factor[j]
                    raw_variance = summed(weights**2, values2)
                    direct_variance = variance(weights, values2, direct, true)
                    residual_variance = variance(residual_weights, values2, residual, true - base)
                    per_budget = np.vstack((
                        np.maximum(count / budgets[:, None] - 1, 0) * raw_variance,
                        (count > budgets[:, None]) * direct_variance / budgets[:, None],
                        (count > budgets[:, None]) * residual_variance / budgets[:, None],
                    )).reshape(len(METHODS), len(BUDGETS), 3)
                    var_images[component, :, :, yy, xx, :] += per_budget * factor[j]**2
                    if count <= PREVIEW_BUDGET:
                        previews = (true, true, true)
                    else:
                        q = PREVIEW_BUDGET / count
                        skip = np.cumsum(rng.geometric(q, 3 * PREVIEW_BUDGET)) - 1
                        while skip[-1] < count:
                            skip = np.append(skip, skip[-1] + np.cumsum(rng.geometric(q, PREVIEW_BUDGET)))
                        idx = skip[skip < count]
                        uniform = summed(weights[idx], values[idx]) / q
                        draws = rng.random(PREVIEW_BUDGET)
                        previews = (uniform, draw(weights, values, direct, direct_cdf, draws),
                                    base + draw(residual_weights, values, residual, residual_cdf, draws))
                    for method, preview in zip(METHODS, previews):
                        images[method][pixel] += preview * factor[j]

    report = {'roi': xyxy, 'terminalSlots': int(valid.sum()), 'screenProjectableTerminals': screen_terminal_count,
              'displacedOrOffscreenTerminals': displaced_terminal_count, 'roiPhotonPrefilterCount': len(selected),
              'envelopeCandidatesExamined': candidate_pair_tests}
    visible = valid.any(axis=0)
    for c, name in enumerate(('caustic', 'global')):
        target = images['exact'][c]
        target2 = np.sum(target**2)
        energy = float(np.sum(target @ LUMA))
        nrmse = np.sqrt(var_images[c].sum(axis=(2, 3, 4)) / target2) if target2 else None
        group_counts = group_sizes[c]
        report[name] = {
            'exactMeanY': float((target @ LUMA)[visible].mean()),
            'projectedRetainedY': float(np.sum(images['projected'][c] @ LUMA) / energy) if energy else None,
            'windowRetainedY': float(np.sum(images['window'][c] @ LUMA) / energy) if energy else None,
            'sharedY': float(np.sum(images['shared'][c] @ LUMA) / energy) if energy else None,
            'zeroContributionFraction': float(np.mean(~np.any(target[visible] > 0, axis=1))),
            'windowZeroWhereExactPositive': int(np.sum(np.any(target > 0, axis=-1) & ~np.any(images['window'][c] > 0, axis=-1))),
            'acceptedP50P95Max': np.percentile(visits[c][visible], [50, 95, 100]).tolist(),
            'tileCandidateP50P95Max': np.percentile(group_counts, [50, 95, 100]).tolist() if group_counts else [0, 0, 0],
            'exactCandidateEvaluations': int(pair_counts[c]),
            'expectedRelativeRms': {method: dict(zip(BUDGETS, nrmse[i].tolist() if nrmse is not None else [None] * len(BUDGETS)))
                                    for i, method in enumerate(METHODS)},
            'expectedCandidateEvaluations': {method: dict(zip(BUDGETS, draws_count[c, i].tolist())) for i, method in enumerate(METHODS)},
        }
    emission = region['emission'][..., :3].sum(axis=0, dtype='f8')
    return report, images, emission
