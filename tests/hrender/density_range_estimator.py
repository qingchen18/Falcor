"""CPU replay of a bounded range query with optional exact quartic moments."""

import heapq
from dataclasses import dataclass
from math import comb
import time

import numpy as np

from fixed_budget_density import LUMA, NORMAL_MIN, kernel, roi_photons, row_dot, row_square, unit


TILE_SIZE = 4
LEAF_SIZE = 64
BOUNDS_BUDGET = 63
SAMPLES = 32
REPEATS = 4
QUADRATIC = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0),
                      (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)])
PRODUCTS = (QUADRATIC[:, None] + QUADRATIC).reshape(-1, 3)
POWERS, PRODUCT_SLOT = np.unique(PRODUCTS, axis=0, return_inverse=True)
SHIFT_TERMS = [(i, j, np.prod([comb(int(a), int(b)) for a, b in zip(target, source)]), target - source)
               for i, target in enumerate(POWERS) for j, source in enumerate(POWERS) if np.all(source <= target)]
SHIFT_DEST = np.array([i for i, _, _, _ in SHIFT_TERMS])
SHIFT_SOURCE = np.array([j for _, j, _, _ in SHIFT_TERMS])
SHIFT_COEFFICIENT = np.array([weight for _, _, weight, _ in SHIFT_TERMS])
SHIFT_POWER = np.array([power for _, _, _, power in SHIFT_TERMS])


def shift_moments(moments, delta):
    coefficients = SHIFT_COEFFICIENT * np.prod(delta**SHIFT_POWER, axis=1)
    terms = moments[SHIFT_SOURCE] * coefficients[:, None]
    return np.column_stack([np.bincount(SHIFT_DEST, channel, minlength=len(POWERS)) for channel in terms.T])


@dataclass
class Node:
    start: int
    end: int
    children: tuple
    center: np.ndarray
    position_min: np.ndarray
    position_max: np.ndarray
    normal_min: np.ndarray
    normal_max: np.ndarray
    plane_normal: np.ndarray | None
    plane_min: float
    plane_max: float


class PhotonTree:
    def __init__(self, positions, normals, flux, radius, plane_bounds, leaf_extent):
        start = time.perf_counter()
        self.nodes = []
        self.leaf_count = 0
        self.radius = radius
        self.origin = (positions.min(axis=0) + positions.max(axis=0)) * .5
        self.moments = {}
        self.moment_photons = 0
        order = np.arange(len(positions))

        def build(first, last):
            ids = order[first:last]
            points = positions[ids]
            lo, hi = points.min(axis=0), points.max(axis=0)
            metric_leaf = not leaf_extent or np.max(hi - lo) <= radius * leaf_extent
            if last - first == 1 or (last - first <= LEAF_SIZE and metric_leaf):
                self.leaf_count += 1
                local_normals = normals[ids]
                nlo, nhi = local_normals.min(axis=0), local_normals.max(axis=0)
                children = ()
            else:
                middle = len(ids) // 2
                axis = int(np.argmax(hi - lo))
                ids[:] = ids[np.argpartition(points[:, axis], middle)]
                left, right = build(first, first + middle), build(first + middle, last)
                nlo = np.minimum(self.nodes[left].normal_min, self.nodes[right].normal_min)
                nhi = np.maximum(self.nodes[left].normal_max, self.nodes[right].normal_max)
                children = (left, right)
            plane_normal = None
            height_min = height_max = 0.
            if plane_bounds:
                middle_normal = nlo + nhi
                length = np.linalg.norm(middle_normal)
                plane_normal = middle_normal / length if length > 1e-10 else normals[ids[0]]
                height = (points - self.origin) @ plane_normal
                height_min, height_max = float(height.min()), float(height.max())
            self.nodes.append(Node(first, last, children, (lo + hi) * .5, lo, hi, nlo, nhi,
                                   plane_normal, height_min, height_max))
            return len(self.nodes) - 1

        self.root = build(0, len(positions))
        self.positions = positions[order]
        self.normals = normals[order]
        self.flux = flux[order]
        self.flux_y = self.flux @ LUMA
        self.flux_prefix = np.r_[0., self.flux_y.cumsum()]
        self.build_seconds = time.perf_counter() - start
        self.moment_seconds = 0.
        self.oracle_axis = int(np.argmax(np.ptp(self.positions, axis=0)))
        self.oracle_order = np.argsort(self.positions[:, self.oracle_axis], kind='stable')
        self.oracle_positions = self.positions[self.oracle_order, self.oracle_axis]

    def local_moment(self, index):
        if index not in self.moments:
            node = self.nodes[index]
            if node.children:
                value = np.zeros((len(POWERS), 3))
                for child in node.children:
                    delta = (self.nodes[child].center - node.center) / self.radius
                    value += shift_moments(self.local_moment(child), delta)
            else:
                ids = slice(node.start, node.end)
                xyz = (self.positions[ids] - node.center) / self.radius
                monomials = np.prod(xyz[None, :, :]**POWERS[:, None, :], axis=2)
                value = monomials @ self.flux[ids]
                self.moment_photons += node.end - node.start
            self.moments[index] = value
        return self.moments[index]

    def moment(self, certified, points, normals):
        if not certified:
            return np.zeros_like(points)
        origin = points[0]
        moments = np.zeros((len(POWERS), 3))
        for index in certified:
            start = time.perf_counter()
            local = self.local_moment(index)
            self.moment_seconds += time.perf_counter() - start
            delta = (self.nodes[index].center - origin) / self.radius
            moments += shift_moments(local, delta)
        radiance = []
        for point, normal in zip((points - origin) / self.radius, normals):
            projection = np.eye(3) - np.outer(normal, normal)
            linear = projection @ point
            quadratic = np.r_[-projection.diagonal(), -2 * projection[[0, 0, 1], [1, 2, 2]]]
            polynomial = np.r_[1 - point @ linear, 2 * linear, quadratic]
            quartic = np.bincount(PRODUCT_SLOT, np.outer(polynomial, polynomial).ravel(), minlength=len(POWERS))
            radiance.append((3 / (np.pi * self.radius**2)) * (quartic @ moments))
        return np.asarray(radiance)

    def bounds(self, points, normals):
        lo, hi = points.min(axis=0), points.max(axis=0)
        reference = normals[0]
        spread = np.sqrt(row_square(normals - reference)).max()
        signed = np.where(reference >= 0, 1., -1.)
        axis = np.abs(reference)
        plane = self.radius * .01
        r2 = self.radius**2
        norm = 3 / (np.pi * r2)
        epsilon = 1e-10
        local_points = points - self.origin

        def classify(node):
            delta_lo = node.position_min - hi
            delta_hi = node.position_max - lo
            near = np.maximum(np.maximum(delta_lo, -delta_hi), 0.)
            far = np.maximum(np.abs(delta_lo), np.abs(delta_hi))
            far2 = far @ far
            pad = spread * np.sqrt(far2) + epsilon
            signed_lo, signed_hi = delta_lo * signed, delta_hi * signed
            gap_lo = np.minimum(signed_lo, signed_hi) @ axis - pad
            gap_hi = np.maximum(signed_lo, signed_hi) @ axis + pad
            if node.plane_normal is not None:
                # A world AABB loses the thickness of a slanted surface.
                # Bound the actual slab, then pad it for receiver normal variation.
                receiver_height = local_points @ node.plane_normal
                deviation = np.sqrt(row_square(normals - node.plane_normal)).max()
                slab_pad = deviation * np.sqrt(far2) + epsilon
                gap_lo = max(gap_lo, node.plane_min - receiver_height.max() - slab_pad)
                gap_hi = min(gap_hi, node.plane_max - receiver_height.min() + slab_pad)
            gap_min = max(gap_lo, -gap_hi, 0.)
            gap_max = max(abs(gap_lo), abs(gap_hi))
            normal_lo, normal_hi = node.normal_min * signed, node.normal_max * signed
            align_hi = np.maximum(normal_lo, normal_hi) @ axis + spread + epsilon
            if gap_min > plane or align_hi < NORMAL_MIN:
                return 0., False
            q_min = max(near @ near - min(plane, gap_max)**2 - epsilon, 0.)
            if q_min >= r2:
                return 0., False
            align_lo = np.minimum(normal_lo, normal_hi) @ axis - spread - epsilon
            inside = gap_max <= plane and align_lo >= NORMAL_MIN and far2 - gap_min**2 + epsilon < r2
            return norm * (1 - q_min / r2)**2, inside

        return classify

    def frontier(self, points, normals, budget):
        classify = self.bounds(points, normals)
        certified, remaining, queue = [], [], []
        visits = 0

        def examine(index):
            nonlocal visits
            visits += 1
            node = self.nodes[index]
            upper, inside = classify(node)
            mass = upper * (self.flux_prefix[node.end] - self.flux_prefix[node.start])
            if mass <= 0:
                return
            if inside:
                certified.append((index, upper, mass))
            elif node.children:
                heapq.heappush(queue, (-mass, index, upper))
            else:
                remaining.append((index, upper, mass))

        examine(self.root)
        while queue and visits + 2 <= budget:
            _, index, _ = heapq.heappop(queue)
            for child in self.nodes[index].children:
                examine(child)
        remaining.extend((index, upper, -negative_mass) for negative_mass, index, upper in queue)
        return certified, remaining, visits

    def proposal(self, choices):
        starts = np.array([self.nodes[index].start for index, _, _ in choices], dtype=np.int64)
        ends = np.array([self.nodes[index].end for index, _, _ in choices], dtype=np.int64)
        upper = np.array([u for _, u, _ in choices])
        mass = np.array([m for _, _, m in choices])
        sparse = None
        if len(starts) and np.sum(ends - starts) <= SAMPLES:
            sparse = np.concatenate([np.arange(lo, hi) for lo, hi in zip(starts, ends)])
        return starts, ends, upper, mass, np.r_[0., mass.cumsum()], sparse

    def weights(self, ids, point, normal, scale=1.):
        radius = self.radius * scale
        delta = self.positions[ids] - point
        gap = row_dot(delta, normal)
        allowed = (np.abs(gap) <= radius * .01) & (row_dot(self.normals[ids], normal) >= NORMAL_MIN)
        return kernel(np.maximum(row_square(delta) - gap**2, 0.), radius) * allowed

    def sample(self, proposal, point, normal, uniforms):
        starts, ends, upper, mass, cdf, sparse = proposal
        if not len(starts):
            return np.zeros((REPEATS, 3))
        if sparse is not None:
            total = self.weights(sparse, point, normal) @ self.flux[sparse]
            return np.broadcast_to(total, (REPEATS, 3))
        target = np.minimum(uniforms * cdf[-1], np.nextafter(cdf[-1], 0.))
        choice = np.searchsorted(cdf[1:], target, side='right')
        fraction = (target - cdf[choice]) / mass[choice]
        lo, hi = self.flux_prefix[starts[choice]], self.flux_prefix[ends[choice]]
        flux_sample = np.minimum(lo + fraction * (hi - lo), np.nextafter(hi, lo))
        ids = np.searchsorted(self.flux_prefix[1:], flux_sample, side='right')
        pdf = self.flux_y[ids] * upper[choice] / cdf[-1]
        if np.any(pdf <= 0):
            raise ValueError('The range sampler reached a zero-probability photon')
        weights = self.weights(ids.ravel(), point, normal).reshape(REPEATS, SAMPLES)
        return np.mean(self.flux[ids] * (weights / pdf)[..., None], axis=1)

    def oracle(self, point, normal):
        # Independently enumerate a generous 1D spatial window, then check all
        # normal, plane and radial conditions for this receiver.
        coordinate = point[self.oracle_axis]
        reach = self.radius * 1.001
        first = np.searchsorted(self.oracle_positions, coordinate - reach)
        last = np.searchsorted(self.oracle_positions, coordinate + reach, side='right')
        ids = self.oracle_order[first:last]
        weights = self.weights(ids, point, normal)
        ids_positive = ids[weights > 0]
        energy = weights[weights > 0, None] * self.flux[ids_positive]
        narrow = self.weights(ids, point, normal, .5) @ self.flux[ids]
        return ids_positive, energy, narrow


def inside_spans(ids, spans):
    if not len(spans):
        return np.zeros(len(ids), dtype=bool)
    start, end = spans.T
    index = np.searchsorted(start, ids, side='right') - 1
    return (index >= 0) & (ids < end[index])


def span_array(tree, choices):
    return np.array(sorted((tree.nodes[i].start, tree.nodes[i].end) for i, _, _ in choices), dtype=np.int64).reshape(-1, 2)


def replay(records, region, xyxy, radii, seed, estimate=True, budget=BOUNDS_BUDGET, plane_bounds=True, leaf_extent=0.):
    x0, y0, x1, y1 = xyxy
    shape = (2, y1 - y0, x1 - x0, 3)
    exact, narrow, interior = (np.zeros(shape) for _ in range(3))
    approx = np.zeros((2, REPEATS, *shape))
    counts = np.zeros(shape[:-1], dtype=np.int64)
    visits, frontier_counts = [[], []], [[], []]
    valid = region['position'][..., 3] > 0
    if not valid.any():
        raise ValueError(f'No terminals in {xyxy}')
    active = region['position'][..., :3][valid].astype('f8')
    selected = roi_photons(records, active, max(radii) * 1.001)
    photon_key = np.column_stack((selected['surface'], (selected['kind'] >> 2) & 1))
    terminal_key = np.concatenate((region['key'][..., :2], (region['albedo'][..., 3:4].astype('u4') & 1)), axis=-1)
    caustic = (selected['kind'] & 2) != 0
    rng = np.random.default_rng(seed)
    node_count = leaf_count = moment_nodes = moment_photons = trees = 0
    tree_seconds = moment_seconds = 0.
    max_moment_error = 0.
    for key in np.unique(terminal_key[valid], axis=0):
        branch, y, x = np.nonzero(valid & np.all(terminal_key == key, axis=-1))
        terminals = region[branch, y, x]
        positions = terminals['position'][:, :3].astype('f8')
        normals = unit(terminals['normal'][:, :3].astype('f8'))
        factors = terminals['albedo'][:, :3].astype('f8') * terminals['throughput'][:, :3] / np.pi
        # World cell and path signature keep spatially disconnected terminals
        # in the same screen tile from creating a needlessly loose bound.
        groups = np.column_stack((branch, (x + x0) // TILE_SIZE, (y + y0) // TILE_SIZE, terminals['key'][:, 3],
                                  np.floor(positions / min(radii))))
        _, group_ids = np.unique(groups, axis=0, return_inverse=True)
        order = np.argsort(group_ids, kind='stable')
        groups = np.split(order, np.flatnonzero(np.diff(group_ids[order])) + 1)
        same_surface = np.all(photon_key == key, axis=1)
        for component, (mask, radius) in enumerate(zip((caustic, ~caustic), radii)):
            photons = selected[same_surface & mask]
            if not len(photons):
                continue
            tree = PhotonTree(photons['position'].astype('f8'), unit(photons['normal'].astype('f8')),
                              .5 * photons['power'].astype('f8'), radius, estimate and plane_bounds,
                              leaf_extent if estimate else 0.)
            node_count += len(tree.nodes)
            leaf_count += tree.leaf_count
            trees += 1
            tree_seconds += tree.build_seconds
            for group in groups:
                if estimate:
                    certified, unresolved, visited = tree.frontier(positions[group], normals[group], budget)
                    a, b = tree.proposal(unresolved), tree.proposal(certified + unresolved)
                    visits[component].append(visited)
                    frontier_counts[component].append(len(unresolved) + len(certified))
                    cert_spans = span_array(tree, certified)
                    all_spans = span_array(tree, certified + unresolved)
                    analytic = tree.moment([i for i, _, _ in certified], positions[group], normals[group])
                for local, index in enumerate(group):
                    point, normal = positions[index], normals[index]
                    ids, energy, fine = tree.oracle(point, normal)
                    pixel = (component, y[index], x[index])
                    factor = factors[index]
                    counts[pixel] += len(ids)
                    exact[pixel] += energy.sum(axis=0) * factor
                    narrow[pixel] += fine * factor
                    if estimate:
                        if np.any(~inside_spans(ids, all_spans) & np.any(energy > 0, axis=1)):
                            raise ValueError('The capped hierarchy pruned positive reference energy')
                        certified_exact = energy[inside_spans(ids, cert_spans)].sum(axis=0)
                        tolerance = 1e-7 * max(1., np.linalg.norm(energy.sum(axis=0)))
                        error = float(np.linalg.norm(certified_exact - analytic[local]))
                        max_moment_error = max(max_moment_error, error)
                        if error > tolerance:
                            raise ValueError(f'Quartic moment differs from enumerated interior: {error}')
                        interior[pixel] += analytic[local] * factor
                        uniforms = (np.arange(SAMPLES) + rng.random((REPEATS, SAMPLES))) / SAMPLES
                        dest = (slice(None), *pixel)
                        approx[(0, *dest)] += (analytic[local] + tree.sample(a, point, normal, uniforms)) * factor
                        approx[(1, *dest)] += tree.sample(b, point, normal, uniforms) * factor
            moment_seconds += tree.moment_seconds
            moment_nodes += len(tree.moments)
            moment_photons += tree.moment_photons

    return {'full': exact, 'halfRadius': narrow, 'interior': interior, 'estimates': approx,
            'emission': region['emission'][..., :3].sum(axis=0, dtype='f8'), 'accepted': counts,
            'boundsVisits': visits, 'frontierSizes': frontier_counts,
            'treeNodes': node_count, 'treeLeaves': leaf_count, 'trees': trees, 'momentNodes': moment_nodes,
            'momentLeafPhotonVisits': moment_photons,
            'treeBuildSeconds': tree_seconds, 'momentBuildSeconds': moment_seconds,
            'maxMomentAbsError': max_moment_error}
