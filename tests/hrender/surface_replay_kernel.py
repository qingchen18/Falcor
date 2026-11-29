"""Float64 area integral of the existing world-space parabolic beam kernel."""

import numpy as np


BEAM = np.dtype([('center', '<f4', 3), ('major', '<f4', 3), ('minor', '<f4', 3),
                 ('owner', '<u4'), ('normal', '<f4', 3), ('flux', '<f4', 3)])
TILE_SIDE = 8
MIN_NORMAL_DOT = .99999


def norm2(a):
    return np.einsum('...i,...i->...', a, a)


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def segment(a, b):
    cross = cross2(a, b)
    result = .5 * cross * (1. - (norm2(a) + np.einsum('ni,ni->n', a, b) + norm2(b)) / 6.)
    outside = norm2(.5 * (a + b)) > 1.
    result[outside] = .25 * np.arctan2(cross[outside], np.einsum('ni,ni->n', a[outside], b[outside]))
    return result


def edge(a, b):
    delta = b - a
    aa = norm2(delta)
    ab = np.einsum('ni,ni->n', a, delta)
    # Use the line's distance to the origin to avoid subtracting large squared dot products.
    discriminant = aa - cross2(a, delta)**2
    crossings = (discriminant > 0.) & (aa > 1e-28)
    integral = segment(a, b)
    if np.any(crossings):
        a, b, delta, aa, ab = (item[crossings] for item in (a, b, delta, aa, ab))
        root = np.sqrt(discriminant[crossings])
        enter = a + np.clip((-ab - root) / aa, 0., 1.)[:, None] * delta
        leave = a + np.clip((-ab + root) / aa, 0., 1.)[:, None] * delta
        integral[crossings] = segment(a, enter) + segment(enter, leave) + segment(leave, b)
    return integral


def kernel_average(corners):
    """Mean of max(1-r², 0) over oriented convex pixel polygons in ellipse coordinates."""
    lo, hi = corners.min(axis=1), corners.max(axis=1)
    plausible = norm2(np.maximum(np.maximum(lo, -hi), 0.)) < 1.
    result = np.zeros(len(corners))
    polygon = corners[plausible]
    if len(polygon) == 0:
        return result
    # Fan area about the first vertex preserves precision for very small projected pixels.
    d1, d2, d3 = (polygon[:, i] - polygon[:, 0] for i in (1, 2, 3))
    area_a = cross2(d1, d2)
    area_b = cross2(d2, d3)
    area = area_a + area_b
    weight = np.maximum(0., 1. - norm2(polygon.mean(axis=1)))
    interior = (np.max(norm2(polygon), axis=1) <= 1.) & (np.abs(area) > 1e-18)
    if np.any(interior):
        p, q, r, s = (polygon[interior, i] for i in range(4))

        def triangle_average(a, b, c):
            return 1. - (norm2(a) + norm2(b) + norm2(c) +
                         np.einsum('ni,ni->n', a, b + c) + np.einsum('ni,ni->n', b, c)) / 6.

        weight[interior] = (area_a[interior] * triangle_average(p, q, r) +
                            area_b[interior] * triangle_average(p, r, s)) / area[interior]
    boundary = ~interior & (np.abs(area) > 1e-18)
    if np.any(boundary):
        vertices = polygon[boundary]
        integral = sum(edge(vertices[:, i], vertices[:, (i + 1) % 4]) for i in range(4))
        weight[boundary] = 2. * integral / area[boundary]
    result[plausible] = np.clip(weight, 0., 1.)
    return result


def footprint_corners(position, normal, pixels, camera, dimensions):
    """Intersect the four actual film-corner rays with each terminal's geometric plane."""
    camera_pos = np.asarray(camera['position'])
    projection = np.asarray(camera['viewProjectionIndexedRows'])
    ray_basis = projection[[0, 1, 3], :3]
    rays = np.linalg.inv(ray_basis)
    center_clip = position @ projection[:, :3].T + projection[:, 3]
    center_ndc = center_clip[:, :2] / center_clip[:, 3, None]
    center_pixels = (center_ndc * [.5, -.5] + .5) * dimensions
    if np.max(np.abs(center_pixels - pixels)) > .015:
        raise ValueError('Camera terminals do not project to the original pixel centers')
    xy = pixels[:, None] + [[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]
    ndc = xy / dimensions * [2., -2.] + [-1., 1.]
    direction = ndc @ rays[:, :2].T + rays[:, 2]
    denominator = np.einsum('nki,ni->nk', direction, normal)
    distance = np.einsum('ni,ni->n', position - camera_pos, normal)[:, None] / denominator
    if not np.all(np.isfinite(distance) & (distance > 0.)):
        raise ValueError('Pixel footprint intersects a grazing horizon')
    return camera_pos + distance[..., None] * direction


def evaluate(records, position, normal, owner, tolerance, corners, tile):
    result = np.zeros_like(position)
    costs = np.zeros((tile.max() + 1, 2), dtype='i8')
    for instance in np.unique(owner):
        pixels = np.flatnonzero(owner == instance)
        candidates = records[records['owner'] == instance]
        center = candidates['center'].astype('f8')
        major = candidates['major'].astype('f8')
        minor = candidates['minor'].astype('f8')
        beam_normal = candidates['normal'].astype('f8')
        # Geometry stays fixed. This bound admits every supported corner plus the original plane tolerance.
        radius = np.sqrt(major**2 + minor**2)
        patch = corners[pixels]
        margin = tolerance[pixels].max() + np.sqrt(norm2(patch - position[pixels, None]).max()) * .0045 + 1e-7
        lower, upper = center - radius - margin, center + radius + margin
        intersects = np.all((upper >= patch.min(axis=(0, 1))) & (lower <= patch.max(axis=(0, 1))), axis=1)
        center, major, minor, beam_normal, lower, upper = (a[intersects] for a in (center, major, minor, beam_normal, lower, upper))
        flux = candidates['flux'][intersects].astype('f8')
        area = np.sqrt(norm2(np.cross(major, minor)))
        if np.any(area <= 0.) or not all(np.isfinite(a).all() for a in (area, flux, center, beam_normal)):
            raise ValueError('Invalid recorded ellipse')
        density = flux * (2. / (np.pi * area))[:, None]
        uv = np.einsum('ni,ni->n', major, minor)
        dual_u = (major * norm2(minor)[:, None] - minor * uv[:, None]) / area[:, None]**2
        dual_v = (minor * norm2(major)[:, None] - major * uv[:, None]) / area[:, None]**2
        plane = np.einsum('ni,ni->n', beam_normal, center)
        for tile_id in np.unique(tile[pixels]):
            q = pixels[tile[pixels] == tile_id]
            poly = corners[q]
            pixel_lo, pixel_hi = poly.min(axis=1), poly.max(axis=1)
            bound_lo, bound_hi = pixel_lo.min(axis=0), pixel_hi.max(axis=0)
            found = np.flatnonzero(np.all((upper >= bound_lo) & (lower <= bound_hi), axis=1))
            costs[tile_id, 0] += len(found)
            for start in range(0, len(found), 2048):
                j = found[start:start + 2048]
                relative_plane = position[q] @ beam_normal[j].T - plane[j]
                possible = (normal[q] @ beam_normal[j].T >= MIN_NORMAL_DOT) & (np.abs(relative_plane) <= tolerance[q, None])
                for axis in range(3):
                    possible &= (upper[j, axis] >= pixel_lo[:, axis, None]) & (lower[j, axis] <= pixel_hi[:, axis, None])
                px, beam = np.where(possible)
                if not len(px):
                    continue
                beam = j[beam]
                delta = poly[px] - center[beam, None]
                uv_corners = np.stack((np.einsum('nki,ni->nk', delta, dual_u[beam]),
                                       np.einsum('nki,ni->nk', delta, dual_v[beam])), axis=-1)
                weight = kernel_average(uv_corners)
                costs[tile_id, 1] += np.count_nonzero(weight)
                contribution = density[beam] * weight[:, None]
                for channel in range(3):
                    result[q, channel] += np.bincount(px, weights=contribution[:, channel], minlength=len(q))
    return result, costs


def verify_kernel():
    edge_points = np.linspace(-1.5, 1.5, 31)
    x, y = np.meshgrid(edge_points[:-1], edge_points[:-1])
    square = np.stack((x.ravel(), y.ravel()), axis=1)[:, None, :] + [[0, 0], [.1, 0], [.1, .1], [0, .1]]
    sample = kernel_average(square)
    np.testing.assert_allclose(sample.sum() * .01 * 2. / np.pi, 1., atol=1e-12)
    np.testing.assert_allclose(sample, kernel_average(square[:, ::-1]), atol=1e-12)
    np.testing.assert_allclose(kernel_average(np.array([[[-2., -2.], [2., -2.], [2., 2.], [-2., 2.]]])), [np.pi / 32.])
