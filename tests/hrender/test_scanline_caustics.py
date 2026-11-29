"""Double-precision check of projective scanline accumulation on occluded planes."""

import unittest

import numpy as np


def ellipse_axes(normal, radii, angle):
    u = np.cross(normal, (0, 1, 0))
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    return np.asarray((u * np.cos(angle) + v * np.sin(angle), v * np.cos(angle) - u * np.sin(angle))) * np.asarray(radii)[:, None]


def clipped_interval(a, b, c, origin, width):
    center = -0.5 * b / a
    height = (a * center + b) * center + c
    if height <= 0:
        return 0, 0
    radius = np.sqrt(height / -a)
    return int(np.clip(np.ceil(origin + center - radius), 0, width)), int(np.clip(np.floor(origin + center + radius) + 1, 0, width))


class ScanlineCausticsTest(unittest.TestCase):
    def test_joined_prefix_stops_at_geometric_and_band_boundaries(self):
        tile_width, band_width = 32, 512
        owners = np.repeat((0, 1, 0, -1, 0, 2, 0), (49, 7, 55, 20, 480, 18, 73))
        random = np.random.default_rng(91)
        for band_start in range(0, len(owners), band_width):
            visible = owners[band_start:band_start + band_width]
            size = len(visible)
            tiles = list(range(0, size, tile_width))
            local_breaks = []
            for start in tiles:
                end = min(start + tile_width, size)
                changes = (np.flatnonzero(visible[start+1:end] != visible[start:end-1]) + start + 1).tolist()
                local_breaks.append([start, *changes] if start == 0 or visible[start-1] != visible[start] else changes)
            joined_bounds = []
            for i, start in enumerate(tiles):
                begin = next((breaks[-1] for breaks in reversed(local_breaks[:i]) if breaks), 0)
                if local_breaks[i] and local_breaks[i][0] == start:
                    begin = start
                end = next((breaks[0] for breaks in local_breaks[i+1:] if breaks), size)
                joined_bounds.append((begin, end))
            changes = [0, *(np.flatnonzero(np.diff(visible)) + 1), size]
            direct = np.zeros((size, 3, 3))
            delta = np.zeros_like(direct)
            for start, end in zip(changes[:-1], changes[1:]):
                for pixel in range(start, end):
                    i = pixel // tile_width
                    local_start = max((point for point in local_breaks[i] if point <= pixel), default=tiles[i])
                    local_end = next((point for point in local_breaks[i] if point > pixel), None)
                    actual_start = joined_bounds[i][0] if local_start == tiles[i] else local_start
                    actual_end = joined_bounds[i][1] if local_end is None else local_end
                    self.assertEqual((actual_start, actual_end), (start, end))
                if visible[start] < 0:
                    continue
                for _ in range(20):
                    left = random.integers(start, end)
                    right = random.integers(left + 1, end + 1)
                    coefficients = random.uniform(-1, 1, (3, 3))
                    direct[left:right] += coefficients
                    delta[left] += coefficients
                    if right < end:
                        delta[right] -= coefficients
            resolved = np.zeros_like(direct)
            tails = []
            for i, start in enumerate(tiles):
                end = min(start + tile_width, size)
                local = [start, *[point for point in local_breaks[i] if point > start], end]
                for a, b in zip(local[:-1], local[1:]):
                    resolved[a:b] = np.cumsum(delta[a:b], axis=0)
                tails.append(resolved[end-1].copy())
                joined_start, _ = joined_bounds[i]
                if joined_start < start:
                    resolved[start:local[1]] += np.sum(tails[joined_start//tile_width:i], axis=0)
            np.testing.assert_allclose(resolved, direct, rtol=1e-12, atol=1e-12)

    def test_tilt_occlusion_and_color(self):
        width, height, chunk_width = 113, 63, 32
        pixels = np.arange(width)
        slopes = np.array((0.012, 0.0, 0.0))
        normals = np.array(((0.35, -0.22, -1.0), (-0.23, 0.16, -1.0)))
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        powers = ((0.9, 0.21, 0.08), (0.11, 0.4, 0.85), (0.13, 0.27, 0.09))
        beams = [(0, np.array((-0.15, 0.05, 2.1)), (0.69, 0.27), 0.38, powers[0]),
                 (0, np.array((0.45, -0.03, 0.0)), (0.55, 0.44), -0.53, powers[1]),
                 (1, np.array((0.04, -0.08, 1.25)), (0.38, 0.29), 0.8, powers[2])]
        # Two light arrivals share the slanted background; the foreground is a separate plane.
        n = normals[0]
        beams[1][1][2] = (n @ beams[0][1] - n[:2] @ beams[1][1][:2]) / n[2]
        peak = 0.0
        for y in range(height):
            base_ray = np.array((-(width - 1) * slopes[0] * 0.5, (y - (height - 1) * 0.5) * 0.014, 1.0))
            rays = base_ray + pixels[:, None] * slopes
            visible = np.zeros(width, dtype=int)
            visible[48:69] = 1
            visible[:7] = -1
            visible[99:101] = -1
            direct = np.zeros((width, 3))
            scan = np.zeros_like(direct)
            for tile_start in range(0, width, chunk_width):
                tile_end = min(tile_start + chunk_width, width)
                origin = (tile_start + tile_end - 1) * 0.5
                origin_ray = base_ray + slopes * origin
                changes = np.flatnonzero(np.diff(visible[tile_start:tile_end])) + tile_start + 1
                runs = np.concatenate(([tile_start], changes, [tile_end]))
                for start, end in zip(runs[:-1], runs[1:]):
                    face = visible[start]
                    if face < 0:
                        continue
                    normal = normals[face]
                    d0, d1 = origin_ray @ normal, slopes @ normal
                    differences = np.zeros((end - start, 3, 3))
                    for beam_face, center, radii, angle, power in beams:
                        if face != beam_face:
                            continue
                        axes = ellipse_axes(normal, radii, angle)
                        dual = axes / np.sum(axes**2, axis=1)[:, None]
                        plane_height = center @ normal
                        uv = (rays[start:end] * (plane_height / (rays[start:end] @ normal))[:, None] - center) @ dual.T
                        density = np.asarray(power) * (2 / (np.pi * np.linalg.norm(np.cross(*axes))))
                        direct[start:end] += np.maximum(0.0, 1.0 - np.sum(uv**2, axis=1))[:, None] * density
                        u0, u1 = dual @ (plane_height * origin_ray - center * d0), dual @ (plane_height * slopes - center * d1)
                        a, b, c = d1*d1 - u1 @ u1, 2 * (d0*d1 - u0 @ u1), d0*d0 - u0 @ u0
                        self.assertLess(a, 0)
                        left, right = clipped_interval(a, b, c, origin, width)
                        left, right = max(left, start), min(right, end)
                        if left < right:
                            coefficients = np.asarray((a, b, c))[:, None] * density
                            differences[left - start] += coefficients
                            if right < end:
                                differences[right - start] -= coefficients
                    a, b, c = np.moveaxis(np.cumsum(differences, axis=0), 1, 0)
                    x = (pixels[start:end] - origin)[:, None]
                    scan[start:end] = ((a*x + b)*x + c) / (rays[start:end] @ normal)[:, None]**2
            self.assertTrue(np.isfinite(scan).all())
            self.assertEqual(float(np.max(np.abs(scan[visible < 0]))), 0.0)
            peak = max(peak, float(np.max(direct)))
            np.testing.assert_allclose(scan, direct, rtol=1e-11, atol=1e-12)
        self.assertGreater(peak, 0.1)


if __name__ == '__main__':
    unittest.main()
