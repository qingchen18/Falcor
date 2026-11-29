"""Area-normalized photon gather across smooth connected triangle edges."""

from collections import defaultdict, deque

import numpy as np

from surface_replay_kernel import edge, norm2


class TriangleSurface:
    def __init__(self, vertices, indices):
        self.triangles = vertices[indices]
        a, b, c = self.triangles.transpose(1, 0, 2)
        self.u, self.v = b-a, c-a
        normals = np.cross(self.u, self.v)
        twice_area = np.sqrt(norm2(normals))
        self.valid = twice_area > 1e-12
        self.normal = normals / np.where(self.valid, twice_area, 1.)[:, None]
        self.tangent = self.u / np.maximum(np.sqrt(norm2(self.u)), 1e-12)[:, None]
        self.bitangent = np.cross(self.normal, self.tangent)
        self.offset = np.einsum('ij,ij->i', a, self.normal)
        incidence = defaultdict(list)
        for face in np.flatnonzero(self.valid):
            for first, second in zip(indices[face], np.roll(indices[face], -1)):
                incidence[tuple(sorted((first, second)))].append((face, first, second))
        self.adjacent = [[] for _ in indices]
        for incidents in incidence.values():
            if len(incidents) != 2:
                continue
            (a, first, second), (b, next_first, next_second) = incidents
            # Keep creases and unwelded surfaces separate, even within one instance.
            if (first, second) != (next_second, next_first) or self.normal[a] @ self.normal[b] < np.cos(np.pi/6.):
                continue
            start, delta = vertices[first], vertices[second]-vertices[first]
            inverse_length2 = 1. / (delta @ delta)
            self.adjacent[a].append((b, start, delta, inverse_length2))
            self.adjacent[b].append((a, start, delta, inverse_length2))

    def contains(self, points, faces):
        d = points-self.triangles[faces, 0]
        u, v, n = self.u[faces], self.v[faces], self.normal[faces]
        dot = lambda a, b: np.einsum('ij,ij->i', a, b)
        uu, vv, uv = norm2(u), norm2(v), dot(u, v)
        du, dv = dot(d, u), dot(d, v)
        det = uu*vv-uv**2
        denominator = np.where(self.valid[faces], det, 1.)
        s, t = (vv*du-uv*dv)/denominator, (uu*dv-uv*du)/denominator
        return self.valid[faces] & (np.abs(dot(d, n)) < 2e-6) & (s > -2e-4) & (t > -2e-4) & (s+t < 1.0002)

    def faces_at(self, points, normals):
        result = np.full(len(points), -1, dtype='i8')
        for start in range(0, len(points), 512):
            stop = min(start+512, len(points))
            p = points[start:stop]
            plane_delta = np.abs(p @ self.normal.T - self.offset)
            alignment = np.abs(normals[start:stop] @ self.normal.T)
            pixel, face = np.where((alignment > .999999) & (plane_delta < 2e-6))
            valid = self.contains(p[pixel], face)
            result[start+pixel[valid]] = face[valid]
        if np.any(result < 0):
            raise ValueError(f'Unmatched terminal triangles: {np.count_nonzero(result < 0)}')
        return result

    def support(self, start_face, points, radius):
        reached = {start_face: np.ones(len(points), dtype=bool)}
        pending = deque([start_face])
        while pending:
            face = pending.popleft()
            active = reached[face]
            for neighbor, start, delta, inverse_length2 in self.adjacent[face]:
                target = reached.get(neighbor, np.zeros(len(points), dtype=bool))
                candidates = active & ~target
                if not np.any(candidates):
                    continue
                offset = points[candidates]-start
                t = np.clip(offset @ delta * inverse_length2, 0., 1.)
                connected = norm2(offset-t[:, None]*delta) < radius**2
                if np.any(connected):
                    target[candidates] = connected
                    reached[neighbor] = target
                    pending.append(neighbor)
        return reached

    def kernel_area(self, face, points, radius):
        delta = self.triangles[face] - points[:, None]
        height = delta[:, 0] @ self.normal[face]
        scale2 = radius**2-height**2
        result = np.zeros(len(points))
        active = scale2 > 1e-20
        delta = delta[active]
        uv = np.stack((delta @ self.tangent[face], delta @ self.bitangent[face]), axis=-1) / np.sqrt(scale2[active, None, None])
        integral = sum(edge(uv[:, j], uv[:, (j+1) % 3]) for j in range(3))
        result[active] = np.maximum(integral, 0.) * scale2[active]**2 / radius**2
        return result


def replay(surface, radius, p, normal, primitive, positions, photon_normal, photon_face, flux):
    # The same geometric support and deposited flux enter both estimators.
    # Side separation also applies to double-sided materials.
    receiver_side = np.einsum('ij,ij->i', normal, surface.normal[primitive]) > 0.
    photon_side = np.einsum('ij,ij->i', photon_normal, surface.normal[photon_face]) > 0.
    key = photon_face*2 + photon_side
    order = np.argsort(key, kind='stable')
    offsets = np.searchsorted(key[order], np.arange(2*len(surface.triangles)+1))
    strict, smooth = (np.zeros((len(p), 4)) for _ in range(2))
    support_count = np.zeros((len(p), 2), dtype='i8')
    for receiver in np.unique(primitive*2 + receiver_side):
        q = np.flatnonzero(primitive*2 + receiver_side == receiver)
        start_face = receiver//2
        for face, active in surface.support(start_face, p[q], radius).items():
            samples = q[active]
            photon = face*2 + receiver%2
            indices = order[offsets[photon]:offsets[photon+1]]
            deposit = positions[indices]
            points = p[samples]
            area = surface.kernel_area(face, points, radius)
            # Subtract a nearby origin before the squared-distance expansion.
            anchor = surface.triangles[face, 0]
            a, b = points-anchor, deposit-anchor
            distance2 = np.maximum(0., norm2(a)[:, None]+norm2(b)[None, :]-2.*(a @ b.T))
            weight = np.maximum(0., 1.-distance2/radius**2)
            contribution = np.column_stack((weight @ flux[indices], area))
            smooth[samples] += contribution
            support_count[samples, 1] += np.count_nonzero(weight, axis=1)
            if face == start_face:
                strict[samples] = contribution
                support_count[samples, 0] = np.count_nonzero(weight, axis=1)
    if np.any(strict[:, 3] <= 0.) or np.any(smooth[:, 3] <= 0.):
        raise ValueError('Zero geometric kernel area on a valid receiver')
    return strict[:, :3]/strict[:, 3:], smooth[:, :3]/smooth[:, 3:], support_count


def verify_support():
    vertices = np.array([[0,0,0], [1,0,0], [0,1,0], [1,1,0], [0,0,.02], [1,0,.02], [0,1,.02], [0,0,1.]])
    surface = TriangleSurface(vertices, np.array([[0,1,2], [1,3,2], [4,5,6], [1,0,7]]))
    radius = .1
    points = np.array([[.51,.51,0], [.48,.48,.02], [.5,0,.02]])
    face = np.array([1, 2, 3])
    deposits = np.array([[.48,.48,0], [.5,.02,0]])
    _, smooth, counts = replay(surface, radius, points, surface.normal[face], face, deposits,
                               surface.normal[[0, 0]], np.array([0, 0]), np.ones((2,3)))
    np.testing.assert_array_equal(counts[:, 1], [1,0,0])
    np.testing.assert_array_equal(smooth[1:], 0.)
    p = np.array([[.25,.25,0]])
    np.testing.assert_allclose(surface.kernel_area(0, p, radius), np.pi*radius**2/2., atol=1e-13)
    return {'coplanarAcrossSharedEdgeAccepted': int(counts[0, 1]), 'disconnectedSameInstanceLeak': float(smooth[1].max()),
            'rightAngleCreaseLeak': float(smooth[2].max())}
