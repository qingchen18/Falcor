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
    def test_receiver_moments_preserve_neutral_and_saturated_light(self):
        rng = np.random.default_rng(731)
        spectra = np.array([[1,1,1], [1,0,0], [0,1,0], [0,0,1], [.2,.6,.1]], dtype=np.float32)
        rgb = spectra[rng.integers(len(spectra), size=700)] * rng.uniform(.001,1.,(700,1)).astype('f4')
        for group in np.array_split(rgb,13):
            r,g,b = group.T
            base,red,blue = np.column_stack((g,r-g,b-g)).sum(axis=0,dtype='f4')
            np.testing.assert_allclose([base+red,base,base+blue],group.sum(axis=0),rtol=2e-6)

    def test_inscribed_strip_flux_for_rectangle_and_diagonal(self):
        from study_optical_rectangle_budget import optimal_strip_flux

        np.testing.assert_allclose(optimal_strip_flux(np.ones((5, 7)), 4), np.ones(4))
        np.testing.assert_allclose(optimal_strip_flux(np.eye(9), 6), np.arange(1, 7) / 9)

    def test_directional_chart_rows_pack_each_pixel_once(self):
        for width,height in ((1,1),(1,13),(23,1),(13,4),(4,13),(16,16),(23,31)):
            y,x = np.indices((height,width))
            for direction,rows in enumerate((y,x,y-x+width-1,y+x)):
                shorter,longer = sorted((width,height))
                addresses = []
                for k in range(int(rows.max())+1):
                    if direction < 2:
                        base = k*(width if direction==0 else height)
                    elif k < shorter:
                        base = k*(k+1)//2
                    elif k < longer:
                        base = shorter*(shorter+1)//2+(k-shorter)*shorter
                    else:
                        tail = width+height-1-k
                        base = width*height-tail*(tail+1)//2
                    along = (y if direction==1 else x)[rows==k]
                    addresses.extend(base+along-along.min())
                np.testing.assert_array_equal(sorted(addresses),np.arange(width*height))

    def test_forward_cone_clipping_against_direct_disk_samples(self):
        rng = np.random.default_rng(71021)
        t = np.arange(-40,41)
        classes = set()
        for _ in range(1000):
            h = rng.uniform(-2,2,3)
            step = rng.uniform(-.1,.1,3)
            near,far = rng.uniform(-2,2,(2,3))
            rays = h+t[:,None]*step
            target = ((rays[:,0]>np.linalg.norm(rays[:,1:],axis=1)) & (rays@near>=0) & (rays@far>=0))
            admissible = np.ones(len(t),dtype=bool)
            lo,hi = float(t[0]),float(t[-1])
            for axis in ([1.,0.,0.],near,far):
                v,dv = h@axis,step@axis
                if dv>0: lo = max(lo,-v/dv)
                elif dv<0: hi = min(hi,-v/dv)
                elif v<0: admissible[:] = False
            metric = np.array([1.,-1.,-1.])
            a,b,c = (step*metric)@step,2*(step*metric)@h,(h*metric)@h
            disc = b*b-4*a*c
            if disc>0:
                stable = -.5*(b+np.copysign(np.sqrt(disc),b))
                first,last = sorted((stable/a,c/stable))
                if a<0: lo,hi = max(lo,first),min(hi,last)
                elif lo<first: hi = min(hi,first)
                else: lo = max(lo,last)
            elif a<=0: admissible[:] = False
            np.testing.assert_array_equal(admissible & (t>=lo) & (t<=hi),target)
            if target.any():
                classes.add((a>0,rays[0,0]*rays[-1,0]<0))
        self.assertIn((True,True),classes)
        self.assertIn((False,False),classes)

    def test_folded_pyramid_spends_flux_once_on_unequal_receiver_areas(self):
        rng = np.random.default_rng(43177)
        # Two independent surface trees, each with four 2x2 cells of varying pixel area.
        area = rng.uniform(.05,2.,size=(2,16))
        flux = np.zeros((2,16,2,4))
        for surface,pixel,fold in np.ndindex(2,16,2):
            count = (3*pixel+7*fold+surface) % 43
            rgb = rng.uniform(.01,1.,size=(count,3)) * ([15.,.4,1.] if pixel==10 else [1.,2.,3.])
            flux[surface,pixel,fold,:3] = rgb.sum(axis=0)
            flux[surface,pixel,fold,3] = np.square(rgb @ [.2126,.7152,.0722]).sum()
        initial = flux[...,:3].sum(axis=1)
        pixel_area = area.copy()
        retained_densities = []
        while flux.shape[1] > 1:
            power = flux[...,:3] @ [.2126,.7152,.0722]
            effective_count = power**2 / np.maximum(flux[...,3],1e-30)
            t = np.clip((effective_count-8.)/24.,0.,1.)
            weight = (t*t*(3.-2.*t))[...,::-1]
            retained_densities.append(flux[...,:3]*weight[...,None]/area[...,None,None])
            fraction = 1.-weight
            flux[...,:3] *= fraction[...,None]
            flux[...,3] *= fraction**2
            flux = flux.reshape(2,-1,4,2,4).sum(axis=2)
            area = area.reshape(2,-1,4).sum(axis=2)
        density = flux[...,:3]/area[...,None,None]
        for retained in reversed(retained_densities):
            density = np.repeat(density,4,axis=1)+retained
        recovered = (density*pixel_area[...,None,None]).sum(axis=1)
        np.testing.assert_allclose(recovered,initial,rtol=2e-15,atol=1e-12)

    def test_source_normalized_tents_conserve_flux_at_surface_and_image_edges(self):
        child = np.indices((5,7)).reshape(2,-1).T
        parent = np.indices((3,4)).reshape(2,-1).T
        areas = .05+(.1+child[:,0])/(1.+child[:,1])
        parent_owner = parent[:,1]//2
        child_owner = child[:,1]//4
        # Keep only a subset of the second surface at the silhouette.
        child_owner[(child[:,1]==6) & (child[:,0]<4)] = -1
        offset = child[None,:,:]-2*parent[:,None,:]-.5
        weights = np.prod(np.maximum(1.-np.abs(offset)*.5,0.),axis=2)
        weights *= parent_owner[:,None]==child_owner[None,:]
        source_flux = np.random.default_rng(57417).uniform(size=(len(parent),3))
        integrals = weights@areas
        valid = integrals>0
        density = weights[valid].T@(source_flux[valid]/integrals[valid,None])
        for owner in (0,1):
            selected = child_owner==owner
            expected = source_flux[valid & (parent_owner==owner)].sum(axis=0)
            np.testing.assert_allclose(areas[selected]@density[selected],expected,rtol=2e-15)
        np.testing.assert_array_equal(density[child_owner<0],0.)

    def test_shared_receiver_field_partitions_two_folds_at_geometry_edges(self):
        rng = np.random.default_rng(41013)
        pitch = 4
        xy = np.indices((23, 35)).reshape(2, -1).T
        cells = np.indices((6, 9)).reshape(2, -1).T
        owner = (xy[:, 1] > 17).astype(int)
        owner[(xy[:, 0] < 7) & (xy[:, 1] < 13)] = -1
        area = rng.uniform(.01, 2., len(owner))
        area[(owner < 0) | (xy[:, 0] == 21)] = 0.
        node_owner = np.full(len(cells), -1)
        for i, cell in enumerate(cells):
            owners = owner[np.all(xy//pitch == cell, axis=1)]
            if np.all(owners == owners[0]):
                node_owner[i] = owners[0]
        delta = (xy[:, None, :] + .5) / pitch - .5 - cells
        tent = np.prod(np.maximum(0., 1.-abs(delta)), axis=2)
        tent *= (owner[:,None] == node_owner) & (owner[:,None] >= 0) & (area[:,None] > 0.)
        source = rng.uniform(size=(len(owner), 2, 3))
        direct = np.rint(65535*rng.uniform(size=(len(owner),2))).astype(int)
        trust = (tent @ rng.uniform(size=(len(cells), 2)))[:,::-1]
        trust[~np.isclose(tent.sum(axis=1),1.)] = 0.
        pooled = np.rint((65535-direct)*trust).astype(int)
        residual = 65535 - direct - pooled
        self.assertGreater(np.count_nonzero(pooled), 0)
        self.assertGreaterEqual(residual.min(), 0)
        rgb = (source*pooled[...,None]/65535.).sum(axis=1)
        mass, surface_area = tent.T @ rgb, tent.T @ area
        nodes = np.divide(mass, surface_area[:,None], out=np.zeros_like(mass), where=surface_area[:,None]>0.)
        irradiance = tent @ nodes
        np.testing.assert_array_equal(irradiance[area == 0.], 0.)
        for plane in (0, 1):
            mask = owner == plane
            outside_field = source[mask]*((direct[mask]+residual[mask])/65535.)[...,None]
            np.testing.assert_allclose(area[mask]@irradiance[mask]+outside_field.sum(axis=(0,1)),
                                       source[mask].sum(axis=(0,1)), rtol=3e-15)

    def test_shared_line_mass_and_receiver_jacobian(self):
        # A normalized 2D parabolic kernel has principal variances a^2/6, b^2/6.
        for count in (4, 8):
            angles = np.pi * np.arange(1, count + 1) / (count + 1)
            weights = 8 * np.sin(angles)**4 / (3 * (count + 1))
            x = np.cos(angles)
            np.testing.assert_allclose([weights.sum(), weights @ x, weights @ (x*x)], [1, 0, 1/6], atol=1e-14)
        # A planar projective transform has area Jacobian det(H)/w^3.
        h = np.array([[12., 2., 60.], [-1., 7., 48.], [.08, -.03, 1.]])
        def project(p):
            q = h @ np.r_[p, 1.]
            return q[:2] / q[2]
        delta = 1.e-5
        for p in (np.array([.7, .3]), np.array([-.6, .04])):
            jac = np.column_stack([(project(p+d)-project(p-d))/(2*delta) for d in delta*np.eye(2)])
            w = (h @ np.r_[p, 1.])[2]
            np.testing.assert_allclose(np.linalg.det(jac), np.linalg.det(h)/w**3, rtol=1e-9)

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
