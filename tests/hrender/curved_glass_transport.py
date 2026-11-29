"""PBRT Caustic Glass with a controlled area light, physical visibility and independent photon references."""

import argparse
import hashlib
from itertools import product
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from fetch_psms_plane import stage
from receiver_residual_transport import View, dr, mi, reference, rotation, save_views
from run_fixed_budget_density import DIMENSIONS, OUTPUT, ROOT, read_json, save_json
from study_six_ray_public import unit


DEST = OUTPUT / 'SSPM-Curved-Emitter-Transfer-20261128'
ASSETS = OUTPUT / 'SSPM-Paper-Scenes/PBRT-v3-Caustic-Glass'
REVISION = '17b3e49d82a2a7c6cf0e2c5f1de22adc6326dda6'
FILES = {
    'glass.pbrt': '433570c9e94fb9b43443ef392c6163f48094a220f4dac0b84a651318229b3c5d',
    'geometry/mesh_00001.ply': '9a38f3a5117b15dff02ae33b22541a31a806d6913a3d16f80c17df558e695988',
    'geometry/mesh_00002.ply': '71993e7ab6509315ab96881bbe919072f7e58b7e93068bbc752e301d5698cb68',
}
ANGLES = {'small': 1., 'medium': 6., 'wide': 24.}
CONDITIONS = tuple(ANGLES) + tuple(f'{k}-blocked' for k in ANGLES)
MOTION_RECT = (420, 260, 1500, 950)


def prepare_assets():
    upstream = f'https://raw.githubusercontent.com/disini/pbrt-v3-scenes/{REVISION}/caustic-glass/'
    release = ROOT / 'build/windows-vs2022/bin/Release/data/HRender/scenes/caustic-glass'
    for name, digest in FILES.items():
        target = ASSETS / name
        if target.is_file():
            data = target.read_bytes()
        elif (release / name).is_file():
            data = (release / name).read_bytes()
        else:
            with urlopen(upstream + name, timeout=45) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Unexpected PBRT asset content: {name}')
        stage(target, data)


def original_vertices(filename):
    raw = (ASSETS / 'geometry' / filename).read_bytes()
    header, vertices = raw.split(b'end_header\n', 1)
    count = int(header.split(b'element vertex ')[1].splitlines()[0])
    return np.frombuffer(vertices, '<f4', count=6*count).reshape(count, 6)[:, :3].astype('f8')


def quad(center, du, dv):
    mesh = mi.Mesh('occluder', 4, 2)
    params = mi.traverse(mesh)
    params['vertex_positions'] = np.array([center + a*du + b*dv for a,b in
                                          ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5))], 'f4').ravel()
    params['faces'] = np.array([0,1,2,0,2,3], 'u4')
    params.update()
    return mesh


def camera_matrix(eye, forward, up, fov):
    # PBRT LookAt uses cross(up, forward) for camera +x. The film's shorter side sets the FOV.
    right = unit(np.cross(up, forward))
    vertical = np.cross(forward, right)
    focal = 1 / np.tan(np.deg2rad(fov)/2)
    basis = np.array([right*focal*DIMENSIONS[1]/DIMENSIONS[0], vertical*focal, forward, forward])
    return np.column_stack((basis, -basis @ eye))


class Glass:
    def __init__(self, condition):
        if condition not in CONDITIONS:
            raise ValueError(condition)
        self.case = condition
        self.asset_id = f'PBRT-v3-Caustic-Glass/{REVISION}/{condition}'
        angle = ANGLES[condition.split('-')[0]]
        ground = original_vertices('mesh_00002.ply')
        self.floor_y = float(ground[0,1])
        np.testing.assert_array_equal(ground[:,1], self.floor_y)
        shift = np.array([0., -self.floor_y, 0.])
        vertices = original_vertices('mesh_00001.ply') + shift
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        center = (lo+hi)/2
        lamp = np.array([0.,5.,9.]) + shift
        up = np.array([0.,1.,0.])
        axis = unit(center-lamp)
        right = unit(np.cross(up, axis))
        vertical = np.cross(axis, right)
        distance = np.linalg.norm(center-lamp)
        half = distance*np.tan(np.deg2rad(angle)/2)
        self.light_quad = (lamp-half*(right+vertical), 2*half*right, 2*half*vertical)
        self.axis = mi.Normal3f(axis)
        # Preserve the original on-axis luminous intensity, L * panel area, at each size.
        self.intensity = float(np.dot([139.8113403320,118.6366500854,105.3887557983], [.2126,.7152,.0722]))
        # All conditions use the same chart. Perspective extrema over either bounding box occur at corners.
        extent = distance*np.tan(np.deg2rad(max(ANGLES.values()))/2)
        bounds = np.array(list(product(*zip(lo,hi))))
        coords = []
        for a,b in product((-extent,extent),repeat=2):
            src = lamp+a*right+b*vertical
            delta = bounds-src
            projected = src + delta*(distance/(delta@axis))[:,None] - center
            coords.extend(np.column_stack((projected@right, projected@vertical)))
        lower, upper = np.min(coords,axis=0)-1e-4, np.max(coords,axis=0)+1e-4
        size = upper-lower
        self.chart_np = (center+lower[0]*right+lower[1]*vertical, size[0]*right, size[1]*vertical)
        self.chart = tuple(mi.Vector3f(x) for x in self.chart_np)
        self.chart_area = float(np.prod(size))
        self.light = tuple(mi.Vector3f(x) for x in self.light_quad)
        self.eye = np.array([-5.5,7.,-5.5])+shift
        self.forward = unit(np.array([-4.75,2.25,0.])+shift-self.eye)
        self.up = up
        self.matrix = camera_matrix(self.eye,self.forward,up,30.)
        transform = mi.ScalarTransform4f.translate(shift.tolist())
        source = {'type':'scene',
                  'glass':{'type':'ply','filename':str(ASSETS/'geometry/mesh_00001.ply'),'to_world':transform,
                           'bsdf':{'type':'dielectric','int_ior':1.25,'ext_ior':1.}},
                  'floor':{'type':'ply','filename':str(ASSETS/'geometry/mesh_00002.ply'),'to_world':transform}}
        if condition.endswith('-blocked'):
            # Fixed opaque strip halfway to the glass, a quarter of the central projected chart width.
            source['occluder'] = quad((lamp+center)/2, size[0]*.5*.25*right, size[1]*.5*1.25*vertical)
        self.scene = mi.load_dict(source, optimize=False)
        shapes = {s.id():s for s in self.scene.shapes()}
        self.glass, self.floor = shapes['glass'], shapes['floor']
        self.ctx = mi.BSDFContext(mi.TransportMode.Importance)
        self.ctx.type_mask = int(mi.BSDFFlags.DeltaTransmission)
        self.configuration = dict(fullAngleDegrees=angle, panelSide=2*half, nominalDistance=distance,
                                  panelCenter=lamp.tolist(), axis=axis.tolist(), chartOrigin=self.chart_np[0].tolist(),
                                  chartDu=self.chart_np[1].tolist(), chartDv=self.chart_np[2].tolist(),
                                  occluder='same physical strip' if condition.endswith('-blocked') else 'none',
                                  glassTriangles=int(self.glass.primitive_count()), branchDepths=[2,4])

    def launch(self, lu, lv, u, v):
        src = mi.Point3f(self.light[0]+self.light[1]*mi.Float(lu)+self.light[2]*mi.Float(lv))
        end = self.chart[0]+self.chart[1]*mi.Float(u)+self.chart[2]*mi.Float(v)
        delta = end-src
        direction = dr.normalize(delta)
        cos = dr.dot(direction, self.axis)
        power = self.intensity*self.chart_area*dr.maximum(cos,0)**2/dr.squared_norm(delta)
        return mi.Ray3f(src,direction), power

    def transport(self, ray, power, limit):
        result = mi.Vector3f(0,0,-1)
        depth = mi.UInt32(0)
        active = power>0
        for bounces in range(limit+1):
            hit = self.scene.ray_intersect(ray, active=active)
            if bounces>=2 and bounces%2==0:
                on_floor = active & hit.is_valid() & (hit.shape==self.floor)
                result = dr.select(on_floor, mi.Vector3f(hit.p.x,hit.p.z,power), result)
                depth = dr.select(on_floor,bounces,depth)
            if bounces==limit:
                break
            active &= hit.is_valid() & (hit.shape==self.glass)
            bs, weight = hit.bsdf().sample(self.ctx,hit,.5,mi.Point2f(.5),active=active)
            outgoing = hit.to_world(bs.wo)
            wi_g, wo_g = dr.dot(hit.n,-ray.d), dr.dot(hit.n,outgoing)
            active &= (bs.pdf>0) & (wi_g*hit.wi.z>0) & (wo_g*bs.wo.z>0)
            adjoint = dr.abs(hit.wi.z*wo_g/(bs.wo.z*wi_g))
            power *= (.2126*weight[0]+.7152*weight[1]+.0722*weight[2])*adjoint
            active &= dr.isfinite(power) & (power>0)
            ray = hit.spawn_ray(outgoing)
        return result, depth

    def trace(self, lu, lv, u, v):
        return self.transport(*self.launch(lu,lv,u,v),4)[0]

    def views(self):
        result = []
        distance = -self.eye[1]/self.forward[1]
        for i in range(9):
            forward = rotation(self.up,.0875*min(i,4)) @ self.forward
            right = unit(np.cross(self.up,forward))
            eye = self.eye + max(0,i-4)*distance*np.tan(np.deg2rad(.0875))*right
            rect = (0,0,*DIMENSIONS) if i==0 else MOTION_RECT
            result.append(View(camera_matrix(eye,forward,self.up,30.),rect,self.scene,self.floor))
        return result


def make_references(condition, fixed, repeats):
    scene = Glass(condition)
    dest = DEST / condition
    dest.mkdir(parents=True, exist_ok=True)
    views = scene.views()
    if not fixed:
        save_views(dest,views)
        save_json(dest/'scene.json',scene.configuration)
    reference(scene,views[:1] if fixed else views,dest,repeats,fixed_centers=fixed)
    path = dest/('conditional.json' if fixed else 'reference.json')
    meta = read_json(path)
    meta['scope'] = 'Two or four transmissions through the original glass, directly visible floor, incident luminance.'
    save_json(path,meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CONDITIONS, nargs='+', default=CONDITIONS)
    parser.add_argument('--action', choices=('prepare','reference','conditional'), default='prepare')
    parser.add_argument('--repeats',type=int,default=16)
    args = parser.parse_args()
    prepare_assets()
    if args.action!='prepare':
        if args.repeats<1:
            parser.error('Reference repeats must be positive.')
        mi.set_variant('cuda_ad_rgb')
        for name in args.case:
            make_references(name,args.action=='conditional',args.repeats)
