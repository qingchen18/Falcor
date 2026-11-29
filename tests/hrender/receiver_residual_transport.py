"""Paired photon charts and traced references for the fixed-budget receiver experiment."""

import argparse
import hashlib
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np

from fetch_sms_fig18 import FILES, REVISION
from study_six_ray_beams import Crop, DIMENSIONS, OUTPUT, dr, mi, read_json, save_json
from study_six_ray_public import MANIFEST_SHA256, MirrorBranch, camera_for, unit


PREVIOUS = OUTPUT/'SSPM-Six-Ray-Study-20261127'
SLAB = OUTPUT/'SSPM-Paper-Scenes/SMS-2020-Fig18'
RESULTS = OUTPUT/'SSPM-Receiver-Residual-20261128'
REGIONS = {'mirror': (730, 470, 1110, 730), 'slab': (500, 526, 1094, 826)}


def rotation(axis, degrees):
    x,y,z = unit(np.asarray(axis,dtype='f8'))
    skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    angle = np.deg2rad(degrees)
    return np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew@skew)


def slab_camera(root):
    sensor = root.find('sensor')
    rot = np.eye(3)
    for op in sensor.find('transform'):
        axis = [float(op.get(c,0)) for c in 'xyz']
        if op.tag == 'rotate':
            rot = rotation(axis,float(op.get('angle'))) @ rot
        elif op.tag == 'translate':
            eye = np.asarray(axis)
        else:
            raise ValueError(op.tag)
    fov = float(sensor.find("float[@name='fov']").get('value'))
    scale = 1/np.tan(np.deg2rad(fov)/2)
    right,up,forward = rot.T
    basis = np.array([-right*scale*DIMENSIONS[1]/DIMENSIONS[0],up*scale,forward,forward])
    matrix = np.column_stack((basis,-basis@eye))
    archive_path = OUTPUT/'SSPM-Fixed-Budget-S2-20261110/reference-sms-final/reference.json'
    if archive_path.is_file():
        archive = read_json(archive_path)
        rows = [0,1,3]
        np.testing.assert_allclose(matrix[rows],np.asarray(archive['camera']['viewProjectionIndexedRows'])[rows],
                                   rtol=1e-4,atol=1.5e-5)
    return matrix


def obj_points(path):
    return np.asarray([list(map(float,s.split()[1:4])) for s in path.read_text(encoding='utf-8').splitlines()
                       if s.startswith('v ')])


class Transport:
    """Uniform area-light and first-interface area coordinates; exact visibility along the selected chain."""
    def __init__(self, case):
        self.case = case
        if case == 'mirror':
            original = MirrorBranch(PREVIOUS/'slab-and-plane-inputs')
            self.scene,self.floor = original.scene,original.floor
            self.origin,self.du,self.dv = original.mirror_origin,original.du,original.dv
            self.normal,self.area,self.radiance = original.mirror_normal,original.area_product,original.radiance
            self.light_quad,self.light_normal = original.light_quad, original.light_normal
            self.interfaces = (original.mirror,)
            self.ctx = original.ctx
            self.matrix = camera_for(original.source,self.scene,self.floor,0.).mat
            up = re.search(r'^camera\.up = float3\(([^)]+)\)',original.source,re.MULTILINE)
            self.camera_up = np.fromstring(up[1],sep=',')
            self.asset_id = MANIFEST_SHA256
        elif case == 'slab':
            for name,(size,digest) in FILES.items():
                content = (SLAB/name).read_bytes()
                if len(content)!=size or hashlib.sha1(f'blob {size}\0'.encode()+content).hexdigest()!=digest:
                    raise ValueError(f'Changed SMS source file: {name}')
            self.asset_id = REVISION
            xml = ET.parse(SLAB/'slab_pt.xml').getroot()
            scene = {'type':'scene'}
            for shape in xml.findall('shape'):
                path = SLAB/shape.find("string[@name='filename']").get('value')
                obj = {'type':'obj','filename':str(path)}
                glass = shape.find("bsdf[@type='dielectric']/float[@name='int_ior']")
                if glass is not None:
                    obj['bsdf'] = {'type':'dielectric','int_ior':float(glass.get('value'))}
                scene[path.stem] = obj
            # Each transmission must hit its specific plate, even though both have the same BSDF.
            self.scene = mi.load_dict(scene,optimize=False)
            ids = {shape.id():shape for shape in self.scene.shapes()}
            self.floor,self.interfaces = ids['floor'],(ids['plane_2'],ids['plane_1'])
            vertices = obj_points(SLAB/'meshes/plane_2.obj')
            lo,hi = vertices.min(axis=0),vertices.max(axis=0)
            assert hi[2]==lo[2]
            self.origin = mi.Point3f(lo)
            self.du,self.dv = mi.Vector3f(float(hi[0]-lo[0]),0,0),mi.Vector3f(0,float(hi[1]-lo[1]),0)
            self.normal = mi.Normal3f(0,0,-1)
            a,b,c,d = obj_points(SLAB/'meshes/light.obj')
            np.testing.assert_allclose(b+c-a,d)
            self.light_quad = a,b-a,c-a
            light_cross = np.cross(b-a,c-a)
            self.light_normal = mi.Normal3f(unit(light_cross))
            self.area = float(np.linalg.norm(light_cross)*(hi[0]-lo[0])*(hi[1]-lo[1]))
            self.radiance = float(xml.find(".//emitter/spectrum[@name='radiance']").get('value'))
            self.ctx = mi.BSDFContext(mi.TransportMode.Importance)
            self.ctx.type_mask = int(mi.BSDFFlags.DeltaTransmission)
            self.matrix = slab_camera(xml)
            self.camera_up = unit(self.matrix[1,:3])
        else:
            raise ValueError(case)

    def trace(self, light_u, light_v, u, v):
        a,du,dv = (mi.Vector3d(v) for v in self.light_quad)
        emitter = dr.zeros(mi.SurfaceInteraction3f,1)
        emitter.p = mi.Point3f(a+du*mi.Float64(light_u)+dv*mi.Float64(light_v))
        emitter.n = self.light_normal
        target = self.origin+self.du*mi.Float(u)+self.dv*mi.Float(v)
        segment = target-emitter.p
        direction = dr.normalize(segment)
        cos1 = dr.maximum(dr.dot(emitter.n,direction),0)
        cos2 = dr.maximum(dr.dot(self.normal,-direction),0)
        power = self.radiance*self.area*cos1*cos2/dr.squared_norm(segment)
        ray = emitter.spawn_ray_to(target)
        ray.maxt = 10000.
        valid = power>0
        for surface in self.interfaces:
            hit = self.scene.ray_intersect(ray,active=valid)
            valid &= hit.is_valid() & (hit.shape==surface)
            bs,weight = hit.bsdf().sample(self.ctx,hit,.5,mi.Point2f(.5),active=valid)
            outgoing = hit.to_world(bs.wo)
            wi_g,wo_g = dr.dot(hit.n,-ray.d),dr.dot(hit.n,outgoing)
            valid &= (bs.pdf>0) & (wi_g*hit.wi.z>0) & (wo_g*bs.wo.z>0)
            adjoint = dr.abs(hit.wi.z*wo_g/(bs.wo.z*wi_g))
            power *= (.2126*weight[0]+.7152*weight[1]+.0722*weight[2])*adjoint
            ray = hit.spawn_ray(outgoing)
        floor = self.scene.ray_intersect(ray,active=valid)
        valid &= floor.is_valid() & (floor.shape==self.floor) & dr.isfinite(power) & (power>=0)
        return mi.Vector3f(dr.select(valid,floor.p.x,0),dr.select(valid,floor.p.z,0),dr.select(valid,power,-1))


class View(Crop):
    def __init__(self, matrix, rectangle, scene, floor):
        super().__init__({'camera':{'viewProjectionIndexedRows':matrix},'reference':{'roi':rectangle}})
        right, up, forward = matrix[[0,1,3],:3]
        eye = np.linalg.solve(matrix[[0,1,3],:3],-matrix[[0,1,3],3])
        right,up = right/(right@right),up/(up@up)
        # Include the neighbors just outside a scoring window when checking a silhouette.
        x0,y0,x1,y1 = rectangle
        x0,y0,x1,y1 = max(0,x0-1),max(0,y0-1),min(DIMENSIONS[0],x1+1),min(DIMENSIONS[1],y1+1)
        visible = np.zeros((y1-y0,x1-x0),dtype=bool)
        for start in range(y0,y1,96):
            y,x = np.mgrid[start:min(start+96,y1),x0:x1]+.5
            d = forward+(2*x[...,None]/DIMENSIONS[0]-1)*right+(1-2*y[...,None]/DIMENSIONS[1])*up
            ray = mi.Ray3f(mi.Point3f(eye),dr.normalize(mi.Vector3f(d.reshape(-1,3).T.copy())))
            hit = scene.ray_intersect(ray)
            visible[start-y0:start-y0+len(y)] = np.asarray(hit.is_valid() & (hit.shape==floor)).reshape(x.shape)
        h,w = visible.shape
        pad = np.pad(visible,1,constant_values=False)
        inside = np.logical_and.reduce([pad[i:i+h,j:j+w] for i in range(3) for j in range(3)])
        ox,oy = self.lo-(x0,y0)
        self.mask = inside[oy:oy+self.size[1],ox:ox+self.size[0]]

    def index(self, points):
        x,z = mi.Float64(points.x),mi.Float64(points.y)
        def coord(i):
            return x*float(self.mat[i,0])+z*float(self.mat[i,2])+float(self.mat[i,3])
        w = coord(3)
        u = (1+coord(0)/w)*(DIMENSIONS[0]/2)-float(self.lo[0])
        v = (1-coord(1)/w)*(DIMENSIONS[1]/2)-float(self.lo[1])
        valid = (w>0)&(u>=0)&(v>=0)&(u<int(self.size[0]))&(v<int(self.size[1]))
        return mi.UInt32(v)*int(self.size[0])+mi.UInt32(u),valid


def views_for(transport):
    base = transport.matrix
    rows = [0,1,3]
    eye = np.linalg.solve(base[rows,:3],-base[rows,3])
    forward = unit(base[3,:3])
    floor_distance = -eye[1]/forward[1]
    assert floor_distance>0
    views = []
    for frame in range(9):
        yaw = .0875*min(frame,4)
        rot = rotation([0,1,0],yaw)
        # Match the published yaw around global up, then translate along camera right.
        direction = rot@forward
        right = unit(np.cross(direction,transport.camera_up))
        up = np.cross(right,direction)
        basis = np.array([right*np.linalg.norm(base[0,:3]),up*np.linalg.norm(base[1,:3]),direction,direction])
        shift = max(0,frame-4)*floor_distance*np.tan(np.deg2rad(.0875))
        matrix = np.column_stack((basis,-basis@(eye+right*shift)))
        if frame==0:
            matrix = base
        rect = (0,0,*DIMENSIONS) if frame==0 else REGIONS[transport.case]
        views.append(View(matrix,rect,transport.scene,transport.floor))
    archive_path = PREVIOUS/'public-reference-yaw0.35.json'
    if transport.case=='mirror' and archive_path.is_file():
        old = read_json(archive_path)
        np.testing.assert_allclose(views[4].mat,np.array(old['cameraMatrix']),atol=2e-10)
    return views


def empty_fields(views):
    return [dr.zeros(mi.Float64,int(np.prod(view.size))) for view in views]


def deposit(views,fields,points,flux):
    for view,field in zip(views,fields):
        idx,valid = view.index(points)
        dr.scatter_reduce(dr.ReduceOp.Add,field,mi.Float64(flux),idx,valid & (flux!=0))


def arrays(views,fields):
    return [np.asarray(field).reshape(view.shape).copy()*view.mask for view,field in zip(views,fields)]


def reference(transport,views,destination,repeats,fixed_centers=False):
    # The conditional check changes only the emitter integration, keeping the exact same traced branch.
    side = 2048 if fixed_centers else 4096
    if fixed_centers:
        repeats = 64
    seeds = (772319, 918073) if fixed_centers else (173021,390411)
    count = side**2*repeats
    saved = {}
    for half,seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        fields = empty_fields(views)
        for rep in range(repeats):
            for start in range(0,side**2,2**19):
                idx = dr.arange(mi.UInt32,2**19)+dr.opaque(mi.UInt32,start)
                if fixed_centers:
                    ru,rv = (mi.Float(a) for a in rng.random((2,2**19),dtype='f4'))
                    lu,lv = (dr.opaque(mi.Float64,(k+.5)/8) for k in divmod(rep,8))
                else:
                    ru,rv,lu,lv = (mi.Float(a) for a in rng.random((4,2**19),dtype='f4'))
                points = transport.trace(lu,lv, (mi.Float(idx%side)+ru)/side,(mi.Float(idx//side)+rv)/side)
                dr.eval(points)
                deposit(views,fields,points,dr.maximum(points.z,0)/count)
                dr.eval(*fields)
            if (rep+1)%max(2,repeats//8)==0 or rep+1==repeats:
                print(f'{transport.case} reference half {half+1}, {rep+1}/{repeats}',flush=True)
        for i,image in enumerate(arrays(views,fields)):
            saved[f'h{half}v{i}'] = image
    name = 'conditional' if fixed_centers else 'reference'
    np.savez_compressed(destination/(name+'.npz'),**saved)
    save_json(destination/(name+'.json'),{'raysPerHalf':count,'seeds':list(seeds),
              'asset':transport.asset_id,'dimensions':list(DIMENSIONS),'continuousAreaLight':not fixed_centers,
              'scope':'Incident luminance flux, one reflection or two transmissions onto the directly visible floor.'})


def save_views(destination,views):
    save_json(destination/'views.json',[{'matrix':v.mat.tolist(),'lo':v.lo.tolist(),'size':v.size.tolist(),
               'visible':int(v.mask.sum())} for v in views])
    np.savez_compressed(destination/'masks.npz',**{f'v{i}':v.mask for i,v in enumerate(views)})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=('mirror','slab'),required=True)
    parser.add_argument('--repeats',type=int,default=16)
    parser.add_argument('--fixed-centers',action='store_true',help='Independent static check at the 64 candidate light positions.')
    parser.add_argument('--output',type=Path,default=RESULTS)
    args = parser.parse_args()
    if args.repeats<1:
        parser.error('Specify at least one independently jittered grid per half.')
    mi.set_variant('cuda_ad_rgb')
    scene = Transport(args.case)
    cameras = views_for(scene)
    destination = args.output/args.case
    destination.mkdir(parents=True,exist_ok=True)
    if args.fixed_centers:
        reference(scene,cameras[:1],destination,args.repeats,fixed_centers=True)
    else:
        save_views(destination,cameras)
        reference(scene,cameras,destination,args.repeats)
