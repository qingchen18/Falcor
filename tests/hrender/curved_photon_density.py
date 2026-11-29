"""Equal-budget surface photon density control; independently vary emitter quadrature and world bandwidth."""

import argparse
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from curved_glass_transport import CONDITIONS, DEST, ROOT, Glass, dr, mi, original_vertices, prepare_assets
from study_finite_pixel_flux import camera, cp
from study_path_allocation import Reconstruction, TIE_SEED
from study_six_ray_beams import DIMENSIONS, PHOTON_COUNT, read_json, save_json


def sample_inputs(seed, paths=PHOTON_COUNT, light_grid=8):
    strata=light_grid**2
    if light_grid<1 or paths<strata or paths%strata:
        raise ValueError('Each light stratum needs an equal positive number of launches.')
    per_site=paths//strata
    data=np.empty((4,paths),'f4')
    table=(ROOT/'Source/HRender/Passes/PathSobolDirections.h').read_text(encoding='utf8')
    words=re.findall(r'\b(0x[0-9a-fA-F]{8})u\b',table)
    directions=np.array([int(x,16) for x in words],dtype='u4').reshape(32,32)[:4]
    indices=np.arange(per_site,dtype='u4')
    gray=indices^(indices>>1)
    base=np.zeros((per_site,4),'u4')
    for bit in range(per_site.bit_length()):
        base[(gray & (1<<bit))!=0] ^= directions[:,bit]
    shifts=np.random.default_rng(seed).integers(0,2**32,size=(strata,4),dtype='u4')
    for site,shift in enumerate(shifts):
        points=((base^shift)>>8).astype('f4') * np.float32(2**-24)
        cell=np.array(divmod(site,light_grid),'f4')
        upper=np.nextafter((cell+1)/light_grid,np.float32(0))
        points[:,:2]=np.minimum((points[:,:2]+cell)/light_grid,upper)
        data[:,site*per_site:(site+1)*per_site]=points.T
    cells=(data[:2]*light_grid).astype('i4')
    if not np.all(np.bincount(light_grid*cells[0]+cells[1],minlength=strata)==per_site):
        raise AssertionError('Light strata do not have equal budgets.')
    return tuple(mi.Float(x) for x in data)


def projection(view):
    matrix=camera(view)
    inverse=np.linalg.inv(matrix)
    w,h=DIMENSIONS
    corners=np.array([[0,0,1],[w,0,1],[w,h,1],[0,h,1]]) @ inverse.T
    if np.any(corners[:,2]<=0):
        raise ValueError('Photon density control requires a finite visible ground-plane footprint.')
    world=corners[:,:2]/corners[:,2,None]
    bounds=[world[:,0].min(),world[:,0].max(),world[:,1].min(),world[:,1].max()]
    return cp.asarray(np.r_[matrix.ravel(),inverse.ravel(),abs(np.linalg.det(inverse)),bounds],dtype='f4')


class PhotonDisk:
    def __init__(self,scene,records,samples,radius=None):
        self.scene,self.samples=scene,samples
        self.cameras=[projection(view) for view in records]
        source=Path(__file__).with_name('receiver_photon_disk.cu').read_text(encoding='utf8')
        self.kernel=cp.RawKernel(source,'photonDisk',options=('--std=c++14',))
        self.image=cp.empty(DIMENSIONS[::-1],'f8')
        if radius is None:
            glass=original_vertices('mesh_00001.ply')
            radius=.01*float(np.ptp(glass[:,[0,2]],axis=0).max())
        self.radius=radius

    def trace(self, emitter):
        lu,lv,u,v=self.samples
        if emitter=='fixed':
            lu,lv=((dr.floor(x*8)+.5)/8 for x in (lu,lv))
        elif emitter!='continuous':
            raise ValueError(emitter)
        # Require a fresh physical launch even with stable sampling dimensions for a static scene.
        points=self.scene.trace(lu,lv,u+dr.opaque(mi.Float,0.),v)
        dr.eval(points)
        dr.sync_thread()
        return cp.stack([cp.from_dlpack(v) for v in (points.x,points.y,points.z)],axis=1)

    def splat(self, photons, view, scale):
        count=len(photons)
        self.image.fill(0.)
        for start in range(0,count,327680):
            end=min(start+327680,count)
            self.kernel(((end-start+127)//128,),(128,),(photons,np.int32(start),np.int32(end),np.int32(count),
                self.cameras[view],np.float32(self.radius*scale),*map(np.int32,DIMENSIONS),self.image))

    def frame(self, emitter, view, scale):
        start=perf_counter()
        photons=self.trace(emitter)
        cp.cuda.get_current_stream().synchronize()
        split=perf_counter()
        self.splat(photons,view,scale)
        cp.cuda.get_current_stream().synchronize()
        end=perf_counter()
        return dict(traceWall=1000*(split-start),filmWall=1000*(end-split),endToEndWall=1000*(end-start))


def disk_check(disk,record):
    # Each isolated, entirely visible photon must integrate to its weight for arbitrary subpixel phases.
    rng=np.random.default_rng(92213)
    sites=np.column_stack((rng.uniform(380,1530,48),rng.uniform(300,901,48),np.ones(48)))
    h=camera(record)
    world=sites @ np.linalg.inv(h).T
    p=np.c_[world[:,:2]/world[:,2,None],np.ones(48)].astype('f4')
    details={}
    for size in (.5,1.,2.):
        mass=[]
        for photon in p:
            disk.splat(cp.asarray(photon[None]),0,size)
            mass.append(float(disk.image.sum()))
        if abs(np.mean(mass)-1)>.012 or max(abs(np.array(mass)-1))>.12:
            raise ValueError(('Photon footprint does not integrate to unit mass.',size,min(mass),max(mass)))
        details[str(size)]=dict(average=float(np.mean(mass)),range=[min(mass),max(mass)])
    return details


def run(case,samples,second_samples,repeats):
    dest=DEST/case
    scene=Glass(case)
    records=read_json(dest/'views.json')
    disk=PhotonDisk(scene,records,samples)
    checks=disk_check(disk,records[0])
    with np.load(dest/'masks.npz') as masks:
        for emitter in ('fixed','continuous'):
            for size in (.5,1.,2.):
                frames={}
                for view in range(9 if size==1. else 1):
                    disk.frame(emitter,view,size)
                    x,y=records[view]['lo']
                    w,h=records[view]['size']
                    a=disk.image[y:y+h,x:x+w].get()*masks[f'v{view}']
                    if not np.isfinite(a).all() or a.min()<0:
                        raise ValueError('Nonfinite or negative flux.')
                    frames[f'v{view}']=a.astype('f4')
                np.savez_compressed(dest/f'disk-{emitter}-h{size:g}.npz',**frames)
        disk.samples=second_samples
        for emitter in ('fixed','continuous'):
            disk.frame(emitter,0,1.)
            image=disk.image.get()*masks['v0']
            np.savez_compressed(dest/f'disk-{emitter}-second-seed.npz',v0=image.astype('f4'))
        disk.samples=samples
    beams={q:Reconstruction(case,q,TIE_SEED,scene=scene,reference_path=dest) for q in (48,64)}
    def frame(name):
        if name in ('fixed','continuous'):
            return disk.frame(name,0,1.)
        policy,order=name.split('-')
        return beams[int(order)].run_frame(policy,0)
    names=('fixed','continuous','boundary-64','pilot-64','pilot-48','predicted-64')
    rng=np.random.default_rng(815401)
    times={n:[] for n in names}
    for cycle in range(3+repeats):
        for name in rng.permutation(names):
            sample=frame(name)
            if cycle>=3:
                times[name].append(sample)
    batches={}
    for name in names:
        dr.kernel_history_clear()
        with dr.scoped_set_flag(dr.JitFlag.KernelHistory,True):
            frame(name)
        rows=[int(k['size']) for k in dr.kernel_history() if k.get('uses_optix',False)]
        if sum(rows)!=PHOTON_COUNT or (name in ('fixed','continuous') and rows!=[PHOTON_COUNT]):
            raise ValueError((name,rows))
        batches[name]=rows
    save_json(dest/'disk.json',dict(worldRadius=disk.radius,seeds=[93181,113197],paths=PHOTON_COUNT,unitMass=checks,
              samples=times,opticalBatches=batches,warmups=3,repeats=repeats,
              gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
              scope='Fresh optical traces through synchronized full caustic film; fixed and continuous share direction samples.'))
    print(case,'photon density',[(n,round(np.median([s['endToEndWall'] for s in r]),2)) for n,r in times.items()],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=CONDITIONS,nargs='+',default=CONDITIONS)
    parser.add_argument('--repeats',type=int,default=17)
    args=parser.parse_args()
    if args.repeats<1:
        parser.error('Positive timing repetitions required.')
    prepare_assets()
    mi.set_variant('cuda_ad_rgb')
    samples=sample_inputs(93181)
    second_samples=sample_inputs(113197)
    for case in args.case:
        run(case,samples,second_samples,args.repeats)
