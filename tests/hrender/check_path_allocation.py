"""Independent polynomial, physical receiver and equal-budget checks for the allocation study."""

import numpy as np

from path_allocation_geometry import DEST, FOLD, heldout_views
from study_finite_pixel_flux import cp, launch
from study_path_allocation import GRIDS, I, LIGHTS, Reconstruction, grid_trace, interior_trace, row_selection
from study_receiver_residual import CHILDREN
from study_six_ray_beams import DIMENSIONS, NODES, dr, mi, save_json


def polynomial_check(study):
    dims=(3,5)  # Both odd; exercises nonaligned last coarse row and column in either orientation.
    cells=8*np.prod(dims)
    count=LIGHTS*cells
    rng=np.random.default_rng(319)
    uv=rng.random((count,2))
    uv=np.where(uv.sum(axis=1)[:,None]>1,1-uv,uv)
    bary=np.column_stack((1-uv.sum(axis=1),uv))
    local=np.arange(cells)
    corners=NODES[CHILDREN[local%4]]
    grids,queries,centers=[],[],[]

    def analytic(u,v):
        return np.stack((u+.25*v+.5*u*v,v+.125*u*u,1+.3*u+.5*v),axis=-1).reshape(-1,3)

    for light in range(LIGHTS):
        rows,cols=dims if (light//8+light%8)%2==0 else dims[::-1]
        x,y=np.indices((2*rows+1,2*cols+1))
        grids.append(analytic(x/(2*rows),y/(2*cols)))
        lower=np.array(np.divmod(local//8,cols)).T
        upper=((local//4)%2)[:,None]
        for coords,targets in ((bary[light*cells:(light+1)*cells],queries),(np.ones((cells,3))/3,centers)):
            pos=(lower+upper+(1-2*upper)*np.einsum('ij,ijk->ik',coords,corners))/[rows,cols]
            targets.append(analytic(*pos.T))
    nodes,truth,mid=[cp.asarray(np.concatenate(a),dtype='f4') for a in (grids,queries,centers)]
    keys=study.rank_cells(nodes,dims,'predicted')
    max_score=float((keys>>np.uint64(32)).astype('u4').view('f4').max())
    if max_score>1.e-5:
        raise AssertionError(f'Coarse and fine evaluations disagree on an exact quadratic: {max_score}')
    matrix=cp.asarray([[[90,0,100],[0,90,100],[0,0,1]]]*2,dtype='f4')
    maxima=[]
    for refined in (False,True):
        patches=study.build(nodes,mid,dims,refined)
        out=cp.empty((count,4),'f4')
        launch(study.probe,count,(nodes,patches,truth,cp.asarray(uv,dtype='f4'),matrix,np.uint64(0),
                                  *map(I,dims),I(count),I(1),out))
        error=out.get()
        assert np.min(error[:,1])>=0 and error[:,1].max()<.0001 and error[:,3].max()==0
        maxima.append(float(error[:,1].max()))
    return {'childrenWithIndependentCoordinates':int(count),'maxPredictedLoss':max_score,
            'maxFilmErrorPxWithoutAndWithTrueCenters':maxima}


def geometry_check(study):
    # Reproject actual camera-ray intersections, independently of source-space beam reconstruction.
    scene=study.scene
    rows=[]
    for view in heldout_views(scene)[::4]:
        mat=view.mat
        eye=np.linalg.solve(mat[[0,1,3],:3],-mat[[0,1,3],3])
        right,up,forward=mat[[0,1,3],:3]
        right,up=right/(right@right),up/(up@up)
        y,x=np.nonzero(view.mask[::7,::7])
        x,y=x*7,y*7
        fx,fy=x+view.lo[0]+.5,y+view.lo[1]+.5
        ray_dirs=forward+(2*fx/DIMENSIONS[0]-1)[:,None]*right+(1-2*fy/DIMENSIONS[1])[:,None]*up
        hit=scene.scene.ray_intersect(mi.Ray3f(mi.Point3f(eye),dr.normalize(mi.Vector3f(ray_dirs.T.copy()))))
        assert np.asarray(hit.is_valid() & (hit.shape==scene.floor)).all()
        matrix_error=np.max(np.abs(np.asarray(hit.p.y)+FOLD*np.abs(np.asarray(hit.p.x))))
        assert matrix_error<2.e-5
        indices,valid=view.index(mi.Vector3f(hit.p.x,hit.p.z,1))
        assert np.asarray(valid).all() and np.array_equal(np.asarray(indices),y*view.size[0]+x)
        sides=np.bincount((np.asarray(hit.p.x)>=0).astype('i4'),minlength=2)
        assert np.all(sides>0)
        rows.append({'visiblePointsPerFace':sides.tolist(),'maxHeightDeviation':float(matrix_error)})
    return rows


def budget_check(study):
    dims=GRIDS['80']
    total=8*np.prod(dims)
    pilots=study.pilots.ids.get()
    assert len(pilots)==2*total and len(np.unique(pilots))==len(pilots)
    nodes=grid_trace(study.scene,dims)
    observation=interior_trace(study.scene,dims,study.pilots.ids)
    rows={}
    for shuffled in (False,True):
        tail=study.pilots.allocate(study,nodes,observation,dims,8102,shuffled).get()
        ids=np.concatenate((pilots,tail))
        per=np.bincount(ids//total,minlength=64)
        assert len(tail)==390048 and len(np.unique(ids))==518528 and (per==8102).all()
        rows[str(shuffled)]={'pilot':len(pilots),'allocated':len(tail),'perEmitter':int(per[0])}
    return rows


def boundary_control_check(study):
    dims=GRIDS['80']
    nodes=grid_trace(study.scene,dims)
    results={}
    for name in ('uniform','boundary'):
        slow=row_selection(study.rank_cells(nodes,dims,name),8102)
        fast=study.pick(nodes,dims,name,8102,None)
        np.testing.assert_array_equal(cp.sort(slow).get(),cp.sort(fast).get())
        results[name]=len(fast)
    return results


if __name__=='__main__':
    mi.set_variant('cuda_ad_rgb')
    study=Reconstruction('fold',64,4099)
    results={'polynomial':polynomial_check(study),'receiver':geometry_check(study),'selection':budget_check(study)}
    results['fastVsSortedIDs']={'fold':boundary_control_check(study)}
    for scene in ('mirror','slab'):
        results['fastVsSortedIDs'][scene]=boundary_control_check(Reconstruction(scene,64,4099))
    save_json(DEST/'checks.json',results)
    print(results)
