"""Compare full-resolution caustic flux at receiver discontinuities against hardware footprints."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from compare_surface_scatter import LUMA, read, rgba, rgb_error
from run_caustic_scanline import MODES, SIZE, check_camera, command, film_positions, fixture, run
from run_fixed_budget_density import OUTPUT, read_json, save_json
from validate_optical_spans import CONTROL, select


def audit(root, candidate=None, work_mode=48, split_depth=6, roulette=3):
    if candidate is None:
        candidate,_ = select(root)
    directory = root/'receiver-edges'
    directory.mkdir(exist_ok=False)
    scene,focal = fixture('tilt',directory)
    data = {}
    for mode in (CONTROL,candidate):
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            path = Path(temp)
            row,_ = run(directory/mode,command(scene,focal,mode,1.,1337,work_mode=work_mode,split_depth=split_depth,roulette=roulette),mode,1,'quality',path,
                        extra_channels=('gDiffuseDepth','sspmReceiverNormalArea','sspmReceiverSurface'))
            owner = np.fromfile(path/'sspmReceiverSurface.bin','<u4').reshape(*SIZE[::-1],2)[...,0]
            pos = rgba(path/'gDiffuseDepth.exr')
            valid = rgba(path/'sspmReceiverNormalArea.exr')[...,3]>0
            flux = read(path/'sspmGameIndirectHorizontal.exr')
            data[mode] = row,owner,pos,valid,flux
    (ra,owners,pos,valid,a),(rb,other,otherpos,other_valid,b) = (data[m] for m in (CONTROL,candidate))
    check_camera(ra['camera'],rb['camera'])
    np.testing.assert_array_equal(owners,other)
    np.testing.assert_array_equal(valid,other_valid)
    np.testing.assert_allclose(pos,otherpos,rtol=0,atol=1e-6)
    if ra['scanline']['inputFingerprint']!=rb['scanline']['inputFingerprint']:
        raise ValueError('Photon beam inputs differ')
    # Locate the card by its world plane, independently of assigned instance IDs.
    card = valid&(np.abs(pos[...,0]-.29)<2e-4)
    ids,counts = np.unique(owners[card],return_counts=True)
    if counts.size==0 or counts.max()<64:
        raise ValueError('Could not register the physical occluding card')
    card_id = ids[counts.argmax()]
    card &= owners==card_id
    if card_id==np.iinfo('u4').max:
        raise ValueError('The visible card has no photon receiver')
    edge = np.zeros_like(card)
    for d in (1,2,3):
        h,v = (owners[:,d:]!=owners[:,:-d]),(owners[d:]!=owners[:-d])
        edge[:,d:] |= h; edge[:,:-d] |= h; edge[d:] |= v; edge[:-d] |= v
    ay,by = a@LUMA,b@LUMA
    result = dict(cardInstance=int(card_id),inputFingerprint=ra['scanline']['inputFingerprint'],regions={})
    for name,mask in [('card',card),('cardEdge',card&edge),('otherReceiverEdges',~card&edge&valid),
                      ('noPrimaryReceiver',~valid)]:
        if not mask.any():
            raise ValueError(f'Empty edge region {name}')
        result['regions'][name] = dict(pixels=int(mask.sum()),referenceFluxPositive=int((ay[mask]>1e-5).sum()),
                                       newlyLit=int(((ay[mask]<=1e-6)&(by[mask]>1e-5)).sum()),
                                       maximumAbsDeltaY=float(abs(ay[mask]-by[mask]).max()),**rgb_error(a[mask],b[mask]))
    save_json(directory/'edges.json',result)


def saddle_edges(directory,methods):
    """Register the visible error against the actual projected triangle edges of the saddle."""
    camera = read_json(directory/methods[0]/'result.json')['camera']
    meta = read_json(directory/'evidence.json')
    mesh = next(m for m in read_json(directory/'lens-inputs.json')['meshes'] if m['name']==meta['receiver'])
    xy = film_positions(np.asarray(mesh['positions'])+mesh['translation'],camera)-np.asarray(meta['roi'][:2])
    faces = np.asarray(mesh['indices']).reshape(-1,3)
    edges = np.stack((faces,np.roll(faces,-1,axis=1)),axis=-1).reshape(-1,2)
    with np.load(directory/'comparison.npz') as data:
        truth = data['reference']
        visible = data['mask']
        height,width = visible.shape
        distance = np.full((height,width),np.inf)
        for a,b in np.unique(np.sort(edges,axis=1),axis=0):
            start,step = xy[a],xy[b]-xy[a]
            if step@step<1e-12:
                continue
            lo = np.maximum(0,np.floor(np.minimum(xy[a],xy[b])-4).astype(int))
            hi = np.minimum([width,height],np.ceil(np.maximum(xy[a],xy[b])+4).astype(int))
            if np.any(lo>=hi):
                continue
            y,x = np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
            offset = np.stack((x+.5,y+.5),axis=-1)-start
            along = np.clip((offset@step)/(step@step),0,1)
            separation = np.linalg.norm(offset-along[...,None]*step,axis=-1)
            patch = distance[lo[1]:hi[1],lo[0]:hi[0]]
            np.minimum(patch,separation,out=patch)
        y = truth@LUMA
        low = visible & (y<.01*y[visible].max())
        regions = {}
        for name,mask in [('belowOnePercentPeak',low),('withinOnePixelOfEdge',low&(distance<=1.)),
                          ('atLeastThreePixelsFromEdge',low&(distance>=3.))]:
            if mask.sum()<64:
                raise ValueError(f'Insufficient matched saddle pixels in {name}')
            regions[name] = dict(pixels=int(mask.sum()),methods={})
            for method in methods:
                pred = data[method][mask]
                error = rgb_error(truth[mask],pred)
                error['medianLuminanceRatio'] = float(np.median((pred@LUMA)/np.maximum(y[mask],1e-12)))
                regions[name]['methods'][method] = error
    return regions


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--candidate', choices=tuple(m for m in MODES if m != CONTROL))
    parser.add_argument('--work-mode',type=int,default=48)
    parser.add_argument('--split-depth',type=int,default=6)
    parser.add_argument('--roulette',type=int,default=3)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(OUTPUT):
        parser.error('Use the project experiment directory')
    audit(root, args.candidate, args.work_mode, args.split_depth, args.roulette)
