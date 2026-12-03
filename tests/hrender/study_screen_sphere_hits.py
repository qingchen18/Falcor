"""Measure raw visible caustic impacts and the reconstructed image on the same curved receiver."""

import argparse
from pathlib import Path
import subprocess

import numpy as np

from analyze_surface_replay import assert_camera, exr, geometry_mask, read_beams, reference_data, relative_l2
from compare_surface_scatter import LUMA
from run_caustic_scanline import command, fixture
from run_fixed_budget_density import DIMENSIONS, OUTPUT, PHOTON_COUNT, RUNTIME, read_json, save_json
from run_surface_replay import CHANNELS, CURVED_ROI
from surface_replay_kernel import footprint_corners


def capture(directory, seed):
    directory.mkdir(parents=True)
    scene, focal = fixture('curved', directory)
    for component in ('combined', 'global', 'caustic'):
        folder = directory/component
        folder.mkdir()
        cmd = command(scene, focal, 'density-filtered', 1., seed, 'curved')
        cmd += ['--headless', '--frames', '1', '--capture-dir', str(folder), '--capture-no-raw',
                '--capture-channels', ','.join(CHANNELS) if component == 'combined' else 'finalOutput',
                '--report', str(folder/'runtime.json'), '--game-statistics-mode', '1']
        cmd += ['--surface-replay-inputs'] if component == 'combined' else [f'--{component}-only']
        save_json(folder/'command.json', cmd)
        with (folder/'console.log').open('wb') as log:
            subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True)


def analyze(directory, reference_dir):
    data = directory/'combined'
    report = read_json(data/'runtime.json')
    if (report['width'], report['height']) != DIMENSIONS or report['sspmNearGuiding']['actualTotalRays'] != PHOTON_COUNT:
        raise ValueError('Unexpected film dimensions or emitted path count')
    source, _, reference_info = reference_data('curved', reference_dir, report)
    records = read_beams(data, report)
    x0, y0, x1, y1 = CURVED_ROI
    region = np.s_[y0:y1, x0:x1]
    h, w = y1-y0, x1-x0
    owner = np.memmap(data/'sspmTerminalSurface.bin', dtype='<u4', mode='r', shape=(*DIMENSIONS[::-1], 2))[region][...,0]
    p = exr(data/'gPosW.exr', 'RGBA', region)
    n = exr(data/'sspmTerminalNormal.exr', 'RGBA', region)
    primary = exr(data/'gDiffuseDepth.exr', 'RGBA', region)
    mask = geometry_mask(p,n,primary,owner) & (owner == owner[h//2,w//2])
    if mask.sum() < h*w*.90:
        raise ValueError('Too little continuous visible sphere in the reference crop')
    py, px = np.where(mask)
    film = np.stack((px+x0+.5,py+y0+.5),axis=-1)
    corners = footprint_corners(p[mask,:3], n[mask,:3], film, report['camera'], DIMENSIONS)
    area = .5*np.linalg.norm(np.cross(corners[:,2]-corners[:,0],corners[:,3]-corners[:,1]),axis=1)
    # The projected center may hit anywhere inside the receiver pixel. Test the front surface
    # and its four-corner world radius to exclude impacts on the back of the sphere.
    radius = np.zeros_like(mask, dtype=float)
    radius[mask] = np.linalg.norm(corners-p[mask,:3][:,None],axis=2).max(axis=1)+2e-5
    projection = np.asarray(report['camera']['viewProjectionIndexedRows'])
    eye = np.asarray(report['camera']['position'])
    mass = np.zeros((h*w,3))
    hits = np.zeros(h*w,dtype='int64')
    for start in range(0, len(records), 131072):
        batch = records[start:start+131072]
        clip = batch['center'] @ projection[:,:3].T + projection[:,3]
        valid = (clip[:,2] > 0) & (clip[:,2] < clip[:,3]) & (batch['owner'] == owner[h//2,w//2])
        batch, clip = batch[valid], clip[valid]
        xy = np.floor((clip[:,:2]/clip[:,3,None]*[.5,-.5]+.5)*DIMENSIONS).astype(int)
        inside = (xy >= [x0,y0]).all(1) & (xy < [x1,y1]).all(1)
        batch = batch[inside]
        x,y = (xy[inside]-[x0,y0]).T
        visible = mask[y,x] & (np.sum((eye-batch['center'])*batch['normal'],axis=1)>0)
        visible &= np.linalg.norm(batch['center']-p[y,x,:3], axis=1) <= radius[y,x]
        ids = y[visible]*w+x[visible]
        hits += np.bincount(ids, minlength=h*w)
        for channel in range(3):
            mass[:,channel] += np.bincount(ids,weights=batch['flux'][visible,channel],minlength=h*w)

    combined = exr(data/'finalOutput.exr', region=region)
    global_frame, caustic_frame = [exr(directory/name/'finalOutput.exr',region=region) for name in ('global','caustic')]
    for name in ('global','caustic'):
        separate = read_json(directory/name/'runtime.json')
        assert_camera(report['camera'],separate['camera'])
        if separate['seed'] != report['seed'] or separate['photonCount'] != PHOTON_COUNT:
            raise ValueError('Unmatched photon budget or seed in the component run')
    emissive = exr(data/'gEmissive.exr',region=region)
    closure = relative_l2((global_frame+caustic_frame-emissive)[mask],combined[mask])
    if closure > .01:
        raise ValueError(f'The component measurements do not close: {closure:.3%}')
    weight = exr(data/'gDiffuseRadianceHitDist.exr',region=region)*exr(data/'gThp.exr',region=region)/np.pi
    raw = global_frame.copy()
    raw[mask] += weight[mask]*mass.reshape(h,w,3)[mask]/area[:,None]
    reference = exr(source)
    np.savez_compressed(directory/'sphere-comparison.npz', reference=reference, screen=combined,
                        rawHitsWithSameGlobal=raw, sphereInterior=mask)
    reference_lit = reference @ LUMA > 1e-5
    near_black = reference_lit & (combined @ LUMA <= 1e-6)
    # Only the same sphere pixels contribute to each pixel/block mean (including silhouette blocks).
    def average(image, side):
        groups = (py//side)*(w//side)+(px//side)
        count = np.bincount(groups)
        return np.stack([np.bincount(groups,weights=image[mask,i])[count>0]/count[count>0] for i in range(3)],axis=1)

    metrics = {}
    for name, image in [('screen',combined),('rawHitsWithSameGlobal',raw),('globalOnly',global_frame)]:
        metrics[name] = {'relativeL2AtBlockSize': {str(s):relative_l2(average(image,s),average(reference,s))
                                                   for s in (1,4,8,16,32)},
                         'meanY':float(np.mean(image[mask] @ LUMA)), 'peakY':float(np.max(image[mask] @ LUMA))}
    return {'seed':report['seed'], 'roi':CURVED_ROI, 'spp':reference_info['spp'], 'beams':len(records),
            'spherePixels':int(mask.sum()), 'acceptedHits':int(hits.sum()),
            'zeroHitFraction':float(np.mean(hits.reshape(h,w)[mask]==0)), 'closureRelativeL2':closure,
            'referenceLitNearBlack':{'crop':int(near_black.sum()),'sphereInterior':int((near_black & mask).sum()),
                                     'interiorWithVisibleHits':int((near_black & mask & (hits.reshape(h,w)>0)).sum())},
            'referenceMeanY':float(np.mean(reference[mask] @ LUMA)),
            'referencePeakY':float(np.max(reference[mask] @ LUMA)), 'estimates':metrics}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=1337)
    parser.add_argument('--reference',type=Path,default=OUTPUT/'SSPM-Surface-Replay-20261112')
    parser.add_argument('--analyze-only',action='store_true')
    args = parser.parse_args()
    folder = args.output.resolve()
    if not folder.is_relative_to(OUTPUT) or folder == OUTPUT:
        parser.error('Use a study directory within project output')
    if not args.analyze_only:
        capture(folder,args.seed)
    save_json(folder/'sphere-hits.json',analyze(folder,args.reference))
