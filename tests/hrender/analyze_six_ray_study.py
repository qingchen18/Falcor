"""Compare the paired receiver fields with independently sampled linear-light references."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from study_six_ray_beams import CAMERA, INPUT, NODES, Crop, DIMENSIONS, OUTPUT, quadrature, read_json, rel, save_json
from fixed_budget_density import LUMA


METHODS = ('point', 'linear', 'quadratic')


def aperture_counterexample():
    # Unit right triangle, uniform flux, a circular aperture in the source chart.
    # A fully opaque blocker and this aperture give identical responses at all six nodes.
    center, radius = np.array([1/3,1/3]), .1
    assert radius < (1-center.sum())/np.sqrt(2) and np.all(center>radius)
    nodes_inside = np.linalg.norm(NODES-center,axis=1) < radius
    samples = quadrature(256)
    passed = np.linalg.norm(samples-center,axis=1) < radius
    assert not nodes_inside.any()
    return {'nodeHits':int(nodes_inside.sum()),'opaqueVisibleFraction':0.,
            'apertureVisibleFraction':float(np.pi*radius**2/.5),
            'verificationSamples':len(samples),'quadratureVisibleFraction':float(passed.mean())}


def floor_points(matrix, x, y):
    """Intersect film coordinates with y=0 using the actual camera projection."""
    width, height = DIMENSIONS
    h = np.asarray(matrix)[[0, 1, 3]][:, [0, 2, 3]]
    screen = np.stack((2*x/width - 1, 1 - 2*y/height, np.ones_like(x)), axis=-1)
    world = screen @ np.linalg.inv(h).T
    return world[..., :2] / world[..., 2:]


def pixel_areas(matrix, x, y):
    corners = [floor_points(matrix, x+dx, y+dy) for dx, dy in ((0,0),(1,0),(1,1),(0,1))]
    def cross(a, b):
        return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]
    return .5 * np.abs(cross(corners[1]-corners[0], corners[2]-corners[0])
                       + cross(corners[2]-corners[0], corners[3]-corners[0]))


def native_capture(dest, seed):
    from analyze_surface_replay import assert_camera, beam_multiset_hash, exr, read_beams, reference_data
    from run_surface_replay import capture

    archive = CAMERA if seed == 1337 else CAMERA.parent / f'seed-{seed}' / 'lens.json'
    archived = read_json(archive)
    crop = Crop(archived)
    x0,y0 = crop.lo
    x1,y1 = crop.lo + crop.size
    region = np.s_[y0:y1,x0:x1]
    with tempfile.TemporaryDirectory(prefix='native-lens-', dir=dest) as directory:
        root = Path(directory)
        capture('lens', root, seed)
        path = root / 'combined'
        report = read_json(path/'runtime.json')
        assert_camera(report['camera'], archived['camera'])
        ref_path, _, reference_meta = reference_data('lens', root, report)
        reference = exr(ref_path)
        frame = exr(path/'finalOutput.exr',region=region)
        weight = exr(path/'gDiffuseRadianceHitDist.exr',region=region) * exr(path/'gThp.exr',region=region) / np.pi
        field = np.fromfile(path/'surface-replay-terminal.bin',dtype='<f4').reshape(DIMENSIONS[::-1])[region]
        assert np.all(field >= 0) and np.all(weight > 0)
        base = frame - field[...,None]*weight
        beams = read_beams(path,report)
        digest = beam_multiset_hash(beams)
        assert np.array_equal(beams['flux'][:,0],beams['flux'][:,1])
        assert np.array_equal(beams['flux'][:,0],beams['flux'][:,2])
        if np.max(abs(beams['center'][:,1])) > 1e-4 or np.min(beams['normal'][:,1]) < .999:
            raise ValueError('This diagnostic requires a single horizontal receiver.')
        positions = beams['center'][:,[0,2]].astype('f8')
        pixels = crop.project(positions)
        keep = crop.inside(pixels)
        xy = pixels[keep].astype(int)
        ids = xy[:,1]*crop.size[0] + xy[:,0]
        a = np.asarray(crop.mat)[[0,1,3]][:,[0,2,3]]
        w = positions[keep] @ a[2,:2] + a[2,2]
        jacobian = np.prod(DIMENSIONS)/4 * abs(np.linalg.det(a)) / w**3
        density = beams['flux'][keep,0] * jacobian
        def bins(weights=None):
            return np.bincount(ids,weights=weights,minlength=int(np.prod(crop.shape))).reshape(crop.shape)
        counts, flux, squares = bins(), bins(density), bins(density*density)
        effective = np.divide(flux*flux,squares,out=np.zeros_like(flux),where=squares>0)
        point = base + weight*flux[...,None]
        info = {'seed':seed,'paths':report['photonCount'],'bounces':report['photonMaxBounces'],
                'beamCount':len(beams),'beamSha256':digest,'matchesSavedMultiset':digest==archived['beamMultisetSha256'],
                'integrator':reference_meta['integrator'],'referenceSha256':reference_meta['sha256'],
                'spp':reference_meta['spp'],'roi':[int(k) for k in (x0,y0,x1,y1)],'depositsInCrop':int(counts.sum()),
                'emptyPixels':int((counts==0).sum()),'effectiveCountMedian':float(np.median(effective)),
                'relativeRgbL2':{'nativeField':rel(frame,reference),'nativePoints':rel(point,reference)},
                'peakYOverReference':{k:float((v@LUMA).max()/(reference@LUMA).max())
                                      for k,v in [('nativeField',frame),('nativePoints',point)]},
                'meanYOverReference':{k:float((v@LUMA).mean()/(reference@LUMA).mean())
                                      for k,v in [('nativeField',frame),('nativePoints',point)]}}
        del beams
    stem = f'native-{seed}'
    save_json(dest/(stem+'.json'),info)
    np.savez_compressed(dest/(stem+'.npz'),point=point,baseline=frame,reference=reference,effective=effective)
    print(stem, info['relativeRgbL2'], info['matchesSavedMultiset'], flush=True)


def lens_results(root):
    crop = Crop(read_json(CAMERA))
    phase = np.load(root/'mesh-phase0.npz')
    independent = np.load(root/'mesh-phase0.731.npz')
    reference = independent['exact16']
    phys = np.load(OUTPUT/'SSPM-Receiver-Study-20261112/lens/lens-linear-fields.npz')['reference']
    y,x = np.indices(crop.shape)
    area = pixel_areas(crop.mat,x+crop.lo[0],y+crop.lo[1])
    albedo, = [np.array(m['albedo']) for m in read_json(INPUT)['meshes'] if m['ior'] is None]
    incident_to_rgb = albedo / (np.pi*area[...,None])
    def sample_scores(data):
        metrics = {}
        for key in METHODS:
            value = data[key+'8']
            rgb = value[...,None]*incident_to_rgb
            metrics[key] = {'relativeFluxL2':rel(value,reference),'relativeRgbL2FullScene':rel(rgb,phys),
                            'peakYOverFullReference':float((rgb@LUMA).max()/(phys@LUMA).max())}
        return metrics
    return {'meshPhase0':sample_scores(phase),'meshPhase0.37':sample_scores(np.load(root/'mesh-phase0.37.npz')),
            'verifierOrder8vs16':rel(independent['exact8'],reference),'verifierPhase0vsIndependent':rel(phase['exact8'],reference),
            'exactBranchRgbL2FullScene':rel(reference[...,None]*incident_to_rgb,phys),
            'geometryRmsPixels':{k:read_json(root/(k+'-phase0.json'))['orders']['8']['endpointRmsPixels'] for k in ('ideal','mesh')}}


def native_results(root, seed):
    record = read_json(root/f'native-{seed}.json')
    with np.load(root/f'native-{seed}.npz') as data:
        gt = data['reference']
        lum = gt@LUMA
        brightest = lum >= np.quantile(lum,.99)
        groups = {}
        for key,mask in [('brightestPercent',brightest),('rest',~brightest)]:
            groups[key] = {'pixels':int(mask.sum()),'medianEffectiveDeposits':float(np.median(data['effective'][mask])),
                           'fieldRgbL2':rel(data['baseline'][mask],gt[mask]),'pointRgbL2':rel(data['point'][mask],gt[mask])}
        record['spatialGroups'] = groups
    return record


def paired_scores(fields, ref, order):
    mean = (ref['halfA']+ref['halfB'])/2
    norm = np.linalg.norm(mean)
    denom = np.vdot(ref['halfA'],ref['halfB'])
    results = {}
    for method in (*METHODS,'exactShared','exact'):
        val = fields[method+str(order)].astype('f8')
        err_a, err_b = val-ref['halfA'], val-ref['halfB']
        results[method] = {'relativeL2':float(np.linalg.norm(val-mean)/norm),
                           'relativeMseCross':float(np.vdot(err_a,err_b)/denom),
                           'relativeFlux':float(val.sum()/mean.sum())}
    p1, p2 = (fields[name+str(order)].astype('f8') for name in ('linear','quadratic'))
    return {'scores':results,'referenceHalfVsFull':rel(ref['halfA'],mean),
            'p1MinusP2SquaredPerHalf':[float((np.vdot(p1-r,p1-r)-np.vdot(p2-r,p2-r))/denom)
                                       for r in (ref['halfA'],ref['halfB'])]}


def split_sources(root, fields, metadata, reference):
    if read_json(root/'public-mixed-yaw0.json')['nodeHash'] != metadata['nodeHash']:
        raise ValueError('The mixed-node replay used different photons.')
    truth = fields['exact16'].astype('f8')
    mixed = fields['mixedExact16'].astype('f8')
    mixed_points = np.load(root/'public-mixed-yaw0.npz')['mixedPoints']
    exact_endpoints = fields['exactShared16'].astype('f8')
    exact_mixed = exact_endpoints + (mixed-mixed_points)
    actual = (reference['halfA']+reference['halfB'])/2
    estimates = {'quadratic':fields['quadratic16'],'exactPositions':exact_endpoints,
                 'exactPositionsAndMixed':exact_mixed,'exactFullAndMixedPoints':truth-mixed+mixed_points,
                 'allRetraced':truth}
    return {'fluxShareOfMixed':float(mixed.sum()/truth.sum()),
            'relativeL2ToConditional':{k:rel(v,truth) for k,v in estimates.items()},
            'relativeL2ToIndependent':{k:rel(v,actual) for k,v in estimates.items()}}


def boundary_candidates(fields, boundary, order):
    suffix = str(order)
    points = boundary['mixedPoints']
    return {mode+'_'+name+suffix:fields[mode+suffix].astype('f8') - points + boundary[name+suffix]
            for mode in ('linear','quadratic') for name in ('localChildren','massMoment')}


def boundary_scores(candidates, reference):
    a,b = reference['halfA'],reference['halfB']
    mean = (a+b)/2
    return {k:{'relativeL2':rel(v,mean),'relativeFlux':float(v.sum()/mean.sum()),
               'relativeL2PerHalf':[rel(v,a),rel(v,b)]} for k,v in candidates.items()}


def motion(root, previous, current, ref0, ref1, order, methods):
    """Compare yaw poses at common floor points, subtracting the reference's footprint change."""
    mats = [np.array(read_json(root/f'public-reference-yaw{yaw}.json')['cameraMatrix']) for yaw in ('0','0.35')]
    width,height = DIMENSIONS
    old_crop = Crop({'camera':{'viewProjectionIndexedRows':mats[0]},'reference':{'roi':[0,0,width,height]}})
    y,x = np.nonzero(ref1['visible'])
    floor = floor_points(mats[1],x+.5,y+.5)
    pixel = old_crop.project(floor)-.5
    ij = np.floor(pixel).astype(int)
    a,b = ij.T
    inside = (a>=0)&(a+1<width)&(b>=0)&(b+1<height)
    y,x,a,b,pixel = (u[inside] for u in (y,x,a,b,pixel))
    valid = np.logical_and.reduce([ref0['visible'][b+dy,a+dx] for dx,dy in ((0,0),(0,1),(1,0),(1,1))])
    y,x,a,b,pixel = (u[valid] for u in (y,x,a,b,pixel))
    dx,dy = pixel.T-(a,b)
    old_areas = [pixel_areas(mats[0],a+ox,b+oy) for ox,oy in ((0,0),(1,0),(0,1),(1,1))]
    new_area = pixel_areas(mats[1],x,y)
    def change(old, new):
        # Convert collected pixel flux to area-averaged irradiance before interpolation.
        samples = [old[b+oy,a+ox]/area for (ox,oy),area in zip(((0,0),(1,0),(0,1),(1,1)),old_areas)]
        warped = ((1-dx)*(1-dy)*samples[0]+dx*(1-dy)*samples[1]
                  +(1-dx)*dy*samples[2]+dx*dy*samples[3])
        return new[y,x]/new_area - warped
    delta_a = change(ref0['halfA'],ref1['halfA'])
    delta_b = change(ref0['halfB'],ref1['halfB'])
    true_change = .5*(delta_a+delta_b)
    denom = np.linalg.norm(.5*(ref1['halfA'][y,x]+ref1['halfB'][y,x])/new_area)
    def score(delta):
        return float(np.linalg.norm(delta-true_change)/denom)
    return {'matchedFloorPixels':len(x),'referenceHalfVsFullChange':score(delta_a),
            'relativeResidual':{k:score(change(previous[k+str(order)], current[k+str(order)])) for k in methods}}


def figure(root, fields, reference, redistributed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import PowerNorm

    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.is_file():
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    native = np.load(root/'native-1337.npz')
    report = read_json(root/'native-1337.json')
    crop = report['roi']
    truth = native['reference'] @ LUMA
    py, px = np.unravel_index(truth.argmax(), truth.shape)
    fig, ax = plt.subplots(2, 3, figsize=(12,7.1), layout='constrained', height_ratios=[1,1.02])
    scale = PowerNorm(.33,vmin=0,vmax=truth.max())
    for axis,img,title in zip(ax[0,:2],(native['baseline']@LUMA,native['point']@LUMA),
                              ('同批光束 · 256 网格重建','同批光束 · 直接落入像素')):
        axis.imshow(img,norm=scale,cmap='inferno',interpolation='nearest')
        axis.axhline(py,linestyle=':',color='white',alpha=.5,lw=.8)
        axis.set_title(title)
        axis.set_axis_off()
    axis = ax[0,2]
    for k,label,col in [('reference','32,768 spp 光追','#20364a'),('point','直接落点','#007a72'),('baseline','256 网格','#c56840')]:
        axis.plot(np.arange(truth.shape[1])+crop[0],(native[k]@LUMA)[py]/truth.max(),color=col,label=label,lw=1.7)
    axis.set_xlim(crop[0]+px-13,crop[0]+px+13)
    axis.set_xlabel('屏幕 x 坐标（像素）')
    axis.set_ylabel('相对参考峰值')
    axis.set_title('穿过玻璃球焦点的亮度剖面')
    axis.legend(frameon=False,fontsize=8)
    # Pick the brightest fixed-size window according to the independent reference alone.
    mean = (reference['halfA']+reference['halfB'])/2
    h,w = 200,320
    ii = np.pad(mean.cumsum(axis=0).cumsum(axis=1),((1,0),(1,0)))
    energy = ii[h:,w:]-ii[:-h,w:]-ii[h:,:-w]+ii[:-h,:-w]
    top,left = np.unravel_index(energy.argmax(),energy.shape)
    window = np.s_[top:top+h,left:left+w]
    scale = PowerNorm(.45,vmin=0,vmax=float(np.percentile(mean[window],99.8)))
    for axis,img,title in zip(ax[1],(fields['quadratic16'],redistributed,mean),
                              ('二次插值 · 混合命中时回退到点','同一内区 · 按有效落点分摊通量','独立追踪参考')):
        axis.imshow(img[window],norm=scale,cmap='inferno',interpolation='nearest')
        axis.set_title(title)
        axis.set_axis_off()
    fig.suptitle('上排  玻璃球焦点与原生光束      /      下排  公开镜面场景的地面焦散',fontsize=15)
    fig.savefig(root/'six-ray-comparison.png',dpi=145)
    plt.close(fig)
    return [int(left),int(top),int(left+w),int(top+h)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--capture-seeds', type=int, nargs='+')
    parser.add_argument('--reference-dir',type=Path,help='Independent public-scene reference at both camera poses')
    args = parser.parse_args()
    root = args.output
    if args.capture_seeds:
        for seed in args.capture_seeds:
            native_capture(root,seed)
        return
    original = np.load(root/'public-yaw0-q16.npz')
    moved = np.load(root/'public-yaw0.35-q8.npz')
    ref_dir = args.reference_dir or root
    ref0 = dict(np.load(ref_dir/'public-reference-yaw0.npz'))
    ref1 = dict(np.load(ref_dir/'public-reference-yaw0.35.npz'))
    m0,m1 = (read_json(root/f'{name}.json') for name in ('public-yaw0-q16','public-yaw0.35-q8'))
    assert m0['nodeHash'] == m1['nodeHash'] and m0['emitted'] == m1['emitted'] == 2600000
    for yaw,fields,record,ref in (('0',original,m0,ref0),('0.35',moved,m1,ref1)):
        np.testing.assert_array_equal(fields['visible'],ref['visible'])
        ref_record = read_json(ref_dir/f'public-reference-yaw{yaw}.json')
        np.testing.assert_array_equal(record['cameraMatrix'],ref_record['cameraMatrix'])
        assert record['sceneManifestSha256'] == ref_record['sceneManifestSha256']
    boundary0,boundary1 = (np.load(root/f'public-mixed-yaw{yaw}.npz') for yaw in ('0','0.35'))
    for yaw in ('0','0.35'):
        assert read_json(root/f'public-mixed-yaw{yaw}.json')['nodeHash'] == m0['nodeHash']
    front16 = boundary_candidates(original,boundary0,16)
    front8 = boundary_candidates(original,boundary0,8)
    turned8 = boundary_candidates(moved,boundary1,8)
    original_motion = {**front8, **{m+'8':original[m+'8'] for m in METHODS}}
    moved_motion = {**turned8, **{m+'8':moved[m+'8'] for m in METHODS}}
    variants = [k.removesuffix('8') for k in original_motion]
    summary = {'lens':lens_results(root),'native':[native_results(root,s) for s in (1337,2347)],
               'apertureCounterexample':aperture_counterexample(),
               'public':{'front':{str(q):paired_scores(original,ref0,q) for q in (4,8,16)},
                         'turned8':paired_scores(moved,ref1,8),'motion8':motion(ref_dir,original_motion,moved_motion,ref0,ref1,8,variants),
                         'errorSources16':split_sources(root,original,m0,ref0),
                         'boundaryFront16':boundary_scores(front16,ref0),'boundaryFront8':boundary_scores(front8,ref0),
                         'boundaryMoved8':boundary_scores(turned8,ref1),
                         'allSixMissedFluxFraction':float(boundary0['hiddenExact16'].sum()/original['exact16'].sum(dtype='f8')),
                         'nodesSha256':m0['nodeHash'],'assetsSha256':m0['sceneManifestSha256'],
                         'referenceRays':2*read_json(ref_dir/'public-reference-yaw0.json')['raysPerHalf']}}
    if ref_dir.resolve() != root.resolve():
        low = np.load(root/'public-reference-yaw0.npz')
        old_mean, new_mean = (low['halfA']+low['halfB'])/2, (ref0['halfA']+ref0['halfB'])/2
        summary['public']['referenceRefinement'] = {'startingRays':2*read_json(root/'public-reference-yaw0.json')['raysPerHalf'],
                                                   'relativeL2Change':rel(old_mean,new_mean),
                                                   'meanFluxRatio':float(old_mean.sum()/new_mean.sum())}
    summary['public']['figureCrop'] = figure(root,original,ref0,front16['quadratic_massMoment16'])
    save_json(root/'ablation-summary.json',summary)


if __name__ == '__main__':
    main()
