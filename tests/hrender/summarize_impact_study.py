"""Audit the fixed-budget impact study and plot like-for-like reference crops and window measurements."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_surface_replay import exr, reference_data, relative_l2
from compare_surface_scatter import LUMA, crop
from run_caustic_scanline import MODES, check_camera
from run_fixed_budget_density import DIMENSIONS, PHOTON_COUNT, read_json, save_json, sha256
from run_surface_scatter import percentiles, verify_game_settings
from study_lattice_spans import study as lattice_span_study
from study_screen_band_impacts import reprojected_motion
from summarize_visible_cells import focus_shape


BASE = 'density-filtered'
METHODS = (BASE,'held-out-hits','impact-pyramid','residual-pyramid','tent-pyramid')
FIGURE_MODES = (BASE,'held-out-hits','residual-pyramid','tent-pyramid')
TITLES = {BASE:'Previous preset','held-out-hits':'Impacts + ellipses','impact-pyramid':'Impact pyramid',
          'residual-pyramid':'Conserved box','tent-pyramid':'Conserved tent'}


def brightness_bands(image, reference):
    # Assign pixels from the reference alone so all methods are measured on the same areas.
    luminance = reference @ LUMA
    peak = float(luminance.max())
    bands = {}
    total_energy = float(np.square(reference.astype('f8')).sum())
    squared_error = np.square(image.astype('f8') - reference)
    total_error = float(squared_error.sum())
    for name, mask in (('belowOnePercent',luminance < .01*peak),
                       ('oneToTenPercent',(luminance >= .01*peak) & (luminance < .1*peak)),
                       ('aboveTenPercent',luminance >= .1*peak)):
        if np.any(mask):
            bands[name] = {'pixels':int(mask.sum()),'relativeL2':relative_l2(image[mask],reference[mask]),
                           'referenceSquaredRgbShare':float(np.square(reference[mask].astype('f8')).sum()/total_energy),
                           'squaredErrorShare':float(squared_error[mask].sum()/total_error) if total_error else 0.,
                           'meanLuminanceBias':float(((image[mask]-reference[mask])@LUMA).mean())}
    return bands


def grid_edges(directory,reference):
    # Screen-grid jumps in the residual relative to the same-camera traced image.
    result = {}
    with np.load(directory/'room-details.npz') as regions:
        for name in ('box','wall','floor'):
            x,y,width,height = regions[name+'XYWH'].tolist()
            residual = (regions[name]-crop(reference,(x,y,width,height))) @ LUMA
            dx,dy = np.abs(np.diff(residual,axis=1)),np.abs(np.diff(residual,axis=0))
            result[name] = levels = {}
            for stride in (8,16):
                xb = (x+np.arange(1,width))%stride == 0
                yb = (y+np.arange(1,height))%stride == 0
                boundary = np.r_[dx[:,xb].ravel(),dy[yb].ravel()].mean()
                interior = np.r_[dx[:,~xb].ravel(),dy[~yb].ravel()].mean()
                levels[stride] = dict(meanAbsErrorJumpAtBoundary=float(boundary),meanAbsErrorJumpElsewhere=float(interior),
                                      boundaryOverInterior=float(boundary/max(interior,1e-20)))
    return result


def finite_pixel_ellipse(aspect, rows_per_pixel, angle=0.):
    # Equal flux and area at every aspect ratio. Integrate the parabolic kernel
    # analytically along x and with midpoint quadrature inside each film row.
    major = 4. * np.sqrt(aspect)
    minor = 4. / np.sqrt(aspect)
    centers = np.arange(-20,21,dtype=float)
    subrows = (np.arange(rows_per_pixel)+.5)/rows_per_pixel-.5
    y = (centers[:,None]+subrows).reshape(-1,1)
    # Complete the square in x for a rotated ellipse.
    c,s = np.cos(angle),np.sin(angle)
    xx = (c/major)**2+(s/minor)**2
    xy = c*s*(1./major**2-1./minor**2)
    x_center = -y*xy/xx
    height = np.maximum(0.,1.-y**2/(major**2*minor**2*xx))
    edge = np.sqrt(height/xx)
    left = np.clip(centers-.5-x_center,-edge,edge)
    right = np.clip(centers+.5-x_center,-edge,edge)
    integral = height*(right-left)-xx*(right**3-left**3)/3.
    mass = integral.reshape(len(centers),rows_per_pixel,-1).mean(axis=1)
    return mass * (2./(np.pi*major*minor))


def angular_basis_errors(aspect):
    # The two neighbouring directions may use even the best convex weight
    # measured against the exact pixel-integrated target. This is an oracle.
    samples = 128
    images = [finite_pixel_ellipse(aspect,32,np.pi*i/samples) for i in range(samples)]
    result = {}
    for directions in (4,8,16,32):
        step = samples//directions
        feasible,oracle = [],[]
        for i,target in enumerate(images):
            start = (i//step)*step
            a = images[start]
            difference = images[(start+step)%samples]-a
            fraction = (i-start)/step
            best = np.clip(np.sum((target-a)*difference)/np.sum(difference**2),0.,1.)
            feasible.append(relative_l2(a+fraction*difference,target))
            oracle.append(relative_l2(a+best*difference,target))
        result[directions] = dict(sampledMaxLinear=float(max(feasible)),sampledMaxOracle=float(max(oracle)),
                                  medianLinear=float(np.median(feasible)))
    return result


def optical_ambiguity(destination):
    metrics = {}
    for aspect in (1,2,4,8,16):
        horizontal = finite_pixel_ellipse(aspect,128)
        vertical = horizontal.T
        midpoint = (horizontal+vertical)/2.
        bound = relative_l2(horizontal,vertical)/2.
        np.testing.assert_allclose([relative_l2(midpoint,horizontal),relative_l2(midpoint,vertical)],bound,atol=1e-12)
        coarse = finite_pixel_ellipse(aspect,32)
        metrics[aspect] = dict(worstCaseLowerBoundRelativeL2=bound,flux=float(horizontal.sum()),
                               quadrature32To128=relative_l2(coarse,horizontal))
        if aspect>1:
            metrics[aspect]['angularBasis128Orientations'] = angular_basis_errors(aspect)
        if aspect==8:
            fig,axes = plt.subplots(1,3,figsize=(8.7,2.8),layout='constrained')
            for ax,array,title in zip(axes,(horizontal,vertical,midpoint),
                                      ('Horizontal 8:1 footprint','Vertical 8:1 footprint','Best common estimate')):
                ax.imshow(array[7:-7,7:-7],cmap='magma',vmin=0,vmax=horizontal.max(),interpolation='nearest')
                ax.set_title(title,fontsize=11)
                ax.set_axis_off()
            fig.savefig(destination,dpi=150,facecolor='white')
            plt.close(fig)
    return metrics


def engine_controls(root,build,mask,truth):
    controls = {}
    for label in ('quality','window-1','window-2'):
        path = root/'engine-controls'/label
        batch = read_json(path/'summary.json')
        if (batch['executableSha256'],batch['shaderSha256'],batch['includeSha256']) != build:
            raise ValueError(f'Different renderer-control build in {path}')
        cases = controls[label] = {}
        for case,entries in batch['cases'].items():
            comparison = root/('final-quality' if label=='quality' else label)/case/BASE
            anchor = read_json(comparison/'result.json')
            methods = cases[case] = {}
            for mode in ('classic','o256'):
                directory = path/case/mode
                run = read_json(directory/'result.json')
                args = read_json(directory/'command.json')
                check_camera(run['camera'],anchor['camera'])
                if (not run['success'] or (run['width'],run['height'])!=DIMENSIONS or run['photonCount']!=PHOTON_COUNT
                        or run['photonMaxBounces']!=24 or run['denoise'] or run['vrEnabled'] or run['seed']!=anchor['seed']
                        or '--regenerate-every-frame' not in args):
                    raise ValueError(f'Unmatched renderer control in {directory}')
                if mode=='o256':
                    verify_game_settings(run,mode)
                else:
                    s = run['sspm']
                    if run['renderer']!='sspm' or s['analyticPhotons']+s['emissivePhotons']!=PHOTON_COUNT:
                        raise ValueError(f'Invalid classic renderer in {directory}')
                entry = entries[mode]
                kept = methods[mode] = {k:entry[k] for k in ('frameMs','medianFps','sampleCount','offlineRoomFrame','offlineFocus')
                                        if k in entry}
                if label.startswith('window') and (run['snapshot'] or kept['sampleCount']!=95):
                    raise ValueError(f'Incomplete moving-window control in {directory}')
                if (directory/'curved-linear.npz').is_file():
                    with np.load(directory/'curved-linear.npz') as data:
                        kept['sphereInteriorRelativeL2'] = relative_l2(data['image'][mask],truth)
    return controls


def cornell_motion(directory,measured,methods=METHODS):
    regions = {}
    for name in ('box','wall','floor'):
        path = directory/f'{name}-world-motion.npz'
        row = regions[name] = {'samplesSha256':sha256(path),'methods':{}}
        with np.load(path) as data:
            frames = data['frames']
            pairs = np.asarray(measured[name]['movingFramePairs'])
            indices = np.searchsorted(frames,pairs)
            np.testing.assert_array_equal(frames[indices],pairs)
            row['points'] = len(data['world'])
            if row['points'] != measured[name]['matchedPoints']:
                raise ValueError(f'Different matched geometry in {name}')
            for mode in methods:
                samples = data[mode].astype(float)
                delta = samples[indices[:,1]]-samples[indices[:,0]]
                dy = delta@LUMA
                chroma = delta[...,[0,2]]-dy[...,None]
                p95 = float(np.percentile(abs(dy),95))
                np.testing.assert_allclose(p95,measured[name]['movingP95AbsDeltaY'][mode],rtol=1e-4,atol=3e-7)
                row['methods'][mode] = dict(luminanceP95=p95,chromaP95=float(np.percentile(np.linalg.norm(chroma,axis=-1),95)))
    return regions


def summarize(root,box,exploration=()):
    sphere = root.parent/'SSPM-Shared-Film-20261130/sphere-native'
    sphere_run = read_json(sphere/'combined/runtime.json')
    with np.load(sphere/'sphere-comparison.npz') as previous:
        mask = previous['sphereInterior']
        truth = previous['reference'][mask]
        cpu = previous['rawHitsWithSameGlobal'][mask]
    result = {'dimensions':DIMENSIONS,'photonPaths':PHOTON_COUNT,'maxBounces':24,
              'spherePixels':int(mask.sum()),'sphereCpuImpactRelativeL2':relative_l2(cpu,truth),'runs':{}}
    result['inputs'] = read_json(root/'inputs.json')
    if sha256(box) != result['inputs']['cornellReferenceSha256']:
        raise ValueError('Cornell radiance reference differs from native validation')
    room_reference = exr(box)
    reference_dir = root.parent/'SSPM-Surface-Replay-20261112'
    batches = [(path.parent.name,path) for path in sorted(root.glob('*/summary.json'))]
    for pilot in exploration:
        batches += [(pilot.name+'/'+path.parent.name,path) for path in sorted(pilot.glob('*/summary.json'))]
    for label,path in batches:
        batch = read_json(path)
        if batch['resolution'] != list(DIMENSIONS) or batch['photonCount'] != PHOTON_COUNT or batch['maxBounces'] != 24:
            raise ValueError(f'Changed comparison budget in {path}')
        row = {'phase':batch['phase'],'modes':batch['modes'],'seed':batch['seeds'],'workMode':batch['workMode'],
               'summarySha256':sha256(path),'exeSha256':batch['executableSha256'],
               'shaderSha256':batch['shaderSha256'],'includes':batch['includeSha256'],'cases':{}}
        result['runs'][label] = row
        for case,raw in batch['cases'].items():
            target = row['cases'][case] = {}
            for mode in batch['modes']:
                directory = path.parent/case/mode
                runtime = read_json(directory/'result.json')
                game = runtime['gameS2']
                if not (runtime['success'] and runtime['seed'] in batch['seeds']
                        and (runtime['width'],runtime['height']) == DIMENSIONS and runtime['photonMaxBounces'] == 24
                        and game['causticScanline'] == MODES[mode] and game['freshPhotonsEveryFrame']
                        and not game['imageDenoising'] and not game['radianceHistory']
                        and runtime['sspmNearGuiding']['actualTotalRays'] == PHOTON_COUNT):
                    raise ValueError(f'Invalid native report in {directory}')
                record = raw[mode]
                item = target[mode] = {k:v for k,v in record.items() if k.startswith('offline') or k in (
                    'frameMs','medianFps','sampleCount','pipelineGpuMs','reconstructMs')}
                s = record['scanline']
                item['work'] = {k:s[k] for k in ('beams','inputFingerprint','fullPointDeposits','partialPointDeposits',
                              'fullDraws','coarseDraws','directPixels','positiveFragments','bufferBytes',
                              'pyramidNodes','pyramidLevels','acceptedImpacts','acceptedFluxRgb','reconstructedFluxRgb') if k in s}
                if 'reconstructedFluxRgb' in s:
                    item['work']['relativeFluxError'] = relative_l2(np.asarray(s['reconstructedFluxRgb']),np.asarray(s['acceptedFluxRgb']))
                if batch['phase'] == 'gpu':
                    perf = runtime['performance']
                    stages = {v['frame']:v for v in perf['sspmStages'] if v['frame'] > batch['warmupFrames']}
                    pipeline = {v['frame']:v['pipelineGpuMs'] for v in perf['timingFrames'] if v['frame'] > batch['warmupFrames']}
                    if stages.keys() != pipeline.keys() or len(stages) != record['sampleCount']:
                        raise ValueError(f'Unmatched GPU timestamps in {directory}')
                    item['traceDepositMs'] = percentiles([v['traceDepositMs'] for v in stages.values()])
                    item['pipelineExcludingCausticReconstructionMs'] = percentiles([
                        pipeline[i]-v['causticScanlineSubstages']['totalMs'] for i,v in stages.items()])
                if mode != batch['modes'][0] and batch['phase']=='quality':
                    anchor = raw[batch['modes'][0]]
                    check_camera(record['camera'],anchor['camera'])
                    if s['inputFingerprint'] != anchor['scanline']['inputFingerprint']:
                        raise ValueError(f'Different photons in {directory}')
                    pairs = raw['comparisons'][mode] if 'comparisons' in raw else raw['frames']
                    item['vsControl'] = pairs['1']['display']
                sample = directory/'curved-linear.npz'
                if sample.exists():
                    check_camera(runtime['camera'],sphere_run['camera'])
                    file,_,meta = reference_data('curved',reference_dir,runtime)
                    np.testing.assert_allclose(exr(file)[mask],truth,rtol=0,atol=0)
                    with np.load(sample) as data:
                        candidate = data['image'][mask]
                        truth_y = truth@LUMA
                        candidate_y = candidate@LUMA
                        missing = (truth_y>1e-5) & (candidate_y<=1e-6)
                        item['sphereInterior'] = dict(relativeL2=relative_l2(candidate,truth),spp=meta['spp'],
                                                     meanY=float(candidate_y.mean()),peakY=float(candidate_y.max()),
                                                     referenceLitNearBlack=int(missing.sum()),
                                                     missingReferenceEnergyShare=float(truth_y[missing].sum()/truth_y.sum()))
                        if label in ('final-quality','confirm'):
                            item['sphereInterior']['brightnessBands'] = brightness_bands(candidate,truth)
                        if runtime['seed'] == sphere_run['seed']:
                            if s['inputFingerprint'] != sphere_run['surfaceBoundary']['causticScanline']['inputFingerprint']:
                                raise ValueError('Different records from independent CPU visibility test')
                            item['sphereInterior']['relativeToCpuOverReferenceNorm'] = float(
                                np.linalg.norm(candidate-cpu)/np.linalg.norm(truth))
                if (directory/'focus-linear.npz').exists():
                    item['lensShape'] = focus_shape(directory)
                if label in ('final-quality','confirm') and (directory/'room-details.npz').exists():
                    item['roomGridEdges'] = grid_edges(directory,room_reference)
            if 'motion' in raw:
                target['motion'] = raw['motion']
    final = result['runs']['final-quality']
    independent = result['runs']['confirm']
    for run in (final,independent):
        if not set(METHODS).issubset(run['modes']) or not all(any(k.startswith(c+'-') for k in run['cases']) for c in ('lens','curved','near')):
            raise ValueError('Missing matched references')
    if set(final['seed']) & set(independent['seed']):
        raise ValueError('Confirmation must use a distinct emitter seed')
    result['engineControls'] = engine_controls(root,(final['exeSha256'],final['shaderSha256'],final['includes']),mask,truth)
    # The moving reference uses the original lens, the exact moving camera and identical world-space crop.
    previous = root.parent/'SSPM-Screen-Bands-20261129'
    comparison = read_json(previous/'moving-focus/reference-comparison.json')
    motion_name = 'final-motion' if (root/'final-motion/summary.json').is_file() else 'motion'
    for case in ('near-1-1337','lens-1-1337'):
        if not set(METHODS).issubset(result['runs'][motion_name]['cases'][case]):
            raise ValueError('Missing moving sequence')
    result['cornellMotion'] = cornell_motion(root/motion_name/'near-1-1337',
                                            result['runs'][motion_name]['cases']['near-1-1337']['motion'])
    result['movingLens'] = {}
    motion_samples = []
    for frame in (20,21):
        prefix = f'moving-focus-{frame}'
        ref_file = previous/'moving-focus'/f'traced-{frame}.exr'
        ref = exr(ref_file)
        old = previous/'release-motion/lens-1-1337'/BASE
        sample = dict(reference=ref.astype(float),camera=read_json(old/(prefix+'.json')),roi=comparison[str(frame)]['roi'])
        row = result['movingLens'][frame] = {'spp':comparison[str(frame)]['spp'],'referenceSha256':sha256(ref_file)}
        for mode in METHODS:
            directory = root/motion_name/'lens-1-1337'/mode
            check_camera(read_json(directory/(prefix+'.json')),read_json(old/(prefix+'.json')))
            with np.load(directory/(prefix+'.npz')) as a, np.load(old/(prefix+'.npz')) as b:
                np.testing.assert_array_equal(a['roi'],comparison[str(frame)]['roi'])
                np.testing.assert_allclose(a['world'],b['world'],rtol=0,atol=2e-5)
                row[mode] = relative_l2(a['image'],ref)
                if mode==BASE:
                    sample['world'] = a['world']
                sample[mode] = a['image'].astype(float)
        motion_samples.append(sample)
    result['movingLens']['reprojected'] = reprojected_motion(*motion_samples,METHODS,20)
    for label,folder in (('cylinder','holdout'),('saddle','saddle')):
        holdout = root/folder
        case = result[label] = read_json(holdout/'evidence.json')
        if (case['referenceSha256'] != sha256(holdout/'reference.exr')
                or case['exportedGeometrySha256'] != sha256(holdout/'lens-inputs.json')
                or case['executableSha256'] != final['exeSha256'] or not set(METHODS).issubset(case['methods'])):
            raise ValueError(f'Unverified {label} reference')
        with np.load(holdout/'comparison.npz') as data:
            mask = data['mask']
            truth = data['reference'][mask]
            np.testing.assert_array_equal(exr(holdout/'reference.exr')[mask],truth)
            truth_y = truth @ LUMA
            case['referenceReceiverLuminance'] = dict(peak=float(truth_y.max()),median=float(np.median(truth_y)))
            for mode,info in case['methods'].items():
                image = data[mode][mask]
                work = read_json(holdout/mode/'result.json')['surfaceBoundary']['causticScanline']
                np.testing.assert_allclose(relative_l2(image,truth),info['receiverRelativeL2'],rtol=1e-6)
                info['brightnessBands'] = brightness_bands(image,truth)
                luminance = image @ LUMA
                info['receiverLuminance'] = dict(peak=float(luminance.max()),median=float(np.median(luminance)))
                if 'acceptedFluxRgb' in work:
                    info['flux'] = {k:work[k] for k in ('acceptedFluxRgb','reconstructedFluxRgb','acceptedImpacts')}
    stable = ('final-quality','confirm',motion_name,'window-1','window-2','gpu-final','scale-work','scale-gpu')
    builds = {(result['runs'][k]['exeSha256'],result['runs'][k]['shaderSha256'],
               tuple(sorted(result['runs'][k]['includes'].items()))) for k in stable}
    if len(builds) != 1:
        raise ValueError('Release confirmation and timing runs must use one build')
    for mode in ('impact-pyramid','residual-pyramid','tent-pyramid'):
        levels = [result['runs']['scale-work']['cases'][f'near-{scale}-1337'][mode]['work'] for scale in (1,4)]
        for key in ('pyramidNodes','pyramidLevels','acceptedImpacts'):
            if levels[0][key] != levels[1][key]:
                raise ValueError(f'Footprint scale unexpectedly changed {key} in {mode}')
    for name,expected in (('paper-window',BASE),('candidate-window','held-out-hits'),('residual-window','tent-pyramid')):
        run = read_json(root/(name+'.json'))
        game = run['gameS2']
        if (not run['success'] or run['snapshot'] or run['frames'] != 32 or (run['width'],run['height']) != DIMENSIONS
                or run['sspmNearGuiding']['actualTotalRays'] != PHOTON_COUNT or run['photonMaxBounces'] != 24
                or game['causticScanline'] != MODES[expected] or not game['freshPhotonsEveryFrame']
                or game['imageDenoising'] or game['radianceHistory']):
            raise ValueError(f'Invalid BAT window {name}')
        result[name] = {'mode':game['causticScanline'],'frames':run['frames'],'sha256':sha256(root/(name+'.json'))}
    result['timingEnvironment'] = read_json(root/'environment.json')
    slab = root/'public-slab'
    if (slab/'evidence.json').is_file():
        case = read_json(slab/'evidence.json')
        if (case['executableSha256']!=final['exeSha256'] or
                case['publishedPreset']['reportSha256']!=sha256(slab/'published-preset.json')):
            raise ValueError('The public scene and the primary study used different builds or evidence')
        for mode,check in case['methods'].items():
            if check['consoleSha256']!=sha256(slab/mode/'console.log'):
                raise ValueError(f'Changed public-scene evidence for {mode}')
        result['publicSlab'] = case
    return result


def room_figure(root,destination,box):
    directory = root/'final-quality/near-1-1337'
    reference = exr(box)
    modes = FIGURE_MODES
    fig,axes = plt.subplots(3,len(modes)+1,figsize=(12.5,6.6),layout='constrained')
    titles = ['65,536 spp reference',*[TITLES[m] for m in modes]]
    for row,name in enumerate(('box','wall','floor')):
        images = []
        for mode in modes:
            with np.load(directory/mode/'room-details.npz') as data:
                bounds = tuple(data[name+'XYWH'].tolist())
                images.append(data[name])
        truth = crop(reference,bounds)
        for column,image in enumerate([truth,*images]):
            # A shared linear exposure followed by the same sRGB transfer on all crops.
            value = np.maximum(0.,image)
            srgb = np.where(value <= .0031308,12.92*value,1.055*value**(1./2.4)-.055)
            ax = axes[row,column]
            ax.imshow(np.clip(srgb,0.,1.),interpolation='nearest')
            label = f'{name.title()}  ·  {bounds[2]} × {bounds[3]}' if column==0 else f'RGB error {relative_l2(image,truth):.2%}'
            ax.set_title((titles[column]+'\n' if row==0 else '')+label,fontsize=9)
            ax.set_axis_off()
    fig.savefig(destination,dpi=160,facecolor='white')
    plt.close(fig)


def reference_figure(root,destination):
    sphere = root.parent/'SSPM-Shared-Film-20261130/sphere-native/sphere-comparison.npz'
    with np.load(sphere) as data:
        curves = [data['reference']]
        sphere_mask = data['sphereInterior']
    modes = FIGURE_MODES
    for mode in modes:
        with np.load(root/'final-quality/curved-1-1337'/mode/'curved-linear.npz') as data:
            curves.append(data['image'])
    rows = [(curves,sphere_mask,'Sphere')]
    for folder,label in (('holdout','Curved strip'),('saddle','Saddle')):
        with np.load(root/folder/'comparison.npz') as data:
            rows.append(([data[k] for k in ('reference',*modes)],data['mask'],label))
    fig,axes = plt.subplots(len(rows),len(modes)+1,figsize=(2.7*(len(modes)+1),8.1),layout='constrained')
    for axrow,(images,mask,label) in zip(axes,rows):
        lum = images[0]@LUMA
        peak = np.max(lum[mask])
        ys,xs = np.where(mask & (lum > .025*peak))
        side = min(min(mask.shape),int(max(np.ptp(ys),np.ptp(xs)))+14)
        y = int(np.clip((ys.min()+ys.max()-side+1)//2,0,mask.shape[0]-side))
        x = int(np.clip((xs.min()+xs.max()-side+1)//2,0,mask.shape[1]-side))
        white = np.max(images[0][mask])
        for ax,image,title in zip(axrow,images,['16,384 spp reference',*[TITLES[m] for m in modes]]):
            rgb = np.arcsinh(np.maximum(image,0)*100/white)/np.arcsinh(100.)
            ax.imshow(np.where(mask[...,None],np.clip(rgb,0,1),.14)[y:y+side,x:x+side],interpolation='nearest')
            error = relative_l2(image[mask],images[0][mask])
            ax.set_title(f'{label} · {title}\n'+(f'Receiver error {100*error:.2f}%' if error else f'{side} × {side} film pixels'),fontsize=10)
            ax.set_axis_off()
    fig.savefig(destination,dpi=165,facecolor='white')
    plt.close(fig)


def timing_figure(result,destination):
    fig,axes = plt.subplots(1,3,figsize=(12.4,3.8),layout='constrained')
    modes = FIGURE_MODES
    colors = ('#59718a','#087d73','#dd982b','#68479c')
    width = .8/len(modes)
    for ax,case in zip(axes,('front','ring-mixed')):
        for i,mode in enumerate(modes):
            values = [result['runs'][r]['cases'][case+'-1-1337'][mode]['frameMs']['p95'] for r in ('window-1','window-2')]
            bars = ax.bar(np.arange(2)+(i-(len(modes)-1)*.5)*width,values,width,
                          color=colors[i],label=TITLES[mode])
            ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=9,
                         bbox=dict(facecolor='white',edgecolor='none',pad=.2))
        ax.axhline(33.3,color='#a83d2b',linestyle='--',linewidth=1.3,label='33.3 ms')
        ax.set_xticks([0,1],['Run 1','Reverse order'])
        ax.set_title({'front':'Cornell exterior','ring-mixed':'Mixed-light ring'}[case])
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Moving window · frame P95 (ms)')
    ymax = max(ax.get_ylim()[1] for ax in axes[:2])
    for ax in axes[:2]:
        ax.set_ylim(0,ymax*1.07)
    stress = result['runs']['scale-gpu']['cases']
    ax = axes[2]
    for i,mode in enumerate(modes):
        values = [stress[f'near-{scale}-1337'][mode]['reconstructMs']['totalMs']['p50'] for scale in (1,4)]
        bars = ax.bar(np.arange(2)+(i-(len(modes)-1)*.5)*width,values,width,
                      color=colors[i],label=TITLES[mode])
        ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=9)
    ax.set_xticks([0,1],['Original axes','4× both axes'])
    ax.set_title('Cornell · footprint stress')
    ax.set_ylabel('GPU reconstruction · median (ms)')
    ax.set_ylim(0,ax.get_ylim()[1]*1.09)
    ax.spines[['top','right']].set_visible(False)
    handles,names = axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc='outside lower center',ncol=len(names),fontsize=9)
    fig.savefig(destination,dpi=160,facecolor='white')
    plt.close(fig)


def motion_figure(result,destination):
    fig,axes = plt.subplots(1,2,figsize=(9.6,3.5),layout='constrained')
    regions = ('box','wall','floor')
    modes = ('held-out-hits','residual-pyramid','tent-pyramid')
    for ax,metric,title in zip(axes,('luminanceP95','chromaP95'),('Luminance change','Chromatic change')):
        for i,(mode,color) in enumerate(zip(modes,('#087d73','#dd982b','#68479c'))):
            values = [result['cornellMotion'][name]['methods'][mode][metric] for name in regions]
            ax.bar(np.arange(len(regions))+(i-1)*.24,values,.24,color=color,label=TITLES[mode])
        ax.set_xticks(range(len(regions)),[name.title() for name in regions])
        ax.set_title(title)
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylabel('P95 change at a matched world position')
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='outside lower center')
    fig.savefig(destination,dpi=155,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--exploration',type=Path,nargs='*',default=[])
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--box-reference',type=Path,help='Relocated copy of the identical Cornell EXR')
    parser.add_argument('--span-input',type=Path,help='Cornell beam dump for the independent sparse span experiment')
    args = parser.parse_args()
    root = args.root.resolve()
    box = args.box_reference or Path(read_json(root/'inputs.json')['cornellReference'])
    report = summarize(root,box,args.exploration)
    args.destination.mkdir(parents=True,exist_ok=True)
    report['sparseOpticalAmbiguity'] = optical_ambiguity(args.destination/'optical-orientation.png')
    span_input = args.span_input or root.parent/'SSPM-Visible-Cells-20261201/native-input'
    spans = lattice_span_study(span_input)
    original = report['runs']['final-quality']['cases']['near-1-1337'][BASE]['work']
    if spans['nativeNear']['inputFingerprint']!=original['inputFingerprint'] or spans['nativeNear']['inputRecords']!=original['beams']:
        raise ValueError('The native lattice-span pilot requires the same optical records as the Cornell control')
    report['latticeSpanPilot'] = spans
    save_json(args.destination/'validation.json',report)
    reference_figure(root,args.destination/'focus-comparison.png')
    timing_figure(report,args.destination/'moving-window.png')
    room_figure(root,args.destination/'room-details.png',box)
    motion_figure(report,args.destination/'motion-stability.png')
