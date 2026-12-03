"""Summarize the fixed-budget screen-basis experiment and draw the work/quality comparison."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze_surface_replay import exr, reference_data, relative_l2
from compare_surface_scatter import LUMA
from run_caustic_scanline import check_camera
from run_fixed_budget_density import read_json, save_json, sha256
from study_shared_line_crossing import scene, study


def focus_metrics(path):
    with np.load(path) as pair:
        reference, candidate = pair['reference'] @ LUMA, pair['candidate'] @ LUMA
    threshold = reference.min() + .5*(reference.max()-reference.min())
    def core(image):
        y,x = np.where(image >= threshold)
        weights = image[y,x]
        return {'peakY':float(image.max()), 'pixelsAboveReferenceHalfPeak':len(y),
                'centerXY':np.average(np.column_stack((x,y)),axis=0,weights=weights).tolist() if weights.sum()>0 else None}
    return {'reference':core(reference),'candidate':core(candidate)}


def moving_focus(new, previous):
    truth = read_json(previous/'moving-focus/reference-comparison.json')
    result = {}
    for frame in (20,21):
        prefix = f'moving-focus-{frame}'
        control = previous/'release-motion/lens-1-1337/density-filtered'
        camera = read_json(control/(prefix+'.json'))
        ref_path = previous/'moving-focus'/f'traced-{frame}.exr'
        reference = exr(ref_path)
        row = {'spp':truth[str(frame)]['spp'], 'referenceSha256':sha256(ref_path),'methods':{}}
        for mode in ('density-filtered','shared-line-4','shared-line-8'):
            folder = new/mode
            check_camera(camera,read_json(folder/(prefix+'.json')))
            with np.load(folder/(prefix+'.npz')) as capture, np.load(control/(prefix+'.npz')) as old:
                np.testing.assert_array_equal(capture['roi'],old['roi'])
                np.testing.assert_array_equal(capture['roi'],truth[str(frame)]['roi'])
                np.testing.assert_allclose(capture['world'],old['world'],atol=2e-5,rtol=0)
                row['methods'][mode] = relative_l2(capture['image'],reference)
        result[str(frame)] = row
    return result


def gpu_outside_reconstruction(path):
    report = read_json(path)
    timings = report['performance']
    warmup = timings['warmupFrames']
    full = {s['frame']:s['pipelineGpuMs'] for s in timings['timingFrames'] if s['frame']>warmup}
    reconstruction = {s['frame']:s['causticScanlineSubstages']['totalMs']
                      for s in timings['sspmStages'] if s['frame']>warmup}
    if not full or full.keys()!=reconstruction.keys():
        raise ValueError('GPU total and caustic reconstruction must come from the same frames')
    times = [t-reconstruction[n] for n,t in full.items()]
    return {'sampleCount':len(times),'p50':float(np.median(times)),'p95':float(np.percentile(times,95)),
            'reportSha256':sha256(path)}


def summarize(root):
    evidence = {'budget':{'resolution':[1920,1080],'paths':2600000,'maxBounces':24}, 'runs':{}, 'work':{},
                'quality':{},'windowMotion':{},'gpu':{},'surfaceMotion':{},'crossing':study()}
    for folder in ('projection-work','area','primary-quality','other-quality','second-seed','motion','gpu',
                   'moving-window','controls','full-detail'):
        source = root/folder/'summary.json'
        summary = read_json(source)
        if (summary['resolution'] != [1920,1080] or summary['photonCount'] != 2600000 or summary['maxBounces'] != 24):
            raise ValueError(f'Unequal budget in {folder}')
        evidence['runs'][folder] = {key:summary[key] for key in ('phase','modes','executableSha256','includeSha256','warmupFrames')}
        evidence['runs'][folder]['summarySha256'] = sha256(source)
        for case, measurements in summary['cases'].items():
            for mode in summary['modes']:
                row = measurements[mode]
                if summary['phase'] == 'work':
                    stats = row['scanline']
                    if 'positiveFragments' in stats and sum(stats['positiveFragments'].values()) != stats['directPixels']:
                        raise ValueError('Fragment classification did not close')
                    if 'residentFullBreakdown' in stats and sum(stats['residentFullBreakdown'].values()) != stats['positiveFragments']['residentFull']:
                        raise ValueError('Full-resolution classification did not close')
                    keys = ('beams','inputFingerprint','directPixels','fullDraws','coarseDraws','positiveFragments',
                            'residentFullBreakdown','sharedBeams','fullPointDeposits','partialPointDeposits',
                            'bufferBytes','projectionCacheBytes','sharedStorageBytes')
                    previous = evidence['work'].setdefault(case,{}).setdefault(mode,{})
                    if any(previous[k] != stats[k] for k in ('beams','inputFingerprint','directPixels','positiveFragments')
                           if k in previous and k in stats):
                        raise ValueError('Additional fragment counters changed the audited work')
                    previous.update({k:stats[k] for k in keys if k in stats})
                if summary['phase'] == 'quality':
                    output = evidence['quality'].setdefault(case,{})
                    metrics = {key:val for key,val in row.items() if key.startswith('offline')}
                    if mode != summary['modes'][0]:
                        compared = measurements.get('comparisons',{}).get(mode, measurements.get('frames',{}))
                        metrics['vsControl'] = compared['1']['display']
                    focus = root/folder/case/mode/'focus-linear.npz'
                    if focus.exists():
                        metrics['focusProfile'] = focus_metrics(focus)
                    metrics['beams'] = row['scanline']['beams']
                    metrics['inputFingerprint'] = row['scanline']['inputFingerprint']
                    output[mode] = metrics
                if summary['phase'] == 'window-motion':
                    evidence['windowMotion'].setdefault(case,{})[mode] = {'frameMs':row['frameMs'],'intervals':row['sampleCount']}
                if summary['phase'] == 'gpu':
                    evidence['gpu'].setdefault(case,{})[mode] = {k:row[k] for k in ('pipelineGpuMs','reconstructMs','sampleCount')}
                    evidence['gpu'][case][mode]['outsideReconstructionMs'] = gpu_outside_reconstruction(
                        root/folder/case/mode/'result.json')
            if summary['phase'] == 'motion':
                evidence['surfaceMotion'][case] = measurements['motion']
    evidence['movingFocus'] = moving_focus(root/'motion/lens-1-1337',root.parent/'SSPM-Screen-Bands-20261129')
    previous_front = root.parent/'SSPM-Screen-Bands-20261129/release-gpu/front-1-1337/density-filtered/result.json'
    evidence['previousFrontOutsideReconstructionMs'] = gpu_outside_reconstruction(previous_front)
    evidence['sphere'] = read_json(root/'sphere-native/sphere-hits.json')
    evidence['staticReferences'] = {}
    for case,phase in (('near','primary-quality'),('lens','primary-quality'),('curved','other-quality')):
        run = read_json(root/phase/f'{case}-1-1337'/'density-filtered/result.json')
        _, _, info = reference_data(case,root.parent/'SSPM-Surface-Replay-20261112',run)
        evidence['staticReferences'][case] = {k:info[k] for k in ('spp','sha256','integrator','globalConvergenceFlag',
                                                                  'referenceConvergedAt1Percent') if k in info}
    report = read_json(root/'paper-window.json')
    config = report['gameS2']
    observations = report['performance']['appFrameIntervals']
    if (not report['success'] or report['snapshot'] or report['performance']['gpuProfiling'] or
            [report['width'],report['height']] != evidence['budget']['resolution'] or
            report['sspmNearGuiding']['actualTotalRays'] != evidence['budget']['paths'] or
            report['photonMaxBounces'] != evidence['budget']['maxBounces'] or config['causticScanline'] != 12 or
            not config['freshPhotonsEveryFrame'] or config['imageDenoising'] or config['radianceHistory'] or
            len(observations) != report['frames']-1):
        raise ValueError('Paper BAT did not run the measured default configuration')
    evidence['paperLauncher'] = {'mode':config['causticScanline'],'frames':report['frames'],
                                 'windowIntervals':len(observations),'reportSha256':sha256(root/'paper-window.json')}
    environment = root/'timing-environment.json'
    if environment.exists():
        evidence['timingEnvironment'] = read_json(environment)
    return evidence


def draw(work, destination):
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False})
    fig = plt.figure(figsize=(10.6,7.2),layout='constrained')
    grid = fig.add_gridspec(2,3,height_ratios=(2.0,1.1))
    ax = fig.add_subplot(grid[0,:])
    groups = [('residentFull','接收面的全分辨率核','#275c74'),('residualGrid','多尺度椭圆','#76acb0'),
              ('sharedGrid','共享采样点','#e6a541'),('unassignedPlane','未分配接收面','#a66a93')]
    modes = ('density-filtered','shared-line-4','shared-line-8')
    short = ('原算法','4 点','8 点')
    for i,scale in enumerate((1,2,4)):
        rows = work[f'near-{scale}-1337']
        for j,mode in enumerate(modes):
            x = i*4+j
            height = 0.
            for key,label,color in groups:
                value = rows[mode]['positiveFragments'][key]/1e6
                ax.bar(x,value,bottom=height,color=color,width=.77,label=label if i==0 and j==0 else None)
                height += value
            ax.text(x,height+7,f'{height:.0f}',ha='center',fontsize=9)
    ax.set_xticks([i*4+j for i in range(3) for j in range(3)],
                  [f'{name}\n{scale}×' for scale in (1,2,4) for name in short])
    ax.set_ylabel('核权重大于零的片元数（百万）')
    ax.set_title('同一批光束放大覆盖范围后，工作花在哪里',loc='left',fontsize=15,weight='bold')
    ax.set_ylim(0,ax.get_ylim()[1]*1.10)
    ax.legend(loc='upper left',frameon=False,ncol=2)
    ax.spines[['top','right']].set_visible(False)
    reference = scene(0,0.)
    exposure = 1/np.percentile(reference[reference>0],95)
    for j,(count,label) in enumerate(((0,'连续椭圆核'),(4,'4 个采样点'),(8,'8 个采样点'))):
        a = fig.add_subplot(grid[1,j])
        a.imshow(np.clip(scene(count,0.)*exposure,0.,1.)**(1/2.2),interpolation='nearest')
        a.set_title(label,fontsize=12)
        a.axis('off')
    fig.savefig(destination,dpi=160,facecolor='white')
    plt.close(fig)


def draw_sphere(source, destination):
    with np.load(source) as data:
        mask = data['sphereInterior']
        reference = data['reference'][mask]
        peak = np.percentile(reference,99.99)
        scale = peak/100
        luminance = data['reference'] @ LUMA
        y, x = np.nonzero(mask & (luminance >= .01*luminance[mask].max()))
        side = int(max(np.ptp(x),np.ptp(y)))+9
        x0 = int(np.clip((x.min()+x.max()-side+1)//2,0,max(0,mask.shape[1]-side)))
        y0 = int(np.clip((y.min()+y.max()-side+1)//2,0,max(0,mask.shape[0]-side)))
        detail = np.s_[y0:y0+side,x0:x0+side]
        fig, axes = plt.subplots(1,3,figsize=(9.8,3.5),layout='constrained')
        for ax,key,label in zip(axes,('reference','screen','rawHitsWithSameGlobal'),
                                ('光追参考 16,384 spp','当前屏幕空间重建','同批原始落点与相同间接光')):
            rgb = np.arcsinh(np.maximum(data[key],0)/scale)/np.arcsinh(peak/scale)
            visible = np.where(mask[...,None],np.clip(rgb,0,1),.15)
            ax.imshow(visible[detail],interpolation='nearest')
            ax.set_title(f'{label}\n峰值亮度 {(data[key][mask] @ LUMA).max():.2f}',fontsize=11)
            ax.axis('off')
        fig.suptitle('同一球面焦点 · 同一视角与显示映射',x=.015,ha='left',fontsize=15,weight='bold')
        fig.savefig(destination,dpi=160,facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    parser.add_argument('destination',type=Path)
    args = parser.parse_args()
    args.destination.mkdir(exist_ok=True,parents=True)
    result = summarize(args.study)
    save_json(args.destination/'validation.json',result)
    draw(result['work'],args.destination/'coverage-and-crossing.png')
    draw_sphere(args.study/'sphere-native/sphere-comparison.npz',args.destination/'curved-focus.png')
