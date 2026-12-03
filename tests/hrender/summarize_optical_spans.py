"""Verify paired frames and generate the compact optical-span results and figures."""

import argparse
from pathlib import Path

import numpy as np

from analyze_surface_replay import exr, reference_data, relative_l2
from check_optical_span_edges import saddle_edges
from compare_surface_scatter import LUMA, crop
from run_caustic_scanline import MODES, check_camera
from run_fixed_budget_density import OUTPUT, PHOTON_COUNT, read_json, save_json, sha256
from run_surface_scatter import verify_game_settings
from study_optical_rectangle_budget import study as rectangle_budget
from study_screen_band_impacts import reprojected_motion
from summarize_impact_study import cornell_motion
from validate_optical_spans import CONTROL, select


WORK = ('beams','inputFingerprint','fullDraws','coarseDraws','positiveFragments','fullPointDeposits','partialPointDeposits',
        'projectedRows','intervals','endpoints','coveredPixels','spanRecords','spanScanRows','spanScanSites','spanChartNodes',
        'spanStorageBytes','bufferBytes')


def results(root):
    chosen,scores = select(root)
    methods = (CONTROL,chosen)
    inputs = read_json(root/'test-inputs.json')
    box = Path(inputs['boxReference'])
    if chosen!=inputs['selected'] or sha256(box)!=inputs['boxReferenceSha256']:
        raise ValueError('Selection or Cornell reference changed')
    atlas = OUTPUT/'SSPM-Shared-Film-20261130/sphere-native'
    with np.load(atlas/'sphere-comparison.npz') as f:
        mask,truth = f['sphereInterior'],f['reference']
    result = dict(selection=inputs,pilotRelativeTimes=scores,photonCount=PHOTON_COUNT,resolution=[1920,1080],maxBounces=24,
                  denoising=False,lightingHistory=False,spherePixels=int(mask.sum()),runs={})
    labels = ('gpu','quality','directions','large-footprints','confirm','motion','scale-work','scale-gpu',
              'window-1','window-2','release-window-1','release-window-2',
              'controls-quality','controls-window-1','controls-window-2')
    for label in labels:
        source = root/label
        path = source/'summary.json'
        batch = read_json(path)
        if (batch['resolution']!=[1920,1080] or batch['photonCount']!=PHOTON_COUNT or batch['maxBounces']!=24
                or batch['workMode']!=48):
            raise ValueError(f'Unexpected experiment budget: {source}')
        entry = result['runs'][label] = dict(phase=batch['phase'],summarySha256=sha256(path),executable=batch['executableSha256'],
                                            includes=batch['includeSha256'],warmup=batch['warmupFrames'],cases={})
        for case,record in batch['cases'].items():
            rows = entry['cases'][case] = {}
            control = record[batch['modes'][0]]
            if label.startswith('controls-'):
                anchor_label = 'quality' if label=='controls-quality' else label.replace('controls-','release-')
                anchor = read_json(root/anchor_label/case/chosen/'result.json')
                check_camera(control['camera'],anchor['camera'])
                if batch['executableSha256']!=result['runs'][anchor_label]['executable'] or batch['includeSha256']!=result['runs'][anchor_label]['includes']:
                    raise ValueError(f'Mismatched release for the engine controls in {source}')
            for mode in batch['modes']:
                v = record[mode]
                directory = source/case/mode
                runtime = read_json(directory/'result.json')
                if (not runtime['success'] or runtime['photonMaxBounces']!=24 or runtime['photonCount']!=PHOTON_COUNT
                        or runtime['denoise'] or runtime['vrEnabled'] or [runtime['width'],runtime['height']]!=[1920,1080]):
                    raise ValueError(f'Different settings in {directory}')
                if mode=='classic':
                    emission = runtime['sspm']
                    if (runtime['renderer']!='sspm' or emission['analyticPhotons']+emission['emissivePhotons']!=PHOTON_COUNT
                            or '--regenerate-every-frame' not in read_json(directory/'command.json')):
                        raise ValueError(f'Mismatched classic SSPM settings in {directory}')
                elif mode=='o256':
                    verify_game_settings(runtime,mode)
                else:
                    game = runtime['gameS2']
                    if (not game['freshPhotonsEveryFrame'] or game['imageDenoising'] or game['radianceHistory']
                            or runtime['sspmNearGuiding']['actualTotalRays']!=PHOTON_COUNT or game['causticScanline']!=MODES[mode]):
                        raise ValueError(f'Different optical estimator in {directory}')
                check_camera(runtime['camera'],control['camera'])
                s = v['scanline']
                row = rows[mode] = {k:v[k] for k in v if k.startswith('offline') or k in (
                    'pipelineGpuMs','frameMs','medianFps','reconstructMs','sampleCount','cameraRegistration')}
                if batch['phase']=='window-motion' and (runtime['snapshot'] or row['sampleCount']!=95):
                    raise ValueError(f'Incomplete timed window in {directory}')
                if batch['phase']=='gpu':
                    perf = runtime['performance']
                    warmup = entry['warmup']
                    timing = {v['frame']:v['pipelineGpuMs'] for v in perf['timingFrames'] if v['frame']>warmup}
                    stages = [v for v in perf['sspmStages'] if v['frame']>warmup]
                    if set(timing)!={v['frame'] for v in stages} or len(stages)!=row['sampleCount']:
                        raise ValueError(f'GPU stages and complete frames differ in {directory}')
                    row['traceDepositMedianMs'] = float(np.median([v['traceDepositMs'] for v in stages]))
                    row['otherThanReconstructionMedianMs'] = float(np.median([
                        timing[v['frame']]-v['causticScanlineSubstages']['totalMs'] for v in stages]))
                row['work'] = {k:s[k] for k in WORK if k in s}
                if 'inputFingerprint' in s and 'inputFingerprint' in control['scanline'] and s['inputFingerprint']!=control['scanline']['inputFingerprint']:
                    raise ValueError(f'Different input records in {directory}')
                if batch['phase'] in ('motion','quality') and mode!=batch['modes'][0]:
                    row['vsControl'] = record['frames'] if 'frames' in record else record['comparisons'][mode]
                if (directory/'curved-linear.npz').is_file():
                    # The classic matrix was checked against its own primary hits in the image driver.
                    path,_,meta = reference_data('curved',OUTPUT/'SSPM-Surface-Replay-20261112',dict(runtime,camera=v['camera']))
                    np.testing.assert_array_equal(exr(path)[mask],truth[mask])
                    with np.load(directory/'curved-linear.npz') as f:
                        image = f['image'][mask]
                    row['sphereInterior'] = dict(spp=meta['spp'],relativeL2=relative_l2(image,truth[mask]),
                                                 missedLitPixels=int(np.sum((image@LUMA<1e-6)&(truth[mask]@LUMA>1e-5))))
            if 'motion' in record:
                rows['motion'] = record['motion']
    result['cornellMotion'] = cornell_motion(root/'motion/near-1-1337',result['runs']['motion']['cases']['near-1-1337']['motion'],methods)
    previous = OUTPUT/'SSPM-Screen-Bands-20261129'
    meta = read_json(previous/'moving-focus/reference-comparison.json')
    frames = []
    for number in (20,21):
        prefix = f'moving-focus-{number}'
        sample = {'reference':exr(previous/'moving-focus'/f'traced-{number}.exr'),'roi':meta[str(number)]['roi']}
        for mode in methods:
            directory = root/'motion/lens-1-1337'/mode
            sample['camera'] = read_json(directory/(prefix+'.json'))
            check_camera(sample['camera'],read_json(previous/'release-motion/lens-1-1337/density-filtered'/(prefix+'.json')))
            with np.load(directory/(prefix+'.npz')) as f:
                np.testing.assert_array_equal(f['roi'],sample['roi'])
                if 'world' in sample:
                    np.testing.assert_allclose(sample['world'],f['world'],rtol=0,atol=2e-5)
                sample['world'],sample[mode] = f['world'],f['image'].astype(float)
        frames.append(sample)
    result['movingLens'] = reprojected_motion(*frames,methods,20)
    result['saddle'] = read_json(root/'saddle/evidence.json')
    result['saddleDarkAndEdges'] = saddle_edges(root/'saddle',methods)
    result['receiverEdges'] = read_json(root/'receiver-edges/edges.json')
    result['publicSlabSeedVariance'] = read_json(root/'slab-seeds/variance.json')
    result['inscribedRectangleBudget'] = rectangle_budget()
    if sha256(root/'saddle/reference.exr')!=result['saddle']['referenceSha256']:
        raise ValueError('Saddle reference mismatch')
    for name in ('public-slab','public-mesh-budget'):
        if (root/name/'evidence.json').is_file():
            result[name] = read_json(root/name/'evidence.json')
    for label,anchor in [('launcher',root/'quality/front-1-1337'/chosen),('launcher-sms',root/'public-mesh-budget'/chosen)]:
        report = root/(label+'.json')
        launcher = read_json(report)
        game = launcher['gameS2']
        fixture = read_json(anchor/'result.json')
        check_camera(launcher['camera'],fixture['camera'])
        if (not launcher['success'] or game['causticScanline']!=31 or not game['freshPhotonsEveryFrame'] or
            launcher['width']!=1920 or launcher['height']!=1080 or launcher['sspmNearGuiding']['actualTotalRays']!=PHOTON_COUNT or
            launcher['photonMaxBounces']!=24 or game['imageDenoising'] or game['radianceHistory'] or
            launcher['frames']!=32 or launcher['snapshot'] or Path(launcher['scene'])!=Path(fixture['scene'])):
            raise ValueError(f'Paper BAT settings differ in {report}')
        result[label] = dict(reportSha256=sha256(report),frames=launcher['frames'],mode=game['causticScanline'])
    result['releaseWindowEnvironment'] = [read_json(root/f) for f in ('release-environment.json','release-environment-after.json')]
    return result


def plot_results(root,result,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    chosen = result['selection']['selected']
    methods,colors = (CONTROL,chosen),('#586675','#087c73')
    names = ('Per footprint','Directional spans')
    data = result['runs']
    fig, axes = plt.subplots(1,3,figsize=(12.7,3.65),layout='constrained')
    scales = [1,2,4]
    for i,(mode,color,title) in enumerate(zip(methods,colors,names)):
        rec = [data['scale-gpu']['cases'][f'near-{scale}-1337'][mode]['reconstructMs']['totalMs']['p50'] for scale in scales]
        axes[0].plot(scales,rec,'o-',color=color,label=title)
        for x,y in zip(scales,rec):
            axes[0].annotate(f'{y:.1f}',(x,y),xytext=(0,7 if i==0 else -13),textcoords='offset points',ha='center',fontsize=8)
        work = [sum(data['scale-work']['cases'][f'near-{s}-1337'][mode]['work']['positiveFragments'].values())/1e6 for s in scales]
        axes[1].plot(scales,work,'o-',color=color)
        x = np.arange(2) + (i-.5)*.34
        values = [[data[f'release-window-{r}']['cases'][scene+'-1-1337'][mode]['frameMs']['p95']
                   for scene in ('front','ring-mixed')] for r in (1,2)]
        for j,v in enumerate(values):
            axes[2].scatter(x,v,color=color,s=56,zorder=3,marker=('o','D')[j])
        axes[2].vlines(x,np.min(values,axis=0),np.max(values,axis=0),color=color)
    axes[0].set(ylabel='GPU median (ms)',title='Caustic reconstruction')
    axes[0].set_ylim(0,axes[0].get_ylim()[1]*1.08)
    axes[1].set(ylabel='Positive raster fragments (million)',title='Remaining raster work')
    for ax in axes[:2]:
        ax.set_xticks(scales); ax.set_xlabel('Diagnostic footprint radius multiplier')
    axes[0].legend(loc='upper left',frameon=False,fontsize=8)
    axes[2].axhline(1000/30,color='#a34836',ls='--',lw=1)
    axes[2].annotate('30 FPS budget',xy=(.01,1000/30),xycoords=('axes fraction','data'),
                     xytext=(0,3),textcoords='offset points',color='#974939',fontsize=8)
    axes[2].set(xticks=[0,1],xticklabels=['Cornell exterior','Ring (RGB)'],xlim=(-.45,1.45),
                ylabel='Presented frame P95 (ms)',title='Moving window, two run orders')
    for ax in axes:
        ax.grid(axis='y',alpha=.20); ax.spines[['top','right']].set_visible(False)
    fig.savefig(destination/'work-and-frame.png',dpi=155,facecolor='white')
    plt.close(fig)

    def show_radiance(ax,image):
        linear = np.maximum(0.,image)
        # One display transform across all methods and references, including HDR caustic peaks.
        linear = linear/(1.+(linear@LUMA)[...,None])
        srgb = np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
        ax.imshow(np.clip(srgb,0,1),interpolation='nearest')
        ax.set_axis_off()

    def read_patch(mode):
        with np.load(root/'quality/near-1-1337'/mode/'room-details.npz') as f:
            return f['floor'],f['floorXYWH']
    first,rect = read_patch(CONTROL)
    truth = crop(exr(Path(result['selection']['boxReference'])),rect)
    rows = [('Cornell floor',truth,first,read_patch(chosen)[0])]
    with np.load(root/'saddle/comparison.npz') as saddle:
        rows.append(('Saddle',saddle['reference'],saddle[CONTROL],saddle[chosen]))
    with np.load(root/'quality/lens-1-1337'/CONTROL/'focus-linear.npz') as a, np.load(root/'quality/lens-1-1337'/chosen/'focus-linear.npz') as b:
        np.testing.assert_array_equal(a['reference'],b['reference'])
        rows.append(('Lens focus',a['reference'],a['candidate'],b['candidate']))
    fig,axes = plt.subplots(len(rows),3,figsize=(9.4,6.9),layout='constrained')
    for r,(label,ref,a,b) in enumerate(rows):
        for i,image in enumerate((ref,a,b)):
            ax=axes[r,i]
            show_radiance(ax,image)
            caption = label if i==0 else f'Relative RGB error  {relative_l2(image,ref):.2%}'
            ax.set_title((('Offline reference',*names)[i]+'\n' if r==0 else '')+caption,fontsize=9)
    fig.savefig(destination/'same-view.png',dpi=150,facecolor='white')
    plt.close(fig)

    with np.load(root/'slab-seeds/mean.npz') as ensemble, np.load(root/'public-mesh-budget/comparison.npz') as current:
        titles = ['Path traced / 2,097,152 spp','Corrected / one frame','Eight-seed mean / diagnostic']
        regions = ('wood','through-glass')
        panels = [[current['reference-'+k],current[chosen+'-'+k],ensemble[k+'-mean']] for k in regions]
        if (root/'public-slab/comparison.npz').is_file():
            with np.load(root/'public-slab/comparison.npz') as previous:
                titles.insert(1,'Previous / one frame')
                for k,panel in zip(regions,panels):
                    np.testing.assert_array_equal(previous['reference-'+k],panel[0])
                    panel.insert(1,previous[chosen+'-'+k])
        fig,axes = plt.subplots(2,len(titles),figsize=(len(titles)*2.6,5.3),layout='constrained')
        for r,(region,panel) in enumerate(zip(('Wood','Through glass'),panels)):
            for i,image in enumerate(panel):
                ax = axes[r,i]
                show_radiance(ax,image)
                label = region if i==0 else f'Relative RGB error  {relative_l2(image,panel[0]):.1%}'
                ax.set_title((titles[i]+'\n' if r==0 else '')+label,fontsize=9)
        fig.savefig(destination/'public-mesh-source.png',dpi=150,facecolor='white')
        plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    destination = args.destination.resolve()
    validation = results(root)
    destination.mkdir(parents=True,exist_ok=True)
    plot_results(root,validation,destination)
    save_json(destination/'validation.json',validation)
