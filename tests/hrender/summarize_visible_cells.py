"""Collect the visible-cell experiment, including renderer costs and matched reference crops."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_surface_replay import exr, reference_data, relative_l2
from compare_surface_scatter import LUMA
from run_caustic_scanline import check_camera
from run_fixed_budget_density import read_json, save_json, sha256
from run_surface_scatter import percentiles
from summarize_shared_film import focus_metrics, gpu_outside_reconstruction


BASE, DISK, CELLS = 'density-filtered', 'disk-clip', 'visible-cells'
MODES = (BASE, DISK, CELLS)
LABELS = ('Pixel / grid control', 'Disk clip test', 'Visible cells')
COLORS = ('#445573', '#c67a18', '#007e74')


def work_counters(s):
    w = s.get('cellWork', {})
    geometric = s['directPixels'] + sum(w.get(k, 0) for k in ('rootTests', 'leafTests', 'boundaryTests'))
    channels = 3 if s['coloredFootprints'] else 1
    interiors = w.get('interiorRoots', 0) + w.get('interiorLeaves', 0)
    coefficient_adds = 6 * channels * interiors
    boundary_adds = channels * w.get('boundaryPositive', 0)
    return dict(rasterPositive=s['directPixels'], geometryOperations=geometric, coefficientAdds=coefficient_adds,
                boundaryAdds=boundary_adds, geometryPlusComputeAdds=geometric+coefficient_adds+boundary_adds,
                cellWork=w, routedBeams=s.get('routedBeams', 0), beamCount=s['beams'],
                beamFingerprint=s['inputFingerprint'], cellBytes=s.get('cellStorageBytes', 0),
                colored=s['coloredFootprints'], residentFull=s['residentFullBreakdown'])


def focus_shape(folder):
    source = folder/'focus-linear.npz'
    result = focus_metrics(source)
    with np.load(source) as pair:
        for key, info in result.items():
            y = pair[key] @ LUMA
            py, px = np.unravel_index(np.argmax(y), y.shape)
            half = (y.max() + y.min()) / 2
            widths = []
            for line, at in ((y[py, :], px), (y[:, px], py)):
                a = b = at
                while a > 0 and line[a-1] >= half:
                    a -= 1
                while b+1 < len(line) and line[b+1] >= half:
                    b += 1
                if a == 0 or b == len(line)-1:
                    widths.append(None)
                else:
                    left = a-(line[a]-half)/(line[a]-line[a-1])
                    right = b+(line[b]-half)/(line[b]-line[b+1])
                    widths.append(float(right-left))
            info['peakXY'] = [int(px),int(py)]
            info['fwhmXYInPixels'] = widths
    return result


def summarize(root):
    native = root/'release'
    def labels(cases, scales=(1,), seed=1337):
        return {f'{case}-{scale}-{seed}' for case in cases for scale in scales}
    scaling = labels(['near'], (1, 2, 4))
    window = labels(['front', 'ring-mixed'])
    expected = {'work-native':scaling, 'rgb-work':labels(['near-rgb'], (1,4)),
                'gpu-scale':scaling, 'gpu':labels(['front','near']),
                'window':window, 'window-repeat':window | labels(['near']), 'window-scale':labels(['near'], (4,)),
                'idle-previous':window,
                'quality':labels(['near','lens','curved','tilt','front','ring-mixed']),
                'seed2':labels(['near','lens'],seed=58013), 'stress-images':labels(['near','near-rgb'],(4,)),
                'motion':labels(['near','lens'])}
    evidence = {'budget': {'dimensions': [1920,1080], 'emittedPaths': 2600000, 'maxBounces': 24,
                           'freshPhotonsEveryFrame': True, 'denoising': False, 'lightingHistory': False},
                'oracle': read_json(root/'cell-oracle.json'), 'runs': {}, 'work': {},
                'gpu': {}, 'window': {}, 'quality': {}, 'references': {}}
    for name in ('work-native', 'rgb-work', 'gpu', 'gpu-scale', 'window', 'window-repeat', 'window-scale', 'idle-previous',
                 'quality', 'seed2', 'stress-images', 'motion'):
        directory = (root if name == 'idle-previous' else native)/name
        manifest = directory/'summary.json'
        batch = read_json(manifest)
        if batch['resolution'] != [1920,1080] or batch['photonCount'] != 2600000 or batch['maxBounces'] != 24:
            raise ValueError(f'Changed budget in {name}')
        if set(batch['cases']) != expected[name]:
            raise ValueError(f'Incomplete native cases in {name}')
        evidence['runs'][name] = dict(summarySha256=sha256(manifest), executableSha256=batch['executableSha256'],
                                      includes=batch['includeSha256'], rendererShader=batch['shaderSha256'],
                                      modes=batch['modes'], warmup=batch['warmupFrames'],workMode=batch['workMode'])
        for case, modes in batch['cases'].items():
            if batch['phase'] == 'work':
                evidence['work'][case] = {m:work_counters(modes[m]['scanline']) for m in MODES}
                if name == 'rgb-work' and not evidence['work'][case][CELLS]['colored']:
                    raise ValueError('Two-color control did not exercise RGB accumulation')
            elif batch['phase'] == 'gpu':
                evidence['gpu'].setdefault(name, {})[case] = {
                    m:{k:v[k] for k in ('sampleCount','pipelineGpuMs','reconstructMs')} for m,v in modes.items()}
                if name == 'gpu':
                    for m in modes:
                        report = directory/case/m/'result.json'
                        stage = evidence['gpu'][name][case][m]
                        stage['outsideReconstructionMs'] = gpu_outside_reconstruction(report)
                        performance = read_json(report)['performance']
                        times = [sample['traceDepositMs'] for sample in performance['sspmStages']
                                 if sample['frame'] > performance['warmupFrames']]
                        if len(times) != stage['sampleCount']:
                            raise ValueError(f'Missing photon transport timings in {report}')
                        stage['photonTraceAndDepositMs'] = percentiles(times)
            elif batch['phase'] == 'window-motion':
                evidence['window'].setdefault(name, {})[case] = {
                    m:{k:v[k] for k in ('sampleCount','frameMs','medianFps')} for m,v in modes.items()}
            elif batch['phase'] == 'motion':
                evidence.setdefault('motion', {})[case] = modes['motion']
            else:
                case_quality = evidence['quality'][case] = {'comparisons': modes['comparisons'], 'methods': {}}
                for mode in batch['modes']:
                    result = modes[mode]
                    method = {k:v for k,v in result.items() if k.startswith('offline')}
                    if result['scanline']:
                        method['beamFingerprint'] = result['scanline']['inputFingerprint']
                        method['routedBeams'] = result['scanline'].get('routedBeams', 0)
                    focus = directory/case/mode
                    if (focus/'focus-linear.npz').is_file():
                        method['focus'] = focus_shape(focus)
                    case_quality['methods'][mode] = method
    if evidence['oracle']['nativeNear']['inputFingerprint'] != evidence['work']['near-1-1337'][BASE]['beamFingerprint']:
        raise ValueError('Independent oracle did not use the measured native records')
    for case in ('near', 'lens', 'curved'):
        run = read_json(native/'quality'/f'{case}-1-1337'/BASE/'result.json')
        _, _, ref = reference_data(case,root.parent/'SSPM-Surface-Replay-20261112',run)
        evidence['references'][case] = {k:v for k,v in ref.items() if k in
            ('spp','sha256','integrator','globalConvergenceFlag','referenceConvergedAt1Percent')}

    sphere = root.parent/'SSPM-Shared-Film-20261130/sphere-native'
    previous = read_json(sphere/'combined/runtime.json')
    current = read_json(native/'quality/curved-1-1337'/CELLS/'result.json')
    check_camera(previous['camera'], current['camera'])
    if previous['surfaceBoundary']['causticScanline']['inputFingerprint'] != current['surfaceBoundary']['causticScanline']['inputFingerprint']:
        raise ValueError('Sphere ablation uses different photon records')
    with np.load(sphere/'sphere-comparison.npz') as ablation:
        mask = ablation['sphereInterior']
        truth = ablation['reference'][mask]
        evidence['sphereInterior'] = {'pixels':int(mask.sum()), 'sourceSha256':sha256(sphere/'sphere-comparison.npz'),
                                      'rawVisibleHitsL2':relative_l2(ablation['rawHitsWithSameGlobal'][mask],truth)}
        for mode in MODES:
            with np.load(native/'quality/curved-1-1337'/mode/'curved-linear.npz') as sample:
                evidence['sphereInterior'][mode] = relative_l2(sample['image'][mask],truth)
                if mode == BASE:
                    evidence['sphereInterior']['repeatControlL2'] = relative_l2(sample['image'][mask],ablation['screen'][mask])

    previous = root.parent/'SSPM-Screen-Bands-20261129'
    moving = evidence['movingFocus'] = {}
    comparison = read_json(previous/'moving-focus/reference-comparison.json')
    for frame in (20,21):
        prefix = f'moving-focus-{frame}'
        path = previous/'moving-focus'/f'traced-{frame}.exr'
        truth = exr(path)
        old = previous/'release-motion/lens-1-1337'/BASE
        row = moving[str(frame)] = {'referenceSpp':comparison[str(frame)]['spp'], 'sha256':sha256(path)}
        for mode in MODES:
            new = native/'motion/lens-1-1337'/mode
            check_camera(read_json(new/(prefix+'.json')),read_json(old/(prefix+'.json')))
            with np.load(new/(prefix+'.npz')) as a, np.load(old/(prefix+'.npz')) as b:
                np.testing.assert_array_equal(a['roi'],comparison[str(frame)]['roi'])
                np.testing.assert_allclose(a['world'],b['world'],rtol=0,atol=2e-5)
                row[mode] = relative_l2(a['image'],truth)

    evidence['paperLauncher'] = {}
    for name, filename, mode in (('default','paper-window.json',12),('VisibleCells','cells-window.json',17)):
        path = native/filename
        run = read_json(path)
        if (not run['success'] or run['gameS2']['causticScanline'] != mode or run['sspmNearGuiding']['actualTotalRays'] != 2600000
                or (run['width'],run['height'],run['frames']) != (1920,1080,32) or run['photonMaxBounces'] != 24 or run['snapshot']
                or not run['gameS2']['freshPhotonsEveryFrame'] or run['gameS2']['imageDenoising'] or run['gameS2']['radianceHistory']):
            raise ValueError(f'Unexpected paper launcher configuration in {path}')
        evidence['paperLauncher'][name] = dict(mode=mode,frames=run['frames'],reportSha256=sha256(path))
    builds = {(v['executableSha256'],v['rendererShader'],tuple(sorted(v['includes'].items())))
              for k,v in evidence['runs'].items() if k != 'idle-previous'}
    if len(builds) != 1:
        raise ValueError('Final experiments did not use a single renderer build')
    evidence['timingEnvironment'] = read_json(root/'environment.json')
    return evidence


def draw(root, evidence, destination):
    fig, axes = plt.subplots(1,2,figsize=(10.4,4.15),layout='constrained')
    scales = (1,2,4)
    for mode, label, color in zip(MODES,LABELS,COLORS):
        work = [evidence['work'][f'near-{s}-1337'][mode]['geometryPlusComputeAdds']/1e6 for s in scales]
        time = [evidence['gpu']['gpu-scale'][f'near-{s}-1337'][mode]['reconstructMs']['totalMs']['p50'] for s in scales]
        for ax, values in zip(axes,(work,time)):
            ax.plot(scales,values,marker='o',color=color,label=label,linewidth=2)
            ax.set_xticks(scales,('1×','2×','4×'))
            ax.set_xlabel('Scale of both footprint axes')
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y',alpha=.22)
            ax.set_axisbelow(True)
            ax.set_ylim(bottom=0)
    axes[0].set_ylabel('Count (millions)')
    axes[0].set_title('Kernel tests and additional compute atomics',loc='left',fontsize=11)
    axes[1].set_ylabel('GPU milliseconds, median')
    axes[1].set_title('Full caustic reconstruction',loc='left',fontsize=11)
    axes[0].legend(frameon=False,loc='upper left',fontsize=9)
    fig.suptitle('Cornell close view · 1920 × 1080 · 2.6M emitted paths',fontsize=14)
    fig.savefig(destination/'work-and-time.png',dpi=155)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2,3.55),layout='constrained')
    rows = (('Cornell front','front-1-1337',('window','window-repeat')),
            ('Ring','ring-mixed-1-1337',('window','window-repeat')),
            ('Cornell close','near-1-1337',('window-repeat',)),
            ('Cornell close · 4× axes','near-4-1337',('window-scale',)))
    for mode, label, color, offset in ((BASE,LABELS[0],COLORS[0],-.12),(CELLS,LABELS[2],COLORS[2],.12)):
        for i, (_, case, batches) in enumerate(rows):
            values = [evidence['window'][batch][case][mode]['frameMs']['p95'] for batch in batches]
            ax.plot([min(values),max(values)],[i+offset,i+offset],color=color,linewidth=2)
            ax.scatter(values,[i+offset]*len(values),color=color,s=40,label=label if i==0 else None)
    ax.axvline(1000/30,linestyle='--',color='#8b5550',linewidth=1.2,label='30 FPS frame budget')
    ax.set_yticks(range(len(rows)),[r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel('95th percentile of window frame intervals (ms) · one dot per run')
    ax.grid(axis='x',alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.23),ncol=3,fontsize=9)
    ax.set_title('Moving camera · 95 measured frame intervals per run',loc='left',fontsize=13)
    fig.savefig(destination/'moving-window.png',dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(8.4,2.9),layout='constrained')
    folder = root/'release/quality/lens-1-1337'
    with np.load(folder/BASE/'focus-linear.npz') as pair, np.load(folder/CELLS/'focus-linear.npz') as candidate:
        images = (pair['reference'],pair['candidate'],candidate['candidate'])
        max_y = np.max(images[0] @ LUMA)
        for ax,image,title in zip(axes,images,('Traced reference · 32,768 spp','Paper control','Visible cells')):
            ax.imshow(np.log1p(image @ LUMA),vmin=0,vmax=np.log1p(max_y),cmap='magma',interpolation='nearest')
            ax.set_title(title,fontsize=11)
            ax.axis('off')
    fig.suptitle('Lens focus · same film pixels and logarithmic luminance scale',fontsize=12)
    fig.savefig(destination/'lens-focus.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    args=parser.parse_args()
    result=summarize(args.study)
    args.destination.mkdir(parents=True,exist_ok=True)
    save_json(args.destination/'validation.json',result)
    draw(args.study,result,args.destination)
