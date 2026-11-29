"""Score finite-pixel photon estimates against independent references and reprojected motion."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from analyze_receiver_residual import camera_warps, fields, find_line, line_metrics, measure, motion, norm
from curved_glass_transport import MOTION_RECT
from study_receiver_bandwidth import CASES, FIXED, HOLDOUT, METHODS, OUT, PHOTON_COUNT, SEEDS, SQUARE, read_json, save_json, source


def static(path, key='v0'):
    with np.load(path) as data:
        return data[key].astype('f8')


def reference_selection(dest, r0, r1):
    # Isolate loss from the available isotropic supports vs noisy single-frame selection.
    # Select on reference half A and initial rendered seed; evaluate on half B and a fresh seed.
    first = np.stack([static(dest/f'{m}-{SEEDS[0]}.npz') for m in FIXED])
    labels = np.zeros(r0.shape,'u1')
    best = np.full(r0.shape, np.inf)
    for i, image in enumerate(first):
        error = np.pad((image-r0)**2,8)
        integral = np.pad(error.cumsum(0).cumsum(1),((1,0),(1,0)))
        local = integral[17:,17:]+integral[:-17,:-17]-integral[:-17,17:]-integral[17:,:-17]
        update = local<best
        labels[update] = i
        best[update] = local[update]
    def selected(stack):
        return np.take_along_axis(stack,labels[None,:,:],axis=0)[0]
    alt = np.stack([static(dest/f'{m}-{SEEDS[1]}.npz') for m in FIXED])
    return dict(sameSeedVsHalfB=float(norm(selected(first)-r1)/norm(r1)),
                independentSeedVsHalfB=float(norm(selected(alt)-r1)/norm(r1)),
                independentFixedVsHalfB={m:float(norm(v-r1)/norm(r1)) for m,v in zip(FIXED,alt)})


def motion_correction(halfdiff, warps):
    # <(e-r0),(e-r1)> = |e-(r0+r1)/2|² - |(r0-r1)/2|², including after linear reprojection.
    floor = np.asarray(motion(halfdiff,warps))**2
    noise,den = np.zeros(2),np.zeros(2)
    for i,(y,x,inv_area,_,scale) in enumerate(warps):
        group = int(i>=4)
        noise[group] += np.sum((halfdiff[i+1][y,x]*inv_area)**2)
        den[group] += scale
    return floor,1-noise/den


def score(case):
    src, dest = source(case), OUT/case
    run = read_json(dest/'run.json')
    if run['paths']!=PHOTON_COUNT or any(sum(v)!=PHOTON_COUNT for v in run['optixBatchSizes'].values()):
        raise ValueError(f'Optical path budget mismatch in {case}')
    for pair in run['checks']:
        if pair['changedHit'] or pair['relativeFluxL1']>1e-6 or pair['landDeltaP99']>1e-5:
            raise ValueError(f'Differential trace changed the evaluated photons in {case}: {pair}')
    ref_file = src/'reference.npz'
    a, b = (fields(ref_file, f'h{i}') for i in range(2))
    ref = [(u+v)/2 for u,v in zip(a,b)]
    masks = [v.astype(bool) for v in fields(src/'masks.npz')]
    rectangles = {'mirror':[(730,470,1110,730)], 'slab':[(870,600,1070,800),(520,550,720,750)]}
    centers = [find_line(a[0], r, masks[0]) for r in rectangles.get(case,[MOTION_RECT])]
    warps = camera_warps(read_json(src/'views.json'), masks, ref)
    floor,den_scale = motion_correction([.5*(u-v) for u,v in zip(a,b)],warps)
    def motion_mse(metrics):
        return ((np.square(metrics['yawAndTranslation'])-floor)/den_scale).tolist()
    other_half = [line_metrics(b[0], c) for c in centers]
    r0, r1 = a[0], b[0]
    cross_energy = np.sum(r0*r1)
    reference = dict(centers=centers, h0=[line_metrics(r0,c) for c in centers], h1=other_half,
                     motionReferenceNoiseRelative=np.sqrt(floor).tolist(), motionDenominatorScale=den_scale.tolist(),
                     splitRelL2=float(norm(r0-r1)/norm(ref[0])), pathsPerHalf=run['referenceHalf'])
    methods = {}
    for method in METHODS:
        base_path = dest/f'{method}-{SEEDS[0]}.npz'
        seq = fields(base_path)
        metrics = measure(seq, ref, masks[0], warps, centers)
        metrics['halfCorrectedMotionMSE'] = motion_mse(metrics)
        alt = static(dest/f'{method}-{SEEDS[1]}.npz')
        timing = run['timings'][method]
        metrics.update(secondSeedL2=float(norm(alt-ref[0])/norm(ref[0])),
                       secondSeedVsHalfB=float(norm(alt-r1)/norm(r1)),
                       secondSeedProfiles=[line_metrics(alt,c) for c in centers],
                       sameViewSeedDifference=float(norm(seq[0]-alt)/norm(ref[0])),
                       halfCorrectedMSE=[float(np.sum((m-r0)*(m-r1))/cross_energy) for m in (seq[0],alt)],
                       timingMs={k:float(np.median([t[k] for t in timing])) for k in timing[0]},
                       p95Ms=float(np.percentile([t['total'] for t in timing],95)))
        if method.startswith('diff'):
            finer = static(base_path,'q256')
            metrics['quadrature256'] = dict(relL2=float(norm(finer-ref[0])/norm(ref[0])),
                                             difference=float(norm(finer-seq[0])/norm(ref[0])),
                                             profiles=[line_metrics(finer,c) for c in centers])
            audit = dest/f'{method}-integration.npz'
            if audit.is_file():
                prior = seq[0]
                convergence = {}
                for q in (256,1024,4096):
                    image = static(audit,f'q{q}v0')
                    convergence[str(q)] = dict(relL2=float(norm(image-ref[0])/norm(ref[0])),
                            changeFromPrevious=float(norm(image-prior)/norm(ref[0])),
                            profiles=[line_metrics(image,c) for c in centers],fluxRatio=float(image.sum()/ref[0].sum()))
                    prior = image
                moving = fields(audit,'q256')
                metrics['refinedMotion256'] = motion([x-y for x,y in zip(moving,ref)],warps)
                metrics['integration'] = convergence
        methods[method] = metrics
    best = min(FIXED, key=lambda m:methods[m]['relL2'])
    result = dict(reference=reference, methods=methods, bestFixedByStaticReference=best,
                  referenceSelectedIsotropic=reference_selection(dest,r0,r1))
    boundary_file = dest/'pixel-boundary.json'
    if boundary_file.is_file():
        follow = read_json(boundary_file)
        if follow['paths']!=PHOTON_COUNT or follow['seeds']!=[SEEDS[0],HOLDOUT]:
            raise ValueError('Subpixel ablation budget or samples changed.')
        out = {}
        for m,times in follow['timings'].items():
            first = static(dest/f'{m}-{SEEDS[0]}.npz')
            alt = fields(dest/f'{m}-{HOLDOUT}.npz')
            latest = measure(alt, ref, masks[0], warps, centers)
            if m in SQUARE:
                primary = measure(fields(dest/f'{m}-{SEEDS[0]}.npz'),ref,masks[0],warps,centers)
            else:
                primary = {key:methods[m][key] for key in latest}
            primary['halfCorrectedMotionMSE'] = motion_mse(primary)
            latest['halfCorrectedMotionMSE'] = motion_mse(latest)
            out[m] = dict(primary=primary, heldout=latest,
                          sameViewSeedDifference=float(norm(first-alt[0])/norm(ref[0])),
                          halfBRelL2=float(norm(alt[0]-r1)/norm(r1)),
                          timingMs={k:float(np.median([t[k] for t in times])) for k in times[0]},
                          p95Ms=float(np.percentile([t['total'] for t in times],95)))
        result['pixelBoundary'] = out
    save_json(dest/'scores.json', result)
    print(case, 'fixed', best, 'adaptive', round(methods['adaptive']['relL2'],4),
          'diff16',round(methods['diff16']['relL2'],4),'disk',round(methods['disk']['relL2'],4), flush=True)
    return result


def figures(results):
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    titles = {'mirror':'法线贴图镜面', 'slab':'双折射板', 'small':'曲面玻璃 · 1° 面光源'}
    boundary = all('pixelBoundary' in r for r in results.values())
    refined = all('integration' in r['methods']['diff64'] for r in results.values())
    variants = [('reference','独立光追参考'), ('disk','世界圆核'), ('diff64','光子微分 · 精细积分' if refined else '光子微分'),
                ('adaptive','自适应 · 硬分箱')]
    variants.append(('square-adaptive','自适应 · 亚像素积分') if boundary else ('pixel2','固定像素核 σ=2.24'))
    fig, axes = plt.subplots(3,5,figsize=(13.6,7.4),layout='constrained')
    for row,(case,label) in enumerate(titles.items()):
        x,y = results[case]['reference']['centers'][0]
        roi = np.s_[y-64:y+65,x-87:x+88]
        path = source(case)/'reference.npz'
        reference = .5*(static(path,'h0v0')+static(path,'h1v0'))
        white = np.quantile(reference[roi], .995)
        for col,(method,name) in enumerate(variants):
            ax = axes[row,col]
            image = reference if method=='reference' else static(OUT/case/f'{method}-{SEEDS[0]}.npz')
            if method=='diff64' and refined:
                image = static(OUT/case/'diff64-integration.npz','q4096v0')
            ax.imshow(np.arcsinh(image[roi]*4/white)/np.arcsinh(4),cmap='gray',vmin=0,vmax=1,
                      interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            if row==0:
                ax.set_title(name)
            if col==0:
                ax.set_ylabel(label)
    fig.suptitle('同一条焦线的局部入射通量，每行共用曝光',fontsize=15)
    fig.savefig(OUT/'focus.png',dpi=148)
    plt.close(fig)

    fig, axes = plt.subplots(3,1,figsize=(10.2,8.4),layout='constrained')
    groups = np.arange(len(CASES))
    curves = [('disk','世界圆核','#735599','o'),('diff64','光子微分（64 点积分）','#bb713a','s'),
              ('best','固定档（按参考事后选择）','#3279a0','^'),('adaptive','自适应 · 硬分箱','#098174','D')]
    for method,label,color,marker in curves:
        rows = [results[c]['methods'][results[c]['bestFixedByStaticReference'] if method=='best' else method]
                for c in CASES]
        for ax, values in zip(axes, ([100*r['relL2'] for r in rows],
                                    [100*r['yawAndTranslation'][0] for r in rows],
                                    [r['timingMs']['total'] for r in rows])):
            ax.plot(groups,values,ls='',marker=marker,color=color,label=label,ms=6,alpha=.9)
    if boundary:
        rows = [results[c]['pixelBoundary']['square-adaptive'] for c in CASES]
        for ax,vs in zip(axes,([100*r['primary']['relL2'] for r in rows],
                               [100*r['primary']['yawAndTranslation'][0] for r in rows],
                               [r['timingMs']['total'] for r in rows])):
            ax.plot(groups,vs,ls='',marker='x',color='#9d3c54',label='自适应 · 亚像素积分',ms=7)
    for ax,ylabel in zip(axes, ('静态相对 L2（%）','转头残差（%）','追光至通量图（ms）')):
        ax.set_ylabel(ylabel)
        ax.set_xticks(groups,['镜面','折射板','1°','6°','24°','1° 遮挡','6° 遮挡','24° 遮挡'])
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(ncol=3,frameon=False,fontsize=9)
    axes[2].set_yscale('log')
    fig.suptitle('同帧 260 万条真实光路，八组条件逐项比较',fontsize=14)
    fig.savefig(OUT/'accuracy-and-cost.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    all_scores = {case:score(case) for case in CASES}
    save_json(OUT/'summary.json',all_scores)
    figures(all_scores)
