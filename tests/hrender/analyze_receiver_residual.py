"""Score signed single-frame estimates, analytic support, and reprojected movement against traced references."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from analyze_six_ray_study import boundary_candidates, floor_points, pixel_areas
from receiver_residual_transport import PREVIOUS, RESULTS
from study_receiver_residual import SEEDS
from study_six_ray_beams import Crop, NODES, bases, quadrature, read_json, save_json


def fields(path, prefix=''):
    with np.load(path) as f:
        return [f[f'{prefix}v{i}'].astype('f8') for i in range(9)]


def norm(x):
    return np.sqrt(np.sum(x*x))


def analytic():
    uv = quadrature(256)
    def outcome(points, fixture):
        x, y = points.T
        if fixture == 'hole':
            return (x-1/3)**2 + (y-1/3)**2 < .1**2
        return (x*x + y*y < .08**2) | ((x-.5)**2 + y*y < .08**2)

    def predicted(live, points):
        w = bases(points)[0] * live
        flux = w.sum(axis=1)
        return flux, (w @ NODES[:, 0])/np.where(flux > 0, flux, 1)

    def gap(x):
        return (x > .16) & (x < .36)

    result = {}
    for fixture, exact in [('hole', 2*np.pi*.1**2), ('disconnected', 1.5*np.pi*.08**2)]:
        live = outcome(NODES, fixture)
        f, px = predicted(live, uv)
        g = f*gap(px)
        entry = {'exactMass':float(exact), 'nodeHits':int(live.sum()), 'baseMass':float(f.mean()),
                 'baseGapMass':float(g.mean()) if fixture == 'disconnected' else None, 'independentTrials':32768}
        for m in (1, 4, 16):
            rng = np.random.default_rng(3427+m)
            a = rng.random((32768*m, 2))
            a = np.where(a.sum(axis=1, keepdims=True)>1, 1-a, a)
            w, x = predicted(live, a)
            true = outcome(a, fixture).astype('f8')
            total = f.mean() + (true-w).reshape(-1, m).mean(axis=1)
            e = {'mean':float(total.mean()), 'std':float(total.std()),
                 'noTrueHitFraction':float((true.reshape(-1, m).sum(axis=1)==0).mean())}
            if fixture == 'disconnected':
                estimate = g.mean() + (true*gap(a[:, 0])-w*gap(x)).reshape(-1, m).mean(axis=1)
                e.update(gapMean=float(estimate.mean()), gapStd=float(estimate.std()))
            entry[str(m)] = e
        result[fixture] = entry
    return result


def camera_warps(records, masks, reference):
    views = [Crop({'camera':{'viewProjectionIndexedRows':r['matrix']},
                   'reference':{'roi':[*r['lo'], *(np.add(r['lo'],r['size']))]}}) for r in records]
    result = []
    offsets = ((0,0),(1,0),(0,1),(1,1))
    for i in range(1, len(views)):
        old, new = views[i-1:i+1]
        y, x = np.nonzero(masks[i])
        world = floor_points(new.mat, x+new.lo[0]+.5, y+new.lo[1]+.5)
        p = old.project(world)-.5
        a, b = np.floor(p).astype('i8').T
        inside = (a>=0) & (b>=0) & (a+1<old.size[0]) & (b+1<old.size[1]) & np.isfinite(p).all(axis=1)
        y,x,a,b,p = (v[inside] for v in (y,x,a,b,p))
        visible = np.logical_and.reduce([masks[i-1][b+oy,a+ox] for ox,oy in offsets])
        y,x,a,b,p = (v[visible] for v in (y,x,a,b,p))
        dx,dy = p.T-(a,b)
        inv_area = 1/pixel_areas(new.mat, x+new.lo[0], y+new.lo[1])
        interp = [(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy]
        kernels = [(b+oy, a+ox, weight/pixel_areas(old.mat,a+old.lo[0]+ox,b+old.lo[1]+oy))
                   for (ox,oy),weight in zip(offsets,interp)]
        scale = np.sum((reference[i][y,x]*inv_area)**2)
        result.append((y,x,inv_area,kernels,scale))
    return result


def motion(errors, warps):
    energy, denom = np.zeros(2), np.zeros(2)
    for i, (y,x,inv_area,kernels,scale) in enumerate(warps):
        diff = errors[i+1][y,x]*inv_area
        for b,a,w in kernels:
            diff -= errors[i][b,a]*w
        mode = int(i>=4)
        energy[mode] += np.sum(diff*diff)
        denom[mode] += scale
    return np.sqrt(energy/denom).tolist()


def find_line(image, rect, mask):
    x0,y0,x1,y1 = rect
    data = image[y0:y1,x0:x1]
    valid = mask[y0:y1,x0:x1]
    # Choose a high-contrast horizontal cross-section once from reference half A.
    d = np.lib.stride_tricks.sliding_window_view(data, 5, axis=0).mean(axis=-1)
    m = np.lib.stride_tricks.sliding_window_view(valid, (5,41)).all(axis=(-2,-1))
    score = d[:,20:-20] - .5*(d[:,:-40]+d[:,40:])
    if not m.any():
        raise ValueError(f'No directly visible profile in {rect}.')
    y,x = np.unravel_index(np.argmax(np.where(m,score,-np.inf)),score.shape)
    return [int(x)+20+x0, int(y)+2+y0]


def line_metrics(image, center):
    x,y = center
    p = image[y-2:y+3,x-20:x+21].mean(axis=0)
    peak = 8+int(np.argmax(p[8:-8]))
    level = (.5*p[peak] + .25*(np.median(p[:4])+np.median(p[-4:])))
    left = np.flatnonzero(p[:peak] <= level)
    right = np.flatnonzero(p[peak+1:] <= level)
    if not len(left) or not len(right):
        width = None
    else:
        a,b = left[-1],peak+right[0]
        cross_a = a+(level-p[a])/max(p[a+1]-p[a],1e-30)
        cross_b = b+(p[b]-level)/max(p[b]-p[b+1],1e-30)
        width = float(cross_b-cross_a)
    return {'peakX':x+peak-20, 'fwhmPx':width}


def measure(est, ref, mask, warps, centers):
    errors = [a-b for a,b in zip(est,ref)]
    def pooled(a, k):
        return np.add.reduceat(np.add.reduceat(a,np.arange(0,a.shape[0],k),axis=0),np.arange(0,a.shape[1],k),axis=1)
    return {'relL2':float(norm(errors[0])/norm(ref[0])),
            'relL2At4pxAnd16px':[float(norm(pooled(errors[0],k))/norm(pooled(ref[0],k))) for k in (4,16)],
            'fluxRatio':float(est[0].sum()/ref[0].sum()),
            'negativeFraction':float(np.sum(est[0]<-1e-7*ref[0].max())/mask.sum()),
            'yawAndTranslation':motion(errors,warps), 'profiles':[line_metrics(est[0],c) for c in centers]}


def analyze(case, root):
    destination = root/case
    aa, bb = (fields(destination/'reference.npz',f'h{i}') for i in (0,1))
    ref = [(a+b)/2 for a,b in zip(aa,bb)]
    masks = [x.astype(bool) for x in fields(destination/'masks.npz')]
    records = read_json(destination/'views.json')
    warps = camera_warps(records,masks,ref)
    rects = ([(730,470,1110,730)] if case=='mirror' else [(870,600,1070,800),(520,550,720,750)])
    centers = [find_line(aa[0],r,masks[0]) for r in rects]
    metrics = {}
    def save(name, image):
        metrics[name] = measure(image, ref, masks[0], warps, centers)
        metrics[name]['l2VsEachIndependentHalf'] = [float(norm(image[0]-a[0])/norm(a[0])) for a in (aa,bb)]
    save('referenceHalf',aa)
    for grid in ('full','80','50'):
        base = fields(destination/f'{grid}-base.npz')
        save(grid+'-base',base)
        if grid == 'full':
            full = base[0]
            continue
        for method in ('refine',*[f'{m}-{s}' for m in ('mixed','uniform') for s in SEEDS]):
            delta = fields(destination/f'{grid}-{method}.npz')
            name = grid+'-'+method
            save(name,[a+b for a,b in zip(base,delta)])
            if method != 'refine':
                # Even a per-image coefficient chosen with the answer in hand cannot beat this error.
                den = np.sum(delta[0]**2)
                alpha = float(np.clip(np.sum((ref[0]-base[0])*delta[0])/den,0,1)) if den else 0.
                metrics[name]['oracleResidualScale'] = alpha
                metrics[name]['oracleRelativeL2'] = float(norm(base[0]+alpha*delta[0]-ref[0])/norm(ref[0]))
    for s in SEEDS:
        save(f'direct-{s}',fields(destination/f'direct-{s}.npz'))
    result = {'staticMaskPixels':int(masks[0].sum()), 'motionPairs':[len(w[0]) for w in warps],
              'profileCenters':centers, 'referenceProfiles':[line_metrics(ref[0],c) for c in centers],
              'reference':read_json(destination/'reference.json'),'metrics':metrics,
              'grids':{g:read_json(destination/f'{g}.json') for g in ('full','80','50')}}
    if case=='mirror' and all((PREVIOUS/p).is_file() for p in ('public-yaw0-q16.npz','public-mixed-yaw0.npz')):
        old = np.load(PREVIOUS/'public-yaw0-q16.npz')
        previous = boundary_candidates(old,np.load(PREVIOUS/'public-mixed-yaw0.npz'),16)['quadratic_massMoment16']
        result['archivedBaselineRepeatRelativeL2'] = float(norm(full-previous)/norm(previous))
        assert np.array_equal(old['visible'],masks[0])
    if all((destination/n).exists() for n in ('conditional.npz','order32-full.npz','order32-80.npz','order32-50.npz')):
        with np.load(destination/'conditional.npz') as data:
            ha,hb = data['h0v0'],data['h1v0']
        conditional = .5*(ha+hb)
        def compare(a,b):
            return float(norm(a-b)/norm(b))
        checks = {'conditionalHalfScale':compare(ha,conditional),
                  'conditionalToContinuous':compare(conditional,ref[0]), 'reconstruction':{}}
        for name in ('full','80','50'):
            fine = first_image(destination/f'order32-{name}.npz')
            coarse = first_image(destination/f'{name}-base.npz')
            if name != 'full':
                coarse += first_image(destination/f'{name}-refine.npz')
            checks['reconstruction'][name] = {
                'q16VsConditional':compare(coarse,conditional),'q32VsConditional':compare(fine,conditional),
                'q32VsContinuous':compare(fine,ref[0]), 'q16VsQ32':compare(coarse,fine),
                'q32VersusContinuousHalves':[compare(fine,z[0]) for z in (aa,bb)],
                'q32FluxRatio':float(fine.sum()/ref[0].sum()), 'q32Profiles':[line_metrics(fine,c) for c in centers]}
            if name != 'full':
                for policy in ('uniform-children','second-tie'):
                    alternate = first_image(destination/f'order32-{name}-{policy}.npz')
                    checks['reconstruction'][name][policy] = compare(alternate,ref[0])
            checks['reconstruction'][name]['supportAudit'] = read_json(destination/f'order32-{name}-support.json')
            path = destination/f'motion32-{name}.npz'
            if path.exists():
                moving = fields(path)
                check = compare(moving[0],fine)
                assert check < 1e-5, f'Frame zero changed between static and moving runs: {check}'
                checks['reconstruction'][name]['q32YawAndTranslation'] = motion([x-y for x,y in zip(moving,ref)],warps)
        result['integrationCheck'] = checks
    return result


def first_image(path):
    with np.load(path) as f:
        return f['v0'].astype('f8')


def figure(root, result):
    chinese = next((name for name in ('Microsoft YaHei','Noto Sans CJK SC','SimHei')
                    if name in font_manager.get_font_names()),None)
    if chinese:
        plt.rcParams['font.family'] = chinese
    titles = (['独立光追参考（5.37 亿条）','全部光路用于原有节点','约 52 万条用于修正像素','约 52 万条用于细分光束']
              if chinese else ['Independent ray trace','All paths at nodes','Interior pixel residual','Positive subdivision'])
    fig, axes = plt.subplots(2,4,figsize=(13,5.8),layout='constrained')
    for row,case in enumerate(('mirror','slab')):
        d = root/case
        ref = np.load(d/'reference.npz')
        center = result[case]['profileCenters'][0]
        x,y = center
        crop = np.s_[y-70:y+70,x-108:x+108]
        base = first_image(d/'80-base.npz')
        images = [((ref['h0v0']+ref['h1v0'])/2)[crop],first_image(d/'full-base.npz')[crop],
                  (base+first_image(d/'80-uniform-101.npz'))[crop],
                  (base+first_image(d/'80-refine.npz'))[crop]]
        scale = np.percentile(images[0][images[0]>0],99)
        for i,(axis,im) in enumerate(zip(axes[row],images)):
            axis.imshow(np.sqrt(np.clip(im/scale,0,1)),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            if row==0:
                axis.set_title(titles[i],fontsize=11)
            axis.set_xticks([])
            axis.set_yticks([])
            if i==0:
                axis.set_ylabel((['镜面反射','双折射板'] if chinese else ['Mirror','Two refractions'])[row],fontsize=12)
            metric = None if i==0 else result[case]['metrics'][['','full-base','80-uniform-101','80-refine'][i]]['relL2']
            if metric is not None:
                label = '整幅相对误差' if chinese else 'Full-view relative L2'
                axis.set_xlabel(f'{label}   {100*metric:.1f}%')
    title = ('同一机位的接收面焦散   ·   各候选均为 260 万条光路' if chinese else
             'Caustic flux on the directly visible floor  |  identical 2.6M-path candidate budgets')
    fig.suptitle(title,fontsize=14)
    fig.savefig(root/'receiver-residual-comparison.png',dpi=150,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=RESULTS)
    args = p.parse_args()
    result = {'analytic':analytic()}
    for case in ('mirror','slab'):
        result[case] = analyze(case,args.output)
        print(case, {k:round(v['relL2'],5) for k,v in result[case]['metrics'].items()},flush=True)
    save_json(args.output/'summary.json',result)
    figure(args.output,result)
