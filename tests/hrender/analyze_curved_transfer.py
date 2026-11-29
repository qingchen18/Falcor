"""Score the curved glass trials against two independent reference halves and visualize the failure boundary."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze_finite_pixel_flux import load_reference, rel
from analyze_receiver_residual import camera_warps, fields, find_line, line_metrics, measure
from curved_glass_transport import ANGLES, CONDITIONS, DEST, MOTION_RECT
from study_curved_transfer import CONTROLS
from study_path_allocation import TIE_SEED
from study_six_ray_beams import read_json, save_json


def stored(case, method, q=64, views=9, seed=TIE_SEED):
    return DEST/case/f'{method}-q{q}-v{views}-s{seed}.npz'


def first_frame(path):
    with np.load(path) as z:
        return z['v0'].astype('f8')


def dot(a,b):
    return float(np.sum(a*b,dtype='f8'))


def analyze(case):
    dest = DEST/case
    halves,ref = load_reference(dest)
    r0,r1 = (h[0] for h in halves)
    with np.load(dest/'conditional.npz') as f:
        c0,c1 = (f[f'h{i}v0'].astype('f8') for i in range(2))
    conditional = (c0+c1)/2
    denominator = dot(r0,r1)
    source_error = dot(c0-r0,c1-r1)/denominator
    masks = [a.astype(bool) for a in fields(dest/'masks.npz')]
    records = read_json(dest/'views.json')
    warps = camera_warps(records,masks,ref)
    # One slice from half A; half B supplies the independent line width.
    center = find_line(r0,MOTION_RECT,masks[0])
    timer = read_json(dest/'timing.json')
    if read_json(dest/'reference.json')['raysPerHalf']!=2**28 or read_json(dest/'conditional.json')['raysPerHalf']!=2**28:
        raise ValueError('Reference budget changed.')

    def score_static(a):
        model = dot(a-c0,a-c1)/denominator
        interaction = (dot(a-c0,c1-r1)+dot(a-c1,c0-r0))/denominator
        total = dot(a-r0,a-r1)/denominator
        if not np.isclose(model+source_error+interaction,total,atol=1e-12):
            raise ValueError('Split-reference error terms do not add up.')
        return dict(relL2=rel(a,ref[0]), conditionalL2=rel(a,conditional),
                    vsEachHalf=[rel(a,r0),rel(a,r1)], fluxRatio=float(a.sum()/ref[0].sum()),
                    normalizedSquaredError=dict(source=source_error,reconstruction=model,cross=interaction,total=total),
                    profile=line_metrics(a,center))

    methods = {}
    for policy in (*CONTROLS,'predicted'):
        main = stored(case,policy)
        info = read_json(main.with_suffix('.json'))
        if (info['nodeRays']+info['extraRays']!=2600000 or info['film']!=[1920,1080] or
            info['denoising'] or info['lightingHistory'] or
            info['offlineSelectionRays']!=(4111360 if policy=='oracle' else 0)):
            raise ValueError((case,policy,info))
        sequence = fields(main)
        metrics = measure(sequence,ref,masks[0],warps,[center])
        metrics.update(score_static(sequence[0]))
        del sequence
        if policy in ('boundary','pilot'):
            metrics['orders']={}
            for q in (32,48,128):
                if q==48:
                    moving = fields(stored(case,policy,q,9))
                    low = measure(moving,ref,masks[0],warps,[center])
                    low.update(score_static(moving[0]))
                    del moving
                else:
                    low = score_static(first_frame(stored(case,policy,q,1)))
                metrics['orders'][str(q)]=low
        if policy in ('boundary','pilot','shuffled'):
            metrics['otherSeeds']={str(s):score_static(first_frame(stored(case,policy,64,1,s))) for s in (19739,104729)}
        methods[policy]=metrics
    timing = {}
    for name,samples in timer['samples'].items():
        assert len(samples)==timer['repeats'] and sum(timer['opticalBatches'][name])==2600000
        timing[name]={field:float(np.median([s[field] for s in samples])) for field in samples[0]}
        timing[name]['endToEndP95'] = float(np.percentile([s['endToEndWall'] for s in samples],95))
    disk_info=read_json(dest/'disk.json')
    disk={}
    for emitter in ('fixed','continuous'):
        variants={}
        for scale in (.5,1.,2.):
            p=dest/f'disk-{emitter}-h{scale:g}.npz'
            if scale==1.:
                sequence=fields(p)
                m=measure(sequence,ref,masks[0],warps,[center])
                m.update(score_static(sequence[0]))
                del sequence
            else:
                m=score_static(first_frame(p))
            # These controls directly sample true rays. Apply the optical error decomposition only to the beam estimators.
            m.pop('normalizedSquaredError')
            variants[f'{scale:g}']=m
        alternate=first_frame(dest/f'disk-{emitter}-second-seed.npz')
        disk[emitter]=dict(scales=variants,secondSeedL2=rel(alternate,ref[0]))
    paired_cost={}
    disk_ms=np.array([s['endToEndWall'] for s in disk_info['samples']['continuous']])
    for name,seq in disk_info['samples'].items():
        if len(seq)!=disk_info['repeats'] or sum(disk_info['opticalBatches'][name])!=2600000:
            raise ValueError((name,'invalid disk/beam comparison'))
        times=np.array([s['endToEndWall'] for s in seq])
        ratios=times/disk_ms
        paired_cost[name]=dict(median=float(np.median(times)),p95=float(np.percentile(times,95)),
                               medianRatioToContinuousDisk=float(np.median(ratios)),
                               cyclesSlowerThanContinuousDisk=int((ratios>1).sum()))
    return dict(scene=read_json(dest/'scene.json'),methods=methods,timingMs=timing,profileCenter=center,
                disk=disk,diskRadius=disk_info['worldRadius'],pairedDiskCostMs=paired_cost,
                referenceViews=records,referenceProfile=line_metrics(ref[0],center),profileHalves=[line_metrics(r,center) for r in (r0,r1)],
                referenceStatistics=dict(raysPerHalf=2**28,conditionalToContinuous=rel(conditional,ref[0]),
                    continuousHalfRelativeScale=rel(r0,ref[0]),conditionalHalfRelativeScale=rel(c0,conditional),
                    sourceRmsSplit=float(np.sqrt(max(0.,source_error))),sourceSquaredSplit=source_error,
                    motionHalf=measure(halves[0],ref,masks[0],warps,[center])['yawAndTranslation'],
                    visiblePixels=int(masks[0].sum()),motionPairs=[len(w[0]) for w in warps]),
                errorAudit=read_json(dest/'audit.json'),opticalCheck=read_json(dest/'optical-check.json'),
                firstHitParallax=read_json(dest/'parallax.json'))


def reference0(case):
    with np.load(DEST/case/'reference.npz') as z:
        return .5*(z['h0v0']+z['h1v0'])


def illustrations(scores):
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    colors = {'boundary':'#b56531','pilot':'#00776a','shuffled':'#6a7687','full':'#37669c'}
    names = {'boundary':'边界优先','pilot':'共享实测误差','shuffled':'打乱共享位置','full':'均匀节点'}
    # One exposure for all six configurations. Draw the camera-invisible receiver in a distinct color.
    base = reference0('small')
    scale = np.quantile(base[base>0],.99)
    x0,y0,x1,y1=MOTION_RECT
    fig,axes = plt.subplots(2,3,figsize=(11.5,6.3),layout='constrained')
    for idx,case in enumerate(CONDITIONS):
        ax=axes.flat[idx]
        f = reference0(case)[y0:y1,x0:x1]
        with np.load(DEST/case/'masks.npz') as z:
            visible=z['v0'][y0:y1,x0:x1].astype(bool)
        # asinh keeps thin peaks visible while the scale remains shared.
        img = np.clip(np.arcsinh(6*f/scale)/np.arcsinh(15),0,1)
        rgb = np.repeat(img[:,:,None],3,axis=2)
        rgb[~visible] = [.14,.18,.22]
        ax.imshow(rgb,interpolation='lanczos')
        ax.set_title(f"{scores[case]['scene']['fullAngleDegrees']:g}°"+('，有遮挡' if idx>=3 else '，无遮挡'))
        ax.set_axis_off()
    fig.suptitle('同一只玻璃杯的独立光追参考，六幅共用曝光',fontsize=15)
    fig.savefig(DEST/'glass-conditions.png',dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(2,3,figsize=(12.5,6.2),layout='constrained')
    for row, suffix in enumerate(('', '-blocked')):
        cases=[size+suffix for size in ANGLES]
        scope='有遮挡' if row else '无遮挡'
        for m in ('boundary','pilot','shuffled'):
            audit=[100*scores[c]['errorAudit']['metrics'][m]['selectedIndependentDiscrepancyFraction'] for c in cases]
            axes[row,0].plot(range(3),audit,'o-',color=colors[m],label=names[m],lw=1.6)
        axes[row,0].axhline(12.61,color='#8a8a8a',ls=':',lw=.9)
        for m in ('full','boundary','pilot'):
            error=[100*scores[c]['methods'][m]['relL2'] for c in cases]
            axes[row,1].plot(range(3),error,'o-',color=colors[m],label=names[m],lw=1.6)
        axes[row,1].plot(range(3),[100*scores[c]['disk']['continuous']['scales']['1']['relL2'] for c in cases],
                         '^-',color='#52438b',label='光子圆核，连续光源',lw=1.5)
        axes[row,1].plot(range(3),[100*scores[c]['referenceStatistics']['sourceRmsSplit'] for c in cases],
                         's--',color='#6856a2',label='仅 64 个发光位置的误差',lw=1.4)
        for m in ('boundary','pilot'):
            a=[scores[c]['pairedDiskCostMs'][m+'-64']['median'] for c in cases]
            axes[row,2].plot(range(3),a,'o-',color=colors[m],label=names[m]+' 64²',lw=1.6)
        axes[row,2].plot(range(3),[scores[c]['pairedDiskCostMs']['pilot-48']['median'] for c in cases],
                         'D--',color='#327fa8',label='共享实测 48²',lw=1.4)
        axes[row,2].plot(range(3),[scores[c]['pairedDiskCostMs']['continuous']['median'] for c in cases],
                         '^-',color='#52438b',label='光子圆核，连续光源',lw=1.5)
        for col,ylabel in enumerate(('选区覆盖的局部误差（%）','静态相对 L2（%）','追光至 1080p 焦散图（ms）')):
            ax=axes[row,col]
            ax.set(xticks=range(3),xticklabels=['1°','6°','24°'],xlabel='面光源张角',ylabel=ylabel)
            ax.set_title(scope+' · '+('误差能否共享','成像误差','中位耗时')[col])
            ax.grid(alpha=.18)
            if not row: ax.legend(frameon=False,fontsize=8)
    fig.savefig(DEST/'transfer-and-cost.png',dpi=155)
    plt.close(fig)

    fig,axes=plt.subplots(3,5,figsize=(13.6,6.8),layout='constrained',
                          gridspec_kw={'width_ratios':[1,1,1,1,1.4]})
    headings=('独立光追','边界优先','共享实测误差','光子圆核，连续光源')
    for row,case in enumerate(('small','wide','wide-blocked')):
        row_title=('1° 无遮挡','24° 无遮挡','24° 有遮挡')[row]
        center=scores[case]['profileCenter']
        x,y=center
        banks=[reference0(case),first_frame(stored(case,'boundary')),first_frame(stored(case,'pilot')),
               first_frame(DEST/case/'disk-continuous-h1.npz')]
        level=banks[0][y-45:y+45,x-60:x+60].max()
        profile=axes[row,-1]
        profile_peak=banks[0][y-2:y+3,x-20:x+21].mean(0).max()
        for col,(title,a) in enumerate(zip(headings,banks)):
            ax=axes[row,col]
            crop=a[y-45:y+45,x-60:x+60]
            ax.imshow(np.sqrt(np.clip(crop/level,0,1)),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            ax.axhline(45,lw=.6,color='#eeae57')
            ax.set(xticks=[],yticks=[])
            if row==0: ax.set_title(title)
            if col==0: ax.set_ylabel(row_title)
            line=a[y-2:y+3,x-20:x+21].mean(0)/profile_peak
            profile.plot(range(-20,21),line,color=('#263442','#b56531','#00776a','#5355a3')[col],
                         lw=1.4,ls=('-','--','-','-.')[col],label=title)
        profile.set(xlabel='距剖面中心（像素）',ylabel='通量 / 参考峰值')
        if row==0: profile.set_title('焦线剖面'); profile.legend(frameon=False,fontsize=7)
        profile.grid(alpha=.17)
    fig.savefig(DEST/'focus-comparison.png',dpi=155)
    plt.close(fig)

    font_pil=ImageFont.truetype(str(font),16) if font.is_file() else ImageFont.load_default()
    frames=[Image.new('RGB',(1086,478),'white') for _ in range(9)]
    for row,case in enumerate(('small','wide','wide-blocked')):
        _,reference=load_reference(DEST/case)
        x,y=scores[case]['profileCenter']
        x=int(np.clip(x,x0+64,x1-64)); y=int(np.clip(y,y0+32,y1-32))
        max_value=max(reference[0][y-32:y+32,x-64:x+64].max(),1e-30)
        for col,(title,seq) in enumerate((('独立光追',reference),('边界优先',fields(stored(case,'boundary'))),
                                          ('共享实测',fields(stored(case,'pilot'))),
                                          ('真实落点圆核',fields(DEST/case/'disk-continuous-h1.npz')))):
            for canvas,rec,im in zip(frames,scores[case]['referenceViews'],seq):
                cx,cy=x-rec['lo'][0],y-rec['lo'][1]
                patch=im[cy-32:cy+32,cx-64:cx+64]
                gray=np.uint8(255*np.sqrt(np.clip(patch/max_value,0,1))+.5)
                img=Image.fromarray(gray).resize((256,128),Image.Resampling.NEAREST)
                canvas.paste(img,(8+col*270,27+row*158))
                state='24° 遮挡' if case.endswith('blocked') else ('1°' if case=='small' else '24°')
                ImageDraw.Draw(canvas).text((8+col*270,4+row*158),state+' · '+title,font=font_pil,fill='#20303a')
    frames[0].save(DEST/'motion.png',save_all=True,append_images=frames[1:],loop=0,duration=290)


if __name__=='__main__':
    scores={}
    for name in CONDITIONS:
        scores[name]=analyze(name)
        save_json(DEST/name/'scores.json',scores[name])
        entry=scores[name]
        print(name,[(m,round(100*entry['methods'][m]['relL2'],2)) for m in CONTROLS],flush=True)
    save_json(DEST/'summary.json',scores)
    illustrations(scores)
