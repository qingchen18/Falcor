"""Score the frozen optical allocation experiment against independent references and make its figures."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze_finite_pixel_flux import load_reference, rel
from analyze_receiver_residual import camera_warps, fields, find_line, line_metrics, measure
from analyze_six_ray_study import floor_points
from path_allocation_geometry import CASES, DEST, FOLD, facet_matrix
from receiver_residual_transport import RESULTS
from study_finite_pixel_flux import STUDY
from study_path_allocation import CURVE_ORDERS, POLICIES, TIE_SEED, reference_dir
from study_six_ray_beams import read_json, save_json


TITLES={'mirror':'镜面反射','slab':'双层折射板','fold':'留出折面'}
LABELS={'full':'均匀节点','boundary':'边界优先','pilot':'共享实测误差','predicted':'粗细网格预测',
        'uniform':'均匀补点','shuffled':'打乱位置','oracle':'离线真实中心'}


def stored(case, method, order=64, views=9, seed=TIE_SEED):
    return DEST/case/f'{method}-q{order}-v{views}-s{seed}.npz'


def image0(path):
    with np.load(path) as data:
        return data['v0'].astype('f8')


def facet_warps(records, masks, reference):
    # A fold pixel can cover both planes. Include it in the static score, and omit it from
    # the temporal comparison where one surface normal would give the wrong differential area.
    sides, arrays = [], []
    for sign,slope in ((-1,FOLD),(1,-FOLD)):
        charts = [dict(r,matrix=facet_matrix(r['matrix'],slope).tolist()) for r in records]
        selected = []
        for r,mask in zip(charts,masks):
            y,x=np.indices(mask.shape)
            x+=r['lo'][0]
            y+=r['lo'][1]
            keep=mask.copy()
            for ox,oy in ((0,0),(1,0),(0,1),(1,1)):
                world=floor_points(r['matrix'],x+ox,y+oy)
                keep &= np.isfinite(world[...,0]) & (sign*world[...,0]>0)
            selected.append(keep)
        sides.append(selected[0])
        arrays.append(camera_warps(charts,selected,reference))
    if np.any(sides[0] & sides[1]):
        raise ValueError('A visible pixel was assigned to both facets.')
    # Both physical area Jacobians are sqrt(1+slope^2). They cancel in the relative motion metric.
    combined=[]
    for left,right in zip(*arrays):
        components=[np.concatenate((left[i],right[i])) for i in range(3)]
        kernels=[tuple(np.concatenate((a,b)) for a,b in zip(l,r)) for l,r in zip(left[3],right[3])]
        combined.append((*components,kernels,left[4]+right[4]))
    return combined,sides


def score(case):
    old, dest=reference_dir(case),DEST/case
    halves,ref=load_reference(old)
    masks=[v.astype(bool) for v in fields(old/'masks.npz')]
    records=read_json(old/'views.json')
    if case=='fold':
        warps,sides=facet_warps(records,masks,ref)
        centers=[find_line(halves[0][0],(500,526,1094,826),s) for s in sides]
    else:
        warps,sides=camera_warps(records,masks,ref),[]
        centers=read_json(RESULTS/'summary.json')[case]['profileCenters']
    with np.load(old/'conditional.npz') as z:
        conditional=.5*(z['h0v0']+z['h1v0'])

    def static(a):
        return {'relL2':rel(a,ref[0]), 'conditionalL2':rel(a,conditional), 'fluxRatio':float(a.sum()/ref[0].sum()),
                'l2VsHalves':[rel(a,h[0]) for h in halves], 'profiles':[line_metrics(a,c) for c in centers],
                'splitReferenceRelativeSquaredError':float(np.sum((a-halves[0][0])*(a-halves[1][0]))/
                                                         np.sum(halves[0][0]*halves[1][0])),
                'facetL2':[rel(a[m],ref[0][m]) for m in sides],
                'facetL2VsHalves':[[rel(a[m],h[0][m]) for h in halves] for m in sides]}

    methods={}
    for method in POLICIES:
        path=stored(case,method)
        info=read_json(path.with_suffix('.json'))
        if (info['nodeRays']+info['extraRays']!=2600000 or info['film']!=[1920,1080] or
                info['denoising'] or info['lightingHistory'] or not info['fullFilmEachFrame'] or
                info['offlineSelectionRays']!=(4111360 if method=='oracle' else 0)):
            raise AssertionError((method,info))
        images=fields(path)
        entry=measure(images,ref,masks[0],warps,centers)
        entry.update(static(images[0]))
        entry['integration']={str(q):static(image0(stored(case,method,q,1))) for q in (16,32,128)}
        entry['q64ToQ128']=rel(images[0],image0(stored(case,method,128,1)))
        if method in ('boundary','pilot'):
            for q in CURVE_ORDERS:
                entry['integration'][str(q)]=static(image0(stored(case,method,q,9 if q==48 else 1)))
            for q in (32,48):
                moving=fields(stored(case,method,q,9))
                entry['integration'][str(q)].update(measure(moving,ref,masks[0],warps,centers))
        if method in ('uniform','boundary','pilot','shuffled'):
            entry['alternativeSeeds']={str(s):static(image0(stored(case,method,64,1,s))) for s in (19739,104729)}
        methods[method]=entry
    has_reference=read_json(old/'reference.json')
    cond_meta=read_json(old/'conditional.json')
    if has_reference['raysPerHalf']!=2**28 or cond_meta['raysPerHalf']!=2**28:
        raise ValueError('Unexpected reference budget.')
    archive={}
    if case!='fold':
        for q in (32,64,128):
            path=STUDY/case/f'q{q}-v1.npz'
            recent=stored(case,'full',q,9 if q==64 else 1)
            archive[str(q)]=rel(image0(recent),image0(path))
            if archive[str(q)]>.002:
                raise ValueError(f'{case}: full-node control diverged from prior independent implementation.')
    timing={}
    for q in sorted((16,32,64,*CURVE_ORDERS)):
        t=read_json(dest/f'timing-q{q}.json')
        if not t.get('boundarySelection'):
            raise ValueError('The geometric control still uses a full sort.')
        times={}
        for name,seq in t['samples'].items():
            med={k:float(np.median([s[k] for s in seq])) for k in seq[0]}
            med['endToEndP95']=float(np.percentile([s['endToEndWall'] for s in seq],95))
            if sum(k['lanes'] for k in t['optixAudit'][name])!=2600000:
                raise ValueError((case,name,t['optixAudit'][name]))
            times[name]=med
        timing[str(q)]=times
    matched={}
    for base_q in (32,64):
        target=methods['boundary'] if base_q==64 else methods['boundary']['integration'][str(base_q)]
        chosen={}
        for name in ('boundary','pilot'):
            options=[]
            for q,ts in timing.items():
                out=methods[name] if q=='64' else methods[name]['integration'][q]
                if out['relL2']<=target['relL2']:
                    options.append((ts[name]['endToEndWall'],int(q),out['relL2']))
            ms,q,error=min(options)
            chosen[name]={'order':q,'ms':ms,'relL2':error}
        matched[str(base_q)]={'targetRelL2':target['relL2'],'fastestTested':chosen}
    return {'methods':methods,'timingMs':timing,'matchedStaticQuality':matched,'independentProbes':read_json(dest/'audit.json'),
            'reference':has_reference,'referenceHalf':measure(halves[0],ref,masks[0],warps,centers),
            'referenceProfiles':[line_metrics(ref[0],c) for c in centers],'profileCenters':centers,
            'visiblePixels':int(masks[0].sum()),'motionPixels':[len(w[0]) for w in warps],
            'facetInteriorPixels':[int(m.sum()) for m in sides],
            'facetFluxFractions':[float(ref[0][m].sum()/ref[0].sum()) for m in sides],
            'referenceConditionalToContinuous':rel(conditional,ref[0]),'archivedFullRepeat':archive}


def graphics(results):
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    draw_font=ImageFont.truetype(str(font),16) if font.is_file() else ImageFont.load_default()
    frames=[Image.new('RGB',(750,490),'white') for _ in range(9)]
    fig=plt.figure(figsize=(13.2,9.2),layout='constrained')
    grid=fig.add_gridspec(3,5,width_ratios=(1,1,1,1.55,1.57))
    codes=('ref','boundary','pilot')
    colors={'full':'#566979','boundary':'#ac692e','pilot':'#087568'}
    for row,case in enumerate(CASES):
        ds=results[case]
        folder=reference_dir(case)
        records=read_json(folder/'views.json')
        _,ref=load_reference(folder)
        arrays={'ref':ref,**{p:fields(stored(case,p)) for p in ('boundary','pilot')}}
        x,y=ds['profileCenters'][0]
        cx=int(np.clip(x,max(r['lo'][0] for r in records)+58,min(r['lo'][0]+r['size'][0] for r in records)-58))
        cy=int(np.clip(y,max(r['lo'][1] for r in records)+32,min(r['lo'][1]+r['size'][1] for r in records)-32))
        sx,sy=49,45
        crop=np.s_[y-sy:y+sy,x-sx:x+sx]
        scale=max(ref[0][crop].max(),1e-30)
        movie_scale=ref[0][cy-32:cy+32,cx-58:cx+58].max()
        for col,key in enumerate(codes):
            label=LABELS.get(key,'独立光追')
            ax=fig.add_subplot(grid[row,col])
            ax.imshow(np.sqrt(np.clip(arrays[key][0][crop]/scale,0,1)),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            ax.set_title(label)
            if col==0: ax.set_ylabel(TITLES[case])
            ax.axhline(sy,color='#ebbd73',lw=.55)
            ax.set_xticks([]); ax.set_yticks([])
            for i,(canvas,r,im) in enumerate(zip(frames,records,arrays[key])):
                ox,oy=r['lo']
                patch=im[cy-oy-32:cy-oy+32,cx-ox-58:cx-ox+58]
                pixels=np.uint8(255*np.sqrt(np.clip(patch/movie_scale,0,1))+.5)
                canvas.paste(Image.fromarray(pixels).resize((232,128),Image.Resampling.NEAREST),(9+col*248,28+row*162))
                ImageDraw.Draw(canvas).text((9+col*248,5+row*162),TITLES[case]+' · '+label,fill='#20303a',font=draw_font)
        profile=fig.add_subplot(grid[row,3])
        ref_line=ref[0][y-2:y+3,x-20:x+21].mean(axis=0)
        for key in codes:
            line=arrays[key][0][y-2:y+3,x-20:x+21].mean(axis=0)/ref_line.max()
            profile.plot(np.arange(-20,21),line,color=colors.get(key,'#16232b'),
                         label=LABELS.get(key,'独立光追'),lw=1.5,ls='--' if key=='boundary' else '-')
        profile.set(xlabel='相对剖面中心（像素）',ylabel='通量 / 参考峰值',title='焦线宽度与强度')
        if row==0: profile.legend(frameon=False,fontsize=8)
        trade=fig.add_subplot(grid[row,4])
        for name,color in colors.items():
            stages=ds['methods'][name]
            orders=sorted(int(q) for q,ts in ds['timingMs'].items() if name in ts)
            x_values=[ds['timingMs'][str(q)][name]['endToEndWall'] for q in orders]
            y_values=[100*(stages if q==64 else stages['integration'][str(q)])['relL2'] for q in orders]
            trade.plot(x_values,y_values,'o-',c=color,lw=1.5,ms=4,label=LABELS[name])
        trade.set(xlabel='从追光到胶片输出（ms）',ylabel='整幅相对 L2（%）',title='同光路预算的画质与耗时')
        trade.grid(alpha=.18)
        if row==0: trade.legend(frameon=False,fontsize=8)
    fig.savefig(DEST/'comparison.png',dpi=155)
    plt.close(fig)
    frames[0].save(DEST/'motion.png',format='PNG',save_all=True,append_images=frames[1:],
                   duration=[550]+[200]*7+[650],loop=0,disposal=0,blend=0)
    fig,ax=plt.subplots(figsize=(7.5,3.8),layout='constrained')
    for case,color,marker in zip(CASES,('#244e70','#087568','#a35a24'),('o','s','^')):
        bins=results[case]['independentProbes']['allPairsTransfer']['bins']
        ax.plot([(v['lower']+v['upper'])/2 for v in bins],[100*v['independentInteriorLossCapture'] for v in bins],
                color=color,marker=marker,label=TITLES[case])
    ax.axhline(100*518528/4111360,ls='--',lw=1,c='#63676b',label='均匀选择的期望')
    ax.set(xlim=(0,1),ylim=(0,100),xlabel='两个发光位置的距离 / 光源对角线',
           ylabel='选中单元所占的落点与通量误差（%）',title='在另一发光位置选择 12.61% 的单元，能找到多少误差？')
    ax.legend(frameon=False,fontsize=9,ncol=2)
    ax.grid(alpha=.15)
    fig.savefig(DEST/'transfer.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    result={case:score(case) for case in CASES}
    save_json(DEST/'summary.json',result)
    graphics(result)
    for case,data in result.items():
        print(case,[(k,round(100*v['relL2'],3),[round(100*x,3) for x in v['yawAndTranslation']])
                    for k,v in data['methods'].items()])
