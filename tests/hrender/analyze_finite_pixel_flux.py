"""Measure static detail, independently reprojected motion residuals, and observed GPU cost."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze_receiver_residual import camera_warps, fields, line_metrics, measure
from study_finite_pixel_flux import RESULTS, STUDY, read_json, save_json


def rel(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def load_reference(folder):
    halves = [fields(folder/'reference.npz', f'h{i}') for i in range(2)]
    return halves, [(x+y)*.5 for x,y in zip(*halves)]


def compare(case):
    old, current = RESULTS/case, STUDY/case
    halves, reference = load_reference(old)
    masks = [a.astype(bool) for a in fields(old/'masks.npz')]
    records = read_json(old/'views.json')
    previous = read_json(RESULTS/'summary.json')[case]
    centers = previous['profileCenters']
    warps = camera_warps(records,masks,reference)
    with np.load(old/'conditional.npz') as f:
        conditional = (f['h0v0'].astype('f8')+f['h1v0'])*.5
    methods = {}

    def score(images):
        a = images[0]
        metrics = {'relL2':rel(a,reference[0]), 'fluxRatio':float(a.sum()/reference[0].sum()),
                   'profiles':[line_metrics(a,c) for c in centers]}
        if len(images)==len(reference):
            metrics.update(measure(images,reference,masks[0],warps,centers))
        else:
            metrics['yawAndTranslation'] = None
        metrics['l2VsEachIndependentHalf'] = [rel(a,h[0]) for h in halves]
        # Cross-products remove the two independent reference noise variances
        # in expectation; the ratio is a diagnostic rather than a confidence interval.
        metrics['splitReferenceRelativeSquaredError'] = float(
            np.sum((a-halves[0][0])*(a-halves[1][0]))/np.sum(halves[0][0]*halves[1][0]))
        metrics['l2VsMatched64EmitterPositions'] = rel(a,conditional)
        return metrics

    for path in sorted(current.glob('*.npz')):
        if path.name.startswith(('native-', 'd3d12-')):
            continue
        info = read_json(path.with_suffix('.json'))
        if info['candidateRays']!=2_600_000 or info['reconstructedLights']!=64 or info['dimensions']!=[1920,1080]:
            raise ValueError(f'Unexpected input budget: {path}')
        with np.load(path) as f:
            images = [f[f'v{i}'].astype('f8') for i in range(len(info['frames']))]
        metrics = score(images)
        samples = info['frames'][0]['ms']
        metrics['staticMedianMs'] = {k:float(np.median([s[k] for s in samples])) for k in samples[0]}
        metrics['staticRepeats'] = len(samples)
        metrics['workload'] = info['frames'][0].get('counts',{})
        methods[path.stem] = metrics
    for key, stem in [('previousQ32','motion32-full'),('previousBoundaryQ32','motion32-80')]:
        methods[key] = score(fields(old/(stem+'.npz')))
    for key, stored, fresh in [('denseRepeat','full-base','q16'),('denseQ32Repeat','order32-full','q32-v1'),
                              ('clipVsRange','clip-n1-t0.25-v1','range-n1-t0.25')]:
        first = (old if key!='clipVsRange' else current)/(stored+'.npz')
        if first.is_file() and (current/(fresh+'.npz')).is_file():
            with np.load(first) as a, np.load(current/(fresh+'.npz')) as b:
                methods[fresh][key] = rel(b['v0'].astype('f8'), a['v0'].astype('f8'))
    with np.load(current/'q128-v1.npz') as archive:
        converged = archive['v0'].astype('f8')
    for k in ('q32-v1','q64-v1','range-n8-t0.25-v1','slice8-n8-t0.25'):
        with np.load(current/(k+'.npz')) as archive:
            methods[k]['l2VsQ128Film'] = rel(archive['v0'].astype('f8'), converged)
    paired = read_json(current/'paired-timing.json')
    for name,samples in paired['samples'].items():
        key = name+'-n8-t0.25' if name.startswith('slice') else ('q32-v1' if name=='q32' else name)
        times = {k:np.array([s[k] for s in samples]) for k in samples[0]}
        methods[key]['pairedMedianMs'] = {k:float(np.median(v)) for k,v in times.items()}
        methods[key]['pairedP95Ms'] = {k:float(np.percentile(v,95)) for k,v in times.items()}
    native = {}
    for path in sorted(current.glob('d3d12-*.npz')):
        images = fields(path)
        native[path.stem] = score(images)
    return {'independentReference':read_json(old/'reference.json'), 'profileCenters':centers, 'D3D12':native,
            'referenceProfiles':previous['referenceProfiles'], 'referenceHalf':previous['metrics']['referenceHalf'],
            'conditionalToContinuous':rel(conditional,reference[0]), 'methods':methods}


def figure(results):
    msfont = Path('C:/Windows/Fonts/msyh.ttc')
    if msfont.is_file():
        font_manager.fontManager.addfont(msfont)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=msfont).get_name()
    plt.rcParams.update({'axes.unicode_minus':False, 'font.size':10, 'axes.spines.top':False,'axes.spines.right':False})
    fig = plt.figure(figsize=(13.8,7.4), layout='constrained',facecolor='white')
    grid = fig.add_gridspec(2,4,width_ratios=(1.03,1.03,1.55,1.85))
    palette = {'q16':'#526d82','range-n4-t0.25':'#235fa4','tent8':'#bf751a','slice8-n8-t0.25':'#00856f',
               'previousBoundaryQ32':'#807092'}
    labels = {'q16':'256 点基线','range-n4-t0.25':'曲片面积积分','tent8':'64 点帐篷核','slice8-n8-t0.25':'单向线积分',
              'previousBoundaryQ32':'上阶段边界细分'}
    for row,case in enumerate(('mirror','slab')):
        old, new = RESULTS/case,STUDY/case
        with np.load(old/'reference.npz') as z:
            ref = (z['h0v0'].astype('f8')+z['h1v0'])*.5
        data = results[case]
        x,y = data['profileCenters'][0]
        name = '公开镜面' if case=='mirror' else '双层折射板'
        a,b = 57,48
        crop = np.s_[y-b:y+b,x-a:x+a]
        normal = ref[crop].max()
        with np.load(new/'slice8-n8-t0.25.npz') as z:
            candidate = z['v0']
        for col,(arr,label) in enumerate([(ref,'独立光追'),(candidate,'单向线积分')]):
            ax = fig.add_subplot(grid[row,col])
            ax.imshow(np.sqrt(np.maximum(arr[crop],0)/normal),vmin=0,vmax=1,cmap='gray',interpolation='nearest')
            ax.set_title((name+' · ' if col==0 else '')+label)
            ax.axhline(b,color='#efb15d',lw=.65,alpha=.7)
            ax.set_xticks([]); ax.set_yticks([])
        profile = fig.add_subplot(grid[row,2])
        trade = fig.add_subplot(grid[row,3])
        def section(im):
            return im[y-2:y+3,x-20:x+21].mean(axis=0)
        scale = max(section(ref))
        profile.plot(np.arange(-20,21), section(ref)/scale, c='#131b24', lw=2.2, label='独立光追')
        for key,color in palette.items():
            path = old/'motion32-80.npz' if key=='previousBoundaryQ32' else new/(key+'.npz')
            if path.exists():
                with np.load(path) as z:
                    profile.plot(np.arange(-20,21),section(z['v0'])/scale,c=color,lw=1,
                                 linestyle='--' if key in ('tent8','previousBoundaryQ32') else '-',label=labels[key])
        profile.set(xlabel='相对焦线中心的位置（像素）', ylabel='线性通量 / 参考峰值', title='同一条焦线的剖面')
        if row==0: profile.legend(fontsize=7, frameon=False, loc='upper right')
        groups = [('点积分','#526d82',['q8','q16','q32-v1']),('帐篷核','#bf751a',['tent4','tent8','tent16']),
                  ('内接线','#a0729b',['line2','line4','line8']),
                  ('单向线','#00856f',[f'slice{k}-n8-t0.25' for k in (2,4,8,16)]),('面积积分','#235fa4',
                   ['range-n1-t0.25','range-n2-t0.25','range-n4-t0.25','range-n8-t0.25-v1'])]
        for label,color,keys in groups:
            ms,errors = [],[]
            for key in keys:
                m = data['methods'].get(key)
                if m:
                    t = m.get('pairedMedianMs',m['staticMedianMs'])
                    ms.append(t['integrate']+t['resolve'])
                    errors.append(m['relL2']*100)
            if ms: trade.plot(ms,errors,'o-',ms=4,lw=1.5,color=color,label=label)
        trade.axhline(100*data['methods']['previousBoundaryQ32']['relL2'],lw=.9,ls=':',c=palette['previousBoundaryQ32'])
        trade.set(xscale='log',xlabel='GPU 积分与输出（毫秒，对数刻度）',ylabel='相对 L2 误差（%）',title='整幅误差与实测耗时')
        trade.grid(True,which='major',alpha=.17)
        if row==0: trade.legend(fontsize=8, frameon=False)
    fig.savefig(STUDY/'comparison.png',dpi=175)
    plt.close(fig)


def motion_strip(results):
    # Hold display exposure per scene constant over views and methods. The small
    # patch is a cut from the original film at fixed screen coordinates.
    frames = [Image.new('RGB',(758,344),'white') for _ in range(9)]
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    font = ImageFont.truetype(str(font_path),17) if font_path.is_file() else ImageFont.load_default()
    for row,case in enumerate(('mirror','slab')):
        old,new=RESULTS/case,STUDY/case
        records=read_json(old/'views.json')
        x,y=results[case]['profileCenters'][0]
        _,ref=load_reference(old)
        data=[ref,fields(new/'q16.npz'),fields(new/'slice8-n8-t0.25.npz')]
        # Use one common absolute rectangle inside every original-film reference crop.
        x=int(np.clip(x,max(r['lo'][0] for r in records)+60,min(r['lo'][0]+r['size'][0] for r in records)-60))
        y=int(np.clip(y,max(r['lo'][1] for r in records)+35,min(r['lo'][1]+r['size'][1] for r in records)-35))
        scale=ref[0][y-35:y+35,x-60:x+60].max()
        for col,images in enumerate(data):
            title=['独立光追','256 点基线','单向线积分'][col]
            label=('镜面' if row==0 else '双层折射板')+' · '+title
            for i,(canvas,im,r) in enumerate(zip(frames,images,records)):
                ox,oy=r['lo']
                patch=im[y-oy-35:y-oy+35,x-ox-60:x-ox+60]
                values=(255*np.sqrt(np.clip(patch/scale,0,1))).round().astype('u1')
                canvas.paste(Image.fromarray(values).resize((240,140),Image.Resampling.NEAREST), (8+col*250,28+row*172))
                ImageDraw.Draw(canvas).text((8+col*250,3+row*172),label,font=font,fill='#18232b')
    frames[0].save(STUDY/'motion.png',format='PNG',save_all=True,append_images=frames[1:],
                   duration=[480]+[220]*7+[650],loop=0,disposal=0,blend=0)


if __name__=='__main__':
    results = {case:compare(case) for case in ('mirror','slab')}
    save_json(STUDY/'summary.json',results)
    figure(results)
    motion_strip(results)
