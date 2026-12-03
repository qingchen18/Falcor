"""Compare directional sharing with its native-pixel control, classic SSPM and O256 using saved measurements."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np

from compare_surface_scatter import LUMA
from run_caustic_scanline import check_camera
from run_fixed_budget_density import OUTPUT, read_json, save_json, sha256
from run_surface_scatter import percentiles
from summarize_visible_cells import focus_shape
from validate_directional_integrals import UNIT, SHARE, BOTH, PAPER


MODES = (UNIT, SHARE, 'classic', 'o256', PAPER)
LABEL = {'reference':'离线光追', UNIT:'逐像素对照', SHARE:'沿焦线共享',
         'classic':'原版 SSPM', 'o256':'O256', PAPER:'当前论文版'}
RADIUS = 16


def trace_peak(profile):
    # Remove the line between the two shoulders; all widths are measured in this horizontal section.
    y = profile - np.interp(np.arange(len(profile)), [1, len(profile)-2],
                            [profile[:3].mean(), profile[-3:].mean()])
    peak = RADIUS - 3 + np.argmax(y[RADIUS-3:RADIUS+4])
    half = y[peak] * .5
    left, right = np.flatnonzero(y[:peak] <= half), np.flatnonzero(y[peak+1:] <= half)
    if half <= 0 or y[peak] < max(y[peak-1], y[peak+1]) or not len(left) or not len(right):
        return None
    a, b = left[-1], peak + 1 + right[0]
    width = b-1 + (y[b-1]-half)/(y[b-1]-y[b]) - a - (half-y[a])/(y[a+1]-y[a])
    isolated = not np.any(y[:a] > half) and not np.any(y[b+1:] > half)
    return dict(width=float(width), contrast=float(y[peak]), peak=int(peak), isolated=bool(isolated))


def wall_lines(halves, samples):
    reference = halves.mean(0)
    films = {name:sample @ LUMA for name,sample in {'reference':reference,**samples}.items()}
    halves_y = halves @ LUMA
    threshold = .5*np.median(films['reference'])
    cuts = []
    for y in (np.asarray([.2,.4,.6,.8])*reference.shape[0]).astype(int):
        rows = {m:im[y-1:y+2].mean(0) for m,im in films.items()}
        halves_rows = halves_y[:,y-1:y+2].mean(1)
        smoothed = np.convolve(rows['reference'],[.25,.5,.25],mode='same')
        peaks = np.flatnonzero((smoothed[1:-1] > smoothed[:-2]) & (smoothed[1:-1] >= smoothed[2:]))+1
        selected = []
        for x in sorted(peaks,key=lambda i:-smoothed[i]):
            if x < RADIUS or x+RADIUS >= len(smoothed) or any(abs(x-p)<2*RADIUS+1 for p in selected):
                continue
            section = slice(x-RADIUS, x+RADIUS+1)
            ref = trace_peak(rows['reference'][section])
            if not ref or not ref['isolated'] or not 1 <= ref['width'] <= 12 or ref['contrast'] < threshold:
                continue
            split = [trace_peak(h[section]) for h in halves_rows]
            if any(not p or abs(p['peak']-ref['peak']) > 1 or abs(p['width']-ref['width']) > 1 for p in split):
                continue
            selected.append(x)
            cut = dict(x=int(x),y=int(y),reference=ref, methods={})
            for m in samples:
                val = trace_peak(rows[m][section])
                matched = bool(val and abs(val['peak']-ref['peak']) <= 3 and val['contrast'] >= ref['contrast']/2)
                cut['methods'][m] = dict(matched=matched,profile=val)
            cuts.append(cut)
    if not cuts:
        raise ValueError('Reference contained no qualifying caustic lines')
    stats = {}
    for m in samples:
        matched = [c for c in cuts if c['methods'][m]['matched']]
        width_errors = [abs(c['methods'][m]['profile']['width']-c['reference']['width']) for c in matched]
        stats[m] = dict(matched=len(matched), medianAbsoluteWidthErrorPixels=float(np.median(width_errors))
                        if matched else None)
    common = [c for c in cuts if all(c['methods'][m]['matched'] for m in (SHARE,'o256'))]
    common_error = {m:float(np.median([abs(c['methods'][m]['profile']['width']-c['reference']['width'])
                                       for c in common])) for m in (SHARE,'o256')} if common else {}
    return dict(sections=cuts,statistics=stats,threshold=float(threshold),
                sharedAndO256Matched=len(common),commonMedianAbsoluteWidthError=common_error), films


def timing(row):
    return {k:row[k] for k in ('sampleCount','medianFps','frameMs')}


def build(root):
    sibling = root.parent
    exterior = sibling/'SSPM-Paper-O256-Motion-20261201/front-reference'
    archive = sibling/'SSPM-Optical-Spans-20261201'
    windows = read_json(root/'window-1/summary.json')
    quality = read_json(root/'quality/summary.json')
    work = read_json(root/'work/summary.json')
    sub = read_json(root/'subpixel/summary.json')
    classic = read_json(root/'classic-subpixel/summary.json')
    if len({b['executableSha256'] for b in (windows, quality, work)}) != 1:
        raise ValueError('Native timings and captures used different binaries')
    if classic['referenceSha256'] != sub['referenceSha256'] or sha256(exterior/'diffuse-crops.npz') != sub['referenceSha256']:
        raise ValueError('Mismatched exterior references')
    results = dict(budget={k:windows[k] for k in ('resolution','photonCount','maxBounces','seeds','warmupFrames')},
                   environment=read_json(root/'window-1-environment.json'), nativeExecutable=windows['executableSha256'],
                   primaryWindow={}, availableReverseWindow={}, archivedClassicWindow=[],positiveFragments={},
                   focus={}, exterior={}, sourceManifests={})
    for name, tests in windows['cases'].items():
        results['primaryWindow'][name] = {m:timing(row) for m,row in tests.items()}
        repeat = {}
        for m in tests:
            path = root/'window-2'/name/m/'result.json'
            if path.is_file():
                row = read_json(path)
                if not row['success'] or row['frames'] != 108:
                    continue
                check_camera(row['camera'],tests[m]['camera'])
                vals = [x['appFrameMs'] for x in row['performance']['appFrameIntervals'] if x['completedFrame']>12]
                if len(vals) == 95:
                    ms = percentiles(vals)
                    repeat[m] = dict(frameMs=ms,medianFps=1000/ms['p50'],sampleCount=len(vals))
        if repeat:
            results['availableReverseWindow'][name] = repeat
    for round_id in (1,2):
        path = archive/f'controls-window-{round_id}'
        row = read_json(path/'summary.json')
        present = root/'window-1/front-1-1337'/SHARE
        past = path/'front-1-1337/classic'
        check_camera(read_json(past/'result.json')['camera'],read_json(present/'result.json')['camera'])
        a,b = (read_json(d/'command.json') for d in (past,present))
        for opt in ('scene','width','height','seed','frames','photon-count','photon-max-bounces','benchmark-warmup',
                    'camera-step-yaw','camera-step-z','camera-motion-start-frame','camera-motion-end-frame'):
            if a[a.index('--'+opt)+1] != b[b.index('--'+opt)+1]:
                raise ValueError(f'Archive differs in {opt}')
        results['archivedClassicWindow'].append(dict(timing(row['cases']['front-1-1337']['classic']),
            summary=str((path/'summary.json').relative_to(sibling)),sha256=sha256(path/'summary.json')))
    for case,variants in work['cases'].items():
        rows = [variants[m]['scanline'] for m in (UNIT,SHARE,BOTH)]
        if len({(r['beams'],*r['inputFingerprint']) for r in rows}) != 1:
            raise ValueError(f'Different input beams: {case}')
        results['positiveFragments'][case] = {m:sum(row['positiveFragments'].values()) for m,row in zip((UNIT,SHARE,BOTH),rows)}
    wall = {}
    with np.load(exterior/'diffuse-crops.npz') as gt:
        halves = gt['wall']
        for m in MODES:
            folder = root/'classic-subpixel' if m == 'classic' else root/'subpixel'/m
            with np.load(folder/'first-frame.npz') as patches:
                wall[m] = patches['wall']
                for region in sub['regions']:
                    src = classic['regions'][region] if m == 'classic' else sub['regions'][region]['methods'][m]
                    ref = gt[region].astype('f8').mean(0)
                    info = dict(stepP95=src['stepP95'],firstFrameRelativeL2=src['firstFrameRelativeL2'],
                                meanYOverReference=float((patches[region]@LUMA).mean()/(ref@LUMA).mean()))
                    if m in (UNIT,SHARE): info['stepResidualVsNativeP95'] = src['stepResidualVsNativeP95']
                    results['exterior'].setdefault(region, {})[m] = info
            focus = focus_shape(root/'quality/lens-1-1337'/m)
            results['focus']['reference'] = focus['reference']
            results['focus'][m] = dict(focus['candidate'],relativeL2=quality['cases']['lens-1-1337'][m]['offlineFocus']['relativeL2'])
    results['wallLines'], films = wall_lines(halves,wall)
    results['phases'] = read_json(root/'phase/bounds.json')
    results['trackedPoints'] = {r:s['points'] for r,s in sub['regions'].items()}
    results['classicTrack'] = classic['regions']
    for manifest in ('work/summary.json','quality/summary.json','second-seed/summary.json','subpixel/summary.json',
                     'classic-subpixel/summary.json','phase/bounds.json','window-1/summary.json'):
        results['sourceManifests'][manifest] = sha256(root/manifest)
    return results, films


def draw(data, films, destination):
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    else:
        plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC','Source Han Sans SC','DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    methods = ('reference',SHARE,'classic','o256')
    colors = {'reference':'#262e38',SHARE:'#0b897d','classic':'#a45218','o256':'#7353a1'}
    cuts = data['wallLines']['sections']
    cut = sorted(cuts,key=lambda c:c['reference']['contrast'])[len(cuts)//2]
    x,y = cut['x'],cut['y']
    fig = plt.figure(figsize=(11.8,6.8),layout='constrained')
    grid = fig.add_gridspec(2,4,height_ratios=(1,1.12))
    for i,m in enumerate(methods):
        ax = fig.add_subplot(grid[0,i])
        # Identical luminance scale and framing, including the very dim classic wall.
        ax.imshow(np.maximum(films[m],0)**(1/2.2),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        ax.plot([x-RADIUS,x+RADIUS],[y,y],color='#eab83b',lw=1)
        ax.set_title(LABEL[m],size=11)
        ax.set_axis_off()
    ax = fig.add_subplot(grid[1,:2])
    distance = np.arange(-RADIUS,RADIUS+1)
    for m in methods:
        line = films[m][y-1:y+2,x-RADIUS:x+RADIUS+1].mean(0)
        ax.plot(distance,line,color=colors[m],label=LABEL[m],linewidth=2)
    ax.set(xlabel='沿黄线的水平距离（像素）',ylabel='线性亮度',title='水箱背墙同一条焦线的亮度剖面')
    ax.margins(y=.15)
    ax.legend(frameon=False,fontsize=8,ncols=2,loc='upper left')
    ax = fig.add_subplot(grid[1,2:])
    xx = np.arange(3)
    for i,m in enumerate((SHARE,'classic','o256')):
        ax.bar(xx+(i-1)*.25,[data['exterior'][r][m]['stepP95'] for r in ('wall','box','floor')],
               width=.23,color=colors[m],label=LABEL[m])
    ax.set_xticks(xx,('背墙','盒面','地面'))
    ax.set(ylabel='相邻帧亮度差绝对值 P95',title='相机横移一个像素，分八步跟踪同一表面点')
    ax.legend(frameon=False,fontsize=8)
    for ax in fig.axes[-2:]:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(destination,dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=OUTPUT/'SSPM-Directional-Integral-20261202')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    data, films = build(args.input)
    args.output.mkdir(parents=True,exist_ok=True)
    save_json(args.output/'evidence.json',data)
    draw(data,films,args.output/'comparison.png')
