"""Collect independent reference, matched work, camera path and real-window evidence."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_caustic_scanline import MODES, check_camera
from run_fixed_budget_density import OUTPUT, read_json, save_json, sha256
from summarize_receiver_realtime import moving_lens
from summarize_visible_cells import focus_shape
from validate_receiver_selection import ACTIVE, CASES, DENSE, PROBES


METHODS = (DENSE,ACTIVE,PROBES)


def exterior_comparison(root, fingerprint):
    result = {'windows': {}, 'motion': read_json(root/'exterior-motion/motion-comparison.json'),
              'independentReference': read_json(root/'exterior-reference/reference-comparison.json')}
    for i, order in enumerate(((ACTIVE,'o256'),('o256',ACTIVE)),1):
        batch = read_json(root/f'o256-window-{i}'/'summary.json')
        if batch['modes'] != list(order) or batch['executableSha256'] != fingerprint:
            raise ValueError('Unmatched exterior window build or order')
        for case, rows in batch['cases'].items():
            check_camera(rows[ACTIVE]['camera'], rows['o256']['camera'])
            for mode in order:
                record = rows[mode]
                if record['sampleCount'] != 95:
                    raise ValueError('Incomplete exterior moving window')
                result['windows'].setdefault(case,{}).setdefault(mode,[]).append(record['frameMs'])
    return result


def summarize(root,pairs):
    batch = read_json(root/'gpu/summary.json')
    fingerprint = batch['executableSha256']
    result = dict(resolution=batch['resolution'],paths=batch['photonCount'],maxBounces=batch['maxBounces'],
                  executableSha256=fingerprint,shaderSha256=batch['includeSha256'],
                  environment=[read_json(root/f'{when}-windows.json') for when in ('before','after')],
                  window={},gpu={},quality={},launchers={})
    if (root/'o256-window-1').is_dir():
        result['o256ExteriorComparison'] = exterior_comparison(root,fingerprint)
    for i,order in enumerate((METHODS,METHODS[::-1]),1):
        directory = root/f'window-{i}'
        sample = read_json(directory/'summary.json')
        if sample['executableSha256']!=fingerprint or sample['modes']!=list(order): raise ValueError('Window build or order')
        for case in CASES:
            key = case+'-1-1337'
            for m in METHODS:
                row = sample['cases'][key][m]
                timing = read_json(directory/key/m/'result.json')['performance']
                if row['sampleCount']!=95 or timing['gpuProfiling'] or timing['synchronousBenchmarkReadback']:
                    raise ValueError('Invalid window timing')
                result['window'].setdefault(case,{}).setdefault(m,[]).append(dict(**row['frameMs'],medianFps=row['medianFps']))
    for case in CASES:
        key = case+'-1-1337'
        result['gpu'][case] = {}
        for m,row in batch['cases'][key].items():
            timing = read_json(root/'gpu'/key/m/'result.json')['performance']
            trace = {s['frame']:s for s in timing['sspmStages'] if s['frame']>batch['warmupFrames']}
            intervals = [s for s in timing['timingFrames'] if s['frame'] in trace]
            rest = [s['pipelineGpuMs']-trace[s['frame']]['causticScanlineSubstages']['totalMs'] for s in intervals]
            result['gpu'][case][m] = dict(pipeline=row['pipelineGpuMs'],reconstruction=row['reconstructMs'],
                traceDepositMedian=float(np.median([s['traceDepositMs'] for s in trace.values()])),
                otherThanReconstructionMedian=float(np.median(rest)))
    for stage in ('quality','second-seed'):
        sample = read_json(root/stage/'summary.json')
        if sample['executableSha256']!=fingerprint: raise ValueError('Unmatched image build')
        for case, rows in sample['cases'].items():
            baseline = rows[DENSE]['scanline']
            record = result['quality'][case] = dict(beamFingerprint=baseline['inputFingerprint'],beams=baseline['beams'])
            for mode in sample['modes']:
                s = rows[mode]['scanline']
                if s['inputFingerprint']!=baseline['inputFingerprint']: raise ValueError('Different optical input')
                r = record[mode] = {k:v for k,v in rows[mode].items() if k.startswith('offline')}
                if mode in (ACTIVE,PROBES):
                    hist = s['fieldTileFlagHistogram']
                    if sum(hist)!=240*135: raise ValueError('Tile coverage does not sum to the film')
                    r['fieldTileFlags'] = hist
                if mode==PROBES:
                    powers = s['probeRgbSumByFold']
                    if len(powers)!=2 or min(powers)<=0 or not np.isfinite(powers).all(): raise ValueError('Empty probe field')
                    r['opticalProbePowerSums'] = powers
                if mode!=DENSE:
                    pair = rows['comparisons'][mode] if 'comparisons' in rows else rows['frames']
                    r['vsDense'] = pair['1']
                    if mode==ACTIVE and (pair['1']['flux']['relativeL2']>1e-5 or pair['1']['flux']['newNearBlackPixels']):
                        raise ValueError(f'Active tiles changed the dense estimator in {case}')
                path = root/stage/case/mode
                if (path/'focus-linear.npz').is_file():
                    r['focusShape'] = focus_shape(path)
    result['crossings'] = [read_json(root/d/'crossing.json') for d in ('crossing','crossing-2')]
    result['edges'] = read_json(root/'receiver-edges/edges.json')['regions']
    result['motion'] = read_json(root/'motion/summary.json')['cases']['near-1-1337']['motion']
    result['movingLens'] = moving_lens(root/'motion/lens-1-1337',METHODS)
    result['ring'] = read_json(root/'ring/comparison.json')
    result['slab'] = read_json(root/'public/evidence.json')
    result['slabPaths'] = read_json(root/'slab-transport/paths.json')
    for case in ('front','ring-mixed'):
        path = root/('launcher-'+case+'.json')
        r = read_json(path)
        if r['gameS2']['causticScanline']!=MODES[ACTIVE] or r['snapshot']: raise ValueError('Wrong BAT or headless')
        result['launchers'][case] = dict(mode=MODES[ACTIVE],reportSha256=sha256(path),
            actualRays=r['sspmNearGuiding']['actualTotalRays'],denoise=r['denoise'],history=r['gameS2']['radianceHistory'])
    estimates = read_json(pairs)
    result['diagnosticBuildSha256'] = estimates['executable']
    result['pairedWork'] = dict()
    for case,estimate in estimates['cases'].items():
        if case+'-1-1337' in result['quality'] and estimate['fingerprint']!=result['quality'][case+'-1-1337']['beamFingerprint']:
            raise ValueError(f'Mismatched work and release beams in {case}')
        result['pairedWork'][case] = dict(beamFingerprint=estimate['fingerprint'],opticalVisits=estimate['positiveVisits'],
            foldSumRelativeL2=estimate['foldSumRelativeL2'],strides={k:{'oracleAt5Percent':v['oracle']['0.05'],
            'fourOppositeFoldProbes':v['heldOutProbe']['4']} for k,v in estimate['grids'].items()})
    return result


def plot(result,root,dest):
    fig,axes = plt.subplots(1,2,figsize=(10,3.6),gridspec_kw={'width_ratios':[1.25,1]})
    x = np.arange(len(CASES))
    styles = [('Dense (previous)','#677489'),('Active tiles','#097b76'),('Four probes','#b95628')]
    for i,(mode,(label,color)) in enumerate(zip(METHODS,styles)):
        values = np.array([[r['p95'] for r in result['window'][c][mode]] for c in CASES])
        pos = x+.19*(i-1)
        axes[0].vlines(pos,*np.sort(values,axis=1).T,colors=color,linewidth=2)
        axes[0].scatter(pos,values[:,0],color=color,s=32,label=label)
        axes[0].scatter(pos,values[:,1],facecolor='white',edgecolor=color,s=30)
    axes[0].axhline(33.33,color='#5b6060',linestyle='--',linewidth=1)
    axes[0].set(xticks=x,xticklabels=['Cornell outside','Cornell inside','RGB Ring'],ylabel='P95 frame interval (ms)',
                title='Moving windows, opposite run order')
    axes[0].set_ylim(15,max(45,axes[0].get_ylim()[1]))
    axes[0].legend(fontsize=8,loc='lower center',ncol=3)
    axes[0].text(.02,33.75,'30 FPS budget',transform=axes[0].get_yaxis_transform(),fontsize=8,color='#5b6060')
    case_order = ('front','entry','near','floor','ring-mixed','lens')
    axes[1].barh(np.arange(len(case_order)),[100*result['pairedWork'][c]['strides']['8']['oracleAt5Percent']['finerVisitsFraction']
        for c in case_order],color='#327c99')
    axes[1].set(yticks=np.arange(len(case_order)),yticklabels=['Outside','Entering','Inside','Floor','RGB Ring','Lens'],
                xlabel='Share of residual fragment visits (%)',xlim=(0,100),title='Work within 5% RGB error at 8 px spacing')
    axes[1].invert_yaxis()
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y' if ax is axes[0] else 'x',alpha=.15)
    fig.tight_layout()
    fig.savefig(dest/'frame-and-work.png',dpi=165,bbox_inches='tight')
    plt.close(fig)
    # Both rows use the same display response and exposure for each method.
    with np.load(root/'public/comparison.npz') as crops:
        fig,axes = plt.subplots(2,3,figsize=(6.9,4.8))
        for i,region in enumerate(('wood','through-glass')):
            for j,(method,title) in enumerate((('reference','Mitsuba 2,097,152 spp'),('held-out-hits','Optical footprints'),(ACTIVE,'Active receiver tiles'))):
                data = crops[f'{method}-{region}']
                mapped = np.maximum(data,0)/(1+np.maximum(data,0))
                axes[i,j].imshow(np.where(mapped<=.0031308,12.92*mapped,1.055*mapped**(1/2.4)-.055),interpolation='nearest')
                axes[i,j].set(xticks=[],yticks=[])
                if i==0: axes[i,j].set_title(title,fontsize=10)
                if j==0: axes[i,j].set_ylabel(('Wood','Through glass')[i])
        fig.tight_layout()
        fig.savefig(dest/'slab-reference.png',dpi=165,bbox_inches='tight')
        plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--paired',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(OUTPUT): p.error('Read from project output')
    result = summarize(root,args.paired)
    args.output.mkdir(exist_ok=True,parents=True)
    save_json(args.output/'validation.json',result)
    plot(result,root,args.output)
