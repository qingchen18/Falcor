"""Plot the fixed-budget screen-space reconstruction experiments from their saved measurements."""

from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT/'output'
RUN = OUTPUT/'SSPM-Screen-Groups-20261129'
NAMES = {'pixel':'逐足迹', 'groups-fine':'细分组', 'groups-coarse':'粗分组',
         'tiled':'分块全表', 'classic':'经典 SSPM', 'o256':'O256', 'compute-long':'跨块区间'}
COLORS = {'pixel':'#545c6b', 'groups-fine':'#007b71', 'groups-coarse':'#b0551d',
          'tiled':'#8c79a9', 'classic':'#6596b5', 'o256':'#8c925e', 'compute-long':'#857251'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def performance():
    lens = load(RUN/'lens-final/summary.json')['cases']
    lens['lens-1-1337'] = load(RUN/'lens-isolated/summary.json')['cases']['lens-1-1337']
    windows = load(RUN/'window-verified/summary.json')['cases']
    fig, (left, right) = plt.subplots(1,2,figsize=(11.8,4.7),layout='constrained')
    for method in ('tiled','pixel','groups-fine','groups-coarse'):
        values = [lens[f'lens-{s}-1337'][method]['reconstructMs']['totalMs']['p95'] for s in (1,2,4)]
        if method=='tiled' and lens['lens-4-1337'][method]['scanline']['tileArenaOverflow']:
            left.plot([1,2],values[:2],marker='o',lw=2,color=COLORS[method],label=NAMES[method])
            left.scatter(4,values[2],marker='x',s=55,color=COLORS[method],label='全表超容回退')
        else:
            left.plot([1,2,4],values,marker='o',lw=2,color=COLORS[method],label=NAMES[method])
    left.set(xticks=[1,2,4],xticklabels=['1×','2×','4×'],xlabel='投影足迹两轴倍率',
             ylabel='重建 GPU P95（ms，对数轴）',title='Lens · 同一批光子，逐步扩大足迹',yscale='log')
    left.grid(axis='y',alpha=.23,which='both')
    left.legend(frameon=False,ncol=2)
    methods = ('classic','o256','pixel','compute-long','groups-fine','groups-coarse','tiled')
    rows = ('front','near','lens')
    x = np.arange(len(rows))
    for i,method in enumerate(methods):
        fps = [windows[f'{case}-1-1337'][method]['medianFps'] for case in rows]
        right.bar(x+(i-3)*.115,fps,width=.112,label=NAMES[method],color=COLORS[method])
    right.set(xticks=x,xticklabels=['Cornell 盒外','Cornell 盒内','Lens'],ylabel='实际窗口中位 FPS',
              title='完整窗口 · 关闭 GPU 计时')
    right.grid(axis='y',alpha=.23)
    right.legend(frameon=False,ncol=3,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.11))
    fig.savefig(RUN/'screen-groups-performance.png',dpi=165)
    plt.close(fig)


def quality():
    rows = (('mirror','法线贴图镜面'),('slab','双折射板'),('wide-blocked','曲面玻璃 · 24° 光源与遮挡'))
    methods = ('reference','individual','groups-fine','groups-coarse')
    fig, axes = plt.subplots(3,4,figsize=(10.8,4.4),layout='constrained')
    for row,(case,title) in enumerate(rows):
        group = RUN/'public'/case
        case_dir = ('SSPM-Curved-Emitter-Transfer-20261128' if case=='wide-blocked' else 'SSPM-Receiver-Residual-20261128')
        source = OUTPUT/case_dir/case
        score = load(group/'scores.json')
        x,y = score['centers'][0]
        roi = np.s_[y-34:y+35,x-75:x+76]
        with np.load(source/'reference.npz') as z:
            reference = .5*(z['h0v0'][roi]+z['h1v0'][roi])
        with np.load(source/'masks.npz') as z:
            mask = z['v0'][roi].astype(bool)
        white = np.quantile(reference[mask],.995)
        for col,method in enumerate(methods):
            if method=='reference':
                patch = reference
            else:
                with np.load(group/f'{method}-157231.npz') as z:
                    patch = z['refined0'][roi]*mask
            ax = axes[row,col]
            ax.imshow(np.sqrt(np.clip(patch/white,0,1)),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            ax.set(xticks=[],yticks=[])
            if row==0:
                ax.set_title(('独立光追参考','逐足迹','细分组','粗分组')[col])
            if col==0:
                ax.set_ylabel(title,fontsize=9)
    fig.savefig(RUN/'screen-groups-quality.png',dpi=165)
    plt.close(fig)


def cornell():
    from run_fixed_budget_density import reference_for
    quality_dir = RUN/'quality/near-1-1337'
    controls = RUN/'controls-registered/near-1-1337'
    reference_path = Path('E:/HRenderResults/SSPM-Box-GT-20261104/gpu-65536-unlimited/reference-65536.exr')
    reference = np.maximum(reference_for('cornell',load(quality_dir/'pixel/result.json'),reference_path),0.)
    srgb = np.where(reference<=.0031308,12.92*reference,1.055*reference**(1/2.4)-.055)
    images = [np.uint8(np.clip(srgb,0,1)*255+.5)]
    for directory in (controls/'classic',controls/'o256',quality_dir/'pixel',quality_dir/'groups-fine'):
        with Image.open(directory/'single-frame.png') as image:
            images.append(np.asarray(image.convert('RGB')))
    regions = (('盒面与墙',np.s_[230:830,540:1390]),('地面',np.s_[950:1080,1330:1740]))
    fig, axes = plt.subplots(2,5,figsize=(12,2.9),gridspec_kw={'height_ratios':[2.15,1]},layout='constrained')
    for col,(title,image) in enumerate(zip(('独立光追 · 65,536 spp','经典 SSPM','O256','逐足迹','细分组'),images)):
        for row,(region,roi) in enumerate(regions):
            ax = axes[row,col]
            ax.imshow(image[roi],interpolation='nearest')
            ax.set(xticks=[],yticks=[])
            if col==0:
                ax.set_ylabel(region)
            if row==0:
                ax.set_title(title)
    fig.savefig(RUN/'screen-groups-cornell.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':10})
    quality()
    performance()
    cornell()
