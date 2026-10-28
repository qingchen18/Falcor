"""Plot preserved analytic audits with Matplotlib; never starts the renderer."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


CHANNELS = [('R', '#aa3b36'), ('G', '#267a4b'), ('B', '#3069ac')]


def load_groups(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    return data.get('groups', data.get('analyticBudgets', {}))


def samples(row):
    # A repeated same seed is not a new independent observation.
    runs = {}
    for item in row['runs']:
        runs.setdefault(item['seed'], item)
    error = np.array([np.array(item['actualMean']) / np.array(item['analyticMean']) - 1
                      for item in runs.values()]) * 100
    return error, list(runs)


def draw_group(axis, x, row, marker='o', failed=False):
    error, seeds = samples(row)
    mean = error.mean(axis=0)
    std = error.std(axis=0, ddof=1) if len(error) > 1 else np.zeros(3)
    for channel, (_, color) in enumerate(CHANNELS):
        center = x + (channel - 1) * .14
        jitter = np.linspace(-.028, .028, len(error))
        axis.scatter(center + jitter, error[:, channel], s=13, color=color, alpha=.3, zorder=3)
        axis.errorbar(center, mean[channel], yerr=std[channel], fmt=marker, markersize=6,
                      color=color, markerfacecolor=color,
                      markeredgecolor='#d51e28' if failed else 'white', markeredgewidth=1.8 if failed else .8,
                      capsize=4, linewidth=1.3, zorder=4)
    return {'meanPercent': mean.tolist(), 'sampleStdPercent': std.tolist(), 'seeds': seeds,
            'rawSeedPercent': error.tolist(), 'fullROICoverage': row['fullROICoverage']}


def style(axis, title):
    axis.axhspan(-2, 2, color='#53a56a', alpha=.13, zorder=0)
    axis.axhline(0, color='#6d7884', linewidth=.9, zorder=1)
    axis.axhline(-2, color='#53a56a', linewidth=.7, linestyle='--')
    axis.axhline(2, color='#53a56a', linewidth=.7, linestyle='--')
    axis.set_title(title, loc='left', fontweight='bold', fontsize=12, pad=12)
    axis.set_ylabel('Full-ROI mean radiance error vs. analytic reference (%)')
    axis.grid(axis='y', alpha=.22)
    axis.spines[['top', 'right']].set_visible(False)
    axis.tick_params(labelsize=10)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget', type=Path, default=root / 'build/sspm-optimization/budget-summary-v4.json')
    parser.add_argument('--resolution', type=Path, default=root / 'build/sspm-optimization/resolution-summary-v4.json')
    parser.add_argument('--fixed2', type=Path, help='Optional later fixed-radius audit; preserves the adaptive failure points')
    parser.add_argument('--output', type=Path, default=root / 'docs/optimization/images/sspm-energy-validation.png')
    args = parser.parse_args()
    budget = load_groups(args.budget)
    resolution = load_groups(args.resolution)
    budget_rows = sorted(((int(re.search(r'-(\d+)-r', key).group(1)), value) for key, value in budget.items()
                          if key.startswith('budget/') and '-r1..7-' in key), key=lambda item: item[0])
    resolution_rows = sorted(((int(re.search(r'/(\d+)x', key).group(1)), value) for key, value in resolution.items()
                              if key.startswith('resolution/') and '-r1..7-' in key), key=lambda item: item[0])
    if len(budget_rows) != 6 or len(resolution_rows) != 3:
        raise ValueError('Expected six predeclared budgets and three resolutions')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlepad': 12,
                         'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [1.4, 1]})
    figure.subplots_adjust(left=.07, right=.98, top=.79, bottom=.28, wspace=.29)
    figure.suptitle('SSPM analytic energy validation — complete world ROI', x=.07, ha='left',
                    y=.965, fontsize=17, fontweight='bold')
    figure.text(.07, .907, 'Three seeds per setting. Every ROI pixel is included; no terminal / atlas / query failures are masked out.',
                color='#354455', fontsize=10)
    style(axes[0], 'A. Photon budget | 256 x 256 | adaptive radius 1–7 px')
    style(axes[1], 'B. Resolution | 3M photons | adaptive radius 1–7 px')
    plotted = {'budget': {}, 'resolution': {}}
    for index, (count, row) in enumerate(budget_rows):
        plotted['budget'][str(count)] = draw_group(axes[0], index, row)
    axes[0].set_xticks(range(6), ['16,384', '16,385', '65,536', '65,537', '200k', '3M'])
    axes[0].set_xlim(-.5, 5.5)
    axes[0].set_xlabel('Requested photons (discrete settings; adjacent padding steps retained)', labelpad=10)
    axes[0].set_ylim(-5.5, 10)
    axes[0].text(4.08, 7.8, 'Finite target-count\nselection bias remains', fontsize=9, color='#7a4a22')
    for index, (size, row) in enumerate(resolution_rows):
        failed = row['highBudgetTargetStatus'] == 'fail'
        plotted['resolution'][str(size)] = draw_group(axes[1], index, row, failed=failed)
    axes[1].set_xticks(range(3), ['256 x 256', '512 x 512', '1024 x 1024'])
    axes[1].set_xlim(-.5, 2.65)
    axes[1].set_ylim(-5.5, 10)
    axes[1].set_xlabel('Same FOV and world ROI; pixel limits imply different world support', labelpad=10, fontsize=9)
    axes[1].annotate('1024: +4.73% to +4.77%\nFAILS the frozen 2% target',
                     xy=(2, 4.75), xytext=(.58, 8.3), color='#c51c29', fontsize=10, fontweight='bold',
                     arrowprops={'arrowstyle': '->', 'color': '#c51c29', 'linewidth': 1.2})
    if args.fixed2:
        fixed = [row for key, row in load_groups(args.fixed2).items() if '1024x1024' in key and '-r2..2-' in key]
        if len(fixed) != 1:
            raise ValueError('Expected exactly one 1024 fixed-radius-2 group')
        plotted['fixed2'] = draw_group(axes[1], 2.43, fixed[0], marker='D')
        axes[1].text(2.42, -4.4, 'Fixed r=2\ncontrol', ha='center', fontsize=8)
    handles = [Line2D([0], [0], color=color, marker='o', linestyle='none', label=f'{name} channel')
               for name, color in CHANNELS]
    handles += [Patch(facecolor='#53a56a', alpha=.2, label='Frozen ±2% target band'),
                Line2D([0], [0], color='#6f7782', marker='.', linestyle='none', label='Individual seeds (faint dots)')]
    figure.legend(handles=handles, loc='lower left', bbox_to_anchor=(.065, .13), ncol=5, frameon=False, fontsize=9)
    figure.text(.07, .105, 'Markers: three-seed means. Error bars: ±1 sample standard deviation across seeds (n=3), NOT confidence intervals.',
                fontsize=9, color='#354455')
    figure.text(.07, .066, 'Seed spread does not certify absence of estimator bias. Fixed-radius controls may diagnose target-count stopping bias; original failures remain visible.',
                fontsize=8.7, color='#354455')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200)
    plt.close(figure)
    paths = [args.budget, args.resolution] + ([args.fixed2] if args.fixed2 else [])
    metadata = {'plot': str(args.output), 'rendererInvoked': False, 'plottingLibrary': 'Matplotlib',
                'errorBars': '±1 sample standard deviation across three preselected seeds; not confidence intervals',
                'primaryROI': 'Full inverse-projected world ROI; conditional successful-query subsets are not used',
                'sourceSha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                'plottedData': plotted}
    args.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'plot': str(args.output), 'metadata': str(args.output.with_suffix('.json')), 'gpuStarted': False}))


if __name__ == '__main__':
    main()
