"""独立汇总 Stage 2 的质量、计时与失败门槛；不拟合曝光。"""
import argparse
import json
from pathlib import Path

import numpy as np
from run_stage2 import save


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def distribution(values):
    x = np.asarray(values, dtype='f8')
    assert len(x) and np.isfinite(x).all()
    return {'samples': len(x), 'p50': float(np.percentile(x, 50)),
            'p95': float(np.percentile(x, 95)), 'max': float(x.max())}


def performance(out, label):
    groups = {}
    for path in sorted(out.glob(label + '-r*-*/result.json')):
        name = path.parent.name.split('-', 2)[-1]
        report = load(path)['performance']
        frames = [f for f in report['timingFrames'] if f['frame'] > 48]
        if not frames:
            continue
        row = {'run': path.parent.name,
               'pipelineGpuMs': distribution([f['pipelineGpuMs'] for f in frames])}
        scene = {f['frame']: f['sceneUpdateGpuMs'] for f in report.get('sceneUpdateTimingFrames', [])}
        if scene:
            row['sceneAndPipelineGpuMs'] = distribution([f['pipelineGpuMs'] + scene[f['frame']] for f in frames])
        stages = [f for f in report['sspmStages'] if f['frame'] > 48]
        row['stages'] = {k: distribution([s[k] for s in stages]) for k in stages[0] if k != 'frame'}
        groups.setdefault(name, []).append(row)
    return {name: {'runs': runs,
                   'p50GpuMs': float(np.median([r['pipelineGpuMs']['p50'] for r in runs])),
                   'p95GpuMs': float(np.median([r['pipelineGpuMs']['p95'] for r in runs]))}
            for name, runs in groups.items()}


def quality(path, control):
    q = load(path)
    luminance = np.array([.2126, .7152, .0722])
    for name, regions in q['regions'].items():
        for region, row in regions.items():
            base = q['regions'][control][region]
            row['varianceRatio'] = row['variance'] / max(base['variance'], 1e-30)
            row['meanLuminanceChange'] = float(np.dot(row['meanRGB'], luminance) /
                                              max(np.dot(base['meanRGB'], luminance), 1e-30) - 1)
            if 'singleFrameNrmse' in row:
                row['nrmseRatio'] = row['singleFrameNrmse'] / max(base['singleFrameNrmse'], 1e-30)
    return q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--performance-label', default='final')
    parser.add_argument('--quality-label', default='final-quality')
    a = parser.parse_args()
    out = a.output.resolve()
    result = {'performance': performance(out, a.performance_label)}
    path = out / (a.quality_label + '-statistics.json')
    if path.exists():
        result['quality'] = quality(path, 'stage1')
    save(out / (a.performance_label + '-analysis.json'), result)
    print(json.dumps({name: {k: v for k, v in row.items() if k != 'runs'}
                      for name, row in result['performance'].items()}, indent=2))
    for name, regions in result.get('quality', {}).get('regions', {}).items():
        print(name, {k: [round(v['varianceRatio'], 4), round(v['meanLuminanceChange'], 4)]
                     for k, v in regions.items() if k != 'full'})


if __name__ == '__main__':
    main()
