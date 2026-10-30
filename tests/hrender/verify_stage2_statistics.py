"""只用标准库复核逐种子方差和误差；用于快速检查已保存的验收数据。"""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=2e-8, abs_tol=2e-12), (actual, expected)


def verify(path):
    q = json.loads(path.read_text(encoding='utf-8'))
    count = 0
    for name, regions in q['regions'].items():
        samples = [s for s in q['samples'] if s['variant'] == name]
        n = len(samples)
        assert n >= 2
        assert len({s['seed'] for s in samples}) == n
        for region, row in regions.items():
            raw = [s['roi'][region] for s in samples]
            for channel in range(3):
                close(row['meanRGB'][channel], sum(s['meanRGB'][channel] for s in raw) / n)
            variance = (sum(s['meanSquare'] for s in raw) - n * row['meanImageSquare']) / (n - 1)
            close(row['variance'], variance)
            if 'singleFrameNrmse' in row:
                mse = sum(s['mseToReference'] for s in raw) / n
                close(row['singleFrameNrmse'], math.sqrt(mse / row['referenceMeanSquare']))
            if 'singleFrameNrmseSecondary' in row:
                mse = sum(s['mseToSecondaryReference'] for s in raw) / n
                close(row['singleFrameNrmseSecondary'], math.sqrt(mse / row['secondaryReferenceMeanSquare']))
            count += 1
    return count


def verify_delivery(folder):
    from verify_realtime_evidence import percentile, verify_manifest
    verify_manifest(folder)
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    groups = {}
    for line in (folder / 'performance/final-frames.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['frame'] > 48:
            groups.setdefault(row['run'], []).append(row['pipelineGpuMs'])
    assert len(groups) == 9 and all(len(v) == 144 for v in groups.values())
    for name in ['stage1', 'stage1-nostats', 'stage2']:
        rows = [groups[f'final-r{i}-{name}'] for i in range(3)]
        close(median(median(v) for v in rows), summary['performance'][name]['p50GpuMs'])
        close(median(percentile(v, .95) for v in rows), summary['performance'][name]['p95GpuMs'])
    apps = {}
    for line in (folder / 'performance/app-frames.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['completedFrame'] > 48:
            apps.setdefault(row['run'], []).append(row['appFrameMs'])
    assert len(apps) == 6
    for case in ['camera', 'water', 'light']:
        for name in ['stage1', 'stage2']:
            values = apps[f'app-{case}-{name}']
            close(median(values), summary['app'][case][name]['appFrameMs']['p50'])
            close(percentile(values, .95), summary['app'][case][name]['appFrameMs']['p95'])
    assert summary['allTargetsMet'] == all(summary['checks'].values())
    return sum(verify(folder / name) for name in ['final-quality-statistics.json', 'final-caustic-statistics.json'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('statistics', type=Path, nargs='*')
    parser.add_argument('--delivery', type=Path)
    a = parser.parse_args()
    if not a.statistics and not a.delivery:
        parser.error('请指定统计文件或 --delivery 目录。')
    total = sum(verify(path) for path in a.statistics)
    if a.delivery:
        total += verify_delivery(a.delivery)
        print('已复核阶段资料哈希及九组 GPU、六组窗口逐帧数据。')
    groups = len(a.statistics) + (2 if a.delivery else 0)
    print(f'已复核 {groups} 组、{total} 个区域的独立种子统计。')


if __name__ == '__main__':
    main()
