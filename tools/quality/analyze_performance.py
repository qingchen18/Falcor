"""Summarize repeated application intervals separately from scoped GPU timers."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def quantiles(values):
    a = np.asarray(values, dtype=np.float64)
    assert len(a) and np.isfinite(a).all()
    return {'minimum': float(a.min()), 'median': float(np.median(a)), 'maximum': float(a.max())}


def telemetry(path):
    rows = []
    for row in csv.reader(path.open(encoding='utf-8')):
        try:
            rows.append([float(v.strip()) for v in row[2:]])
        except ValueError:
            pass
    a = np.asarray(rows)
    assert len(a) and a.shape[1] == 5
    return {'wholeRunGpuUtilizationMedianPercent': float(np.median(a[:, 0])),
        'wholeRunMemoryMaximumMiB': float(a[:, 1].max()), 'wholeRunPowerMedianWatts': float(np.median(a[:, 2])),
        'wholeRunPowerP95Watts': float(np.percentile(a[:, 2], 95)), 'wholeRunClockMedianMHz': float(np.median(a[:, 3])),
        'wholeRunTemperatureRangeC': [float(a[:, 4].min()), float(a[:, 4].max())]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    suite = json.loads((a.root / 'suite-results.json').read_text(encoding='utf-8'))
    assert len(suite) == 24 and all(c['exitCode'] == 0 for c in suite)
    a.output.mkdir(parents=True)
    grouped = {}
    for entry in suite:
        case = a.root / entry['name']
        validation = json.loads((case / 'validation.json').read_text(encoding='utf-8'))
        report = json.loads((case / 'result.json').read_text(encoding='utf-8'))
        perf = validation['performance']
        assert validation['passed'] and perf['eligibleForSteadyRanking'] and validation['deviceTelemetry']['complete']
        assert (report['width'], report['height']) == (1920, 1080) and report['frames'] == 512
        assert not report['denoise'] and not report['vrEnabled']
        expected_x = .511 if entry['name'].startswith('camera-') else 0.
        assert np.allclose(report['camera']['position'], [expected_x, .990944, 6.83879], atol=1e-4), 'unexpected camera input'
        assert report['camera']['focalLength'] == 66 and report['seed'] == 1337
        if 'qualitySspm' in report:
            q = report['qualitySspm']
            assert q['valid'] and q['photonEpoch'] == 512 and q['cameraEpoch'] == 512
            assert q['cumulativeEmitted'] == 512 * report['photonCount']
        app = [x['appFrameMs'] for x in report['performance']['appFrameIntervals'] if x['completedFrame'] > 256]
        assert len(app) == 255 and perf['appSteadyIntervalSamples'] == 255
        stages = report.get('qualitySspm', {}).get('stageGpuTimingFrames', [])
        stage_medians = {name: float(np.median([x[name] for x in stages if x['frame'] > 256]))
            for name in ['cameraMs', 'generationMs', 'gatherMs', 'reconstructionMs', 'composeMs']} if stages else {}
        key, repetition = entry['name'].rsplit('-', 1)
        grouped.setdefault(key, []).append({'case': str(case.resolve()), 'repetition': int(repetition),
            'executableSha256': validation['executableSha256'], 'performance': perf, 'device': telemetry(case / 'gpu-telemetry.csv'),
            'stageGpuMediansMs': stage_medians, 'appIntervals': app,
            'ownedBytesEstimate': report.get('qualitySspm', {}).get('declaredOwnedBytesEstimate'),
            'sourceAllocationBuilds': report.get('qualitySspm', {}).get('sourceAllocationBuilds')})
    result = {'contract': 'Three independent repetitions, interleaved presets; 512 frames/run, warmup 256; 255 completed application intervals; no captures during measurement',
        'scopes': ['Application intervals include waits/submission and, in windowed unprofiled cases, UI/presentation; they are not isolated CPU work.',
            'Pipeline GPU timers exclude scene update and UI/display/presentation; scene+pipeline explicitly adds scene update including geometry/AS work.',
            'The UI FPS is the final 60-frame tracker window. The primary steady FPS uses all post-warmup application intervals.',
            'Device telemetry covers the whole run including startup, not an isolated steady power experiment.',
            'Dynamic/water/v6 configurations differ in quality and workload; their costs are not an equal-quality speed ranking.'],
        'groups': {}}
    for key, runs in grouped.items():
        assert len(runs) == 3
        perf = [r['performance'] for r in runs]
        group = {'runs': runs, 'appSteadyFps': quantiles([r['appSteadyFps'] for r in perf]),
            'appSteadyP95Ms': quantiles([r['appSteadyP95Ms'] for r in perf]),
            'uiTrackerFps': quantiles([r['appFps'] for r in perf]),
            'windowed': all(r['applicationWindow'] == 'windowed' for r in perf),
            'allThreeMeanFpsAtLeast30': all(r['appSteadyFps'] >= 30 for r in perf),
            'allThreeApplicationP95Within33_33Ms': all(r['appSteadyP95Ms'] <= 1000 / 30 for r in perf)}
        for name in ['pipelineGpuP50Ms', 'pipelineGpuP95Ms', 'sceneAndPipelineGpuP50Ms', 'sceneAndPipelineGpuP95Ms']:
            group[name] = quantiles([r[name] for r in perf]) if perf[0][name] is not None else None
        for run in runs:
            del run['appIntervals']
        result['groups'][key] = group
    result['exactQueryPipelineSpeedupAtMatchedSampling'] = (
        result['groups']['complete-profiled']['pipelineGpuP50Ms']['median'] /
        result['groups']['quality-profiled']['pipelineGpuP50Ms']['median'])
    labels = [key for key in grouped if key.endswith('profiled') and not key.endswith('unprofiled')]
    fig, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
    positions = np.arange(len(labels))
    axis.bar(positions - .18, [result['groups'][k]['pipelineGpuP50Ms']['median'] for k in labels], .36, label='Pipeline GPU P50')
    axis.bar(positions + .18, [result['groups'][k]['sceneAndPipelineGpuP95Ms']['median'] for k in labels], .36, label='Scene + pipeline GPU P95')
    axis.axhline(1000 / 30, color='black', linestyle='--', linewidth=1, label='33.33 ms budget (GPU scope only)')
    axis.set_xticks(positions, labels, rotation=15)
    axis.set_ylabel('Milliseconds; median across 3 runs')
    axis.legend(fontsize=8)
    fig.savefig(a.output / 'gpu-performance.png', dpi=140)
    plt.close(fig)
    (a.output / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: {'appFps': value['appSteadyFps'], 'windowed': value['windowed'],
        'gpuP50': value['pipelineGpuP50Ms']} for key, value in result['groups'].items()}))


if __name__ == '__main__':
    main()
