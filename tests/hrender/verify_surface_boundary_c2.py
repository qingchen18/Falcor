"""无 GPU 复核 C2 冻结资料，保留已知未过的性能和逐像素诊断。"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

from verify_realtime_evidence import percentile, verify_manifest


def close(a, b):
    assert math.isclose(a, b, rel_tol=2e-9, abs_tol=2e-12), (a, b)


def verify(folder):
    verify_manifest(folder)
    load = lambda name: json.loads((folder / name).read_text(encoding='utf-8'))
    summary, quality, contracts = [load(name) for name in ['summary.json', 'analytic-quality.json', 'contracts.json']]
    assert summary['resolution'] == [1920, 1080] and summary['initialPhotons'] == 2600000
    assert not any(summary[key] for key in ['vr', 'nrd', 'imageDenoising', 'radianceHistory', 'defaultReplaced'])
    for name in ['c1', 'strict', 'c2']:
        rows = quality[name]['singleFrames']
        assert len(rows) == len({row['seed'] for row in rows}) == 8
        values = [row['boundaryNRMSE'] for row in rows]
        close(mean(values), quality[name]['boundaryNRMSEMean'])
        close(mean(values), summary['quality'][name]['mean'])
        close(2.365 * stdev(values) / math.sqrt(8), summary['quality'][name]['mean95HalfWidth'])
    improvement = 1 - quality['c2']['boundaryNRMSEMean'] / quality['c1']['boundaryNRMSEMean']
    close(improvement, quality['boundaryImprovement'])
    close(improvement, summary['boundarySingleFrameImprovement'])
    assert improvement >= .2 and quality['c2']['newLitZeroPixelsPerSeed'] == [0] * 8
    assert any(quality['strict']['newLitZeroPixelsPerSeed'])
    worst = 0
    for row in contracts['distanceCalibration'].values():
        assert len(row['seedMeanRGB']) == 8 and len(set(row['seeds'])) == 8
        for c in range(3):
            values = [v[c] for v in row['seedMeanRGB']]
            close(mean(values), row['meanRGB'][c])
            error = mean(values) / row['referenceMeanRGB'][c] - 1
            close(error, row['relativeMeanErrorRGB'][c]); worst = max(worst, abs(error))
            close(2.365 * stdev(values) / math.sqrt(8), row['mean95HalfWidthRGB'][c])
    close(worst, contracts['worstAnalyticMeanError'])
    drift = max(abs(contracts['distanceCalibration'][str(d)]['meanRGB'][c]
                    / contracts['distanceCalibration']['5']['meanRGB'][c] - 1) for d in [3, 8] for c in range(3))
    close(drift, contracts['worstDistanceDrift'])
    assert worst <= .05 and drift <= .02 and contracts['backlit']['maxAbs'] == 0
    assert contracts['tessellation']['pixelAgreement0p2PercentMet'] is False
    assert contracts['tessellation']['relativeL2'] > .002
    bands = contracts['tessellation']['geometryBandDiagnostic']['bands']
    gap = abs(bands['meshEdge']['linearLeastSquaresScaleToAnalytic'] - bands['interior']['linearLeastSquaresScaleToAnalytic'])
    close(gap, contracts['tessellation']['geometryBandDiagnostic']['scaleGap']); assert gap < .02
    groups = {}
    for line in (folder / 'performance/gpu-frames.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['frame'] > 48:
            groups.setdefault(row['run'], []).append(row['pipelineGpuMs'])
    assert len(groups) == 6 and all(len(values) == 144 for values in groups.values())
    for variant in ['c1', 'c2']:
        rows = [groups[f'perf-r{index}-{variant}'] for index in range(3)]
        close(median(median(values) for values in rows), summary['gpu'][variant]['p50'])
        close(median(percentile(values, .95) for values in rows), summary['gpu'][variant]['p95'])
    delta = summary['gpu']['c2']['p50'] - summary['gpu']['c1']['p50']
    close(delta, summary['gpu']['extraP50Ms'])
    assert delta > .5 and not summary['checks']['gpuP50ExtraAtMost0p5Ms']
    app = {}
    for line in (folder / 'performance/window-frames.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['completedFrame'] > 48:
            app.setdefault(row['variant'], []).append(row['appFrameMs'])
    assert set(app) == {'c1', 'c2'} and all(len(values) == 911 for values in app.values())
    for variant, values in app.items():
        close(percentile(values, .5), summary['window'][variant]['p50'])
        close(percentile(values, .95), summary['window'][variant]['p95'])
        close(1000 / mean(values), summary['window'][variant]['runs'][0]['meanFps'])
    resources = summary['gpu']['c2']['runs'][0]['resourcePayloadBytes'] - summary['gpu']['c1']['runs'][0]['resourcePayloadBytes']
    assert resources == summary['extraResourcePayloadBytes'] <= 16 * 2**20
    assert all(v for k, v in summary['checks'].items() if k != 'gpuP50ExtraAtMost0p5Ms')
    assert not summary['allC2TargetsMet']
    video = load('dolly-validation.json')
    assert video['passed'] and video['encodedFrames'] == 240 and abs(video['seconds'] - 8) < .05
    assert not any(video[k] for k in ['nrd', 'radianceHistory', 'imageDenoising', 'vr', 'rawFrameDiskBytes'])
    source = load('source-after.json')
    assert source['rendererSources'] == video['sourceHashes']
    assert source['executableSha256'] == video['executableSha256']
    print('已复核 C2 哈希、八种子统计、距离标定、六组 GPU、两组窗口逐帧数据及视频身份。')
    print('已保留未过项：新增 GPU P50 超 0.5 ms；细分平面逐像素 0.2% 诊断未过。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--delivery', type=Path, required=True)
    verify(parser.parse_args().delivery.resolve())
