"""无 GPU 的 C1 交付数据复核：哈希、独立种子均值和原始逐帧分位数。"""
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
    load=lambda name:json.loads((folder/name).read_text(encoding='utf-8'))
    summary=load('summary.json');calibration=load('calibration.json')
    assert summary['resolution']==[1920,1080] and len(calibration)==12
    worst=0.
    for case in calibration.values():
        assert len(case['seeds'])==len(set(case['seeds']))==len(case['seedMeanRGB'])==8
        assert case['pixels']>100
        for channel in range(3):
            values=[row[channel] for row in case['seedMeanRGB']]
            value=mean(values)
            close(value,case['meanRGB'][channel])
            error=value/case['referenceMeanRGB'][channel]-1
            close(error,case['relativeErrorRGB'][channel])
            close(2.365*stdev(values)/math.sqrt(8),case['mean95HalfWidthRGB'][channel])
            worst=max(worst,abs(error))
        assert case['worldPixelArea']['independentCornerCheck']['maxRelativeError']<5e-4
    close(worst,summary['worstAnalyticMeanRelativeError'])
    drift=0.
    for name in ['near','far']:
        for channel in range(3):
            value=calibration[name]['meanRGB'][channel]/calibration['standard']['meanRGB'][channel]-1
            close(value,summary['distanceMeanRelativeDriftRGB'][name][channel])
            drift=max(drift,abs(value))
    close(drift,summary['worstDistanceMeanDrift'])
    groups={}
    for line in (folder/'performance/gpu-frames.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        if row['frame']>48:groups.setdefault(row['run'],[]).append(row['pipelineGpuMs'])
    assert len(groups)==6 and all(len(rows)==144 for rows in groups.values())
    for name in ['control','surface']:
        rows=[groups[f'perf-r{index}-{name}'] for index in range(3)]
        close(median(median(values) for values in rows),summary['gpu'][name]['p50GpuMs'])
        close(median(percentile(values,.95) for values in rows),summary['gpu'][name]['p95GpuMs'])
    delta=summary['gpu']['surface']['p50GpuMs']-summary['gpu']['control']['p50GpuMs']
    close(delta,summary['extraPipelineP50Ms'])
    app={}
    for line in (folder/'performance/window-frames.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        if row['completedFrame']>48:app.setdefault(row['variant'],[]).append(row['appFrameMs'])
    assert set(app)=={'control','surface'} and all(len(values)>=900 for values in app.values())
    for name,values in app.items():
        close(percentile(values,.5),summary['window'][name]['p50'])
        close(percentile(values,.95),summary['window'][name]['p95'])
        close(1000/mean(values),summary['window'][name]['meanFps'])
    checks={'analyticMeanError':worst<=.05,'distanceDrift':drift<=.02,
            'controlPreserved':all(row['relativeL2']<2e-6 for row in summary['controlParity'].values()),
            'pipelineP50ExtraAtMost0p3Ms':delta<=.3,
            'extraResourcePayloadAtMost16MiB':summary['extraResourcePayloadBytes']<=16*2**20}
    assert checks==summary['checks'] and all(checks.values())==summary['allC1TargetsMet']
    print('已复核 C1 哈希、12 组八种子标定、六组 GPU 和两组窗口逐帧数据。')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--delivery',type=Path,required=True)
    verify(parser.parse_args().delivery.resolve())
