"""将已完成的 SSPM 阶段记录整理成适合 Git 保存的数据与对照图。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    assert sha(source) == sha(target)


def provenance(source, target, stage):
    after = load(source/'after.json')
    save(target/'provenance.json', {
        'measurementStage': stage, 'baseCommit': after['baseCommit'],
        'sourceHashes': after['sourceHashes'], 'executableSha256': after['executableSha256'],
        'hashScope': '测量时工作树的原始字节；Git 清理过滤器可能归一化换行。',
        'sourceSummarySha256': sha(source/'summary.json'),
        'dataScope': '冻结测量结果；不把基线提交本身描述为被测优化版本。',
    })


def export_timings(source, target):
    performance = target/'performance'
    performance.mkdir()
    suites = {
        'final': sorted(source.glob('final-perf-*/result.json')),
        'dynamic': sorted(source.glob('dynamic-water-motion-*/result.json')) + sorted(source.glob('dynamic-light-step-*/result.json')),
        'prototype-2d': sorted(source.glob('split-perf-*/result.json')),
        'prototype-separable': sorted(source.glob('separable-perf-*/result.json')),
    }
    assert len(suites['final']) == 9 and len(suites['dynamic']) == 4
    runs = []
    for suite, paths in suites.items():
        with (performance/(suite+'-gpu-frames.jsonl')).open('w', encoding='utf-8') as stream:
            for path in paths:
                report = load(path); data = report['performance']; run = path.parent.name
                stages = {r['frame']: r for r in data['sspmStages']}
                scene = {r['frame']: r['sceneUpdateGpuMs'] for r in data['sceneUpdateTimingFrames']}
                runs.append({'suite': suite, 'run': run, 'sourceReportSha256': sha(path),
                    'adapter': report['adapter'], 'width': report['width'], 'height': report['height'],
                    'photons': report['photonCount'], 'frames': report['frames'],
                    'warmupFrames': data['warmupFrames'], 'nrd': report['denoise'], 'vr': report['vrEnabled'],
                    'command': load(path.parent/'command.json')})
                assert not report['denoise'] and not report['vrEnabled']
                # 保留预热帧，读者可直接重算不同预热窗口；各 GPU 子项不能重复相加。
                for frame in data['timingFrames']:
                    n = frame['frame']
                    row = {'run': run, **frame, 'sceneUpdateGpuMs': scene[n],
                        'sspmStages': {k: v for k, v in stages[n].items() if k != 'frame'}}
                    stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
    app_runs = []
    with (performance/'app-intervals.jsonl').open('w', encoding='utf-8') as stream:
        paths = sorted(source.glob('sustain-*/result.json')) + sorted(source.glob('dynamic-unprofiled-*/result.json'))
        assert len(paths) == 8
        for path in paths:
            report = load(path)
            assert not report['performance']['gpuProfiling']
            app_runs.append({'run': path.parent.name, 'sourceReportSha256': sha(path),
                'width': report['width'], 'height': report['height'], 'photons': report['photonCount'],
                'frames': report['frames'], 'command': load(path.parent/'command.json')})
            for frame in report['performance']['appFrameIntervals']:
                stream.write(json.dumps({'run': path.parent.name, **frame}, separators=(',', ':'), allow_nan=False)+'\n')
    save(performance/'runs.json', {'runs': runs, 'appRuns': app_runs,
        'gpuScope': 'pipelineGpuMs 不包含 sceneUpdateGpuMs；sspmStages 已包含在 SSPM pass 中，不能重复相加。',
        'appScope': '应用间隔来自无同步 GPU 分析的无窗口运行；包含 CPU 和 GPU 调度，不等同于窗口 FPS。',
        'anomaly': '保留 dynamic-unprofiled-camera-budget 的 40.69 ms 突增，未归因；三组重复结果另列。'})


def export_provenance(source, target):
    output = target/'measurement-provenance.json'
    assert not output.exists()
    names = {'directionSequences': 'scatter-provenance.json', 'full2dSupport': 'split-perf-provenance.json',
        'separablePrototype': 'separable-perf-provenance.json', 'finalPerformance': 'final-perf-provenance.json',
        'finalQuality': 'final-quality-provenance.json', 'dynamicPerformance': 'dynamic-provenance.json'}
    save(output, {key: load(source/name) for key, name in names.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--diagnostics', type=Path, required=True)
    p.add_argument('--stage', type=Path, required=True)
    a = p.parse_args()
    d = ROOT/'docs/delivery/sspm-global-diagnostics'
    s = ROOT/'docs/delivery/sspm-realtime-stage1'
    assert not d.exists() and not s.exists(), '禁止覆盖已经发布的阶段证据。'
    assert load(a.stage/'summary.json')['passedSoFar']
    d.mkdir(); s.mkdir()
    # PDF 含 ASCII85 图像流，不能依赖 Git 的前缀自动识别二进制文件。
    (s/'.gitattributes').write_text('review.pdf binary\n', encoding='utf-8')
    copy_file(a.diagnostics/'summary.json', d/'summary.json')
    provenance(a.diagnostics, d, 'G1/G2 资源减重与分项诊断')
    for name in ['G1-memory.png', 'G2-components.png', 'G2-noise-sources.png']:
        copy_file(a.diagnostics/'final'/name, d/'images'/name)
    copy_file(a.stage/'summary.json', s/'summary.json')
    provenance(a.stage, s, 'Stage 1 实时单帧分项密度估计')
    for name in ['gates.json', 'occlusion-analytic-proof.json', 'delivery-bridge.json', 'pdf-validation.json']:
        copy_file(a.stage/name, s/name)
    for name in ['Composite-Comparison.png', 'Global-Comparison.png', 'Detail-Comparison.png']:
        copy_file(a.stage/'final'/name, s/'images'/name)
    copy_file(a.stage/'final/SSPM-Realtime-Stage1-Review.pdf', s/'review.pdf')
    save(s/'experiments.json', {name: load(a.stage/file) for name, file in {
        'directionSequences': 'scatter-statistics.json', 'full2dSupport': 'split-statistics.json'}.items()})
    export_timings(a.stage, s)
    export_provenance(a.stage, s)
    print(json.dumps({'created': [str(d), str(s)], 'bytes': sum(x.stat().st_size for folder in [d, s] for x in folder.rglob('*') if x.is_file())}))


if __name__ == '__main__':
    main()
