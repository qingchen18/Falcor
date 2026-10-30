"""整理 Stage 2 的最终对照与逐帧数据，不复制原始帧或构建产物。"""
import argparse
import json
from pathlib import Path

from curate_realtime_evidence import ROOT, load, save, sha, copy_file


def timings(source, target):
    output = target / 'performance'
    output.mkdir()
    runs = []
    for suite, paths, expected in [
        ('final', sorted(source.glob('final-r*-*/result.json')), 9),
        ('dynamic', sorted(source.glob('dynamic-*/result.json')), 4),
        ('app', sorted(source.glob('app-*/result.json')), 6)]:
        assert len(paths) == expected
        with (output / (suite + '-frames.jsonl')).open('w', encoding='utf-8') as stream:
            for path in paths:
                original = path
                if suite == 'app' and path.parent.name.endswith('-stage2') and (source / 'light-cache/bridge.json').is_file():
                    case = path.parent.name.split('-')[1]
                    bridge = load(source / 'light-cache/bridge.json')
                    run_name = bridge.get('deliveryAppRuns', {'light': 'window-cached'}).get(case)
                    if run_name:
                        path = source / 'light-cache' / run_name / 'result.json'
                report = load(path)
                data = report['performance']
                assert report['success'] and not report['denoise'] and not report['vrEnabled']
                assert not report['photonNoiseReduction']['radianceHistory']
                run = original.parent.name
                runs.append({'suite': suite, 'run': run, 'sourceReportSha256': sha(path),
                             'command': load(path.parent / 'command.json'),
                             'adapter': report['adapter'], 'photons': report['photonCount']})
                if suite == 'app':
                    assert not data['gpuProfiling'] and '--headless' not in runs[-1]['command']
                    for frame in data['appFrameIntervals']:
                        stream.write(json.dumps(dict(run=run, **frame), separators=(',', ':')) + '\n')
                else:
                    scene = {r['frame']: r['sceneUpdateGpuMs'] for r in data['sceneUpdateTimingFrames']}
                    stages = {r['frame']: r for r in data['sspmStages']}
                    for frame in data['timingFrames']:
                        row = dict(run=run, **frame, sceneUpdateGpuMs=scene[frame['frame']],
                                   sspmStages=stages[frame['frame']])
                        stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
    save(output / 'runs.json', {'runs': runs,
         'gpuScope': '渲染流水线不含场景更新；子项已包含在总时间中。保留预热帧。',
         'appScope': '实际窗口、无同步 GPU 分析或录制的完整应用间隔；每组 384 帧。'})
    if (source / 'light-cache/bridge.json').is_file():
        with (output / 'light-cache-frames.jsonl').open('w', encoding='utf-8') as stream:
            for name in ['uncached', 'cached']:
                report = load(source / f'light-cache/window-{name}/result.json')
                for row in report['performance']['appFrameIntervals']:
                    stream.write(json.dumps(dict(run=name, **row), separators=(',', ':')) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    a = p.parse_args()
    source = a.source.resolve()
    target = ROOT / 'docs/delivery/sspm-realtime-stage2'
    assert not target.exists(), '不覆盖已保存的阶段资料。'
    assert load(source / 'pdf-validation.json')['passed']
    assert load(source / 'acceptance-app-provenance.json')['windowApp']
    target.mkdir()
    (target / '.gitattributes').write_text('review.pdf binary\n', encoding='utf-8')
    names = ['summary.json', 'gates.json', 'detail-gates.json', 'final-variants.json',
             'final-quality-statistics.json', 'final-caustic-statistics.json', 'contracts.json',
             'caustic-peaks.json', 'caustic-profiles.json', 'caustic-peak-rule.json',
             'caustic-peaks-before-matching-fix.json', 'peak-matching-validation.json',
             'optimized-image-parity.json', 'geometry-packing-validation.json',
             'sobol-lookup2-validation.json', 'sobol-source.json', 'independent-reference-validation.json',
             'emission-correction.json', 'prior-experiment-scope.json', 'source-verification.json',
             'mean-retention.json', 'final-videos.json', 'final-retention.json', 'media-retention.json', 'pdf-validation.json']
    for name in names:
        copy_file(source / name, target / name)
    save(target / 'provenance.json', {**load(source / 'final-source.json'),
                                    'baseCommit': load(source / 'before.json')['head']})
    previous = source.parent if (source.parent / 'first-candidate-rejection.json').is_file() else source
    save(target / 'experiments.json', {name: load(previous / name) for name in [
         'screen-quality-statistics.json', 'boundary-quality-statistics.json',
         'hybrid-quality-statistics.json']})
    if previous != source:
        copy_file(previous / 'first-candidate-rejection.json', target / 'first-candidate-rejection.json')
        for name in ['contract-plane-stage1.png', 'contract-plane-stage2.png', 'contract-plane-new-zero-mask.png']:
            copy_file(previous / 'final' / name, target / 'images' / ('rejected-' + name))
    for name in ['Composite-Comparison.png', 'Global-Comparison.png', 'Caustic-Comparison.png',
                 'Detail-Comparison.png', 'Emission-Correction.png',
                 'A-Global-RR-screening.png', 'B-Boundary-support-screening.png']:
        copy_file(source / 'final' / name, target / 'images' / name)
    copy_file(source / 'final/SSPM-Realtime-Stage2-Review.pdf', target / 'review.pdf')
    if (source / 'light-cache/bridge.json').is_file():
        copy_file(source / 'light-cache/bridge.json', target / 'delivery-bridge.json')
        copy_file(source / 'delivery-source.json', target / 'delivery-source.json')
    timings(source, target)
    print(target)


if __name__ == '__main__':
    main()
