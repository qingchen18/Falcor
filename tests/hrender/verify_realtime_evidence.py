"""从入库逐帧数据重算性能分位数，并验证阶段材料完整性；无需 GPU。"""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT/'docs/delivery/sspm-realtime-stage1'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path, method):
    data = path.read_bytes()
    if method == 'utf8-lf':
        data = data.decode('utf-8').replace('\r\n', '\n').encode('utf-8')
    else:
        assert method == 'binary'
    return hashlib.sha256(data).hexdigest()


def percentile(values, p):
    # 与原统计使用的线性插值分位数一致，避免引入 NumPy 依赖。
    values = sorted(values)
    x = (len(values)-1)*p
    i = math.floor(x); j = math.ceil(x)
    return values[i]+(values[j]-values[i])*(x-i)


def verify_manifest(folder):
    manifest = load(folder/'data-manifest.json')
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p.name != 'data-manifest.json'}
    assert actual == {row['path'] for row in manifest['files']}, folder
    for row in manifest['files']:
        assert digest(folder/row['path'], row['method']) == row['sha256'], row['path']


def main():
    verify_manifest(ROOT/'docs/delivery/sspm-global-diagnostics')
    verify_manifest(STAGE)
    summary = load(STAGE/'summary.json')
    runs = {}
    for line in (STAGE/'performance/final-gpu-frames.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['frame'] > 48:
            runs.setdefault(row['run'], []).append(row['pipelineGpuMs'])
    assert len(runs) == 9 and all(len(v) == 144 for v in runs.values())
    values = {}
    for variant in ['balanced', 'budget', 'quality']:
        groups = [runs[f'final-perf-r{n}-{variant}'] for n in range(3)]
        values[variant] = {'p50GpuMs': median(median(x) for x in groups),
            'p95GpuMs': median(percentile(x, .95) for x in groups)}
        for name, value in values[variant].items():
            assert math.isclose(value, summary['performance'][variant][name], rel_tol=1e-12, abs_tol=1e-12)
    assert len(summary['quality']['seeds']) == 8
    assert len(summary['quality']['samples']) == 24
    assert summary['contracts']['occlusionAnalyticProof']['unexplainedNewZeroPixels'] == 0
    assert summary['performanceAnomaly']['run'] == 'dynamic-unprofiled-camera-budget'
    app = {}
    for line in (STAGE/'performance/app-intervals.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['completedFrame'] > 48:
            app.setdefault(row['run'], []).append(row['appFrameMs'])
    assert len(app) == 8
    for run, intervals in app.items():
        expected = summary['sustainedAppPerformance'][run]['appFrameMs']
        assert math.isclose(median(intervals), expected['p50'], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(percentile(intervals, .95), expected['p95'], rel_tol=1e-12, abs_tol=1e-12)
    publication = load(STAGE/'publication-verification.json')
    for check in publication['imageAndReportChecks'].values():
        assert check['imageParity']['relativeL2'] < 2e-6
    print(json.dumps({'verified': True, 'performanceRecalculated': values,
        'scope': '验证材料哈希及逐帧性能统计；方差重算仍需重新采集原始 HDR。'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
