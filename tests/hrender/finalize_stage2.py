"""按原定门槛汇总验收，失败项保持失败，不用曝光拟合掩盖差异。"""
import argparse
import json
from pathlib import Path

import numpy as np
from run_stage2 import save, sha
from summarize_stage2 import quality, performance, distribution


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def peak(profile, center, radius):
    left, right = max(0, center - radius), min(len(profile) - 1, center + radius)
    base = max(float(np.min(profile[left:center + 1])), float(np.min(profile[center:right + 1])))
    height = float(profile[center])
    half = base + .5 * (height - base)
    lo = center
    while lo > left and profile[lo] > half:
        lo -= 1
    hi = center
    while hi < right and profile[hi] > half:
        hi += 1
    if lo == center or hi == center or profile[lo] > half or profile[hi] > half:
        return None
    x0 = lo + float((half - profile[lo]) / max(profile[lo + 1] - profile[lo], 1e-30))
    x1 = hi - float((half - profile[hi]) / max(profile[hi - 1] - profile[hi], 1e-30))
    return {'height': height, 'baseline': base, 'prominence': height - base, 'width': x1 - x0}


def matching_peak(profile, index, radius):
    choices = [j for j in range(max(1, index - radius), min(len(profile) - 1, index + radius + 1))
               if profile[j] > profile[j - 1] and profile[j] >= profile[j + 1]]
    # 同一输入必须匹配回原峰；优先最近的局部峰，避免跳到邻近较高的峰。
    return min(choices, key=lambda j: (abs(j - index), -profile[j])) if choices else None


def peak_comparison(out):
    rule = load(out / 'caustic-peak-rule.json')
    cache = out / 'caustic-profiles.json'
    paths = [out / f'rolling/{name}-mean.npy' for name in ['stage1', 'stage2']]
    if all(p.is_file() for p in paths):
        a, b = [np.load(p).astype('f8') for p in paths]
        luminance = np.array([.2126, .7152, .0722])
        profiles = []
        for row in rule['profiles']:
            y, x0, x1 = row['y'], row['x0'], row['x1']
            profiles.append(dict(row, control=np.mean(a[y - 2:y + 3, x0:x1] @ luminance, axis=0).tolist(),
                                 candidate=np.mean(b[y - 2:y + 3, x0:x1] @ luminance, axis=0).tolist()))
        save(cache, {'rule': rule, 'meanFileSha256': [sha(p) for p in paths], 'profiles': profiles})
    else:
        saved = load(cache)
        assert saved['rule'] == rule
        profiles = saved['profiles']
    definitions = []
    for row in profiles:
        y, x0, x1 = row['y'], row['x0'], row['x1']
        ref = np.asarray(row['control'], dtype='f8')
        new = np.asarray(row['candidate'], dtype='f8')
        for i in range(17, len(ref) - 17):
            if not (ref[i] > ref[i - 1] and ref[i] >= ref[i + 1]):
                continue
            value = peak(ref, i, rule['valleySearchRadius'])
            if value is None or value['prominence'] < rule['prominenceFractionOfProfileMaxMin'] * float(ref.max()):
                continue
            if not rule['widthMinPixels'] <= value['width'] <= rule['widthMaxPixels']:
                continue
            definitions.append({'profile': row['name'], 'x': x0 + i, 'y': y, 'reference': value,
                                'refProfile': ref, 'newProfile': new, 'localIndex': i})
    selected = []
    for d in sorted(definitions, key=lambda d: d['reference']['prominence'], reverse=True):
        if any(d['profile'] == old['profile'] and abs(d['x'] - old['x']) < rule['minimumPeakSeparationPixels'] for old in selected):
            continue
        selected.append(d)
        if len(selected) == rule['maximumPeaks']:
            break
    result = []
    for d in selected:
        i, profile = d['localIndex'], d['newProfile']
        r = rule['candidatePeakSearchRadius']
        center = matching_peak(profile, i, r)
        value = peak(profile, center, rule['valleySearchRadius']) if center is not None else None
        row = {k: v for k, v in d.items() if k not in ['refProfile', 'newProfile', 'localIndex']}
        row['candidate'] = value
        row['positionChangePixels'] = center - i if center is not None else None
        if value:
            row['peakRelativeChange'] = value['height'] / d['reference']['height'] - 1
            row['widthRelativeChange'] = value['width'] / d['reference']['width'] - 1
        result.append(row)
    save(out / 'caustic-peaks.json', {'rule': rule, 'peaks': result,
         'matchingRevision': 'Nearest local maximum inside the original radius. Corrects nonidentity matching to a taller neighboring peak; original measurements retained separately.'})
    return result


def reference_validation(out):
    from analyze_images import read, metrics
    final = Path(load(out / 'final-quality-statistics.json')['reference']['path'])
    root = final.parent.parent
    command = load(root / 'command.json')
    seed = int(command[command.index('--seed') + 1])
    tested = load(out / 'final-quality-statistics.json')['seeds']
    assert seed not in tested
    middle = root / 'captures/frame-256/referenceMean.exr'
    validation = {
        'referenceSeed': seed, 'evaluationSeeds': tested, 'seedSetsDisjoint': True,
        'referenceSha256': sha(final), 'samples': 512,
        'scope': 'Global only; offline diagnostics; original legacy BSDF/scale; geometry-normalized radius 3. Not physically calibrated ground truth.',
        'convergence256To512': metrics(read(middle), read(final)),
        'independentSeedDifference': metrics(read(root.parent / 'reference-surface-512/captures/referenceMean.exr'), read(final))}
    save(out / 'independent-reference-validation.json', validation)
    return validation


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    gates = load(out / 'gates.json')
    detail_gates = load(out / 'detail-gates.json')
    variants = load(out / ('delivery-variants.json' if (out / 'delivery-variants.json').exists() else 'final-variants.json'))
    q = quality(out / 'final-quality-statistics.json', 'stage1')
    c = quality(out / 'final-caustic-statistics.json', 'stage1')
    perf = performance(out, 'final')
    contracts = load(out / 'contracts.json')
    app = {}
    for case in ['camera', 'water', 'light']:
        app[case] = {}
        for name in variants:
            r = load(out / f'app-{case}-{name}/result.json')['performance']
            x = [f['appFrameMs'] for f in r['appFrameIntervals'] if f['completedFrame'] > 48]
            app[case][name] = {'appFrameMs': distribution(x), 'averageFps': 1000 / float(np.mean(x))}
    light_bridge = None
    light_before = app['light']['stage2']
    app_before_cache = {case: dict(rows) for case, rows in app.items()}
    if (out / 'light-cache/bridge.json').is_file():
        light_bridge = load(out / 'light-cache/bridge.json')
        assert light_bridge['passed']
        for case, run_name in light_bridge.get('deliveryAppRuns', {'light': 'window-cached'}).items():
            r = load(out / 'light-cache' / run_name / 'result.json')['performance']
            x = [f['appFrameMs'] for f in r['appFrameIntervals'] if f['completedFrame'] > 48]
            app[case]['stage2'] = {'appFrameMs': distribution(x), 'averageFps': 1000 / float(np.mean(x)),
                                  'sourceRun': 'light-cache/' + run_name}
    dynamic = {}
    for case in ['water', 'light']:
        dynamic[case] = {}
        for name in variants:
            r = load(out / f'dynamic-{case}-{name}/result.json')['performance']
            scene = {f['frame']: f['sceneUpdateGpuMs'] for f in r['sceneUpdateTimingFrames']}
            frames = [f for f in r['timingFrames'] if f['frame'] > 48]
            dynamic[case][name] = {'sceneAndPipelineGpuMs': distribution([f['pipelineGpuMs'] + scene[f['frame']] for f in frames])}
    peaks = peak_comparison(out)
    reference = reference_validation(out)
    caustic_parity = load(out / 'caustic-mean-parity.json')
    q2 = q['regions']['stage2']
    energy = all(abs(v['meanLuminanceChange']) <= gates['energyChangeMax']
                 for result in [q, c] for k, v in result['regions']['stage2'].items() if k != 'full')
    cvariance = all(c['regions']['stage2'][k]['varianceRatio'] <= gates['causticVarianceRatioMax'] for k in q2 if k != 'full')
    peak_ok = bool(peaks) and all(v['candidate'] is not None and
        abs(v['peakRelativeChange']) <= detail_gates['causticPeakRelativeMax'] for v in peaks)
    width_ok = bool(peaks) and all(v['candidate'] is not None and
        abs(v['widthRelativeChange']) <= detail_gates['causticFwhmRelativeMax'] for v in peaks)
    details = peak_ok and width_ok
    image_cases = [v for v in contracts.values() if 'difference' in v]
    cold = all(contracts[k + 'Cold']['relativeL2'] < detail_gates['coldRelativeL2Max'] for k in ['camera', 'water', 'light'])
    seed = all(contracts[k + 'SeedBatchParity']['relativeL2'] < detail_gates['seedBatchRelativeL2Max'] for k in variants)
    coverage = all(v['difference']['newZeroPixels'] == 0 for v in image_cases)
    payload = contracts['main']['stage2']['resourcePayload'] - contracts['main']['stage1']['resourcePayload']
    storage_root = out.parent if (out.parent / 'first-candidate-rejection.json').is_file() else out
    storage = sum(p.stat().st_size for p in storage_root.rglob('*') if p.is_file()) / 2**20
    video_paths = load(out / 'final-videos.json')['directories'] if (out / 'final-videos.json').is_file() else {
        name: f'light-cache/video-{name}' if light_bridge and name == 'stage2' else f'video-{name}' for name in variants}
    videos = {name: load(out / video_paths[name] / 'validation.json') for name in variants}
    base, new = perf['stage1'], perf['stage2']
    window_app = load(out / 'acceptance-app-provenance.json')['windowApp']
    detailed = {
        'globalVariance': q2['room']['varianceRatio'] <= gates['globalVarianceRatioMax'],
        'globalNrmse': q2['room']['nrmseRatio'] <= gates['globalNrmseRatioMax'],
        'globalAndCausticEnergy': energy, 'causticVariance': cvariance,
        'causticPeak': peak_ok, 'causticFwhm': width_ok,
        'coverageRawZeroDifference': coverage, 'coldResponse': cold, 'seedBatchParity': seed,
        'pipelineP50': new['p50GpuMs'] <= base['p50GpuMs'] * gates['pipelineP50RatioMax'],
        'pipelineP95': new['p95GpuMs'] <= base['p95GpuMs'] * gates['pipelineP95RatioMax'],
        'windowAppP95': bool(window_app) and all(v['stage2']['appFrameMs']['p95'] <= gates['appP95MsMax'] for v in app.values()),
        'resourcePayload': payload / 2**20 <= gates['extraMemoryMiBMax'],
        'storage': storage <= gates['storageMiBMax'], 'videos': all(v['passed'] for v in videos.values())}
    checks = {
        'Global 方差至少下降 25%': q2['room']['varianceRatio'] <= gates['globalVarianceRatioMax'],
        'Global 误差至少下降 15%': q2['room']['nrmseRatio'] <= gates['globalNrmseRatioMax'],
        '亮度及 Caustic 噪声和细节': energy and cvariance and details,
        '覆盖及当前帧即时响应': coverage and cold and seed,
        'GPU P50 和 P95 预算': detailed['pipelineP50'] and detailed['pipelineP95'],
        '完整窗口 P95 不超过 16.667 ms': detailed['windowAppP95'],
        '资源及磁盘预算': payload / 2**20 <= gates['extraMemoryMiBMax'] and storage <= gates['storageMiBMax'],
        '八秒对照视频': all(v['passed'] for v in videos.values())}
    vr = 100 * (1 - q2['room']['varianceRatio'])
    er = 100 * (1 - q2['room']['nrmseRatio'])
    cost = 100 * (new['p50GpuMs'] / base['p50GpuMs'] - 1)
    status = '全部目标通过。' if all(checks.values()) else '仍有门槛未达到，保留为候选，默认对照不替换。'
    summary = {'variants': variants, 'gates': gates, 'detailGates': detail_gates,
               'quality': q, 'causticQuality': c, 'windowAppMeasured': bool(window_app),
               'performance': perf, 'contracts': contracts, 'app': app, 'dynamic': dynamic,
               'lightLayoutBridge': light_bridge, 'appLightBeforeLayoutCache': light_before,
               'appBeforeLayoutCache': app_before_cache,
               'versionScope': 'Static quality/GPU use measured-source.zip. Delivery adds exact CPU light-layout reuse; bridge keeps shader bytes identical and validates HDR. Delivery app timing and candidate video use the delivery source.',
               'videoDirectories': video_paths,
               'referenceValidation': reference,
               'peaks': peaks, 'causticMeanParity': caustic_parity,
               'newResourcePayloadMiB': payload / 2**20, 'storageMiB': storage, 'storageScope': str(storage_root),
               'checks': checks, 'detailedChecks': detailed,
               'coverageRawZeroPixels': {k: v['difference']['newZeroPixels'] for k, v in contracts.items() if 'difference' in v},
               'allTargetsMet': all(checks.values()),
               'conclusion': f'房间 Global 方差下降 {vr:.1f}%，单帧误差下降 {er:.1f}%，流水线 GPU P50 变化 {cost:+.1f}%。{status}',
               'implementation': '后续反弹延后终止；本帧路径低差异采样；接收面边界混合宽窄光子核。跳过必然事件的无效随机计算，RGB 保持完整浮点精度。候选关闭逐光子诊断计数，另列关闭计数的 Stage 1 公平对照。',
               'dynamicConclusion': '应用间隔包含场景更新；水面测试含连续顶点变形和完整静态 BLAS 重建。录制成本与正式计时分开。',
               'limitations': '参考继承论文 BSDF 与辐射尺度，不等于物理标定的离线路径追踪真值。既有屏幕外接收面、多层折射和共面实例支持截断仍未完全解决。',
               'experimentsSummary': ['波内合并沉积、重复材质准备复用、直接核拆分和固定采样分支未显示稳定提速，未选用。',
                                      '接收面面积归一化未显示主场景收益。低差异序列保留原发射分层以维持射线相干性。',
                                      '仅在首次漫反射后切换序列的原型质量和成本均无优势，未选用。',
                                      '首个原型的发射抖动与分层编号相关，平面出现条纹；修正后同预算单平面 HDR 与 Stage 1 完全一致。',
                                      '旧固定核参考和匹配表面归一化的参考均保留；正式主参考采用独立种子 999983。'],
               'videos': {name: {k: v[k] for k in ['passed', 'seconds', 'realRenderedFrames', 'rawFrameDiskBytes', 'videoSha256']} for name, v in videos.items()}}
    save(out / 'summary.json', summary)
    print(json.dumps({'conclusion': summary['conclusion'], 'checks': checks, 'newResourcePayloadMiB': payload / 2**20}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
