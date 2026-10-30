"""保留 C2 最终图片、逐帧计时与复现数据；原始 HDR 不复制进 Git。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from run_surface_flux_c1 import ROOT, RUNTIME, save, sha, storage


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def curate(out, video_directory):
    assert out.is_relative_to(Path('E:/HRenderResults').resolve())
    summary = load(out / 'summary.json')
    assert all(value for name, value in summary['checks'].items() if name != 'gpuP50ExtraAtMost0p5Ms')
    assert summary['checks']['gpuP50ExtraAtMost0p5Ms'] is False and summary['defaultReplaced'] is False
    phases = ['candidate-r6', 'performance', 'analytic-direct', 'contracts-r6', 'window', 'views']
    identities = [load(out / (phase + '-source.json')) for phase in phases]
    current = {p.relative_to(ROOT).as_posix(): sha(p) for p in (ROOT / 'Source/HRender').rglob('*') if p.is_file()}
    executable = sha(RUNTIME / 'HRenderNew.exe')
    for phase, record in zip(phases, identities):
        assert record['rendererSources'] == current and record['executableSha256'] == executable, phase
    video_root = (out / video_directory).resolve()
    assert video_root.parent == out
    video = load(video_root / 'validation.json')
    assert video['passed'] and video['encodedFrames'] == 240 and abs(video['seconds'] - 8) < .05
    assert video['sourceHashes'] == current and video['executableSha256'] == executable
    assert sha(video_root / 'dolly-8s.mp4') == video['videoSha256']
    old = load(ROOT / 'docs/delivery/sspm-surface-flux-c1/source-after.json')['rendererSources']
    changed = sorted(name for name in old if current[name] != old[name])
    expected = sorted(['Source/HRender/App/HRenderApp.cpp', 'Source/HRender/App/HRenderApp.h',
        'Source/HRender/Passes/SSPM.cpp', 'Source/HRender/Passes/SSPM.h',
        *['Source/HRender/Shaders/SSPM/' + name for name in ['Generate.rt.slang', 'PostProcess.cs.slang', 'SplitSplat.cs.slang']]])
    assert changed == expected
    deployed = []
    for path in (ROOT / 'Source/HRender/Shaders').rglob('*'):
        if path.suffix not in ['.slang', '.slangh']:
            continue
        target = RUNTIME / 'shaders/HRender' / path.relative_to(ROOT / 'Source/HRender')
        assert target.is_file() and sha(target) == sha(path), target
        deployed.append(target.relative_to(RUNTIME).as_posix())
    identity = {'baseCommit': summary['baseCommit'], 'rendererSources': current, 'executableSha256': executable,
        'changedExistingFiles': changed, 'newRendererFiles': sorted(set(current) - set(old)),
        'preservedExistingFiles': len(old) - len(changed), 'deployedShaders': deployed,
        'verifiedPhases': phases + [video_directory], 'videoDirectory': video_directory,
        'scope': 'All final algorithm measurements use these exact renderer source and executable hashes. No default replacement.'}
    save(out / 'source-after.json', identity)
    with zipfile.ZipFile(out / 'source-after.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in current:
            archive.write(ROOT / name, name)
    shutil.copy2(RUNTIME / 'HRenderNew.exe', out / 'HRenderNew-C2.exe')
    # 日志先无损归档并逐文件校验，再只删除本阶段的原始日志。
    logs = [p for p in out.rglob('*.log') if p.is_file()]
    retained = []
    with zipfile.ZipFile(out / 'console-logs.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in logs:
            assert path.resolve().is_relative_to(out)
            archive.write(path, path.relative_to(out).as_posix())
    with zipfile.ZipFile(out / 'console-logs.zip') as archive:
        for path in logs:
            name = path.relative_to(out).as_posix(); digest = sha(path)
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
            retained.append({'path': name, 'bytes': path.stat().st_size, 'sha256': digest, 'archive': 'console-logs.zip'})
            path.unlink()
    save(out / 'log-retention.json', retained)
    destination = ROOT / 'docs/delivery/sspm-surface-boundary-c2'
    assert not destination.exists(), destination
    destination.mkdir(parents=True)
    (destination / 'images').mkdir(); (destination / 'performance').mkdir()
    for name in ['summary.json', 'analytic-quality.json', 'analytic-reference.json', 'contracts.json', 'views.json',
                 'performance.json', 'window.json', 'source-after.json', 'density-fast-parity.json',
                 'launcher-test.json', 'retention-events.jsonl', 'log-retention.json', 'video-variant.json']:
        shutil.copy2(out / name, destination / name)
    shutil.copy2(video_root / 'validation.json', destination / 'dolly-validation.json')
    for path in (out / 'final').glob('*'):
        if path.is_file():
            shutil.copy2(path, destination / 'images' / path.name)
    runs = []
    with (destination / 'performance/gpu-frames.jsonl').open('w', encoding='utf-8') as stream:
        for directory in sorted(out.glob('perf-r*-c*')):
            report = load(directory / 'result.json')
            assert report['success'] and report['photonCount'] == 2600000 and not report['denoise']
            stages = {row['frame']: row for row in report['performance']['sspmStages']}
            runs.append({'run': directory.name, 'command': load(directory / 'command.json'),
                         'sourceReportSha256': sha(directory / 'result.json')})
            for frame in report['performance']['timingFrames']:
                stream.write(json.dumps({'run': directory.name, **frame, 'sspmStages': stages.get(frame['frame'])}, separators=(',', ':')) + '\n')
    with (destination / 'performance/window-frames.jsonl').open('w', encoding='utf-8') as stream:
        for variant in ['c1', 'c2']:
            directory = out / ('window-r0-' + variant); report = load(directory / 'result.json')
            runs.append({'run': directory.name, 'command': load(directory / 'command.json'),
                         'sourceReportSha256': sha(directory / 'result.json')})
            for frame in report['performance']['appFrameIntervals']:
                stream.write(json.dumps({'variant': variant, **frame}, separators=(',', ':')) + '\n')
    save(destination / 'performance/runs.json', runs)
    (destination / 'README.md').write_text(
        '# SSPM C2 表面边界验收资料\n\n'
        '固定 1920×1080、260 万光子、论文 BSDF，无 VR、NRD、图像降噪或光照历史。\n\n'
        '八独立单帧边界误差下降约 66.94%；主视角、近远位置无新增全黑像素。'
        '新增 GPU P50 为 0.639488 ms，略超 0.5 ms 目标，故保持独立候选、不替换默认。'
        '近视角仍有 11 个已有的屏外投影终点；原始状态计数保留在 views.json。\n\n'
        'contracts.json 保留细分平面逐像素 0.2% 门槛未通过的记录，另存独立解析亮度的网格边缘诊断。'
        'performance/ 保存全部 GPU 与窗口逐帧数据。source-after.json 固定程序及源码身份。'
        'HDR、源码/程序快照、8 秒视频及无损日志在 '
        '`E:/HRenderResults/SSPM-SurfaceBoundary-C2-20261030`，不复制进 Git。\n\n'
        '运行 `python tests/hrender/verify_surface_boundary_c2.py --delivery docs/delivery/sspm-surface-boundary-c2` '
        '可无 GPU 复核数据哈希、独立种子统计和原始逐帧分位数。它不替代全部 HDR 重新采集。\n', encoding='utf-8')
    records = []
    for path in sorted(destination.rglob('*')):
        if not path.is_file():
            continue
        binary = path.suffix == '.png'
        content = path.read_bytes() if binary else path.read_text(encoding='utf-8').replace('\r\n', '\n').encode('utf-8')
        records.append({'path': path.relative_to(destination).as_posix(), 'method': 'binary' if binary else 'utf8-lf',
                        'sha256': hashlib.sha256(content).hexdigest(), 'bytes': path.stat().st_size})
    save(destination / 'data-manifest.json', {'files': records})
    print('Curated', destination, '| archive MiB', storage(out) / 2**20, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--video-directory', default='dolly-c2-nvenc')
    args = parser.parse_args(); curate(args.output.resolve(), args.video_directory)
