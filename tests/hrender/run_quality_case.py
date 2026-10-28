"""Bounded serial renderer acquisition; keep source failures and raw images."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import re
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def process_snapshot():
    command=['C:/Program Files/PowerShell/7/pwsh.exe','-NoProfile','-Command',
             'Get-Process | Select-Object ProcessName,Id,CPU,WorkingSet64 | ConvertTo-Json -Compress']
    try:
        observed=subprocess.run(command,capture_output=True,text=True,encoding='utf-8-sig',timeout=10,check=True)
        rows=json.loads(observed.stdout)
        if isinstance(rows,dict):rows=[rows]
        competing=re.compile(r'DeltaForce|delta_force|HRenderNew|Mogwai|FalcorTest|3DMark|FurMark|^pbrt$',re.I)
        return {'complete':True,'recordedUtc':datetime.now(timezone.utc).isoformat(),'processes':rows,
                'competing':[r for r in rows if competing.search(r['ProcessName'])]}
    except (subprocess.SubprocessError,OSError,ValueError) as error:
        return {'complete':False,'error':str(error),'competing':[]}


def telemetry_summary(path,elapsed,errors):
    stamps=[]
    with path.open(encoding='utf-8') as stream:
        for row in csv.reader(stream):
            if not row:continue
            try:
                assert len(row)==7
                stamps.append(datetime.strptime(row[0].strip(),'%Y/%m/%d %H:%M:%S.%f').timestamp())
                assert all(np.isfinite(float(v.strip())) for v in row[2:])
            except (ValueError,AssertionError):errors.append('invalid device telemetry row')
    gap=max(np.diff(stamps),default=0.) if stamps else None
    complete=not errors and len(stamps)>=max(1,int(elapsed/5)) and gap is not None and gap<=5
    return {'complete':bool(complete),'samples':len(stamps),'maximumGapSeconds':float(gap) if gap is not None else None,
        'errors':errors,'scope':'whole-device one-second telemetry includes startup/captures; not an isolated steady-state power measurement'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--exe', type=Path, default=ROOT / 'build/windows-vs2022/bin/Release/HRenderNew.exe')
    p.add_argument('--renderer', choices=['sspm-quality', 'sspm-v6', 'sspm-realtime'], default='sspm-quality')
    p.add_argument('--stage', type=int, default=6)
    p.add_argument('--frames', type=int, default=128)
    p.add_argument('--photons', type=int, default=200000)
    p.add_argument('--seed', type=int, default=1337)
    p.add_argument('--warmup', type=int, default=32)
    p.add_argument('--capture-frames', default='1,8,32')
    p.add_argument('--scene', type=Path)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--no-capture', action='store_true')
    p.add_argument('--windowed', action='store_true')
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--extra', nargs=argparse.REMAINDER, default=[])
    a = p.parse_args()
    out, exe = a.output.resolve(), a.exe.resolve()
    assert not out.exists(), 'Use a fresh case directory, including for retries'
    assert not any(x in a.extra for x in ['--width', '--height', '--renderer', '--frames', '--report', '--capture-dir'])
    out.mkdir(parents=True)
    command = [str(exe), '--renderer', a.renderer, '--no-nrd', '--width', '1920', '--height', '1080',
        '--camera-focal-length', '66', '--camera-target-y', '0.990944', '--camera-target-z', '0',
        '--photon-count', str(a.photons), '--seed', str(a.seed), '--frames', str(a.frames),
        '--report', str(out / 'result.json'), '--benchmark-warmup', str(a.warmup)]
    if not a.windowed:
        command.append('--headless')
    if a.renderer == 'sspm-quality':
        command += ['--quality-stage', str(a.stage)]
    elif a.renderer == 'sspm-v6':
        command += ['--v6-aux-cell-bins', '--regenerate-every-frame']
    if a.scene:
        command += ['--scene', str(a.scene.resolve())]
    if a.profile:
        command.append('--profile-gpu')
    if not a.no_capture:
        command += ['--capture-dir', str(out)]
        if a.capture_frames:
            command += ['--capture-frames', a.capture_frames]
    command += a.extra
    runtime_shaders = exe.parent / 'shaders/HRender/Shaders'
    shader_files = [p for folder in ['SSPMQuality', 'SSPMRealtime', 'SSPMAdaptiveV6', 'VBufferPMV6']
                    for p in (runtime_shaders / folder).glob('*') if p.is_file()]
    invocation = {'startedUtc': datetime.now(timezone.utc).isoformat(), 'command': command, 'cwd': str(exe.parent),
        'testHarnessSha256':sha(Path(__file__)), 'processesBefore':process_snapshot(),
        'executableSha256': sha(exe), 'runtimeShaders': [{'path': str(p), 'sha256': sha(p)} for p in shader_files],
        'scope': 'Implementation/data acquisition; physical quality judged separately against a converged reference'}
    write(out / 'invocation.json', invocation)
    start=time.perf_counter()
    timeout=False;process=None;monitor=None;monitor_errors=[];supervision_errors=[]
    with (out/'stdout.log').open('w',encoding='utf-8') as log, (out/'gpu-telemetry.csv').open('w',encoding='utf-8') as telemetry, \
         (out/'gpu-telemetry-errors.log').open('w',encoding='utf-8') as monitor_log:
        try:
            # One persistent read-only monitor. A slow NVML call cannot abort
            # acquisition or leave an unowned renderer running in the background.
            try:
                monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw,clocks.gr,temperature.gpu',
                    '--format=csv,noheader,nounits','--loop=1'],stdout=telemetry,stderr=monitor_log,
                    creationflags=subprocess.CREATE_NO_WINDOW)
            except OSError as error:monitor_errors.append(str(error))
            process=subprocess.Popen(command,cwd=exe.parent,stdout=log,stderr=subprocess.STDOUT)
            invocation['rendererPid']=process.pid
            write(out/'invocation.json',invocation)
            while process.poll() is None:
                if time.perf_counter()-start>a.timeout:
                    timeout=True;process.kill();break
                try:process.wait(timeout=.25)
                except subprocess.TimeoutExpired:pass
            code=process.wait()
        except (OSError,subprocess.SubprocessError) as error:
            supervision_errors.append(str(error));code=None
        finally:
            if process is not None and process.poll() is None:process.kill();process.wait()
            if monitor is not None:
                if monitor.poll() is not None:monitor_errors.append(f'monitor exited early: {monitor.returncode}')
                else:
                    monitor.terminate()
                    try:monitor.wait(timeout=5)
                    except subprocess.TimeoutExpired:monitor.kill();monitor.wait()
    elapsed = time.perf_counter() - start
    device_telemetry=telemetry_summary(out/'gpu-telemetry.csv',elapsed,monitor_errors)
    after=process_snapshot()
    write(out/'processes-after.json',after)
    errors,captures=supervision_errors,[]
    path = out / 'result.json'
    if code != 0: errors.append(f'process exit {code}')
    if timeout: errors.append('owned process exceeded timeout')
    if not path.is_file(): errors.append('missing final report')
    report = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    if report:
        if report.get('success') is not True: errors.append('renderer did not pass its final checks')
        if (report.get('width'), report.get('height')) != (1920, 1080): errors.append('resolution changed')
        if report.get('frames') != a.frames: errors.append('frame count mismatch')
        if report.get('vrEnabled') is not False: errors.append('VR unexpectedly enabled')
        if a.renderer == 'sspm-quality' and report.get('qualitySspm', {}).get('valid') is not True:
            errors.append('quality counters invalid')
        if a.renderer == 'sspm-realtime':
            q=report.get('realtimeSspm',{})
            if q.get('valid') is not True: errors.append('realtime counters invalid')
            for field in ['radianceHistoryRead','imageDenoisingExecuted','temporalAccumulationExecuted',
                          'accumulate','spatial','temporal','progressive','previewReuseExecuted','nrdExecuted']:
                if q.get(field) is not False: errors.append(f'realtime contract violated: {field}')
            if q.get('historySamples')!=0: errors.append('realtime history sample count is not zero')
            if q.get('photonEpoch')!=a.frames: errors.append('realtime did not generate a fresh photon batch each frame')
            if q.get('counters',{}).get('emitted')!=q.get('allocatedPhotons'):
                errors.append('primary photon normalization/count mismatch')
        if report.get('denoise') is not False:errors.append('NRD unexpectedly enabled')
        if not a.no_capture:
            for png in out.rglob('desktop-preview.png'):
                with Image.open(png) as image:
                    if image.size != (1920, 1080): errors.append(f'PNG dimensions: {png}')
                captures.append({'path': str(png), 'sha256': sha(png)})
            if not captures: errors.append('no renderer screenshot')
            for field in ['finalOutput', 'qualityRaw', 'qualityCaustic', 'qualityGlobal', 'referenceMean']:
                raw = out / (field + '.bin')
                if not raw.exists(): continue
                values = np.fromfile(raw, dtype='<f4')
                if values.size != 1920 * 1080 * 4 or not np.isfinite(values).all():
                    errors.append(f'nonfinite/incorrect float field: {field}')
            if a.renderer in ['sspm-quality','sspm-realtime']:
                rgb = lambda field: np.fromfile(out / (field + '.bin'), dtype='<f4').reshape(1080, 1920, 4)[..., :3]
                if all((out / (x + '.bin')).exists() for x in ['finalOutput','qualityCaustic','qualityGlobal']):
                    actual, expected = rgb('finalOutput'), rgb('qualityCaustic') + rgb('qualityGlobal')
                    maximum = float(np.max(np.abs(actual - expected)))
                    if maximum > 1e-6: errors.append(f'component composition mismatch {maximum}')
                if a.renderer=='sspm-realtime' and all((out/(x+'.bin')).exists() for x in ['finalOutput','qualityRaw']):
                    if not np.array_equal(rgb('finalOutput'),rgb('qualityRaw')):
                        errors.append('realtime final output differs from the unfiltered current-frame estimate')
    timings = report.get('performance', {}).get('timingFrames', [])
    accepted = [x['pipelineGpuMs'] for x in timings if x['frame'] > a.warmup]
    if a.profile and (len(timings)!=a.frames or not all(np.isfinite(x) and x>0 for x in accepted)):
        errors.append('incomplete/nonfinite GPU timing series')
    scene={x['frame']:x['sceneUpdateGpuMs'] for x in report.get('performance',{}).get('sceneUpdateTimingFrames',[])}
    scene_and_pipeline=[x['pipelineGpuMs']+scene.get(x['frame'],0) for x in timings if x['frame']>a.warmup]
    app_intervals=[x['appFrameMs'] for x in report.get('performance',{}).get('appFrameIntervals',[]) if x['completedFrame']>a.warmup]
    if 'appFrameIntervals' in report.get('performance',{}):
        if len(report['performance']['appFrameIntervals'])!=a.frames-1 or not all(np.isfinite(x) and x>0 for x in app_intervals):
            errors.append('incomplete/nonfinite application frame intervals')
    capture_ids=[int(x) for x in a.capture_frames.split(',') if x]
    recent_captures=not a.no_capture and any(x>a.frames-64 for x in capture_ids)
    audit_complete=invocation['processesBefore']['complete'] and after['complete']
    competitors=invocation['processesBefore']['competing']+after['competing']
    timing_summary = {'profiled': a.profile, 'samples': len(accepted),
        'pipelineGpuP50Ms': float(np.median(accepted)) if accepted else None,
        'pipelineGpuP95Ms': float(np.percentile(accepted, 95)) if accepted else None,
        'sceneAndPipelineGpuP50Ms':float(np.median(scene_and_pipeline)) if scene_and_pipeline else None,
        'sceneAndPipelineGpuP95Ms':float(np.percentile(scene_and_pipeline,95)) if scene_and_pipeline else None,
        'appFps': report.get('performance', {}).get('displayFps') if a.frames>=128 else None,
        'applicationWindow':'windowed' if a.windowed else 'headless',
        'appSteadyIntervalSamples':len(app_intervals),
        'appSteadyFps':float(1000/np.mean(app_intervals)) if app_intervals else None,
        'appSteadyMeanMs':float(np.mean(app_intervals)) if app_intervals else None,
        'appSteadyP50Ms':float(np.median(app_intervals)) if app_intervals else None,
        'appSteadyP95Ms':float(np.percentile(app_intervals,95)) if app_intervals else None,
        'rawStartupSensitiveTrackerFps':report.get('performance',{}).get('displayFps'),
        'eligibleForSteadyRanking':bool(not errors and a.frames>=256 and not recent_captures and device_telemetry['complete'] and audit_complete and not competitors),
        'competingProcessesObserved':competitors,
        'fpsScope': 'Observed application frame tracker; synchronized profiling adds benchmark overhead' if a.profile else 'Observed application frame tracker without synchronized profiling',
        'acquisitionWallSecondsIncludingStartupAndCapture': elapsed}
    validation = {'schemaVersion': 1, 'passed': not errors, 'processExitCode': code,
        'endedUtc': datetime.now(timezone.utc).isoformat(), 'errors': errors, 'screenshots': captures,
        'executableSha256': invocation['executableSha256'], 'command': command, 'performance': timing_summary,
        'deviceTelemetry':device_telemetry,'processAuditComplete':audit_complete,
        'physicalQualityStatus': 'pending independent reference analysis'}
    write(out / 'validation.json', validation)
    print(json.dumps({'output': str(out), 'passed': not errors, 'errors': errors, 'performance': timing_summary}, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == '__main__':
    raise SystemExit(main())
