"""Bounded, serial BSDF ablations with immutable per-run evidence directories."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / 'build/windows-vs2022/bin/Release'
ARCHIVE_ROOT = ROOT / 'output/CodexArchive'
DEFAULT_OUT = ARCHIVE_ROOT / 'SSPM-BSDF-Restart-20261025'
MODES = {
    'original': ['--renderer', 'sspm-realtime', '--realtime-mode', '0', '--realtime-camera-policy', '0'],
    'legacy-single': ['--renderer', 'sspm-realtime', '--realtime-mode', '0', '--realtime-camera-policy', '1'],
    'native-single': ['--renderer', 'sspm-realtime', '--realtime-mode', '0', '--realtime-camera-policy', '2'],
    'transmission-single': ['--renderer', 'sspm-realtime', '--realtime-mode', '0', '--realtime-camera-policy', '3'],
    'thesis-port': ['--renderer', 'sspm', '--sampling-mode', '1'],
    'v6-legacy': ['--renderer', 'sspm-v6', '--legacy-camera-sampling', '--v6-aux-cell-bins'],
}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def run(out, name, mode, seed=1337, photons=200000, frames=1, profile=False,
        capture=True, moving=False, scene='Calibration', extras=(), camera_y='.990944'):
    case = out / name
    case.mkdir(parents=True, exist_ok=False)
    scene_file = ROOT / 'data/HRender/scenes/water-caustic' / (
        'waterCausticPhysical.pyscene' if scene == 'Calibration' else 'waterCaustic.pyscene')
    if isinstance(scene, Path):
        scene_file = scene
    warmup = 32 if frames > 32 else 0
    cmd = [str(RUNTIME / 'HRenderNew.exe'), *MODES[mode], '--no-nrd', '--headless',
           '--width', '1920', '--height', '1080', '--scene', str(scene_file),
           '--camera-focal-length', '66', '--camera-target-y', str(camera_y), '--camera-target-z', '0',
           '--photon-count', str(photons), '--seed', str(seed), '--frames', str(frames),
           '--benchmark-warmup', str(warmup), '--regenerate-every-frame',
           '--quality-radius-c', '.015', '--quality-radius-g', '.05', '--report', str(case / 'result.json')]
    if profile:
        cmd += ['--profile-gpu']
    if moving:
        cmd += ['--camera-step-z', '.001']
    if capture:
        channels = ('finalOutput,qualityRaw,qualityCaustic,qualityGlobal,qualityDiagnostic'
                    if mode in ('original', 'legacy-single', 'native-single', 'transmission-single') else
                    'finalOutput,gPosW,gThp,gPhotonImage')
        if mode == 'v6-legacy':
            channels = 'finalOutput,gPosW,gThp'
        cmd += ['--capture-dir', str(case), '--capture-channels', channels]
    cmd += list(extras)
    write(case / 'invocation.json', {
        'command': cmd, 'mode': mode, 'scene': str(scene_file),
        'sceneSha256': hashlib.sha256(scene_file.read_bytes()).hexdigest(),
        'executableSha256': hashlib.sha256((RUNTIME / 'HRenderNew.exe').read_bytes()).hexdigest(),
        'captureExcludedFromPerformance': not capture, 'profiled': profile,
    })
    telemetry_command = ['nvidia-smi', '--query-gpu=timestamp,name,driver_version,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu', '--format=csv']
    if not capture:
        with (case / 'gpu-before.csv').open('w', encoding='utf-8') as f:
            subprocess.run(telemetry_command, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=15)
    started = time.perf_counter()
    with (case / 'run.log').open('w', encoding='utf-8') as log:
        p = subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    record = {'name': name, 'exitCode': p.returncode, 'wallSeconds': time.perf_counter() - started}
    if not capture:
        with (case / 'gpu-after.csv').open('w', encoding='utf-8') as f:
            subprocess.run(telemetry_command, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=15)
    if p.returncode != 0:
        write(case / 'validation.json', {**record, 'passed': False})
        raise RuntimeError(f'{name}: process failed; see {case / "run.log"}')
    report = json.loads((case / 'result.json').read_text(encoding='utf-8'))
    assert report['success'] and (report['width'], report['height']) == (1920, 1080)
    assert not report['denoise'] and not report['vrEnabled'] and report['frames'] == frames
    q = report.get('realtimeSspm')
    if q:
        assert q['valid'] and q['cameraPolicy'] == {'original': 0, 'legacy-single': 1, 'native-single': 2, 'transmission-single': 3}[mode]
        assert not any(q[k] for k in ['radianceHistoryRead', 'imageDenoisingExecuted', 'temporalAccumulationExecuted'])
        assert q['photonEpoch'] == frames and q['cumulativeEmitted'] == photons * frames
        assert q['counters']['probeRaySegments'] == 0
        assert q['counters']['nonfinite'] == 0 and q['counters']['queryOverflow'] == 0
    if mode == 'thesis-port':
        assert report['samplingMode'] == 1 and report['sspm']['generatedFrames'] == frames
    if mode == 'v6-legacy':
        assert report['cameraSampling']['mode'] == 1 and report['cameraSampling']['photonSamplingMode'] == 0
        assert report['adaptiveSettings']['regenerateEveryFrame'] and report['adaptiveSspm']['generatedFrames'] == frames
    write(case / 'validation.json', {**record, 'passed': True})
    print(json.dumps(record), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--phase', choices=['smoke', 'quality', 'profile', 'moving', 'historical', 'historical-profile', 'budget', 'contracts'], required=True)
    a = p.parse_args()
    if a.phase == 'smoke':
        for mode in ['original', 'legacy-single', 'native-single']:
            run(a.out, f'smoke/{mode}', mode, photons=2000)
    elif a.phase == 'quality':
        for seed in [1337, 2112, 4099]:
            for mode in ['original', 'legacy-single', 'native-single', 'transmission-single']:
                run(a.out, f'quality/{mode}-s{seed}', mode, seed=seed)
    elif a.phase == 'profile':
        order = ['original', 'legacy-single', 'native-single', 'transmission-single']
        for repeat in range(3):
            for mode in order[repeat:] + order[:repeat]:
                run(a.out, f'profile/r{repeat}-{mode}', mode, frames=256, profile=True, capture=False)
    elif a.phase == 'moving':
        for mode in ['original', 'legacy-single', 'native-single', 'transmission-single']:
            run(a.out, f'moving/{mode}', mode, frames=256, capture=False, moving=True)
    elif a.phase == 'historical':
        for mode in ['thesis-port', 'v6-legacy', 'original', 'legacy-single', 'transmission-single']:
            for photons in ([200000, 3000000] if mode in ['thesis-port', 'v6-legacy'] else [200000]):
                run(a.out, f'historical/{mode}-{photons}', mode, photons=photons, scene='Historical')
    elif a.phase == 'budget':
        for photons in [100000, 400000]:
            run(a.out, f'budget/transmission-single-{photons}', 'transmission-single', photons=photons)
            run(a.out, f'budget/profile-transmission-single-{photons}', 'transmission-single', photons=photons,
                frames=128, profile=True, capture=False)
    elif a.phase == 'contracts':
        for mode in ['original', 'legacy-single', 'native-single', 'transmission-single']:
            run(a.out, f'contracts/lambert-{mode}', mode, photons=20000,
                scene=ROOT / 'tests/hrender/fixtures/QualityLambertPlane.pyscene', camera_y='0')
        run(a.out, 'contracts/slab-transmission', 'transmission-single', photons=20000,
            scene=ROOT / 'tests/hrender/fixtures/QualityGlassCamera.pyscene', extras=['--quality-no-jitter'])
        run(a.out, 'contracts/tir-transmission', 'transmission-single', photons=20000,
            scene=ROOT / 'tests/hrender/fixtures/QualityCameraTIR.pyscene', extras=['--quality-no-jitter'])
    elif a.phase == 'historical-profile':
        cases = [('thesis-port', 200000), ('thesis-port', 3000000), ('v6-legacy', 3000000), ('transmission-single', 200000)]
        for repeat in range(3):
            for mode, photons in cases[repeat:] + cases[:repeat]:
                run(a.out, f'historical-profile/r{repeat}-{mode}-{photons}', mode, photons=photons,
                    frames=128, profile=True, capture=False, moving=True, scene='Historical')


if __name__ == '__main__':
    main()
