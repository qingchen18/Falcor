"""Bounded P1/P2 runtime checks; never treats the desktop preview as photon parity."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--configuration', choices=['Debug', 'Release'], default='Release')
    parser.add_argument('--suite', choices=['all', 'foundation', 'scenes'], default='all')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    runtime = root / 'build/windows-vs2022/bin' / args.configuration
    exe = runtime / 'HRenderNew.exe'
    output = root / 'build/migration-tests' / args.configuration
    output.mkdir(parents=True, exist_ok=True)
    cases = {
        'clear': ['--clear-only', '--frames', '2'],
        'material-lifecycle': ['--self-test', '--exercise-lifecycle', '--frames', '8', '--width', '320', '--height', '200'],
    }
    if args.suite == 'scenes':
        cases = {}
    summary = {}
    for name, flags in cases.items():
        case_dir = output / name
        case_dir.mkdir(exist_ok=True)
        report = case_dir / 'result.json'
        # Remove stale success evidence before attempting a fresh run.
        report.unlink(missing_ok=True)
        with (case_dir / 'console.log').open('w', encoding='utf-8') as log:
            result = subprocess.run([str(exe), '--headless', '--report', str(report),
                                     '--capture-dir', str(case_dir), *flags],
                                    cwd=case_dir, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        assert result.returncode == 0, f'{name}: exit {result.returncode}; see console.log'
        evidence = json.loads(report.read_text(encoding='utf-8'))
        assert evidence['success'] and evidence['vrEnabled'] is False
        assert evidence['photonAlgorithmsMigrated'] is False
        assert (case_dir / 'desktop-preview.png').is_file()
        if name == 'material-lifecycle':
            assert evidence['resourceProbe']['passed']
            assert evidence['materialProbe']['passed']
            assert evidence['sceneLoads'] == 2
            assert evidence['cameraMoveExercised']
            assert evidence['lifecycleCompleted']
            assert (evidence['width'], evidence['height']) == (317, 191)
            for mode in (0, 1):
                subprocess.run([sys.executable, str(root / 'tests/hrender/validate_material_probe.py'), str(report), '--mode', str(mode)], check=True)
        summary[name] = {'passed': True, 'report': str(report)}
    manifest = json.loads((root / 'data/HRender/scene-manifest.json').read_text(encoding='utf-8'))
    for scene in manifest['scenes']:
        if args.suite == 'foundation':
            break
        case_dir = output / ('scene-' + scene['name'])
        case_dir.mkdir(exist_ok=True)
        report = case_dir / 'result.json'
        report.unlink(missing_ok=True)
        scene_path = runtime / 'data/HRender' / scene['path']
        with (case_dir / 'console.log').open('w', encoding='utf-8') as log:
            result = subprocess.run([str(exe), '--headless', '--frames', '2', '--width', '320', '--height', '200',
                                     '--scene', str(scene_path), '--report', str(report), '--capture-dir', str(case_dir)],
                                    cwd=case_dir, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        assert result.returncode == 0, f'{scene["name"]}: exit {result.returncode}; see console.log'
        evidence = json.loads(report.read_text(encoding='utf-8'))
        assert evidence['success'] and evidence['materialCount'] > 0
        summary['scene-' + scene['name']] = {'passed': True, 'report': str(report)}
    (output / f'smoke-summary-{args.suite}.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
