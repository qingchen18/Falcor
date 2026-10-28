"""Run an independent PBRT reference, recording identity and CPU wall time."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', required=True, type=Path)
    p.add_argument('--seed', type=int, default=1337)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--exe', type=Path, default=Path('D:/Project/pbrt-v3-sspm-reference/build/Release/pbrt.exe'))
    args = p.parse_args()
    scene, exe = args.scene.resolve(), args.exe.resolve()
    output = scene.parent
    manifest = json.loads(scene.with_suffix('.json').read_text(encoding='utf-8'))
    assert not Path(manifest['outputExr']).exists(), 'Preserve previous reference output; choose a new case'
    report = output / 'execution.json'
    assert not report.exists(), 'Preserve previous execution evidence'
    environment = os.environ.copy()
    environment.update(PBRT_REFERENCE_SEED=str(args.seed), PBRT_REFERENCE_CHECKPOINTS='1')
    command = [str(exe), '--nthreads', str(args.threads), '--outfile', manifest['outputExr'], str(scene)]
    data = {'status': 'running', 'startedUtc': datetime.now(timezone.utc).isoformat(), 'command': command,
        'executableSha256': sha(exe), 'sceneSha256': sha(scene), 'seed': args.seed,
        'seedContract': 'Independent randomized Halton camera permutations and photon Cranley-Patterson shifts',
        'performanceScope': 'Independent CPU reference wall time; not a GPU or equal-hardware renderer speed comparison'}
    report.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    start = time.perf_counter()
    with (output / 'pbrt.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(command, cwd=scene.parent, env=environment, stdout=log, stderr=subprocess.STDOUT)
    data.update(status='completed' if result.returncode == 0 else 'failed', processExitCode=result.returncode,
        elapsedWallSeconds=time.perf_counter() - start, endedUtc=datetime.now(timezone.utc).isoformat())
    images = []
    for path in sorted(output.glob('*.exr')):
        images.append({'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)})
    data['images'] = images
    data['passedExecution'] = result.returncode == 0 and bool(images)
    data['referenceConverged'] = False  # Independent image analysis must set a separate verdict.
    report.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: data[k] for k in ['status', 'processExitCode', 'elapsedWallSeconds', 'passedExecution']}))
    return 0 if data['passedExecution'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
