"""Run and independently audit the bounded auxiliary-power GPU experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from validate_sspm_adaptive import require, write_json
from validate_sspm_aux_precision import inspect


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_identity(runtime):
    shaders = runtime / 'shaders/HRender/Shaders/SSPMAdaptiveV6'
    files = sorted(path for path in shaders.rglob('*') if path.is_file())
    require(files, 'Missing deployed v6 shaders')
    return {'executableSha256': digest(runtime / 'HRenderNew.exe'),
            'deployedShaderHashes': {str(path.relative_to(runtime)): digest(path) for path in files}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--configuration', choices=('Release', 'Debug'), default='Release')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    runtime = root / 'build/windows-vs2022/bin' / args.configuration
    require(not args.output.exists(), 'Use a fresh output directory; old evidence is preserved')
    args.output.mkdir(parents=True)
    command = [str(runtime / 'HRenderNew.exe'), '--aux-precision-probe', '--headless', '--clear-only',
               '--frames', '1', '--width', '64', '--height', '64', '--no-nrd',
               '--report', str(args.output.resolve() / 'result.json')]
    identity = runtime_identity(runtime)
    invocation = {'command': command, **identity, 'passed': False,
                  'startedAtUnixSeconds': time.time(), 'configuration': args.configuration}
    write_json(args.output / 'invocation.json', invocation)
    env = os.environ.copy()
    env.update(FALCOR_DEVMODE='0', PYTHONIOENCODING='utf-8')
    try:
        with (args.output / 'console.log').open('wb') as log:
            result = subprocess.run(command, cwd=runtime, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=120)
        invocation['processExitCode'] = result.returncode
        require(result.returncode == 0, f'GPU probe exited {result.returncode}')
        require(runtime_identity(runtime) == identity, 'Runtime changed during probe')
        invocation['validation'] = inspect(json.loads((args.output / 'result.json').read_text(encoding='utf-8')))
        invocation['passed'] = True
    except Exception as error:
        invocation['error'] = f'{type(error).__name__}: {error}'
    invocation['completedAtUnixSeconds'] = time.time()
    write_json(args.output / 'invocation.json', invocation)
    write_json(args.output / 'validation.json', invocation)
    print(json.dumps({'output': str(args.output), 'passed': invocation['passed'],
                      'validation': invocation.get('validation'), 'error': invocation.get('error')}), flush=True)
    raise SystemExit(0 if invocation['passed'] else 1)


if __name__ == '__main__':
    main()
