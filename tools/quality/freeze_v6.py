"""Preserve the complete pre-quality v6 runtime and source without changing Git."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    runtime = root / 'build/windows-vs2022/bin/Release'
    executable = runtime / 'HRenderNew.exe'
    assert executable.is_file(), executable
    assert not output.exists(), 'Use a new output; frozen baselines must not be overwritten'
    assert digest(executable) == '0432917a9409ab12f3efd2c518e55e1e40a33b7d03a192b2050129da8b0f457d', 'Unexpected baseline runtime'
    output.mkdir(parents=True)
    status = subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain=v1', '-uall'])
    (output / 'git-status-before.txt').write_bytes(status)
    (output / 'tracked-diff.patch').write_bytes(subprocess.check_output(['git', '-C', str(root), 'diff', '--binary', 'HEAD']))
    # Symbols are not required to run the executable. All runtime data, DLLs,
    # shader modules and Python files are retained with their original paths.
    shutil.copytree(runtime, output / 'runtime', ignore=shutil.ignore_patterns('*.pdb', '__pycache__'))
    for relative in ['Source/HRender', 'data/HRender', 'docs/optimization', 'docs/review', 'tests/hrender', 'tools/run-sspm-v6.ps1']:
        src, dst = root / relative, output / 'source' / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
        else:
            shutil.copy2(src, dst)
    files = []
    for base in ['runtime', 'source']:
        for path in sorted((output / base).rglob('*')):
            if path.is_file():
                relative = path.relative_to(output).as_posix()
                original = runtime / path.relative_to(output / 'runtime') if base == 'runtime' else root / path.relative_to(output / 'source')
                sha = digest(path)
                assert original.is_file() and digest(original) == sha, relative
                files.append({'path': relative, 'bytes': path.stat().st_size, 'sha256': sha})
    manifest = {'schemaVersion': 1, 'recordedUtc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Immutable current-v6 comparison before Q0-Q6 quality work',
        'baseCommit': subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
        'executableSha256': digest(executable), 'runtime': str(output / 'runtime'),
        'constraints': {'width': 1920, 'height': 1080, 'vr': False, 'nrd': False},
        'fileCount': len(files), 'totalBytes': sum(x['bytes'] for x in files), 'files': files}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in manifest.items() if k != 'files'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
