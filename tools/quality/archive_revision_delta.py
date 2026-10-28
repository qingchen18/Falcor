"""Preserve a small runnable overlay on an existing complete candidate."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists() and (a.base / 'manifest.json').exists()
    a.output.mkdir(parents=True)
    files = []
    for original, relative in [(ROOT / 'build/windows-vs2022/bin/Release/HRenderNew.exe', 'runtime/HRenderNew.exe'),
        *[(ROOT / name, 'source/' + name) for name in ['Source/HRender/App/HRenderApp.cpp', 'Source/HRender/App/HRenderApp.h',
            'Source/HRender/Passes/QualitySSPM.cpp', 'Source/HRender/Passes/QualitySSPM.h']]]:
        target = a.output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
        with target.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        files.append({'path': relative, 'bytes': target.stat().st_size, 'sha256': digest})
    (a.output / 'manifest.json').write_text(json.dumps({'base': str(a.base.resolve()),
        'contract': 'Overlay these explicit runtime/source files on the complete base; preserve failed acquisition reproducibility.',
        'files': files}, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(a.output.resolve()), 'files': len(files)}))


if __name__ == '__main__':
    main()
