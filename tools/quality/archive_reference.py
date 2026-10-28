"""Archive exact offline-reference patches, build settings and acquired images."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(repository, *args):
    return subprocess.check_output(['git', '-C', str(repository), *args])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repository', type=Path, default=Path('D:/Project/pbrt-v3-sspm-reference'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists()
    a.output.mkdir(parents=True)
    repo = a.repository
    for label, directory in [('root', repo), ('openexr', repo / 'src/ext/openexr')]:
        (a.output / f'{label}.patch').write_bytes(git(directory, 'diff', '--binary'))
        (a.output / f'{label}-commit.txt').write_bytes(git(directory, 'rev-parse', 'HEAD'))
    (a.output / 'submodules.txt').write_bytes(git(repo, 'submodule', 'status', '--recursive'))
    for relative in ['build/CMakeCache.txt', 'build/Release/pbrt.exe', 'src/integrators/sppm.cpp',
                     'src/samplers/halton.cpp', 'src/ext/openexr/OpenEXR/IlmImf/ImfAttribute.cpp']:
        target = a.output / 'build-and-source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / relative, target)
    references = ['Q0-reference-seed1337', 'Q0-reference-seed2112', 'Q0-reference-seed1337-4096']
    for name in references:
        original = ROOT / 'build/sspm-quality' / name
        assert json.loads((original / 'execution.json').read_text(encoding='utf-8'))['status'] == 'completed'
        shutil.copytree(original, a.output / 'acquired' / name)
    files = [{'path': str(f.relative_to(a.output)), 'bytes': f.stat().st_size, 'sha256': digest(f)}
             for f in sorted(a.output.rglob('*')) if f.is_file()]
    manifest = {'sourceRepository': str(repo.resolve()), 'baseCommit': git(repo, 'rev-parse', 'HEAD').decode().strip(),
        'build': 'VS2022 x64 Release, C++14; /EHsc /D_HAS_AUTO_PTR_ETC=1 /D_SILENCE_TR1_NAMESPACE_DEPRECATION_WARNING; full cache archived',
        'patchContract': 'Randomized Halton camera permutations and photon Cranley-Patterson shifts; non-destructive image checkpoints; OpenEXR obsolete binary_function compatibility removal',
        'referenceStatus': 'Provisional: strict all-ROI 1 percent convergence gate not passed; retain cross-seed/budget uncertainty',
        'fileCount': len(files), 'files': files}
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'archive': str(a.output.resolve()), 'files': len(files)}))


if __name__ == '__main__':
    main()
