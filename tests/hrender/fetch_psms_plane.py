"""Stage the public PSMS ReflectivePlane assets for Falcor 9 on the project drive."""

import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


REVISION = 'b2c0d425034e6b6c45e083285d6374dda9d54e84'
UPSTREAM = f'https://raw.githubusercontent.com/Utah-Graphics-Lab/PSMS-ReSTIR/{REVISION}/'
PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / 'output/SSPM-Paper-Scenes/PSMS-2025-Plane'
SCENE = 'scenes/ReflectivePlane/'
FILES = {
    'LICENSE.md': ('LICENSE.md', 1950),
    'original/plane.pyscene': (SCENE + 'plane.pyscene', 2043),
    'original/textures-README.md': (SCENE + 'textures/README.md', 351),
    'models/floor.obj': (SCENE + 'models/floor.obj', 311),
    'models/light.obj': (SCENE + 'models/light.obj', 319),
    'models/plane.obj': (SCENE + 'models/plane.obj', 309),
    'textures/normalmap_gaussian.exr': (SCENE + 'textures/normalmap_gaussian.exr', 2938082),
    'textures/[2K]Tiles71/Tiles71_col.jpg': (SCENE + 'textures/[2K]Tiles71/Tiles71_col.jpg', 8555078),
}


def stage(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Existing asset differs from the pinned content: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as file:
        file.write(content)


def main():
    manifest = {'project': 'https://graphics.cs.utah.edu/research/projects/psms-restir/', 'revision': REVISION, 'files': {}}
    for name, (source, size) in FILES.items():
        url = UPSTREAM + quote(source)
        with urlopen(url, timeout=30) as stream:
            content = stream.read(size + 1)
        if len(content) != size:
            raise ValueError(f'Unexpected length for {url}')
        stage(OUTPUT / name, content)
        manifest['files'][name] = {'url': url, 'sha256': hashlib.sha256(content).hexdigest(), 'bytes': size}
    port = Path(__file__).with_name('psms_plane_falcor9.pyscene').read_bytes()
    stage(OUTPUT / 'plane_falcor9.pyscene', port)
    manifest['portSha256'] = hashlib.sha256(port).hexdigest()
    stage(OUTPUT / 'source.json', (json.dumps(manifest, indent=2) + '\n').encode('utf-8'))
    print(OUTPUT / 'plane_falcor9.pyscene')


if __name__ == '__main__':
    main()
