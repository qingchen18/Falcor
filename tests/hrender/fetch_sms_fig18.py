"""Fetch the pinned SMS Figure 18 scene and convert its PT scene for Falcor 9."""

import hashlib
from io import BytesIO
import json
import math
from urllib.parse import quote
from urllib.request import urlopen
import xml.etree.ElementTree as ET

from fetch_psms_plane import PROJECT, stage


REVISION = '1f0e40342a8760450d5aa6202ea096feaa70256a'
REPOSITORY = 'https://github.com/tizian/specular-manifold-sampling'
RAW = f'https://raw.githubusercontent.com/tizian/specular-manifold-sampling/{REVISION}/'
OUTPUT = PROJECT / 'output/SSPM-Paper-Scenes/SMS-2020-Fig18'
SCENE_PREFIX = 'results/Figure_18_DoubleRefraction/'
FILES = {
    'LICENSE': (2190, '6a13fac92689a9d831f28cdc15e3b8822c582561'),
    'slab_pt.xml': (3503, '833a5589899d18ed2c7f62e7102ebf724d3f0729'),
    'slab_sms.xml': (4828, '9aefdb850e7f3ea3ef4722447422307b55a9a073'),
    'render.py': (2933, '17e665ee4c1c205af735c05a6f2431fdafb8399c'),
    'render_references.py': (1849, '7dc8ebd5c0695a4a426bc0c0b2e961acbafe4387'),
    'meshes/floor.obj': (361, '467d86e669f43e25b77d01452624457b6616dba9'),
    'meshes/light.obj': (355, 'c04860be706c9e54dc87d9ed7dc763cbeee121ea'),
    'meshes/plane_1.obj': (12169249, '0b2070bdbc1ffbaf7e8c7f2a84c8fa06e2131c4e'),
    'meshes/plane_2.obj': (121766, 'dd2caeb9cb7f0dbe26cf587ed38a348d7a39faa8'),
    'meshes/planes_border.obj': (190521, '5c6d7862bb6d5de48d5a445ace5ed811182500e3'),
    'textures/README.md': (76, '6bcb2718724966d063435ea8a68941d5ddb43d87'),
    'textures/[2K]Wood30/Wood030_2K_Color.jpg': (5241359, '05cf283a1b5189b3655e59a7a9e699125792fe25'),
}


def falcor_scene(path):
    scene = ET.parse(path)
    root = scene.getroot()
    defaults = {node.attrib['name']: node.attrib['value'] for node in root.findall('default')}
    for node in root.findall('default'):
        root.remove(node)
    for node in root.iter():
        for attribute, value in node.attrib.items():
            if value.startswith('$'):
                node.set(attribute, defaults[value[1:]])

    root.find(".//spectrum[@type='bitmap'][@name='reflectance']").tag = 'texture'
    # Preserve the upstream renderer's default diffuse BSDF on the area light.
    light = next(shape for shape in root.findall('shape') if shape.find("emitter[@type='area']") is not None)
    bsdf = ET.SubElement(light, 'bsdf', type='diffuse')
    ET.SubElement(bsdf, 'rgb', name='reflectance', value='0.5, 0.5, 0.5')

    # The smaller axis is vertical in the pinned landscape scene, with a 24 mm sensor height.
    sensor = root.find('sensor')
    sensor.remove(sensor.find("./string[@name='fov_axis']"))
    fov = sensor.find("./float[@name='fov']")
    focal_mm = 12.0 / math.tan(math.radians(float(fov.attrib['value'])) / 2.0)
    fov.set('name', 'focal_length')
    fov.set('value', f'{focal_mm:.9f}')

    ET.indent(scene, space='    ')
    output = BytesIO()
    scene.write(output, encoding='utf-8', xml_declaration=True)
    return output.getvalue()


def main():
    manifest = {'repository': REPOSITORY, 'commit': REVISION, 'files': []}
    for name, (size, blob) in FILES.items():
        source = name if name == 'LICENSE' else SCENE_PREFIX + name
        path = OUTPUT / name
        if path.is_file():
            content = path.read_bytes()
        else:
            with urlopen(RAW + quote(source), timeout=30) as response:
                content = response.read(size + 1)
        blob_header = f'blob {len(content)}\0'.encode('ascii')
        if len(content) != size or hashlib.sha1(blob_header + content).hexdigest() != blob:
            raise ValueError(f'Asset does not match pinned Git blob: {name}')
        stage(path, content)
        manifest['files'].append({'path': name, 'source': source, 'bytes': size, 'gitBlob': blob})

    generated = {
        'slab_falcor9.xml': falcor_scene(OUTPUT / 'slab_pt.xml'),
        'upstream-manifest.json': (json.dumps(manifest, indent=2) + '\n').encode('utf-8'),
    }
    for name, content in generated.items():
        path = OUTPUT / name
        if path.is_file() and path.read_bytes().replace(b'\r\n', b'\n') == content:
            continue
        stage(path, content)
    print(OUTPUT / 'slab_falcor9.xml')


if __name__ == '__main__':
    main()
