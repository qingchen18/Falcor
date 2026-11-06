"""Export the explicit Lambert/ideal-glass water scene for independent PBRT-v3."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--camera-report', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--iterations', type=int, default=128)
    p.add_argument('--photons', type=int, default=2000000)
    p.add_argument('--radius', type=float, default=.0125)
    p.add_argument('--checkpoint-interval', type=int, default=64)
    p.add_argument('--max-depth', type=int, default=10)
    p.add_argument('--integrator', choices=['sppm', 'path', 'bdpt'], default='sppm')
    args = p.parse_args()
    assert args.max_depth > 0 and args.iterations > 0 and args.photons > 0 and args.radius > 0
    args.output = args.output.resolve()
    root = Path(__file__).resolve().parents[2]
    original = root / 'data/HRender/scenes/water-caustic/scene-v4.pbrt'
    report = json.loads(args.camera_report.read_text(encoding='utf-8-sig'))
    assert report['width'] == 1920 and report['height'] == 1080
    camera = report['camera']
    matrix = camera['viewProjectionIndexedRows']
    scale_y = math.sqrt(sum(float(v) ** 2 for v in matrix[1][:3]))
    fov = math.degrees(2 * math.atan(1 / scale_y))
    body = original.read_text(encoding='utf-8').split('WorldBegin', 1)[1]
    for old, new, count in [
        ('"diffuse"', '"matte"', 7), ('"dielectric"', '"glass"', 1),
        ('"rgb reflectance"', '"rgb Kd"', 7), ('"float eta"', '"float index"', 1),
    ]:
        assert body.count(old) == count, (old, body.count(old))
        body = body.replace(old, new)
    gpu_materials = {m['name']: m for m in report.get('runtimeMaterials', [])}
    if gpu_materials:
        for name in ['LeftWall', 'RightWall', 'Floor', 'Ceiling', 'BackWall', 'ShortBox', 'TallBox']:
            material = gpu_materials.get(name) or gpu_materials.get('Floor')
            assert material is not None and 'baseColor' in material
            rgb = ' '.join(format(float(v), '.12g') for v in material['baseColor'][:3])
            pattern = re.compile(r'(MakeNamedMaterial "' + re.escape(name) + r'"\s+"string type"\s*\[\s*"matte"\s*\]\s+"rgb Kd"\s*\[)[^\]]+(\])')
            body, changed = pattern.subn(lambda m: m.group(1) + ' ' + rgb + ' ' + m.group(2), body)
            assert changed == 1, (name, changed)
        water = gpu_materials.get('WaterPhysical') or gpu_materials.get('Water')
        assert water is not None
        ior = format(float(water['ior']), '.12g')
        body, changed = re.subn(r'("float index"\s*\[)[^\]]+(\])', lambda m: m.group(1) + ' ' + ior + ' ' + m.group(2), body)
        assert changed == 1
    body = body.replace('"point3 P"', '"point P"').replace('"point2 uv"', '"float uv"')
    assert body.count('"bool remaproughness" [ false ]') == 1
    body = body.replace('"bool remaproughness" [ false ]', '"bool remaproughness" [ "false" ]')
    if 'WorldEnd' not in body:
        body += '\nWorldEnd\n'
    meshes = []
    def mesh(match):
        path = (original.parent / match.group(2)).resolve()
        assert path.is_file() and path.suffix.lower() == '.ply'
        meshes.append({'path': str(path), 'sha256': sha(path)})
        return match.group(1) + path.as_posix() + match.group(3)
    body = re.sub(r'("string filename"\s*\[\s*")([^"]+)(")', mesh, body)
    assert len(meshes) == 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assert not args.output.exists(), 'Do not overwrite previous reference scenes'
    position, target = camera['position'], camera['target']
    image = args.output.with_suffix('.exr')
    integrator = (f'Integrator "sppm" "integer iterations" [{args.iterations}] '
                  f'"integer photonsperiteration" [{args.photons}] "integer maxdepth" [{args.max_depth}] '
                  f'"float radius" [{args.radius}] "integer imagewritefrequency" [{args.checkpoint_interval}]') if args.integrator == 'sppm' else f'Integrator "{args.integrator}" "integer maxdepth" [{args.max_depth}]'
    def normalized(values):
        length = math.sqrt(sum(v * v for v in values))
        return [v / length for v in values]
    right = normalized([float(v) for v in matrix[0][:3]])
    up = normalized([float(v) for v in matrix[1][:3]])
    forward = normalized([float(b) - float(a) for a, b in zip(position, target)])
    # PBRT LookAt has a different handedness from Falcor's pinhole basis.
    # Specify world-to-camera explicitly so the image is not mirrored.
    rows = [[*axis, -sum(a * p for a, p in zip(axis, position))] for axis in [right, up, forward]]
    rows.append([0, 0, 0, 1])
    transform = ' '.join(format(rows[r][c], '.12g') for c in range(4) for r in range(4))
    light = report.get('runtimeLights', [{'position':[0,1.995,0], 'direction':[0,-1,0],
        'intensity':[8,8,8], 'openingAngle':1.5707, 'penumbraAngle':0}])
    assert len(light) == 1 and light[0]['penumbraAngle'] == 0 and not report.get('environmentLighting', False)
    light = light[0]
    numbers = lambda values: ' '.join(format(float(v), '.12g') for v in values)
    light_from = numbers(light['position'])
    light_to = numbers([a+b for a,b in zip(light['position'],light['direction'])])
    text = (f'{integrator}\nSampler "halton" "integer pixelsamples" [{args.iterations}]\n'
            'PixelFilter "box" "float xwidth" [.5] "float ywidth" [.5]\n'
            f'Film "image" "integer xresolution" [1920] "integer yresolution" [1080] '
            f'"string filename" ["{image.as_posix()}"]\n'
            f'Transform [{transform}]\nCamera "perspective" "float fov" [{fov:.12g}]\nWorldBegin\n'
            f'AttributeBegin\nLightSource "spot" "point from" [{light_from}] "point to" [{light_to}] '
            f'"rgb I" [{numbers(light["intensity"])}] "float coneangle" [{math.degrees(light["openingAngle"]):.12g}] "float conedeltaangle" [0]\n'
            'AttributeEnd\n' + body)
    args.output.write_text(text, encoding='utf-8', newline='\n')
    manifest = {'schemaVersion': 1, 'renderer': 'independent PBRT-v3',
        'contract': 'PBRT Lambert matte, ideal dielectric IOR 1.8, radiance eta^2, 8 W/sr spot, black environment',
        'source': str(original), 'sourceSha256': sha(original), 'cameraReport': str(args.camera_report.resolve()),
        'cameraReportSha256': sha(args.camera_report), 'resolution': [1920, 1080],
        'camera': camera, 'worldToCameraRows': rows, 'fovYDegrees': fov, 'pixelFilter': 'box width .5',
        'integrator': args.integrator, 'cameraSamplesPerPixel': args.iterations,
        'iterations': args.iterations, 'photonsPerIteration': args.photons, 'initialRadius': args.radius,
        'maxDepth': args.max_depth, 'meshFiles': meshes, 'scene': str(args.output.resolve()),
        'sceneSha256': sha(args.output), 'outputExr': str(image.resolve()),
        'seedMechanism': 'PBRT_REFERENCE_SEED randomizes Halton permutations and photon Cranley-Patterson shifts',
        'runtimeMaterials': list(gpu_materials.values()), 'runtimeLight': light,
        'parameterAlignment': 'runtime GPU material quantization and light data' if gpu_materials else 'source declarations only; pilot',
        'calibrationScope': 'Matched against waterCausticPhysical.pyscene, not the historical Standard-material fallback scene'}
    args.output.with_suffix('.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ['scene', 'resolution', 'fovYDegrees', 'iterations', 'photonsPerIteration']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
