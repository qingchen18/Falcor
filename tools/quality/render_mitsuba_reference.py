"""独立 GPU 光线追踪参考；只支持当前已核对的 PBRT Cornell 水面场景。

ptracer 从灯发射路径并在每个非镜面顶点连到相机，不进行光子密度查询。
适用范围是当前全部相机首交点均为不透明 Lambert 的近景，不能代替透过水面的相机参考。
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image
import mitsuba as mi
import drjit as dr

ROOT = Path(__file__).resolve().parents[2]
mi.set_variant('cuda_ad_rgb')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def srgb(value):
    return np.uint8(255*np.clip(np.where(value <= .0031308, 12.92*value,
        1.055*np.maximum(value, 0)**(1/2.4)-.055), 0, 1)+.5)


def scene(manifest, out, integrator, depth, water, batch_spp):
    materials = {m['name']: m for m in manifest['runtimeMaterials']}
    camera = manifest['camera']
    basis = np.array(manifest['worldToCameraRows'])[:3, :3]
    to_world = np.eye(4)
    to_world[:3, :3] = basis.T @ np.diag([-1, 1, 1])
    to_world[:3, 3] = camera['position']
    sensor = {'type': 'perspective', 'to_world': mi.ScalarTransform4f(to_world),
        'fov': manifest['fovYDegrees'], 'fov_axis': 'y', 'near_clip': .00001,
        'far_clip': 1000., 'sampler': {'type': 'independent', 'sample_count': batch_spp},
        'film': {'type': 'hdrfilm', 'width': 1920, 'height': 1080,
                 'pixel_format': 'rgb', 'component_format': 'float32',
                 'rfilter': {'type': 'box'}}}
    light = manifest['runtimeLight']
    direction = np.array(light['direction'])
    position = np.array(light['position'])
    emitter = {'type': 'spot',
        'to_world': mi.ScalarTransform4f().look_at(origin=position, target=position+direction, up=[0, 0, 1]),
        'intensity': {'type': 'rgb', 'value': light['intensity']},
        'cutoff_angle': math.degrees(light['openingAngle']),
        'beam_width': math.degrees(light['openingAngle'])}
    method = {'type': integrator, 'max_depth': depth, 'rr_depth': 5}
    if integrator == 'ptracer':
        method['samples_per_pass'] = min(batch_spp, 2)
    d = {'type': 'scene', 'integrator': method, 'sensor': sensor, 'light': emitter}
    source = Path(manifest['source'])
    text = source.read_text(encoding='utf-8')
    blocks = re.findall(r'\nNamedMaterial "([^"]+)"\s*Shape "trianglemesh"(.*?)(?=\nNamedMaterial|\Z)', text, re.S)
    assert len(blocks) == 7
    for name, block in blocks:
        def array(token, columns, dtype):
            match = re.search('"'+re.escape(token)+'"\\s*\\[([^]]+)\\]', block)
            assert match is not None, (name, token)
            return np.fromstring(match.group(1), sep=' ', dtype=dtype).reshape(-1, columns)
        p = array('point3 P', 3, 'f4')
        n = array('normal N', 3, 'f4')
        f = array('integer indices', 3, 'u4')
        # PBRT 将着色法线朝向几何法线；源墙面的 N 有几组与绕序相反。
        # 保持真实几何与材质双面性，仅复现 PBRT 的该法线约定。
        ng = np.cross(p[f[:, 1]]-p[f[:, 0]], p[f[:, 2]]-p[f[:, 0]])
        for face, normal in zip(f, ng):
            for vertex in face:
                if np.dot(n[vertex], normal) < 0:
                    n[vertex] *= -1
        mat = materials.get(name, materials['Floor'])
        bsdf = mi.load_dict({'type': 'twosided', 'nested': {'type': 'diffuse',
            'reflectance': {'type': 'rgb', 'value': mat['baseColor'][:3]}}})
        props = mi.Properties()
        props['bsdf'] = bsdf
        mesh = mi.Mesh(name, len(p), len(f), props, has_vertex_normals=True)
        params = mi.traverse(mesh)
        params['vertex_positions'] = p.ravel()
        params['vertex_normals'] = n.ravel()
        params['faces'] = f.ravel()
        params.update()
        d[name] = mesh
    if water:
        mat = materials.get('WaterPhysical', materials.get('Water'))
        assert mat is not None
        for i, item in enumerate(manifest['meshFiles']):
            path = Path(item['path'])
            assert sha(path) == item['sha256']
            d['Water'+str(i)] = {'type': 'ply', 'filename': str(path),
                'to_world': mi.ScalarTransform4f().scale([1, 1.5, 1]),
                'bsdf': {'type': 'dielectric', 'int_ior': mat['ior'], 'ext_ior': 1.}}
    loaded = mi.load_dict(d)
    # 校对同一像素射线，防止传入另一渲染器后镜像或视场角变化。
    samples = [[.5, .5], [.1, .1], [.9, .8]]
    errors = []
    for uv in samples:
        ray, _ = loaded.sensors()[0].sample_ray(0., .5, mi.Point2f(uv), mi.Point2f(.5))
        tan_y = math.tan(math.radians(manifest['fovYDegrees'])/2)
        expected = basis[2]+basis[0]*(2*uv[0]-1)*tan_y*1920/1080+basis[1]*(1-2*uv[1])*tan_y
        expected /= np.linalg.norm(expected)
        errors.append(float(np.max(np.abs(np.array(ray.d).reshape(3)-expected))))
    assert max(errors) < 2e-6, errors
    return loaded, errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--spp', type=int, default=1024)
    p.add_argument('--batch-spp', type=int, default=32)
    p.add_argument('--depth', type=int, default=24)
    p.add_argument('--seed', type=int, default=170141)
    p.add_argument('--integrator', choices=['ptracer', 'path'], default='ptracer')
    p.add_argument('--no-water', action='store_true')
    args = p.parse_args()
    assert args.spp > 0 and args.spp % args.batch_spp == 0
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/'execution.json').exists(), '保留已有证据，选择新目录'
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    report = json.loads(Path(manifest['cameraReport']).read_text(encoding='utf-8'))
    assert report['vbuffer']['transmissionEvents'] == report['vbuffer']['reflectionEvents'] == report['vbuffer']['misses'] == 0
    data = {'status': 'running', 'startedUtc': datetime.now(timezone.utc).isoformat(),
        'renderer': 'Mitsuba '+mi.__version__, 'drjit': dr.__version__, 'variant': mi.variant(),
        'sourceManifest': str(args.manifest.resolve()), 'sourceManifestSha256': sha(args.manifest),
        'scriptSha256': sha(Path(__file__)), 'resolution': [1920, 1080], 'camera': manifest['camera'],
        'runtimeMaterials': manifest['runtimeMaterials'], 'runtimeLight': manifest['runtimeLight'],
        'integrator': args.integrator, 'maxDepth': args.depth, 'rrDepth': 5, 'water': not args.no_water,
        'targetSpp': args.spp, 'batchSpp': args.batch_spp, 'completedSpp': 0, 'seedBase': args.seed,
        'pixelFilter': 'box', 'imageDenoising': False, 'densityKernel': False,
        'scope': '全部相机首交点为 Lambert 的固定近景；ptracer 不能表示相机端镜面链。',
        'referenceConverged': False}
    save(out/'execution.json', data)
    start = time.perf_counter()
    loaded, errors = scene(manifest, out, args.integrator, args.depth, not args.no_water, args.batch_spp)
    data['cameraRayMaxError'] = max(errors)
    sums = np.zeros((2, 1080, 1920, 3), dtype='f8')
    counts = [0, 0]
    for batch in range(args.spp//args.batch_spp):
        image = mi.render(loaded, seed=args.seed+batch*1009, spp=args.batch_spp)
        rgb = np.array(image)
        assert rgb.shape == (1080, 1920, 3) and np.isfinite(rgb).all() and rgb.min() >= -1e-7
        sums[batch % 2] += rgb
        counts[batch % 2] += 1
        data.update(completedSpp=(batch+1)*args.batch_spp, elapsedSeconds=time.perf_counter()-start)
        save(out/'execution.json', data)
        print(json.dumps({'spp': data['completedSpp'], 'seconds': round(data['elapsedSeconds'], 2)}), flush=True)
        if batch+1 in [args.spp//args.batch_spp//2, args.spp//args.batch_spp]:
            mean = (sums.sum(axis=0)/(batch+1)).astype('f4')
            mi.Bitmap(mean).write(str(out/f'reference-{data["completedSpp"]}.exr'))
            Image.fromarray(srgb(mean)).save(out/'preview.jpg', quality=95, subsampling=0)
    for i, (total, count) in enumerate(zip(sums, counts)):
        if count:
            mi.Bitmap((total/count).astype('f4')).write(str(out/f'independent-{i}.exr'))
    data.update(status='completed', endedUtc=datetime.now(timezone.utc).isoformat(),
                elapsedSeconds=time.perf_counter()-start, independentSpp=[n*args.batch_spp for n in counts])
    data['images'] = [{'file': f.name, 'sha256': sha(f), 'bytes': f.stat().st_size} for f in out.glob('*.exr')]
    save(out/'execution.json', data)


if __name__ == '__main__':
    main()
