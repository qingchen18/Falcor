"""Render independent, same-projection Lens and SMS radiance references."""

import argparse
import math
from pathlib import Path
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET

import drjit as dr
import mitsuba as mi
import numpy as np

from fixed_budget_density import LUMA
from run_fixed_budget_density import CASES, DIMENSIONS, OUTPUT, ROOT, RUNTIME, case_scene, read_json, save_json, sha256


def export_lens(directory, setup='lens(sceneBuilder)', factory='lens_focus'):
    bench = ROOT / 'data/HRender/scenes/caustic-benchmarks/caustic_scenes.py'
    path = directory / 'lens-inputs.json'
    command_log = directory / 'lens-export.log'
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        scene = Path(scratch) / 'lens-export.pyscene'
        scene.write_text(f"""
from pathlib import Path
from runpy import run_path
import json
from falcor import StandardMaterial, TriangleMesh

lens = run_path({str(bench)!r})[{factory!r}]
original_place = lens.__globals__['place']
original_light = lens.__globals__['spotlight']
diffuse = lens.__globals__['diffuse']
data = {{'meshes': []}}

def place(builder, name, mesh, material, position=(0., 0., 0.), rotation=(0., 0., 0.)):
    def rgb(v):
        return [v.x, v.y, v.z]
    data['meshes'].append({{'name': name, 'translation': position,
        'frontFaceCW': mesh.frontFaceCW, 'positions': [rgb(v.position) for v in mesh.vertices],
        'normals': [rgb(v.normal) for v in mesh.vertices], 'indices': list(mesh.indices),
        'albedo': rgb(material.baseColor),
        'ior': material.indexOfRefraction if isinstance(material, StandardMaterial) else None}})
    if any(rotation):
        data['meshes'][-1]['rotationEulerDeg'] = rotation
    original_place(builder, name, mesh, material, position, rotation)

def spotlight(builder, name, position, target, intensity, angle):
    previous = data.get('light')
    data['light'] = {{'position': position, 'target': target, 'intensity': intensity, 'angle': angle}}
    if previous is not None:
        data.setdefault('lights', [previous]).append(data['light'])
    original_light(builder, name, position, target, intensity, angle)

lens.__globals__.update(place=place, spotlight=spotlight)
{setup}
Path({str(path)!r}).write_text(json.dumps(data), encoding='utf-8')
""", encoding='utf-8')
        command = [str(RUNTIME / 'HRenderNew.exe'), '--headless', '--frames', '1', '--scene', str(scene),
                   '--renderer', 'sspm-realtime', '--width', '32', '--height', '32', '--photon-count', '4096', '--no-nrd']
        with command_log.open('wb') as log:
            subprocess.run(command, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    return read_json(path)


def sensor_for(camera, roi, batch_spp, dimensions=DIMENSIONS):
    x0, y0, x1, y1 = roi
    matrix = np.array(camera['viewProjectionIndexedRows'])
    basis = matrix[[0, 1, 3], :3]
    lens_scale = np.linalg.norm(basis, axis=1)
    basis /= lens_scale[:, None]
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=2e-6)
    aspect = dimensions[0] / dimensions[1]
    np.testing.assert_allclose(lens_scale[1] / lens_scale[0], aspect, atol=2e-6)
    to_world = np.eye(4)
    to_world[:3, :3] = basis.T @ np.diag([-1, 1, 1])
    to_world[:3, 3] = camera['position']
    film = {'type': 'hdrfilm', 'width': dimensions[0], 'height': dimensions[1],
            'crop_offset_x': x0, 'crop_offset_y': y0, 'crop_width': x1 - x0, 'crop_height': y1 - y0,
            'pixel_format': 'rgb', 'component_format': 'float32', 'rfilter': {'type': 'box'}}
    fov_y = math.degrees(2 * math.atan(1 / lens_scale[1]))
    sensor = mi.load_dict({'type': 'perspective', 'to_world': mi.ScalarTransform4f(to_world), 'fov': fov_y,
                           'fov_axis': 'y', 'near_clip': .00001, 'far_clip': 10000.,
                           'sampler': {'type': 'independent', 'sample_count': batch_spp}, 'film': film})
    errors = []
    for uv in ((.5, .5), (.1, .1), (.9, .8)):
        full = (np.array([x0, y0]) + np.array(uv) * [x1 - x0, y1 - y0]) / dimensions
        ndc = full * [2, -2] + [-1, 1]
        expected = basis[2] + ndc[0] / lens_scale[0] * basis[0] + ndc[1] / lens_scale[1] * basis[1]
        expected /= np.linalg.norm(expected)
        ray, _ = sensor.sample_ray(0., .5, mi.Point2f(uv), mi.Point2f(.5))
        errors.append(float(np.max(np.abs(np.array(ray.d).reshape(3) - expected))))
    if max(errors) >= 2e-6:
        raise ValueError(f'Reference film rays differ from the runtime projection: {errors}')
    return sensor, max(errors)


def lens_scene(data):
    scene = {'type': 'scene'}
    for index, mesh in enumerate(data['meshes']):
        positions = np.array(mesh['positions'], dtype='f4')
        normals = np.array(mesh['normals'], dtype='f4')
        if 'rotationEulerDeg' in mesh:
            # Falcor's quatFromEulerAngles composes Rz * Ry * Rx for column vectors.
            rx, ry, rz = (mi.ScalarTransform4f().rotate(axis, degrees) for axis, degrees in
                          zip(np.eye(3).tolist(), mesh['rotationEulerDeg']))
            rotation = np.array((rz @ ry @ rx).matrix, dtype='f4')[:3, :3]
            positions, normals = positions @ rotation.T, normals @ rotation.T
        positions += np.array(mesh['translation'], dtype='f4')
        faces = np.array(mesh['indices'], dtype='u4').reshape(-1, 3)
        if mesh['frontFaceCW']:
            faces = faces[:, [0, 2, 1]]
        if mesh['ior'] is None:
            bsdf = {'type': 'twosided', 'nested': {'type': 'diffuse',
                    'reflectance': {'type': 'rgb', 'value': mesh['albedo']}}}
        else:
            bsdf = {'type': 'dielectric', 'int_ior': mesh['ior'], 'ext_ior': 1.}
        props = mi.Properties()
        props['bsdf'] = mi.load_dict(bsdf)
        shape = mi.Mesh(mesh['name'], len(positions), len(faces), props, has_vertex_normals=True)
        params = mi.traverse(shape)
        params['vertex_positions'] = positions.ravel()
        params['vertex_normals'] = normals.ravel()
        params['faces'] = faces.ravel()
        params.update()
        scene[f'mesh{index}'] = shape
    for index, light in enumerate(data.get('lights', [data['light']])):
        cone = math.degrees(light['angle'])
        scene['light' if index == 0 else f'light{index}'] = {
            'type': 'spot', 'cutoff_angle': cone, 'beam_width': cone,
            'intensity': {'type': 'rgb', 'value': light['intensity']},
            'to_world': mi.ScalarTransform4f().look_at(origin=light['position'], target=light['target'], up=[0., 1., 0.])}
    return mi.load_dict(scene)


def sms_scene(path):
    source = ET.parse(path).getroot()
    for node in list(source):
        if node.tag != 'shape':
            source.remove(node)
    flags = {'caustic_caster_multi', 'caustic_bouncer', 'caustic_receiver', 'caustic_emitter_multi'}
    for parent in source.iter():
        for child in list(parent):
            if child.get('name') in flags:
                parent.remove(child)
        if parent.tag == 'string' and parent.get('name') == 'filename':
            asset = (path.parent / parent.get('value')).resolve(strict=True)
            parent.set('value', asset.as_posix())
    return mi.load_string(ET.tostring(source, encoding='unicode'))


def render_roi(loaded, integrator, sensor, roi, spp, batch_spp, seed):
    x0, y0, x1, y1 = roi
    accum = np.zeros((2, y1 - y0, x1 - x0, 3), dtype='f8')
    batches = spp // batch_spp
    start = time.perf_counter()
    for index in range(batches):
        rgb = np.array(mi.render(loaded, sensor=sensor, integrator=integrator, seed=seed + 1009 * index, spp=batch_spp))
        if rgb.shape != accum.shape[1:] or not np.all(np.isfinite(rgb) & (rgb >= -1e-7)):
            raise ValueError('Reference produced invalid radiance')
        accum[int(index >= batches // 2)] += rgb
        if (index + 1) % max(1, batches // 8) == 0:
            print(f'  {(index + 1) * batch_spp}/{spp} spp in {time.perf_counter() - start:.1f} s', flush=True)
    half = accum[0] / (batches // 2)
    independent = accum[1] / (batches // 2)
    if np.array_equal(half, independent):
        raise ValueError('Independent reference halves are identical')
    full = (half + independent) / 2
    l2 = np.linalg.norm(full)
    mean_y = (full @ LUMA).mean()
    if l2 <= 0 or mean_y <= 0:
        raise ValueError('Reference crop contains no light')
    metrics = {'relativeL2HalfVsFull': float(np.linalg.norm(half - full) / l2),
               'relativeL2IndependentHalves': float(np.linalg.norm(half - independent) / l2),
               'meanY': float(mean_y), 'meanYChangeOnDoubling': float((half @ LUMA).mean() / mean_y - 1),
               'seconds': time.perf_counter() - start}
    metrics['referenceConvergedAt1Percent'] = (metrics['relativeL2HalfVsFull'] < .01 and
                                               abs(metrics['meanYChangeOnDoubling']) < .01)
    return full.astype('f4'), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('lens', 'sms'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--camera-report', required=True, type=Path)
    parser.add_argument('--spp', required=True, type=int)
    parser.add_argument('--batch-spp', type=int, default=256)
    parser.add_argument('--regions', nargs='+')
    args = parser.parse_args()
    directory = args.output.resolve()
    if not directory.is_relative_to(OUTPUT.resolve()) or directory == OUTPUT.resolve():
        parser.error('--output must be a new subdirectory in the project output folder')
    if args.spp <= 0 or args.batch_spp <= 0 or args.spp % (2 * args.batch_spp):
        parser.error('--spp must be a positive multiple of twice --batch-spp')
    rois = CASES[args.case]
    labels = args.regions or list(rois)
    if any(label not in rois for label in labels):
        parser.error(f'Choose regions from {list(rois)}')
    source, _ = case_scene(args.case, directory)
    report = read_json(args.camera_report)
    if (report['width'], report['height']) != DIMENSIONS or Path(report['scene']).resolve() != source.resolve():
        parser.error('Camera report must match the 1080p scene')
    directory.mkdir(parents=True)
    mi.set_variant('cuda_ad_rgb')
    if not dr.has_backend(dr.JitBackend.CUDA):
        raise RuntimeError('CUDA reference renderer is unavailable')
    mi.set_log_level(mi.LogLevel.Error)
    kind = 'ptracer' if args.case == 'lens' else 'path'
    method = {'type': kind, 'max_depth': -1, 'rr_depth': 5}
    if kind == 'ptracer':
        # Light tracing uses full-film paths even when only a crop is splatted.
        method['samples_per_pass'] = 2 if args.batch_spp % 2 == 0 else 1
    integrator = mi.load_dict(method)
    loaded = lens_scene(export_lens(directory)) if args.case == 'lens' else sms_scene(source)
    evidence = {'case': args.case, 'camera': report['camera'], 'cameraReport': str(args.camera_report.resolve()),
                'cameraReportSha256': sha256(args.camera_report), 'scene': str(source), 'sceneSha256': sha256(source),
                'resolution': DIMENSIONS, 'integrator': method, 'renderer': mi.__version__, 'drjit': dr.__version__,
                'variant': mi.variant(), 'spp': args.spp, 'batchSpp': args.batch_spp, 'pixelFilter': 'box',
                'scope': 'directly visible diffuse receivers' if kind == 'ptracer' else 'camera path tracing with area emitter',
                'regions': {}}
    for index, label in enumerate(labels):
        print(f'{args.case} {label}: {args.spp} spp ({kind})', flush=True)
        roi = rois[label]
        sensor, ray_error = sensor_for(report['camera'], roi, args.batch_spp)
        seed = 170141 + index * 104729
        rgb, metrics = render_roi(loaded, integrator, sensor, roi, args.spp, args.batch_spp, seed)
        image = directory / f'{label}.exr'
        mi.Bitmap(rgb).write(str(image))
        evidence['regions'][label] = dict(metrics, roi=roi, seed=seed, image=image.name,
                                          sha256=sha256(image), cameraRayMaxError=ray_error)
        save_json(directory / 'reference.json', evidence)


if __name__ == '__main__':
    main()
