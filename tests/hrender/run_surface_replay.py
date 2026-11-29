"""Freeze O256 caustic beams and camera terminals for a same-input reconstruction audit."""

import argparse
from pathlib import Path
import subprocess

from run_fixed_budget_density import DIMENSIONS, OUTPUT, PHOTON_COUNT, ROOT, RUNTIME, read_json, save_json, sha256
from run_surface_scatter import render_args, scene_for, verify_game_settings


CURVED_SETUP = """
def colored(builder, name, position, target, intensity, angle):
    spotlight(builder, name, position, target, (10.0, 19.0, 29.0), angle)

lens.__globals__['spotlight'] = colored
lens(sceneBuilder)
matte = diffuse('ProbeMatte', (0.57, 0.57, 0.57))
place(sceneBuilder, 'Curved probe', TriangleMesh.createSphere(0.27, 36, 24), matte, (0.44, 0.28, -0.25))
"""
CHANNELS = ('finalOutput', 'gPosW', 'sspmTerminalNormal', 'sspmTerminalSurface', 'gDiffuseRadianceHitDist',
            'gThp', 'gDiffuseDepth', 'gEmissive')
REFERENCE_BOX = Path('E:/HRenderResults/SSPM-Box-GT-20261104/gpu-65536-unlimited/reference-65536.exr')
REFERENCE_LENS = OUTPUT / 'SSPM-Fixed-Budget-S2-20261110/reference-lens-final/reference.json'
CURVED_ROI = (1048, 544, 1176, 672)
VARIANT = 'all-native'


def scene_for_replay(case, directory):
    if case != 'curved':
        return scene_for(case, directory)
    helpers = ROOT / 'data/HRender/scenes/caustic-benchmarks/caustic_scenes.py'
    scene = directory / 'colored-lens-curved-receiver.pyscene'
    scene.write_text(f"""from runpy import run_path
from falcor import TriangleMesh

lens = run_path({str(helpers)!r})['lens_focus']
spotlight = lens.__globals__['spotlight']
place = lens.__globals__['place']
diffuse = lens.__globals__['diffuse']
{CURVED_SETUP}""", encoding='utf-8')
    return scene, '66'


def capture(case, root, seed, global_replay_instance=None):
    scene, focal = scene_for_replay(case, root)
    # Paired component runs are required only where O256 falls back to mixed screen/chart reconstruction.
    components = ('combined', 'caustic', 'global') if case == 'curved' else ('combined',)
    for component in components:
        path = root / component
        path.mkdir()
        flags = render_args(case, scene, focal, VARIANT)
        flags[flags.index('--seed') + 1] = str(seed)
        channels = CHANNELS
        if global_replay_instance is not None and component != 'caustic':
            flags += ['--global-replay-instance', str(global_replay_instance)]
            channels += ('gPhotonRadianceFinal',)
        flags += ['--headless', '--frames', '1', '--report', str(path / 'runtime.json'), '--capture-dir', str(path),
                  '--capture-no-raw', '--capture-channels', ','.join(channels)]
        if component != 'global':
            flags += ['--surface-replay-inputs']
        if component != 'combined':
            flags += [f'--{component}-only']
        command = [str(RUNTIME / 'HRenderNew.exe'), *flags]
        save_json(path / 'command.json', command)
        print(f'{case} {component} seed {seed}', flush=True)
        with (path / 'console.log').open('wb') as log:
            subprocess.run(command, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
        report = read_json(path / 'runtime.json')
        verify_game_settings(report, VARIANT)
        if (not report['success'] or (report['width'], report['height']) != DIMENSIONS or report['frames'] != 1 or
                report['photonCount'] != PHOTON_COUNT or report['photonMaxBounces'] != 24 or report['denoise'] or
                report['vrEnabled'] or not report['gameS2']['weightedCamera']):
            raise ValueError(f'Unexpected capture settings: {path}')
        if component != 'global':
            export = report['surfaceReplayInputs']
            file = path / 'surface-replay-beams.bin'
            if export['recordCount'] <= 0 or export['recordStride'] != 64 or file.stat().st_size != 64 * export['recordCount']:
                raise ValueError(f'Invalid beam buffer export: {file}')
        if global_replay_instance is not None and component != 'caustic':
            export = report['globalReplayInputs']
            file = path / 'global-replay-deposits.bin'
            if (export['instance'] != global_replay_instance or export['records'] <= 0 or export['stride'] != 48 or
                    file.stat().st_size != export['records'] * export['stride']):
                raise ValueError(f'Invalid Global deposit export: {file}')
    return scene


def curved_reference(directory, capture_directory, spp):
    from render_density_reference import export_lens, lens_scene, mi, render_roi, sensor_for

    report = read_json(capture_directory / 'combined/runtime.json')
    if (report['width'], report['height']) != DIMENSIONS:
        raise ValueError('Curved reference requires the original 1080p projection')
    mi.set_variant('cuda_ad_rgb')
    mi.set_log_level(mi.LogLevel.Error)
    scene_inputs = export_lens(directory, CURVED_SETUP)
    runtime_light, = report['runtimeLights']
    if (scene_inputs['light']['intensity'] != runtime_light['intensity'] or
            not any(m['name'] == 'Curved probe' for m in scene_inputs['meshes'])):
        raise ValueError('Curved reference scene export differs from the runtime scene')
    scene = lens_scene(scene_inputs)
    batch_spp = 256
    seed = 170141
    method = {'type': 'ptracer', 'max_depth': -1, 'rr_depth': 5, 'samples_per_pass': 2}
    integrator = mi.load_dict(method)
    sensor, ray_error = sensor_for(report['camera'], CURVED_ROI, batch_spp)
    image, convergence = render_roi(scene, integrator, sensor, CURVED_ROI, spp, batch_spp, seed)
    image_path = directory / 'focus.exr'
    mi.Bitmap(image).write(str(image_path))
    save_json(directory / 'reference.json', {'case': 'curved', 'sceneSha256': sha256(Path(report['scene'])),
        'camera': report['camera'], 'resolution': DIMENSIONS, 'spp': spp, 'batchSpp': batch_spp,
        'renderer': mi.__version__, 'variant': mi.variant(), 'integrator': method, 'pixelFilter': 'box',
        'regions': {'focus': dict(convergence, roi=CURVED_ROI, seed=seed, image=image_path.name,
                                  sha256=sha256(image_path), cameraRayMaxError=ray_error)}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('lens', 'near', 'curved'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=1337)
    parser.add_argument('--curved-reference-for', type=Path)
    parser.add_argument('--global-replay-instance', type=int)
    parser.add_argument('--spp', type=int, default=16384)
    args = parser.parse_args()
    path = args.output.resolve()
    if path == OUTPUT.resolve() or not path.is_relative_to(OUTPUT.resolve()):
        parser.error('--output must be a new directory within the project output folder')
    if args.curved_reference_for is not None and (args.case != 'curved' or args.spp <= 0 or args.spp % 512):
        parser.error('Curved reference requires case curved and a positive multiple of 512 samples')
    if args.global_replay_instance is not None and (args.case != 'curved' or args.curved_reference_for is not None or
                                                    not 0 <= args.global_replay_instance < 2**32-1):
        parser.error('Global replay capture requires a curved runtime case and a valid instance index')
    path.mkdir(parents=True)
    if args.curved_reference_for is None:
        scene = capture(args.case, path, args.seed, args.global_replay_instance)
        save_json(path / 'capture.json', {'case': args.case, 'seed': args.seed, 'scene': str(scene), 'sceneSha256': sha256(scene)})
    else:
        curved_reference(path, args.curved_reference_for, args.spp)


if __name__ == '__main__':
    main()
