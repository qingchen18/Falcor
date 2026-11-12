"""Compare fixed-budget transport on matched single frames and near-view motion."""

import argparse
from pathlib import Path
import shutil
import tempfile

import numpy as np

from capture_sspm_paper import NEAR_REGIONS, crop, match_camera
from compare_surface_scatter import LUMA, capture, moving, rgb_error
from run_density_s2 import offline
from run_fixed_budget_density import ROOT, RUNTIME, save_json, sha256
from run_fixed_budget_gpu import PROBES
from run_surface_flux_c1 import read
from run_surface_scatter import CASES, FIELD_MODES, SEED, scene_for


def compare_case(out, case, component, seeds, pairs, references):
    scene, focal = scene_for(case, out)
    results = {}
    for seed in seeds:
        result, control, camera = {}, None, None
        results[str(seed)] = result
        for mode, depth in pairs:
            name = f'{mode}-{depth}'
            directory = out / str(seed) / name
            directory.mkdir(parents=True)
            print(case, component, seed, name, flush=True)
            with tempfile.TemporaryDirectory(dir=out, prefix='raw-') as temp:
                scratch = Path(temp)
                report = capture(directory, scratch, case, scene, focal, mode, 'static', component, depth, seed)
                image = read(scratch/'finalOutput.exr')
                if seed == seeds[0]:
                    shutil.copyfile(scratch/'desktop-preview.png', directory/'single-frame.png')
            if control is None:
                control, camera = image, report['camera']
            match_camera(camera, report['camera'])
            field = report['surfaceBoundary']['fluxField']
            result[name] = {'fullImage': rgb_error(control, image), 'field': field}
            if case == 'near':
                result[name]['nearRegions'] = {}
                for region, bounds in NEAR_REGIONS.items():
                    source = crop(control, bounds)
                    candidate = crop(image, bounds)
                    delta = candidate - source
                    chroma = delta - (delta @ LUMA)[..., None]
                    result[name]['nearRegions'][region] = {
                        **rgb_error(source, candidate),
                        'relativeChromaRms': float(np.sqrt(np.mean(chroma**2)) / max(float((source @ LUMA).mean()), 1e-8)),
                    }
            if case == 'lens' and component == 'combined' and references:
                x, y, w, h = PROBES['lens']
                reference, meta = offline('lens', references, report, (x, y, x+w, y+h))
                result[name]['offlineLens'] = {
                    'metrics': rgb_error(reference, crop(image, (x, y, w, h))), 'reference': meta,
                }
            save_json(out/'summary.json', results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=('near',))
    parser.add_argument('--components', nargs='+', choices=('combined','direct','indirect','caustic'), default=('combined',))
    parser.add_argument('--variants', nargs='+', choices=FIELD_MODES, default=('all-native',))
    parser.add_argument('--max-bounces', nargs='+', type=int, default=(24,))
    parser.add_argument('--seeds', nargs='+', type=int, default=(SEED,))
    parser.add_argument('--references', type=Path, help='Compare the combined Lens receiver crop with the offline reference.')
    parser.add_argument('--motion', nargs='*', choices=('still', 'forward', 'yaw'),
                        help='Run standard 24-bounce near-camera paths; omit paths to run all three.')
    args = parser.parse_args()
    out = args.output.resolve()
    if (out.exists() or not out.is_relative_to(ROOT/'output') or any(not 1 <= d <= 64 for d in args.max_bounces)
            or any(not 0 <= seed <= 0xffffffff for seed in args.seeds) or 'classic' in args.variants):
        parser.error('Use a fresh project output directory and valid game modes, seeds and depths.')
    out.mkdir(parents=True)
    pairs = [(mode, depth) for depth in args.max_bounces for mode in args.variants]
    result = {'executableSha256': sha256(RUNTIME/'HRenderNew.exe'), 'static': {}, 'motion': {}}
    for case in args.cases:
        for component in args.components:
            name = f'{case}-{component}'
            directory = out/name
            directory.mkdir()
            result['static'][name] = compare_case(directory, case, component, args.seeds, pairs, args.references)
            save_json(out/'summary.json', result)
    if args.motion is not None:
        directory = out/'movement'
        directory.mkdir()
        scene, focal = scene_for('near', directory)
        for path in args.motion or ('still', 'forward', 'yaw'):
            print(path, flush=True)
            (directory/path).mkdir()
            result['motion'][path] = moving(directory/path, scene, focal, tuple(args.variants), path)
            save_json(out/'summary.json', result)


if __name__ == '__main__':
    main()
