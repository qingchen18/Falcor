"""Short comparative probes for SSPM frame time and quality at 1080p."""

import argparse
from pathlib import Path
from statistics import mean, median

import numpy as np

from run_surface_boundary_c2 import provenance
from run_adaptive_guiding import fixture
from run_surface_flux_c1 import ROOT, rgba, run, save
from run_surface_quality_k import LUMA, REGIONS, USER_CAMERAS, crop, global_quality, gradient_error, relative_l2, save_preview, scene_for, settings
from run_surface_quality_l import clear_captures, motion
from analyze_images import read


PHOTONS = 2_600_000
MARKED = {'top': (700, 5, 1790, 32), 'leftStrip': (57, 150, 86, 470),
          'wedgeWall': (904, 548, 953, 565), 'wedgeFloor': (935, 645, 957, 700)}
CASES = {
    'L': (24, 'K', ()),
    'depth8': (8, 'K', ()),
    'rounded': (24, 'K-global', ()),
    'screen': (24, 'G', ('--game-global-refracted-support',)),
    'source512': (24, 'G', ('--game-global-refracted-support', '--game-structured-caustics', '512')),
    'tail25': (24, 'K', ()),
    'grid256': (24, 'K', ()),
    'tail25-grid256': (24, 'K', ()),
    'field-native': (24, 'K', ('--game-flux-field-mode', '1')),
    'field-compact': (24, 'K', ('--game-flux-field-mode', '2')),
    'field-native-compact': (24, 'K', ('--game-flux-field-mode', '3')),
    'field-two': (24, 'K', ('--game-flux-field-mode', '4')),
    'field-one': (24, 'K', ('--game-flux-field-mode', '5')),
    'trace-clip': (24, 'K', ('--game-photon-work-mode', '1')),
    'trace-material': (24, 'K', ('--game-photon-work-mode', '2')),
    'trace-both': (24, 'K', ('--game-photon-work-mode', '3')),
    'trace-ser': (24, 'K', ('--game-photon-work-mode', '4')),
    'trace-inline': (24, 'K', ('--game-photon-work-mode', '8')),
    'trace-emission-order': (24, 'K', ('--game-photon-work-mode', '16')),
    'trace-split3': (24, 'K', ('--game-photon-split-depth', '3')),
    'trace-split6': (24, 'K', ('--game-photon-split-depth', '6')),
    'field-one-split6': (24, 'K', ('--game-flux-field-mode', '5', '--game-photon-split-depth', '6')),
    'field-one-split6-inline': (24, 'K', ('--game-flux-field-mode', '5', '--game-photon-split-depth', '6', '--game-photon-work-mode', '8')),
    'field-one-terminal': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field')),
    'field-one-terminal-split6': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field', '--game-photon-split-depth', '6')),
    'field-one-terminal-split6-rr1': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-roulette-mode', '1')),
    'field-one-terminal-ordered': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '16')),
    'field-one-terminal-cache': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '16', '--game-cache-receiver-geometry')),
    'field-one-terminal-cache-grid256': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '16', '--game-cache-receiver-geometry')),
    'field-one-terminal-cache-grid256-indexed': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '48', '--game-cache-receiver-geometry')),
    'field-one-terminal-cache-grid256-prefix1': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '80', '--game-cache-receiver-geometry')),
    'field-one-terminal-cache-grid256-prefix2': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '144', '--game-cache-receiver-geometry')),
    'field-one-terminal-cache-grid256-skip': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '272', '--game-cache-receiver-geometry')),
    'field-one-terminal-cache-grid256-indexed-skip': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '304', '--game-cache-receiver-geometry')),
    'field-one-terminal-cache-grid256-shared': (24, 'K', ('--game-flux-field-mode', '7', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '304', '--game-cache-receiver-geometry')),
    'field-one-terminal-cache-grid256-shared-indexed': (24, 'K', ('--game-flux-field-mode', '8', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '304', '--game-cache-receiver-geometry')),
    'planar-global-grid256': (24, 'K', ('--game-flux-field-mode', '8', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '1328', '--game-cache-receiver-geometry')),
    'planar-global-grid384': (24, 'K', ('--game-flux-field-mode', '8', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '1328', '--game-cache-receiver-geometry')),
    'planar-global-grid512': (24, 'K', ('--game-flux-field-mode', '8', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '1328', '--game-cache-receiver-geometry')),
    'field-one-terminal-cache-grid256-optics': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '816', '--game-cache-receiver-geometry')),
    'field-one-terminal-cache-grid256-hybrid': (24, 'K', ('--game-flux-field-mode', '9', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '304', '--game-cache-receiver-geometry')),
    'field-one-terminal-cache-grid256-shared-hybrid': (24, 'K', ('--game-flux-field-mode', '10', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '304', '--game-cache-receiver-geometry')),
    'field-one-terminal-cull-grid256': (24, 'K', ('--game-flux-field-mode', '6', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '16', '--game-cache-receiver-geometry')),
    'field-one-terminal-cull-grid256-rr1': (24, 'K', ('--game-flux-field-mode', '6', '--game-terminal-flux-field', '--game-photon-split-depth', '6', '--game-photon-work-mode', '16', '--game-cache-receiver-geometry', '--game-roulette-mode', '1')),
    'field-one-terminal-grid256': (24, 'K', ('--game-flux-field-mode', '5', '--game-terminal-flux-field')),
    'field-one-grid256': (24, 'K', ('--game-flux-field-mode', '5')),
    'field-one-rr1': (24, 'K', ('--game-flux-field-mode', '5', '--game-roulette-mode', '1')),
    'field-one-rr2': (24, 'K', ('--game-flux-field-mode', '5', '--game-roulette-mode', '2')),
    'field-two-trace': (24, 'K', ('--game-flux-field-mode', '4', '--game-photon-work-mode', '3')),
    'field-one-trace': (24, 'K', ('--game-flux-field-mode', '5', '--game-photon-work-mode', '3')),
}


def options_for(name, pose):
    depth, renderer, extra = CASES[name]
    extra = list(extra)
    options = settings(renderer, pose)
    options[options.index('--photon-max-bounces') + 1] = str(depth)
    if name == 'screen':
        options[options.index('--game-world-footprint') + 1] = '0'
    if 'tail25' in name:
        options[options.index('--game-roulette-mode') + 1] = '5'
    for side in ('256', '384', '512'):
        if f'grid{side}' in name:
            options[options.index('--game-flux-field') + 1] = side
            break
    if '--game-roulette-mode' in extra:
        index = extra.index('--game-roulette-mode')
        options[options.index('--game-roulette-mode') + 1] = extra[index + 1]
        del extra[index:index + 2]
    options += ['--game-global-page-halo', *extra, '--benchmark-warmup', '8']
    return options, depth, extra


def run_fixed_case(out, label, name, pose, scene, *, extra, **kwargs):
    options, depth, _ = options_for(name, pose)
    report, captures = run(out, label, scene=scene, photons=PHOTONS, extra=options + extra, **kwargs)
    assert report['photonMaxBounces'] == depth and report['sspmNearGuiding']['actualTotalRays'] == PHOTONS
    return report, captures


def probe(out, name, pose, scene, window, frame_count, component, marked, colored_light, moving_water=False):
    options, depth, extra = options_for(name, pose)
    if component != 'combined':
        options += [f'--{component}-only']
    if not window:
        options += ['--profile-gpu']
    if moving_water:
        options += ['--water-change-at-frame', '9', '--water-deformation', '0.025', '--water-motion']
    channels = ['finalOutput', 'gPhotonImage'] if marked and pose == 'small' else ['finalOutput']
    report, captures = run(out, f'{pose}-{name}', scene=scene, photons=PHOTONS, frames=frame_count,
                           extra=options, channels=channels, capture=not window, window=window, timeout=170)
    assert report['photonMaxBounces'] == depth and report['gameS2']['globalPageHalo']
    guide = report['sspmNearGuiding']
    assert guide['actualTotalRays'] == guide['mainRays'] + guide['pilotRays'] == PHOTONS
    if 'tail25' in name:
        assert report['photonNoiseReduction']['rouletteMode'] == 5
    if '--game-flux-field' in options:
        assert report['gameS2']['fluxField'] == int(options[options.index('--game-flux-field') + 1])
    if '--game-flux-field-mode' in extra:
        mode = int(extra[extra.index('--game-flux-field-mode') + 1])
        assert report['gameS2']['fluxFieldMode'] == mode
        field = report['surfaceBoundary']['fluxField']
        rectangles = (5, 5, 3, 3, 2, 1, 1, 1, 1, 1, 1)
        assert field['rectanglesPerBeam'] == rectangles[mode]
        assert field['nativeAtomic'] == (mode in {1, 3})
        assert field['sharedPlaneTransforms'] == (mode in {7, 8, 10})
        assert field['indexedBeams'] == (mode in {8, 10})
        if mode in {9, 10} and not colored_light and component != 'global':
            assert 0 < field['localScatterBeams'] <= field['acceptedBeams']
    if '--game-photon-work-mode' in extra:
        mode = int(extra[extra.index('--game-photon-work-mode') + 1])
        assert report['gameS2']['photonWorkMode'] == mode
        if mode & 4:
            assert report['surfaceBoundary']['photonReordering']
        if mode & 8:
            assert report['surfaceBoundary']['photonInlineTrace']
        if mode & 192:
            prefix = report['surfaceBoundary']['photonPrefixGeometry']
            assert prefix['depth'] == (mode & 192) >> 6
            if not window:
                assert all(prefix['reused'][depth] > 0 for depth in range(prefix['depth']))
        if mode & 256:
            density = report['surfaceBoundary']['densityWork']
            assert density['primaryTiles'] == 32400
            assert 0 <= density['emptyPrimaryTiles'] <= density['primaryTiles']
        if mode & 1024:
            atlas = report['surfaceBoundary']['planarGlobal']
            assert atlas['mappedInstances'] > 0 and atlas['rectangularFaces'] >= atlas['mappedInstances']
            if not window:
                assert atlas['terminalPixels'] > 0 and atlas['unmappedTerminalPixels'] == 0
                assert (atlas['deposits'] > 0) == (component != 'caustic')
        if mode & 512:
            optics = report['surfaceBoundary']['opticalGeometry']
            assert optics['triangles'] > 100_000
            if moving_water:
                assert report['controlledWaterChange']['latestFrame'] == frame_count
                assert optics['builds'] >= frame_count - 8
            else:
                assert 0 < optics['builds'] < frame_count - 8
    if '--game-photon-split-depth' in extra:
        assert report['surfaceBoundary']['photonContinuation']['queued'] > 0
    if '--game-cache-receiver-geometry' in extra:
        assert report['gameS2']['cacheReceiverGeometry']
        cache = report['surfaceBoundary']['receiverGeometryCache']
        atlas = report['surfaceBoundary'].get('planarGlobal')
        assert cache['generation'] > 0
        assert cache['reusedPages'] > 0 or (atlas and atlas['fallbackInstances'] == 0 and cache['rebuiltPages'] == 0)
    if '--game-terminal-flux-field' in extra:
        assert report['gameS2']['terminalFluxField']
        if component != 'global':
            assert report['surfaceBoundary']['fluxField']['terminalComplete'] == (not colored_light)
            if colored_light:
                assert report['surfaceBoundary']['fluxField']['fallbackColor'] > 0
    stages = report['performance']
    result = {'photons': PHOTONS, 'pilotRays': guide['pilotRays'], 'mainRays': guide['mainRays'],
              'maxDepth': depth, 'camera': report['camera'],
              'settings': report['gameS2'], 'boundary': report['surfaceBoundary']}
    if window:
        ms = [r['appFrameMs'] for r in stages['appFrameIntervals'] if r['completedFrame'] > 8]
        result.update(frameMedianMs=median(ms), frameP95Ms=float(np.percentile(ms, 95)), samples=len(ms))
        return result, None
    rows = [r for r in stages['sspmStages'] if 8 < r['frame'] < frame_count]
    elapsed = {key: mean(row[key] for row in rows) for key in rows[0] if key.endswith('Ms')}
    result.update(gpuStagesMs=elapsed, sspmGpuMs=sum(elapsed.values()), samples=len(rows))
    if 'fluxFieldSubstages' in rows[0]:
        fields = [row['fluxFieldSubstages'] for row in rows]
        result['fluxFieldGpuMs'] = {key: mean(row[key] for row in fields) for key in fields[0]}
    image = read(captures / 'finalOutput.exr')
    if 'gPhotonImage' in channels:
        status = rgba(captures / 'gPhotonImage.exr')[..., 3].astype(np.uint32)
        result['markedRegions'] = {key: {'pixels': int(crop(status, bounds).size),
                                          'terminalFieldPixels': int(((crop(status, bounds) & 256) != 0).sum())}
                                   for key, bounds in MARKED.items()}
    save_preview(out, f'{pose}-{name}', image)
    clear_captures(out)
    return result, image


def compare(image, baseline, pose):
    regions = {}
    bounds_by_name = {**REGIONS.get(pose, {}), **(MARKED if pose == 'small' else {})}
    for name, bounds in bounds_by_name.items():
        current = crop(image, bounds)
        control = crop(baseline, bounds)
        y, y0 = current @ LUMA, control @ LUMA
        regions[name] = {'relativeL2RGB': relative_l2(current, control),
                         'relativeGradientErrorY': gradient_error(y, y0),
                         'meanYRatio': float(y.mean() / max(y0.mean(), 1e-8))}
    return {'relativeL2RGB': relative_l2(image, baseline), 'regions': regions,
            'newZeroPixels': int(((image.max(-1) == 0) & (baseline.max(-1) > 1e-4)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--poses', nargs='+', choices=['front', 'small'], required=True)
    parser.add_argument('--cases', nargs='+', choices=CASES, required=True)
    parser.add_argument('--window', action='store_true')
    parser.add_argument('--component', choices=['combined', 'global', 'caustic'], default='combined')
    parser.add_argument('--marked', action='store_true')
    parser.add_argument('--motion', action='store_true')
    parser.add_argument('--global-seeds', action='store_true', help='Measure independent-seed indirect Global at the small-box pose.')
    parser.add_argument('--colored-light', action='store_true', help='Exercise the full RGB caustic fallback in the small-box view.')
    parser.add_argument('--moving-water', action='store_true', help='Exercise geometry rebuilds during controlled water deformation.')
    parser.add_argument('--frames', type=int, default=28)
    args = parser.parse_args()
    if args.frames < 12:
        parser.error('Measure at least 12 frames including warmup.')
    if args.colored_light and args.poses != ['small']:
        parser.error('The colored-light check uses only the small-box pose.')
    if args.motion and (args.poses != ['small'] or len(args.cases) != 2 or args.window or args.colored_light or args.moving_water):
        parser.error('Motion uses a matched pair in the small-box pose.')
    if args.global_seeds and (args.poses != ['small'] or args.window or args.colored_light or args.moving_water or args.motion):
        parser.error('The independent Global check uses the fixed small-box pose.')
    out = args.output.resolve()
    if not out.is_relative_to((ROOT / 'output').resolve()) or args.cases[0] != 'L':
        parser.error('Use a new directory under HRenderNew/output and put baseline L first.')
    out.mkdir(parents=True, exist_ok=False)
    provenance(out, 'fps-probe')
    if args.motion:
        motion(out, args.poses, tuple(args.cases), run_fixed_case)
        return
    if args.global_seeds:
        global_quality(out, args.cases, runner=run_fixed_case, cleanup=clear_captures)
        return
    results = {}
    for pose in args.poses:
        unculled = unshared = previous = None
        if args.colored_light:
            folder = ROOT / 'data/HRender/scenes/water-caustic'
            source = (folder / 'waterCausticPhysical.pyscene').read_text(encoding='utf-8')
            for old, new in [('"scene-v4.pbrt"', repr((folder / 'scene-v4.pbrt').as_posix())),
                             ('spot.intensity = float3(8.0)', 'spot.intensity = float3(8.0, 5.0, 3.0)')]:
                assert source.count(old) == 1
                source = source.replace(old, new)
            colored = out / 'colored-light.pyscene'
            colored.write_text(source, encoding='utf-8')
            position, target, up = USER_CAMERAS[pose]
            scene = fixture(out, pose, position, target, source=colored, up=up)
        else:
            scene = scene_for(out, pose)
        for name in args.cases:
            result, image = probe(out, name, pose, scene, args.window, args.frames, args.component, args.marked, args.colored_light, args.moving_water)
            if name == 'L':
                baseline, camera = image, result['camera']
            else:
                assert result['camera'] == camera
                if (name.startswith('field-') and 'terminal' not in name and not name.endswith('-trace')) or name in {'rounded', 'grid256', 'tail25', 'tail25-grid256'}:
                    assert result['boundary']['beamRecordsDrawn'] == results[f'{pose}-L']['boundary']['beamRecordsDrawn']
                if image is not None:
                    result['versusL'] = compare(image, baseline, pose)
            if name == 'field-one-terminal-cache-grid256':
                unculled = image
            if name == 'field-one-terminal-cull-grid256' and unculled is not None:
                result['versusUnculled'] = compare(image, unculled, pose)
            if name == 'field-one-terminal-cache-grid256-indexed' and unculled is not None:
                result['versusUnindexed'] = compare(image, unculled, pose)
            if '-prefix' in name and unculled is not None:
                result['versusUncachedPrefix'] = compare(image, unculled, pose)
            if name.endswith('-skip') and unculled is not None:
                result['versusFullDensity'] = compare(image, unculled, pose)
            if name == 'field-one-terminal-cache-grid256-indexed-skip':
                unshared = image
            if '-shared' in name and unshared is not None:
                result['versusUnshared'] = compare(image, unshared, pose)
            if name.endswith('-optics') and unshared is not None:
                result['versusUncachedOptics'] = compare(image, unshared, pose)
            if name.endswith('-hybrid') and unshared is not None:
                result['versusOriginalScatter'] = compare(image, unshared, pose)
            if name == 'field-one-terminal-cache-grid256-shared-indexed':
                previous = image
            if name.startswith('planar-global-') and previous is not None:
                result['versusScreenGlobal'] = compare(image, previous, pose)
            results[f'{pose}-{name}'] = result
            save(out / 'probe.json', results)


if __name__ == '__main__':
    main()
