"""Serial S2 acquisition with small, explicit captures and disk-space limits."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT/'build/windows-vs2022/bin/Release'
SCENES = ROOT/'data/HRender/scenes/water-caustic'
CHANNELS = 'finalOutput,gPosW,gThp,gPathInfo,gDiffuseDepth,gPhotonRadianceFinal'


def storage(root, phase):
    size = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    scratch = root/'scratch'
    temporary = sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file()) if scratch.exists() else 0
    batch = root/phase
    batch_bytes = sum(p.stat().st_size for p in batch.rglob('*') if p.is_file()) if batch.exists() else 0
    free = {drive: shutil.disk_usage(drive+'/').free for drive in ['D:', 'E:']}
    assert size < 1024**3, 'Stage evidence exceeds 1 GiB; summarize and prune before proceeding.'
    assert temporary < 512*1024**2, 'Temporary captures exceed 512 MiB.'
    assert batch_bytes < 512*1024**2, 'Current acquisition batch exceeds 512 MiB.'
    assert free['D:'] >= 12*1024**3 and free['E:'] >= 8*1024**3, 'Disk-space reserve reached.'
    return {'stageBytes': size, 'scratchBytes': temporary, 'batchBytes': batch_bytes, 'freeBytes': free}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=['sanity', 'continuity', 'quality', 'performance', 'motion'], required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    assert out.is_dir() and (out/'source-before.zip').exists(), 'Use the prepared stage directory.'
    jobs = []

    def add(name, variant='weighted', scene='historical', photons=3000000, seed=1337, frames=1,
            profile=False, capture=True, diagnostic=False, extra=()):
        scene_path = SCENES/('waterCaustic.pyscene' if scene == 'historical' else 'waterCausticPhysical.pyscene')
        if scene not in ['historical', 'calibration']:
            scene_path = ROOT/'tests/hrender/fixtures'/scene
        directory = out/args.phase/name
        command = [str(RUNTIME/'HRenderNew.exe'), '--headless', '--renderer', 'sspm' if variant == 'legacy' else 'sspm-game',
                   '--sampling-mode', '1', '--no-nrd', '--regenerate-every-frame', '--capture-no-raw',
                   '--width', '1920', '--height', '1080', '--frames', str(frames), '--photon-count', str(photons),
                   '--seed', str(seed), '--scene', str(scene_path), '--camera-focal-length', '66',
                   '--report', str(directory/'result.json')]
        if scene in ['historical', 'calibration']:
            command += ['--camera-target-y', '.990944', '--camera-target-z', '0']
        if variant != 'legacy':
            command += ['--game-camera-policy', {'control':'0', 'weighted':'1', 'deterministic':'2'}[variant]]
        if profile: command += ['--profile-gpu', '--benchmark-warmup', '48']
        if capture:
            command += ['--capture-dir', str(directory), '--capture-channels', CHANNELS if diagnostic else 'finalOutput']
        command += list(extra)
        jobs.append({'name': name, 'variant': variant, 'scene': scene, 'photons': photons,
                     'seed': seed, 'command': command, 'directory': str(directory),
                     'sceneSha256': hashlib.sha256(scene_path.read_bytes()).hexdigest()})

    if args.phase == 'sanity':
        for variant in ['legacy', 'control', 'weighted']:
            add(variant, variant, diagnostic=True)
        add('glass-slab', scene='QualityGlassCamera.pyscene', photons=1, diagnostic=True)
        add('total-internal-reflection', scene='QualityCameraTIR.pyscene', photons=1, diagnostic=True)
    elif args.phase == 'continuity':
        add('deterministic', 'deterministic', diagnostic=True)
        add('glass-slab', 'deterministic', scene='QualityGlassCamera.pyscene', photons=1, diagnostic=True)
        add('total-internal-reflection', 'deterministic', scene='QualityCameraTIR.pyscene', photons=1, diagnostic=True)
    elif args.phase == 'quality':
        for scene in ['historical', 'calibration']:
            for seed in [1337, 2112, 4099]:
                for variant in ['legacy', 'deterministic']:
                    add(f'{scene}-{variant}-s{seed}', variant, scene, seed=seed, diagnostic=seed == 1337)
    elif args.phase == 'performance':
        for budget in [200000, 3000000]:
            for repeat, order in enumerate([['legacy', 'deterministic', 'weighted'], ['weighted', 'legacy', 'deterministic'], ['deterministic', 'weighted', 'legacy']]):
                for variant in order:
                    add(f'p{budget}-r{repeat}-{variant}', variant, photons=budget, frames=192,
                        profile=True, capture=False, extra=['--camera-step-z', '.001'])
        for variant in ['legacy', 'deterministic']:
            add(f'uncaptured-moving-{variant}', variant, frames=384, capture=False, extra=['--camera-step-z', '.001'])
    else:
        for position in ['near', 'far']:
            for variant in ['legacy', 'deterministic']:
                add(f'{position}-{variant}', variant, extra=['--camera-offset-z', '-.4' if position == 'near' else '.4'])
        add('light-step', 'deterministic', frames=2, extra=['--light-change-at-frame', '2', '--light-scale', '.25'])
        add('water-step', 'deterministic', frames=2, extra=['--water-change-at-frame', '2', '--water-deformation', '.025'])
        add('light-cold', 'deterministic', extra=['--light-change-at-frame', '1', '--light-scale', '.25'])
        add('water-cold', 'deterministic', extra=['--water-change-at-frame', '1', '--water-deformation', '.025'])
        add('combined-step', 'deterministic', frames=2, extra=['--light-change-at-frame', '2', '--light-scale', '.25',
                                                            '--water-change-at-frame', '2', '--water-deformation', '.025'])
        add('combined-cold', 'deterministic', extra=['--light-change-at-frame', '1', '--light-scale', '.25',
                                                    '--water-change-at-frame', '1', '--water-deformation', '.025'])
        for variant in ['legacy', 'deterministic']:
            add('unchanged-'+variant, variant)
    manifest = out/(args.phase+'-commands.json')
    assert not manifest.exists(), 'This phase already has evidence; use a new stage or inspect it.'
    manifest.write_text(json.dumps(jobs, indent=2)+'\n', encoding='utf-8')
    provenance = {'executableSha256': hashlib.sha256((RUNTIME/'HRenderNew.exe').read_bytes()).hexdigest(),
                  'runtimeShaders': {str(p.relative_to(RUNTIME)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in (RUNTIME/'shaders/HRender/Shaders').rglob('*')
                                     if p.suffix in ['.slang', '.slangh']}}
    assert provenance['runtimeShaders'], 'Runtime shader provenance is missing.'
    (out/(args.phase+'-provenance.json')).write_text(json.dumps(provenance, indent=2)+'\n', encoding='utf-8')
    status = []
    for job in jobs:
        before = storage(out, args.phase)
        directory = Path(job['directory'])
        directory.mkdir(parents=True)
        print('START '+job['name'], flush=True)
        with (directory/'console.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(job['command'], cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        assert result.returncode == 0, f'{job["name"]}: see console.log'
        report = json.loads((directory/'result.json').read_text(encoding='utf-8'))
        assert report['success'] and not report['denoise'] and not report['vrEnabled']
        assert report['width'] == 1920 and report['height'] == 1080
        assert report['sspm']['generatedFrames'] == report['frames'], 'Photon generation was cached.'
        if job['variant'] != 'legacy':
            assert not report['gameS2']['radianceHistory'] and not report['gameS2']['imageDenoising']
        after = storage(out, args.phase)
        status.append({'case': job['name'], 'exitCode': result.returncode, 'storageBefore': before, 'storageAfter': after})
        (out/(args.phase+'-status.json')).write_text(json.dumps(status, indent=2)+'\n', encoding='utf-8')
        print('DONE '+job['name']+f' | stage {after["stageBytes"]/2**20:.1f} MiB', flush=True)


if __name__ == '__main__':
    main()
