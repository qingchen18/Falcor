"""Bounded single-frame photon sampling ablations and interleaved GPU timings."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT/'build/windows-vs2022/bin/Release'
VARIANTS = {'reference': (.3, 0, 0), 'retention60': (.6, 0, 0), 'retention100': (1, 0, 0),
            'rr1': (1, 1, 0), 'rr2': (1, 2, 0), 'strata': (1, 0, 1), 'balanced': (1, 1, 1)}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def storage(out, phase):
    total = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    batch = sum(p.stat().st_size for p in (out/phase).rglob('*') if p.is_file()) if (out/phase).exists() else 0
    assert total < 768*2**20 and batch < 512*2**20, 'Summarize and prune this stage before further acquisition.'
    free = {d: shutil.disk_usage(d+'/').free for d in ['D:', 'E:']}
    assert free['D:'] > 12*2**30 and free['E:'] > 8*2**30
    return {'stageBytes': total, 'batchBytes': batch, 'freeBytes': free}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['sweep', 'performance', 'final', 'contracts', 'matched'], required=True)
    p.add_argument('--candidate', choices=VARIANTS, default='balanced')
    p.add_argument('--variants', nargs='+', choices=VARIANTS)
    p.add_argument('--matched-photons', type=int, default=2900000)
    a = p.parse_args()
    assert 0 < a.matched_photons <= 16000000
    out = a.output.resolve()
    assert (out/'source-before.zip').exists()
    assert not (out/(a.phase+'-commands.json')).exists(), 'Refuse to overwrite previous runs.'
    jobs = []

    def add(name, variant, component='both', seed=1337, frames=1, photons=3000000,
            profile=False, capture=True, scene=None, extra=(), windowed=False):
        directory = out/a.phase/name
        retention, rr, strata = VARIANTS[variant]
        command = [str(RUNTIME/'HRenderNew.exe'), '--headless', '--renderer', 'sspm-game',
            '--game-camera-policy', '2', '--sampling-mode', '1', '--no-nrd', '--regenerate-every-frame',
            '--game-global-retention', str(retention), '--game-roulette-mode', str(rr), '--game-emission-strata', str(strata),
            '--width', '1920', '--height', '1080', '--frames', str(frames), '--photon-count', str(photons), '--seed', str(seed),
            '--camera-focal-length', '66', '--report', str(directory/'result.json')]
        scene_path = ROOT/'data/HRender/scenes/water-caustic/waterCaustic.pyscene'
        if scene is not None:
            scene_path = ROOT/scene
        else:
            command += ['--camera-target-y', '.990944', '--camera-target-z', '0']
        command += ['--scene', str(scene_path)]
        if windowed:
            command.remove('--headless')
        if component != 'both':
            command += ['--'+component+'-only']
        if profile:
            command += ['--profile-gpu', '--benchmark-warmup', '48']
        if capture:
            command += ['--capture-no-raw', '--capture-channels', 'finalOutput', '--capture-dir', str(directory)]
        command += list(extra)
        jobs.append({'name': name, 'variant': variant, 'component': component, 'seed': seed, 'photons': photons,
                     'frames': frames, 'settings': [retention, rr, strata], 'windowed': windowed, 'command': command,
                     'sceneSha256': sha(scene_path), 'directory': str(directory)})

    if a.phase == 'sweep':
        for seed in [1337, 2112, 4099]:
            for variant in a.variants or VARIANTS:
                add(f'{variant}-global-s{seed}', variant, 'global', seed)
            for variant in ['reference', 'strata', 'balanced']:
                add(f'{variant}-caustic-s{seed}', variant, 'caustic', seed)
        add('reference-both', 'reference')
        add('rr1-caustic-control', 'rr1', 'caustic')
    elif a.phase == 'performance':
        variants = a.variants or ['reference', 'retention100', 'strata', 'balanced', 'rr2']
        for repeat in range(3):
            order = variants[repeat:]+variants[:repeat]
            for variant in order:
                add(f'r{repeat}-{variant}', variant, frames=192, profile=True, capture=False,
                    extra=['--camera-step-z', '.001'])
        for variant in ['reference', a.candidate]:
            add('uncaptured-'+variant, variant, frames=384, capture=False, extra=['--camera-step-z', '.001'])
        for variant in ['reference', a.candidate]:
            add('windowed-'+variant, variant, frames=384, capture=False, windowed=True, extra=['--camera-step-z', '.001'])
    elif a.phase == 'final':
        for seed in [1337, 2112, 4099]:
            for variant in ['reference', a.candidate]:
                add(f'{variant}-both-s{seed}', variant, seed=seed)
        for position, z in [('near', '-.4'), ('far', '.4')]:
            for variant in ['reference', a.candidate]:
                add(f'{position}-{variant}', variant, extra=['--camera-offset-z', z])
    elif a.phase == 'matched':
        for repeat in range(3):
            order = ['reference', a.candidate] if repeat % 2 == 0 else [a.candidate, 'reference']
            for variant in order:
                add(f'r{repeat}-{variant}', variant, frames=192, profile=True, capture=False,
                    photons=3000000 if variant == 'reference' else a.matched_photons,
                    extra=['--camera-step-z', '.001'])
        for seed in [1337, 2112, 4099]:
            add(f'{a.candidate}-both-s{seed}', a.candidate, seed=seed, photons=a.matched_photons)
    else:
        for scene in ['QualityLambertPlane.pyscene', 'RealtimeLambertTessellated.pyscene', 'AdaptiveThinSheetBacklight.pyscene']:
            for variant in ['reference', a.candidate]:
                add(scene.removesuffix('.pyscene')+'-'+variant, variant, photons=200000,
                    scene='tests/hrender/fixtures/'+scene)
        for variant in ['reference', a.candidate]:
            add('light-step-'+variant, variant, frames=2, extra=['--light-change-at-frame', '2', '--light-scale', '.25'])
            add('light-cold-'+variant, variant, extra=['--light-change-at-frame', '1', '--light-scale', '.25'])
        for photons in [1, 17, 65537]:
            add(f'non-square-{photons}', a.candidate, photons=photons,
                scene='tests/hrender/fixtures/QualityLambertPlane.pyscene')
    save(out/(a.phase+'-commands.json'), jobs)
    source_hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in (ROOT/'Source/HRender').rglob('*') if p.is_file()}
    executable = sha(RUNTIME/'HRenderNew.exe')
    save(out/(a.phase+'-provenance.json'), {'executableSha256': executable, 'sourceHashes': source_hashes})
    statuses = []
    for job in jobs:
        before = storage(out, a.phase)
        directory = Path(job['directory'])
        directory.mkdir(parents=True)
        print('START '+job['name'], flush=True)
        with (directory/'console.log').open('w', encoding='utf-8') as log:
            run = subprocess.run(job['command'], cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        assert run.returncode == 0, f'{job["name"]}: see console.log'
        r = load(directory/'result.json')
        assert r['success'] and (r['width'], r['height']) == (1920, 1080)
        assert not r['denoise'] and not r['vrEnabled'] and not r['photonNoiseReduction']['imageDenoising']
        assert not r['photonNoiseReduction']['radianceHistory'] and r['sspm']['generatedFrames'] == job['frames']
        q = r['photonNoiseReduction']
        assert abs(q['globalRetention']-job['settings'][0]) < 1e-6
        assert [q['rouletteMode'], int(q['stratifiedEmission'])] == job['settings'][1:]
        after = storage(out, a.phase)
        statuses.append({'case': job['name'], 'returnCode': run.returncode, 'before': before, 'after': after})
        save(out/(a.phase+'-status.json'), statuses)
        print('DONE '+job['name']+f' | {after["stageBytes"]/2**20:.1f} MiB', flush=True)
    assert sha(RUNTIME/'HRenderNew.exe') == executable
    assert {p.relative_to(ROOT).as_posix(): sha(p) for p in (ROOT/'Source/HRender').rglob('*') if p.is_file()} == source_hashes


if __name__ == '__main__':
    main()
