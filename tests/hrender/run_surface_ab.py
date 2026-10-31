"""Bounded A/B verification; freeze the existing dirty Balanced implementation first."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT/'build/windows-vs2022/bin/Release'

def load(p):
    return json.loads(p.read_text(encoding='utf-8'))

def save(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def storage(out):
    size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    assert size < 768*2**20
    assert shutil.disk_usage('D:/').free > 12*2**30 and shutil.disk_usage('E:/').free > 8*2**30
    return size

def command(directory, *, frames=1, scene=None, photons=3000000, seed=1337, extra=(), capture=True):
    cmd=[str(RUNTIME/'HRenderNew.exe'), '--headless', '--renderer', 'sspm-game',
        '--game-camera-policy', '2', '--sampling-mode', '1', '--no-nrd', '--regenerate-every-frame',
        '--game-global-retention', '1', '--game-roulette-mode', '1', '--game-emission-strata', '1',
        '--width', '1920', '--height', '1080', '--photon-count', str(photons), '--seed', str(seed),
        '--frames', str(frames), '--camera-focal-length', '66', '--report', str(directory/'result.json')]
    if scene is None:
        scene='data/HRender/scenes/water-caustic/waterCaustic.pyscene'
        cmd += ['--camera-target-y', '.990944', '--camera-target-z', '0']
    cmd += ['--scene', str(ROOT/scene), *extra]
    if capture:
        cmd += ['--capture-no-raw', '--capture-channels', 'finalOutput', '--capture-dir', str(directory)]
    return cmd

def run(out, name, cmd):
    storage(out)
    d=out/name
    d.mkdir(parents=True)
    print('START '+name, flush=True)
    save(d/'command.json', cmd)
    with (d/'console.log').open('w', encoding='utf-8') as log:
        proc=subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, timeout=300)
    assert proc.returncode == 0, d
    r=load(d/'result.json')
    assert r['success'] and (r['width'], r['height']) == (1920,1080)
    assert not r['denoise'] and not r['vrEnabled'] and not r.get('photonNoiseReduction',{}).get('radianceHistory',False)
    print('DONE '+name+f' | {storage(out)/2**20:.1f} MiB', flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['prepare','normalize','a-smoke','a-performance','b-smoke','b-layered','b-profile','b-cached','b-performance','b-probe','b-extras'], required=True)
    p.add_argument('--label')
    p.add_argument('--surface',type=int,choices=[0,1,2,3,4],default=4)
    a=p.parse_args()
    out=a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.label:
        assert a.phase in ['b-cached','b-performance','b-probe'] and all(c in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in a.label)
    if a.phase == 'normalize':
        for item in load(out/'before.json')['files']:
            if item['lf'] and item['lf'] == item['crlf']:
                f=ROOT/item['path']; b=f.read_bytes()
                normalized=b.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
                if b != normalized:
                    f.write_bytes(normalized)
                assert f.read_bytes().startswith(b'\xef\xbb\xbf') == item['bom']
        return
    if a.phase != 'prepare':
        provenance=out/((a.label or a.phase)+'-provenance.json')
        assert not provenance.exists()
        hashes={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'Source/HRender').rglob('*') if p.is_file()}
        save(provenance,{'executableSha256':sha(RUNTIME/'HRenderNew.exe'),'sourceHashes':hashes})
        if a.phase == 'a-smoke':
            for mode in [1,0,2]:
                name=f'a-smoke-mode{mode}'
                run(out,name,command(out/name,extra=['--game-statistics-mode',str(mode),'--profile-gpu']))
        elif a.phase == 'a-performance':
            for repeat in range(3):
                order=[0,1,2][repeat:]+[0,1,2][:repeat]
                for mode in order:
                    name=f'a-performance-r{repeat}-mode{mode}'
                    run(out,name,command(out/name,frames=192,capture=False,
                        extra=['--game-statistics-mode',str(mode),'--profile-gpu','--benchmark-warmup','48','--camera-step-z','.001']))
            for mode in [1,0,2]:
                name=f'a-unprofiled-mode{mode}'
                run(out,name,command(out/name,frames=384,capture=False,
                    extra=['--game-statistics-mode',str(mode),'--camera-step-z','.001']))
        elif a.phase == 'b-smoke':
            for label,scene,photons in [('water',None,3000000),
                ('thin','tests/hrender/fixtures/AdaptiveThinSheetBacklight.pyscene',200000),
                ('plane','tests/hrender/fixtures/QualityLambertPlane.pyscene',200000)]:
                for variant,surface,independent in [('reference',0,False),('deposits',1,False),('checked',2,False),('independent',2,True)]:
                    name=f'b-smoke-{label}-{variant}'
                    extra=['--game-statistics-mode','1','--game-surface-mode',str(surface)]
                    if independent: extra+=['--game-independent-deposit']
                    run(out,name,command(out/name,scene=scene,photons=photons,extra=extra))
        elif a.phase == 'b-layered':
            for label,scene,photons in [('water',None,3000000),
                ('thin','tests/hrender/fixtures/AdaptiveThinSheetBacklight.pyscene',200000),
                ('plane','tests/hrender/fixtures/QualityLambertPlane.pyscene',200000)]:
                name=f'b-layered-{label}'
                run(out,name,command(out/name,scene=scene,photons=photons,
                    extra=['--game-statistics-mode','1','--game-surface-mode','3','--game-independent-deposit']))
        elif a.phase == 'b-profile':
            for surface,stats in [(0,1),(1,0),(2,0),(3,0)]:
                name=f'b-profile-surface{surface}'
                run(out,name,command(out/name,frames=192,capture=False,
                    extra=['--game-statistics-mode',str(stats),'--game-surface-mode',str(surface),
                        '--game-independent-deposit','--profile-gpu','--benchmark-warmup','48','--camera-step-z','.001']))
        elif a.phase == 'b-probe':
            for label,scene,photons in [('water',None,3000000),
                ('thin','tests/hrender/fixtures/AdaptiveThinSheetBacklight.pyscene',200000)]:
                name=(a.label or 'b-probe')+'-'+label
                run(out,name,command(out/name,scene=scene,photons=photons,
                    extra=['--game-statistics-mode','1','--game-surface-mode',str(a.surface),'--game-independent-deposit']))
        elif a.phase == 'b-cached':
            cases=[('water',None,3000000,3,True),('water-reference',None,3000000,0,False),
                ('thin','AdaptiveThinSheetBacklight.pyscene',200000,3,True),
                ('plane','QualityLambertPlane.pyscene',200000,3,True),
                ('tessellated','RealtimeLambertTessellated.pyscene',200000,3,True),
                ('arrival-flat','SurfaceArrivalFlat.pyscene',200000,3,True),
                ('arrival-bent','SurfaceArrivalBent.pyscene',200000,3,True),
                ('arrival-coupled','SurfaceArrivalBent.pyscene',200000,3,False),
                ('occlusion','RealtimeLambertOcclusion.pyscene',200000,3,True),
                ('split','AdaptiveSplitSurface.pyscene',200000,3,True),
                ('split-reference','AdaptiveSplitSurface.pyscene',200000,0,False)]
            for label,scene,photons,surface,independent in cases:
                if surface: surface=a.surface
                name=(a.label or 'b-cached')+'-'+label
                scene='tests/hrender/fixtures/'+scene if scene else None
                extra=['--game-statistics-mode','1','--game-surface-mode',str(surface)]
                if independent: extra+=['--game-independent-deposit']
                run(out,name,command(out/name,scene=scene,photons=photons,extra=extra))
        elif a.phase == 'b-extras':
            name='b-extras-plane-mode2'
            run(out,name,command(out/name,scene='tests/hrender/fixtures/QualityLambertPlane.pyscene',photons=200000,
                extra=['--game-surface-mode','2','--game-independent-deposit']))
            for seed in [2112,4099]:
                for surface in [0,4]:
                    name=f'b-extras-seed{seed}-surface{surface}'
                    extra=['--game-surface-mode',str(surface)]
                    if surface: extra+=['--game-independent-deposit']
                    run(out,name,command(out/name,seed=seed,extra=extra))
            for label,z in [('near','-.4'),('far','.4')]:
                for surface in [0,4]:
                    name=f'b-extras-{label}-surface{surface}'
                    extra=['--game-surface-mode',str(surface),'--camera-offset-z',z]
                    if surface: extra+=['--game-independent-deposit']
                    run(out,name,command(out/name,extra=extra))
            for kind in ['light','water']:
                for label,frames in [('step',2),('cold',1)]:
                    name=f'b-extras-{kind}-{label}'
                    extra=['--game-surface-mode','4','--game-independent-deposit',f'--{kind}-change-at-frame',str(frames)]
                    run(out,name,command(out/name,frames=frames,extra=extra))
            for repeat in range(3):
                order=[0,4] if repeat%2==0 else [4,0]
                for surface in order:
                    name=f'b-extras-window-r{repeat}-surface{surface}'
                    extra=['--game-surface-mode',str(surface),'--camera-step-z','.001']
                    if surface: extra+=['--game-independent-deposit']
                    cmd=command(out/name,frames=384,capture=False,extra=extra)
                    cmd.remove('--headless')
                    run(out,name,cmd)
            for surface in [0,4]:
                name=f'b-extras-water-motion-surface{surface}'
                extra=['--game-surface-mode',str(surface),'--camera-step-z','-.001',
                    '--water-change-at-frame','1','--water-motion','--profile-gpu','--benchmark-warmup','24']
                if surface:extra+=['--game-independent-deposit']
                run(out,name,command(out/name,frames=120,capture=False,extra=extra))
            name='b-extras-classic'
            d=out/name
            cmd=[str(RUNTIME/'HRenderNew.exe'),'--headless','--renderer','sspm','--no-nrd',
                '--width','1920','--height','1080','--frames','2','--photon-count','200000',
                '--scene',str(ROOT/'tests/hrender/fixtures/QualityLambertPlane.pyscene'),
                '--report',str(d/'result.json')]
            run(out,name,cmd)
        else:
            for repeat in range(3):
                variants=[(0,1),(a.surface,0),(a.surface,1)]
                for surface,stats in variants[repeat:]+variants[:repeat]:
                    name=f'{a.label or "b-performance"}-r{repeat}-surface{surface}-stats{stats}'
                    extra=['--game-surface-mode',str(surface),'--game-statistics-mode',str(stats),
                        '--profile-gpu','--benchmark-warmup','48','--camera-step-z','.001']
                    if surface: extra+=['--game-independent-deposit']
                    run(out,name,command(out/name,frames=192,capture=False,extra=extra))
        assert sha(RUNTIME/'HRenderNew.exe') == load(provenance)['executableSha256']
        assert hashes == {p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'Source/HRender').rglob('*') if p.is_file()}
        return
    assert not (out/'before.json').exists()
    old=load(Path('E:/HRenderResults/SSPM-Noise-20261029/after.json'))
    assert sha(RUNTIME/'HRenderNew.exe') == old['executableSha256']
    files=[p for p in (ROOT/'Source/HRender').rglob('*') if p.is_file()]
    files += [ROOT/p for p in ['历史启动入口/01-S2-初始对照.bat','tools/start-hrender.bat','tools/run-sspm-game.ps1','README-HRenderNew.md',
        'docs/optimization/SSPM-Next-Optimization-Plan.md','tests/hrender/run_photon_noise.py','tests/hrender/analyze_photon_noise.py']]
    entries=[]
    with zipfile.ZipFile(out/'source-before.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in files:
            b=f.read_bytes()
            entries.append({'path':f.relative_to(ROOT).as_posix(),'sha256':sha(f),'crlf':b.count(b'\r\n'),
                            'lf':b.count(b'\n'),'bom':b.startswith(b'\xef\xbb\xbf')})
            z.write(f, f.relative_to(ROOT).as_posix())
    shutil.copy2(RUNTIME/'HRenderNew.exe', out/'balanced-before.exe')
    save(out/'before.json', {'files':entries,'executableSha256':sha(RUNTIME/'HRenderNew.exe'),
        'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        'priorEvidence':'E:/HRenderResults/SSPM-Noise-20261029','storageBytes':storage(out)})
    for name, scene, photons in [('before-water',None,3000000),
        ('before-plane','tests/hrender/fixtures/QualityLambertPlane.pyscene',200000),
        ('before-thin','tests/hrender/fixtures/AdaptiveThinSheetBacklight.pyscene',200000)]:
        run(out,name,command(out/name,scene=scene,photons=photons))

if __name__=='__main__':
    main()
