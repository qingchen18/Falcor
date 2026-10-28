"""Bounded GPU integration checks for the feature delivery sequence; no captures by default."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--exe', type=Path, default=ROOT/'build/windows-vs2022/bin/Release/HRenderNew.exe')
    p.add_argument('--output', type=Path, default=ROOT/'build/delivery-smoke')
    p.add_argument('--phase', choices=['foundation','camera','sspm','rtpm','tooling','v5','v6-reference','v6-fast','quality','realtime','bsdf','game','all'], default='foundation')
    a = p.parse_args()
    exe = a.exe.resolve()
    out = a.output.resolve()/a.phase
    out.mkdir(parents=True, exist_ok=True)
    water = ROOT/'data/HRender/scenes/water-caustic/waterCaustic.pyscene'
    phases = {
        'foundation': [('clear', ['--clear-only','--frames','2']),
                       ('material-lifecycle', ['--self-test','--exercise-lifecycle','--frames','8'])],
        'camera': [('vbuffer',['--renderer','vbuffer','--scene',str(water),'--frames','2'])],
        'sspm': [('sspm',['--renderer','sspm','--scene',str(water),'--frames','2'])],
        'rtpm': [('rtpm',['--renderer','rtpm','--scene',str(water),'--frames','2']),
                 ('photon-as',['--clear-only','--as-probe','--frames','2']),
                 ('legacy-nrd',['--renderer','sspm','--scene',str(water),'--frames','2'])],
        'tooling': [('profiled-sspm',['--renderer','sspm','--scene',str(water),'--frames','12',
                                    '--profile-gpu','--benchmark-warmup','2','--regenerate-every-frame','--camera-step-x','.001'])],
        'v5': [('v5',['--renderer','sspm-adaptive','--scene',str(water),'--frames','2','--regenerate-every-frame'])],
        'v6-reference': [('v6-reference',['--renderer','sspm-v6','--scene',str(water),'--frames','2',
                                        '--reference-photon-traversal','--legacy-camera-sampling','--regenerate-every-frame'])],
        'v6-fast': [('v6-fast',['--renderer','sspm-v6','--scene',str(water),'--frames','2',
                              '--v6-aux-cell-bins','--legacy-camera-sampling','--regenerate-every-frame'])],
        'quality': [('quality',['--renderer','sspm-quality','--scene',str(ROOT/'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'),
                               '--frames','2','--quality-no-accumulate','--quality-no-filter','--quality-no-temporal'])],
        'realtime': [('realtime',['--renderer','sspm-realtime','--scene',str(ROOT/'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'),
                                 '--frames','2','--realtime-mode','0'])],
        'bsdf': [('weighted-camera',['--renderer','sspm-realtime','--scene',str(water),'--frames','2','--realtime-mode','0','--realtime-camera-policy','3'])],
        'game': [('game',['--renderer','sspm-game','--scene',str(water),'--frames','2','--game-camera-policy','2']),
                 ('glass',['--renderer','sspm-game','--scene',str(ROOT/'tests/hrender/fixtures/QualityGlassCamera.pyscene'),
                           '--frames','1','--game-camera-policy','1']),
                 ('tir',['--renderer','sspm-game','--scene',str(ROOT/'tests/hrender/fixtures/QualityCameraTIR.pyscene'),
                         '--frames','1','--game-camera-policy','2'])],
    }
    jobs = [job for values in phases.values() for job in values] if a.phase == 'all' else phases[a.phase]
    env = dict(os.environ, FALCOR_DEVMODE='0', PYTHONIOENCODING='utf-8')
    rows = []
    for name, flags in jobs:
        report = out/(name+'.json')
        report.unlink(missing_ok=True)
        command = [str(exe),'--headless',*([] if name == 'legacy-nrd' else ['--no-nrd']),
                   '--width','1920','--height','1080','--photon-count','100000','--seed','1337','--report',str(report),*flags]
        print('START '+name, flush=True)
        with (out/(name+'.log')).open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=exe.parent, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        assert result.returncode == 0, f'{name}: exit {result.returncode}; inspect {out/(name+".log")}'
        data = json.loads(report.read_text(encoding='utf-8'))
        assert data['success'] and not data['vrEnabled']
        if name != 'material-lifecycle': assert (data['width'],data['height']) == (1920,1080)
        else: assert data['resourceProbe']['passed'] and data['materialProbe']['passed'] and data['lifecycleCompleted']
        if name == 'photon-as': assert data['photonAsProbe']['passed']
        if name == 'legacy-nrd': assert data['denoise'] and data['nrdHistoryResets'] > 0
        if name == 'vbuffer': assert data['vbuffer']['terminalHits'] > 0 and data['vbuffer']['nonfinite'] == 0
        if name == 'profiled-sspm':
            assert len(data['performance']['timingFrames']) == 12 and data['sspm']['generatedFrames'] == 12
        if name == 'game':
            assert data['sspm']['generatedFrames'] == 2 and data['vbuffer']['rejectedSamples'] == 0
            assert not data['denoise'] and not data['gameS2']['radianceHistory'] and not data['gameS2']['imageDenoising']
        rows.append({'name':name,'passed':True,'command':command,'executableSha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
                     'renderer':data['renderer'],'width':data['width'],'height':data['height'],'report':str(report)})
        (out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
        print('PASS '+name, flush=True)


if __name__ == '__main__': main()
