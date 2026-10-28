"""Serial, reproducible RT0-RT2 acquisition. Each case keeps its own raw evidence."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CHANNELS = 'finalOutput,qualityRaw,qualityCaustic,qualityGlobal,qualityDiagnostic'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--phase', choices=['quality', 'contracts', 'performance', 'videos'], required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    commands = []

    def case(name, mode=2, seed=1337, frames=1, scene=None, extra=(), profile=False, capture=True):
        command = [sys.executable, str(ROOT/'tests/hrender/run_quality_case.py'),
            '--output', str(out/name), '--renderer', 'sspm-realtime', '--frames', str(frames),
            '--warmup', '32' if frames>=256 else '0', '--capture-frames', '', '--seed', str(seed)]
        if scene: command += ['--scene', str(ROOT/'tests/hrender/fixtures'/scene)]
        if profile: command.append('--profile')
        if not capture: command.append('--no-capture')
        command += ['--extra', '--realtime-mode', str(mode), '--quality-radius-c', '.015',
                    '--quality-radius-g', '.05', '--capture-channels', CHANNELS, *extra]
        commands.append((name, command))

    if args.phase == 'quality':
        for seed in [1337,2112,4099]:
            for mode, label in [(0,'rt1'),(1,'strata'),(2,'rt2')]:
                case(f'{label}-quality-s{seed}', mode, seed)
    elif args.phase == 'contracts':
        for seed in [1337,2112,4099]:
            case(f'lambert-s{seed}', seed=seed, scene='QualityLambertPlane.pyscene',
                 extra=['--camera-target-y','0','--camera-target-z','0'])
        for label, scene in [('tessellated','RealtimeLambertTessellated.pyscene'),
                             ('occlusion','RealtimeLambertOcclusion.pyscene'),
                             ('thinwall','AdaptiveThinSheetBacklight.pyscene')]:
            case(label,scene=scene,extra=['--camera-target-y','0','--camera-target-z','0'])
        case('motion-sequence',frames=2,extra=['--camera-step-z','.02'])
        case('motion-cold',extra=['--camera-offset-z','.02','--realtime-sample-offset','1'])
        case('light-step',frames=2,extra=['--light-change-at-frame','2','--light-scale','.25'])
        case('light-cold',extra=['--light-change-at-frame','1','--light-scale','.25','--realtime-sample-offset','1'])
        case('water-step',frames=2,extra=['--water-change-at-frame','2','--water-deformation','.025'])
        case('water-cold',extra=['--water-change-at-frame','1','--water-deformation','.025','--realtime-sample-offset','1'])
    elif args.phase == 'performance':
        # Interleave modes; synchronized GPU timings are explicitly distinct from uncaptured FPS.
        for repeat in range(3):
            for mode in [(0,1,2),(2,0,1),(1,2,0)][repeat]:
                case(f'profile-r{repeat}-m{mode}',mode,frames=256,profile=True,capture=False)
        for mode in range(3):
            case(f'uncaptured-moving-m{mode}',mode,frames=256,capture=False,extra=['--camera-step-z','.001'])
    else:
        for variant in ['v6','r20-raw','r20-dynamic','rt1','strata','footprints']:
            commands.append((f'video-{variant}',[sys.executable,str(ROOT/'tests/hrender/record_realtime_dolly.py'),
                '--output',str(out/f'video-{variant}'),'--variant',variant]))

    manifest = out/f'{args.phase}-commands.json'
    assert not manifest.exists(), 'Use a fresh phase output directory; failed attempts are retained'
    manifest.write_text(json.dumps(commands,indent=2)+'\n',encoding='utf-8')
    results=[]
    for name, command in commands:
        print(f'START {name}',flush=True)
        with (out/f'{name}.runner.log').open('w',encoding='utf-8') as log:
            p=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        results.append({'case':name,'exitCode':p.returncode})
        (out/f'{args.phase}-status.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
        print(f'END {name}: {p.returncode}',flush=True)
        if p.returncode: return p.returncode
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
