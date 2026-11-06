"""G：本帧精确无彩色通量专用路径；完整 RGB 自动回退。"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from run_world_footprint_f import flags, box
from run_surface_flux_c1 import run, save
from run_surface_boundary_c2 import clear_rolling
from analyze_images import read, srgb

POSES = {
    'outside': ((-2.7925,1.0126,5.713),(-2.3618,.9996,4.8106)),
    'water-up': ((.1633,.3741,.9478),(-.1533,.8752,.1424)),
    'floor': ((.62,.47,.74),(-.18,.01,-.78)),
    'close-wall': ((-.6897,1.0868,-.4628),(-1.1025,1.1135,-1.3733)),
}


def mode_name(mode):
    return {1:'F',2:'G',3:'capacity-control'}[mode]


def options(mode):
    return flags(mode)


def scene(out, pose):
    if pose == 'nearbox':
        return box(out)
    if pose in POSES:
        from run_adaptive_guiding import fixture
        return fixture(out,pose,*POSES[pose])
    return 'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'


def settings(mode, pose):
    return options(mode) + (['--camera-target-y', '.990944', '--camera-target-z', '0'] if pose == 'front' else [])


def verify(report, mode):
    assert report['gameS2']['worldFootprint'] == mode and report['photonMaxBounces'] == 24
    assert report['photonCount'] == 2600000 and report['photonSequence'] == 2
    assert not report['referenceFilmMean']['enabled']
    assert not report['photonNoiseReduction']['imageDenoising']
    assert not report['photonNoiseReduction']['radianceHistory']
    assert not report['denoise'] and not report['vrEnabled']
    if mode>=2:
        assert report['surfaceBoundary']['beamRecordsOverflow']==0


def profile(out, modes):
    summary = {}
    for pose in ['front', 'nearbox']:
        for mode in modes:
            label = f'{mode_name(mode)}-{pose}'
            report, _ = run(out, label, scene=scene(out, pose), frames=80, capture=False,
                extra=settings(mode, pose)+['--profile-gpu', '--benchmark-warmup', '16'])
            verify(report, mode)
            rows = [x for x in report['performance']['sspmStages'] if x['frame'] > 16]
            value = {k: float(np.median([x[k] for x in rows])) for k in rows[0] if k.endswith('Ms')}
            value['sumMs'] = float(np.median([sum(v for k,v in x.items() if k.endswith('Ms')) for x in rows]))
            value['beam'] = {k: float(np.median([x['worldBeamSubstages'][k] for x in rows]))
                             for k in rows[0]['worldBeamSubstages']}
            summary[label] = value
            save(out/'profile.json', summary)
            print(label, value, flush=True)


def parity(out, modes):
    assert len(modes)==2 and modes[-1]==2
    summary = {}
    for pose in ['front', 'nearbox', *POSES]:
        pair = []
        for mode in modes:
            label = f'{mode_name(mode)}-{pose}'
            report, temp = run(out, label, scene=scene(out, pose), extra=settings(mode, pose))
            verify(report, mode)
            rgb = read(temp/'finalOutput.exr')
            assert np.isfinite(rgb).all() and rgb.min() >= 0
            pair.append(rgb)
            Image.fromarray(srgb(rgb)).save(out/(label+'.jpg'),quality=95,subsampling=0)
            clear_rolling(out)
        before, after = [x.astype('f8') for x in pair]
        delta = after-before
        summary[pose] = {'relativeL2': float(np.linalg.norm(delta)/np.linalg.norm(before)),
            'maxAbs': float(np.abs(delta).max()), 'meanRGBChange': delta.mean(axis=(0,1)).tolist(),
            'relativeMeanChange': float(abs(delta.mean())/max(before.mean(),1e-12)),
            'newZeroPixels': int(((before.max(-1)>1e-7)&(after.max(-1)<=1e-7)).sum())}
        save(out/'parity.json', summary)
        print(pose, summary[pose], flush=True)
        # 无优化的足量容量对照自身重复误差为 0.0392%，旧 F 为 0.0465%。
        # 使用既有重复波动约两倍的 0.12% L2 上界，另约束均值及新黑洞；不宣称位级相同。
        assert summary[pose]['newZeroPixels'] == 0
        assert summary[pose]['relativeL2'] < .0012, summary[pose]
        assert summary[pose]['relativeMeanChange'] < .0001, summary[pose]


def fallback(out,modes):
    from run_adaptive_guiding import fixture
    from run_caustic_footprint_d import POSE
    import json
    view=fixture(out,'colored-light',tuple(POSE['position']),tuple(POSE['target']),up=tuple(POSE['up']),
        extra_lines=["colored=PointLight('G colored fallback')",'colored.intensity=float3(5,2,1)',
                     'colored.position=float3(.2,1.9,0)','sceneBuilder.addLight(colored)'])
    images=[];states={}
    for mode in modes:
        label=mode_name(mode)
        report,temp=run(out,label,scene=view,frames=2,
            extra=options(mode)+['--light-change-at-frame','2','--light-scale','0','--capture-frames','1'])
        verify(report,mode)
        first=json.loads((temp/'frame-1/result.json').read_text(encoding='utf-8'))
        images.append([read(temp/'frame-1/finalOutput.exr'),read(temp/'finalOutput.exr')])
        if mode==2:
            states={'before':first['surfaceBoundary']['exactMonochromeFlux'],
                    'after':report['surfaceBoundary']['exactMonochromeFlux']}
            assert not states['before']['enabled'] and states['before']['colorRecords']>0
            assert states['after']['enabled'] and states['after']['colorRecords']==0
        Image.fromarray(srgb(images[-1][0])).save(out/(label+'-colored.jpg'),quality=95,subsampling=0)
        clear_rolling(out)
    errors=[float(np.abs(images[0][i]-images[1][i]).max()) for i in range(2)]
    relative=[float(np.linalg.norm(images[0][i].astype('f8')-images[1][i])/max(np.linalg.norm(images[0][i].astype('f8')),1e-20)) for i in range(2)]
    save(out/'fallback.json',{'states':states,'maxAbsRgbPerFrame':errors,'relativeL2PerFrame':relative})
    assert max(errors)<1e-4 and max(relative)<2e-5,(errors,relative)
    print(states,errors,flush=True)


def repeatability(out,modes):
    summary={}
    for mode in modes:
        pair=[]; counts=[]
        for repeat in range(2):
            label=f'{mode_name(mode)}-{repeat}'
            report,temp=run(out,label,scene=scene(out,'front'),extra=settings(mode,'front'))
            verify(report,mode)
            pair.append(read(temp/'finalOutput.exr'))
            counts.append({k:v for k,v in report['surfaceBoundary'].items() if k.startswith('beamRecords')})
            clear_rolling(out)
        a,b=[x.astype('f8') for x in pair]
        summary[str(mode)]={'relativeL2':float(np.linalg.norm(a-b)/np.linalg.norm(a)),
            'maxAbs':float(np.abs(a-b).max()),'records':counts}
        save(out/'repeatability.json',summary)
        print(mode,summary[str(mode)],flush=True)


def performance(out, modes):
    for repeat in range(2):
        directory=out/str(repeat)
        directory.mkdir(exist_ok=True)
        profile(directory,modes if repeat==0 else modes[::-1])


def contracts(out, modes):
    from run_view_stability_d import dynamic_scene
    mode=modes[-1]
    def check(report,unused=None): verify(report,mode)
    dynamic_scene(out,settings_override=options(mode),verify_override=check)
    report,_=run(out,'lifecycle',scene=box(out),frames=8,capture=False,
                 extra=options(mode)+['--exercise-lifecycle'])
    verify(report,mode)
    assert report['lifecycleCompleted']
    save(out/'contracts.json',{'lifecycleCompleted':True})


def motion(out,modes):
    from run_view_stability_d import capture
    for mode in modes:
        def check(report,unused): verify(report,mode)
        capture(out,mode_name(mode),['inside-turn','inside-translate','far-to-near'],
                settings_override=options(mode),verify_override=check)


def windows(out,modes,poses=('front','nearbox')):
    from run_caustic_footprint_d import POSE
    summary=json.loads((out/'windows.json').read_text(encoding='utf-8')) if (out/'windows.json').exists() else {}
    expected={'front':((0.,.990944,6.83879),(0.,.990944,0.)),
              'nearbox':(POSE['position'],POSE['target'])}
    for pose in poses:
        for mode in modes:
            label=f'{mode_name(mode)}-{pose}'
            report,temp=run(out,label,scene=scene(out,pose),frames=320,capture=True,window=True,
                extra=settings(mode,pose)+['--benchmark-warmup','64'])
            verify(report,mode)
            # 可交互窗口可能收到输入；机位发生变化的运行不能混入同机位性能对照。
            for field,value in zip(('position','target'),expected[pose]):
                assert np.allclose(report['camera'][field],value,rtol=0,atol=1e-5), (label,report['camera'])
            rows=[x['appFrameMs'] for x in report['performance']['appFrameIntervals'] if x['completedFrame']>64]
            summary[label]={'medianMs':float(np.median(rows)),'p95Ms':float(np.quantile(rows,.95)),
                            'fpsFromMedian':float(1000/np.median(rows)),'samples':len(rows),
                            'records':{k:v for k,v in report['surfaceBoundary'].items() if k.startswith('beamRecords')}}
            Image.fromarray(srgb(read(temp/'finalOutput.exr'))).save(out/(label+'.jpg'),quality=95,subsampling=0)
            clear_rolling(out)
            save(out/'windows.json',summary)
            print(label,summary[label],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=['profile','parity','performance','contracts','motion','windows','fallback','repeatability'], required=True)
    parser.add_argument('--modes', nargs='+', type=int, choices=[1,2,3], default=[1,2])
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    globals()[args.phase](args.output, args.modes)
