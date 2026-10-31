"""有界存储的视角/采样研究；先冻结已发布 C2，再采集问题姿态。"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import numpy as np
from PIL import Image

from run_surface_flux_c1 import ROOT, RUNTIME, run, rgba, save, sha, storage
from run_surface_boundary_c2 import clear_rolling
from verify_realtime_evidence import percentile


BASE = '4554d24d5b18e1285d10b4f161b0ba0e2f032113'
POSES = {
    'side': ((-2.7925, 1.0126, 5.7130), (-2.3618, .9969, 4.8106), (0, 1, 0)),
    'up': ((.1633, .3741, .9478), (-.1533, .8752, .1424), (.0003, 1, .0007)),
    'rotate': ((1.0008, .2337, 3.4276), (.4941, .2996, 2.5679), (0, 1, 0)),
}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def identity():
    return {'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'rendererSources': {p.relative_to(ROOT).as_posix(): sha(p)
                                for p in (ROOT/'Source/HRender').rglob('*') if p.is_file()},
            'executableSha256': sha(RUNTIME/'HRenderNew.exe')}


def prepare(out):
    published = load(ROOT/'docs/delivery/sspm-surface-boundary-c2/source-after.json')
    current = identity()
    assert current['head'] == BASE
    assert current['rendererSources'] == published['rendererSources']
    assert current['executableSha256'] == published['executableSha256']
    save(out/'before.json', current)
    formats = {}
    for p in [*(ROOT/'Source/HRender').rglob('*'), ROOT/'tools/run-sspm-game.ps1', ROOT/'README-HRenderNew.md']:
        if not p.is_file():
            continue
        data = p.read_bytes()
        formats[p.relative_to(ROOT).as_posix()] = {
            'bom': data.startswith(b'\xef\xbb\xbf'), 'lf': data.count(b'\n'), 'crlf': data.count(b'\r\n')}
    save(out/'source-format.json', formats)
    shutil.copy2(RUNTIME/'HRenderNew.exe', out/'HRenderNew-C2.exe')
    with zipfile.ZipFile(out/'source-before.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for name in current['rendererSources']:
            z.write(ROOT/name, name)
    write_fixtures(out)
    save(out/'poses.json', POSES)
    storage(out)


def write_fixtures(out):
    fixtures = out/'fixtures'
    fixtures.mkdir(exist_ok=True)
    source = (ROOT/'data/HRender/scenes/water-caustic/waterCaustic.pyscene').as_posix()
    for name, (position, target, up) in POSES.items():
        # Imported PBRT cameras retain a scene-node transform. Use an unattached
        # camera so the initial scene update cannot restore the imported pose.
        script = ["from falcor import *", f"sceneBuilder.importScene({source!r})", 'camera=Camera()']
        for field, value in [('position', position), ('target', target), ('up', up)]:
            script.append(f'camera.{field}=float3({",".join(map(str,value))})')
        script += ['camera.focalLength=66.0', 'sceneBuilder.addCamera(camera)', 'sceneBuilder.selectedCamera=camera']
        (fixtures/(name+'.pyscene')).write_text('\n'.join(script)+'\n', encoding='utf-8')


def discard_rejected_pose_captures(out):
    records = []
    for name in ['before-side-c1', 'before-side-c2', 'before-up-c1', 'before-up-c2']:
        folder = out/name
        for p in folder.glob('*'):
            if p.suffix in ['.png', '.exr', '.npz']:
                assert p.resolve().parent.parent == out.resolve()
                records.append({'path': p.relative_to(out).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)})
    save(out/'rejected-fixture-camera.json', {
        'reason': 'Imported camera node reset the scripted camera pose; captures are invalid for user-view comparison.',
        'retained': 'commands, reports, logs and analysis; baseline recapture validates actual position and direction',
        'removedProcessFiles': records})
    for row in records:
        (out/row['path']).unlink()
    clear_rolling(out)


def restore_formats(out):
    changed = []
    for name, fmt in load(out/'source-format.json').items():
        p = ROOT/name
        data = p.read_bytes()
        assert data.startswith(b'\xef\xbb\xbf') == fmt['bom'], name
        if fmt['lf'] and fmt['lf'] == fmt['crlf']:
            normalized = data.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
            if normalized != data:
                p.write_bytes(normalized)
                changed.append(name)
    print('restored line endings: '+json.dumps(changed), flush=True)


def compact_geometry(folder, p, normal, path, surface, status, projected):
    valid = p[..., 3] > .5
    indices = np.flatnonzero(valid)
    indices = indices[np.linspace(0, len(indices)-1, min(len(indices), 8192), dtype='i8')]
    np.savez_compressed(folder/'diagnostic-masks.npz', valid=valid, projected=projected, status=status.astype('u1'),
                        instance=surface[..., 0], probeIndices=indices.astype('u4'),
                        probePositions=p.reshape(-1, 4)[indices], probeNormals=normal.reshape(-1, 4)[indices],
                        probePaths=path.reshape(-1, 4)[indices])


def prune_development(out):
    removed = []
    for pose in POSES:
        for prefix, label in [('baseline', 'c2'), ('cutaway', 'candidate')]:
            folder = out/f'{prefix}-{pose}-{label}'
            path = folder/'terminals.npz'
            if path.exists():
                with np.load(path) as data:
                    p, n, info, surfaces, status = [data[key] for key in ['positions', 'normals', 'paths', 'surfaces', 'status']]
                # This representation retains exact status/instance maps and raw
                # geometric probes; dense coordinates are development captures.
                h = np.concatenate([p[..., :3], np.ones((1080,1920,1), dtype='f4')], -1) @ np.array(load(folder/'result.json')['camera']['viewProjectionIndexedRows']).T
                ndc = h[..., :3]/np.where(abs(h[..., 3:])>1e-20,h[..., 3:],1e-20)
                projected = (p[...,3]>.5)&(h[...,3]>0)&(ndc[...,2]>=0)&(ndc[...,2]<=1)&(abs(ndc[...,:2])<=1).all(-1)
                compact_geometry(folder,p,n,info,surfaces,status,projected)
                removed.append(path)
        for prefix, label in [('baseline','c1'), ('cutaway','candidate')]:
            path = out/f'{prefix}-{pose}-{label}'/'finalOutput.exr'
            if path.exists():
                removed.append(path)
        for prefix in ['wide-r1','ortho-r2','hybrid-r3']:
            folder=out/f'{prefix}-{pose}-candidate'
            path=folder/'finalOutput.exr'
            if path.exists():
                assert (folder/'desktop-preview.png').is_file() and (folder/'analysis.json').is_file()
                removed.append(path)
    records = []
    for path in removed:
        assert path.resolve().parent.parent == out.resolve()
        records.append({'path': path.relative_to(out).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha(path)})
    with (out/'retention-events.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps({'action':'compact dense development geometry; retain exact status/instance masks, probes, baseline C2 HDR, PNGs, metrics, commands and logs','files':records})+'\n')
    for path in removed:
        path.unlink()
    storage(out)


def analyze(folder, rolling, report, detailed):
    rgb = rgba(rolling/'finalOutput.exr')[..., :3]
    shutil.copy2(rolling/'finalOutput.exr', folder/'finalOutput.exr')
    shutil.copy2(rolling/'desktop-preview.png', folder/'desktop-preview.png')
    if not detailed:
        return {'allZeroRgbPixels': int(np.all(rgb == 0, axis=-1).sum())}
    p, normal, path = [rgba(rolling/(name+'.exr')) for name in ['gPosW', 'sspmTerminalNormal', 'gPathInfo']]
    status = rgba(rolling/'gPhotonImage.exr')[..., 3].astype('u4')
    surface = np.fromfile(rolling/'sspmTerminalSurface.bin', dtype='<u4').reshape(1080, 1920, 2)
    valid = p[..., 3] > .5
    matrix = np.array(report['camera']['viewProjectionIndexedRows'], dtype='f8')
    h = np.concatenate([p[..., :3], np.ones((1080, 1920, 1), dtype='f4')], axis=-1) @ matrix.T
    ndc = h[..., :3] / np.where(np.abs(h[..., 3:]) > 1e-20, h[..., 3:], 1e-20)
    xy = ndc[..., :2]*[.5, -.5]+.5
    projected = valid & (h[..., 3] > 0) & (ndc[..., 2] >= 0) & (ndc[..., 2] <= 1) & (xy >= 0).all(-1) & (xy <= 1).all(-1)
    black = valid & np.all(rgb == 0, axis=-1)
    groups = {}
    for instance in np.unique(surface[..., 0][valid]):
        mask = valid & (surface[..., 0] == instance)
        groups[str(int(instance))] = {
            'pixels': int(mask.sum()), 'zeroRgb': int((mask & black).sum()),
            'outsideProjection': int((mask & ~projected).sum()),
            'missingReceiver': int((mask & (status == 2)).sum()),
            'normalMean': normal[..., :3][mask].mean(0, dtype='f8').tolist(),
            'minPosition': p[..., :3][mask].min(0).tolist(), 'maxPosition': p[..., :3][mask].max(0).tolist(),
            'meanRgb': rgb[mask].mean(0, dtype='f8').tolist()}
    stats = {
        'vbuffer': report['vbuffer'], 'boundary': report['surfaceBoundary'],
        'validTerminals': int(valid.sum()), 'validZeroRgb': int(black.sum()),
        'outsideProjection': int((valid & ~projected).sum()),
        'behindCamera': int((valid & (h[..., 3] <= 0)).sum()),
        'missingReceiver': int((valid & (status == 2)).sum()),
        'representedZeroRgb': int((black & ((status & 1) != 0)).sum()),
        'statusCounts': {str(int(v)): int((status == v).sum()) for v in np.unique(status)},
        'cameraTerminalFailures': {str(int(v)): int((~valid & (path[..., 3] == v)).sum())
                                   for v in np.unique(path[..., 3][~valid])},
        'byInstance': groups}
    cause = np.zeros((1080, 1920, 3), dtype='u1')
    cause[valid] = (40, 160, 70)
    cause[black & ((status & 1) != 0)] = (240, 180, 0)
    cause[valid & (status == 2)] = (255, 0, 120)
    cause[valid & ~projected] = (0, 150, 255)
    Image.fromarray(cause).save(folder/'terminal-causes.png')
    compact_geometry(folder,p,normal,path,surface,status,projected)
    return stats


def curate_final(out,partial=False):
    completed=[]
    for pose in POSES:
        final=out/f'v1-final-{pose}-candidate'
        if partial and not (final/'analysis.json').is_file():continue
        assert (final/'desktop-preview.png').is_file() and (final/'analysis.json').is_file()
        completed.append(pose)
    parity=(out/'final-main-parity.json').is_file() and load(out/'final-main-parity.json')['relativeL2']<3e-6
    if not partial:assert parity
    removed=[]
    for folder in out.iterdir():
        if not folder.is_dir():continue
        prototype=any(folder.name==f'{prefix}-{pose}-candidate' for prefix in ['cutaway','wide-r1','ortho-r2','hybrid-r3','hybrid-r4'] for pose in completed)
        duplicate=parity and folder.name in ['r4-main-c2','r4-main-candidate','final-main-candidate']
        if prototype or duplicate:
            for path in folder.iterdir():
                if path.is_file() and (path.suffix.lower() in ['.exr','.npz'] or (prototype and path.suffix.lower()=='.png')):
                    assert path.resolve().parent.parent==out.resolve()
                    removed.append(path)
    if not partial:
        # 保留主视角与仰视的代表HDR；另外两张基线已有最终PNG、精确状态/实例图、几何探针与统计。
        for pose in ['side','rotate']:
            folder=out/f'baseline-{pose}-c2';path=folder/'finalOutput.exr'
            if path.exists():
                assert (folder/'desktop-preview.png').is_file() and (folder/'diagnostic-masks.npz').is_file()
                removed.append(path)
    records=[{'path':p.relative_to(out).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in removed]
    with (out/'retention-events.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps({'action':'retain baseline and final stage images; superseded prototype images and duplicate parity HDR removed','files':records})+'\n')
    for path in removed:path.unlink()
    print('Final archive MiB:',storage(out)/2**20,flush=True)


def views(out, prefix='before', boundary=2, extra=(), poses=None):
    save(out/(prefix+'-source.json'), identity())
    for pose in poses or POSES:
        modes = [('c1', 0), ('c2', 2)] if prefix == 'baseline' else [('candidate', boundary)]
        for label, mode in modes:
            name = f'{prefix}-{pose}-{label}'
            channels = ['finalOutput']
            if mode:
                channels += ['gPhotonImage', 'gPosW', 'gPathInfo', 'sspmTerminalNormal', 'sspmTerminalSurface', 'gThp']
            report, rolling = run(out, name, scene=out/'fixtures'/(pose+'.pyscene'), channels=channels,
                                  extra=['--game-surface-boundary', str(mode), *extra])
            expected_position, expected_target, _ = POSES[pose]
            position, target = [np.array(report['camera'][key]) for key in ['position', 'target']]
            expected_direction = np.array(expected_target)-expected_position
            direction = target-position
            assert np.linalg.norm(position-expected_position) < 1e-4, report['camera']
            assert np.linalg.norm(direction/np.linalg.norm(direction)-expected_direction/np.linalg.norm(expected_direction)) < 1e-4
            stats = analyze(out/name, rolling, report, bool(mode))
            save(out/name/'analysis.json', stats)
            print(name+' '+json.dumps(stats, ensure_ascii=False), flush=True)
            clear_rolling(out)
            if prefix=='v1-final':curate_final(out,partial=True)
            storage(out)


def sequence(out,label):
    save(out/(label+'-sequence-source.json'), identity())
    summary = {}
    for mode in [0, 1, 2]:
        name = label+'-sequence-'+str(mode)
        report, rolling = run(out, name, frames=32, channels=['finalOutput'], extra=[
            '--game-surface-boundary', '2', '--game-photon-sequence', str(mode), '--game-sequence-report', '--game-roi-series',
            '--camera-step-z', '.002', '--camera-motion-start-frame', '9', '--camera-motion-end-frame', '16'])
        # Only the final image reaches disk. The diagnostic readback is excluded
        # from timing, and stores a small CPU-only HDR sample series in the report.
        values = np.array([row['values'] for row in report['photonRoiFrames'] if row['frame']>=17], dtype='f8')
        average = values.mean(0)
        valid = average.mean(-1) > .001
        denominator = np.square(average[valid]).sum()
        stats = {'normalizedTemporalRms': float(np.sqrt(values.var(0)[valid].sum()/denominator)),
                 'adjacentRelativeRms': float(np.sqrt(np.square(np.diff(values, axis=0))[:, valid].mean(0).sum()/denominator)),
                 'cpuOnlyEvaluation': True, 'roi': [750, 450, 1250, 700], 'stride': 16, 'samples': 16,
                 'sequence': report['photonSequenceFrames']}
        np.savez_compressed(out/name/'temporal-roi.npz', frames=values.astype('f4'))
        shutil.copy2(rolling/'desktop-preview.png', out/name/'desktop-preview.png')
        save(out/name/'analysis.json', stats)
        summary[str(mode)] = stats
        clear_rolling(out)
        storage(out)
        print(name+' rms='+str(stats['normalizedTemporalRms']), flush=True)
    save(out/(label+'-sequence.json'), summary)


def main_parity(out, label):
    save(out/(label+'-parity-source.json'), identity())
    results = {}
    images = []
    for name, mode in [('c2',2), ('candidate',3)]:
        flags = ['--game-surface-boundary',str(mode),'--game-photon-sequence','2']
        if mode==3:
            flags += ['--game-cutaway-camera']
        report, rolling = run(out,label+'-main-'+name,channels=['finalOutput','gPhotonImage'],extra=flags)
        image = rgba(rolling/'finalOutput.exr')[...,:3].astype('f8')
        status = rgba(rolling/'gPhotonImage.exr')[...,3].astype('u1')
        images.append(image)
        folder = out/(label+'-main-'+name)
        shutil.copy2(rolling/'desktop-preview.png',folder/'desktop-preview.png')
        shutil.copy2(rolling/'finalOutput.exr',folder/'finalOutput.exr')
        np.savez_compressed(folder/'geometry-mask.npz',valid=(status&1)!=0,status=status)
        results[name] = {'allocation':report['surfaceBoundary'],'validZeroRgb':int((np.all(image==0,-1)&((status&1)!=0)).sum())}
        clear_rolling(out)
    a,b = images
    results['relativeL2'] = float(np.linalg.norm(a-b)/np.linalg.norm(a))
    results['maxAbs'] = float(np.max(abs(a-b)))
    results['newZeroRgb'] = int((np.any(a>0,-1)&np.all(b==0,-1)).sum())
    save(out/(label+'-main-parity.json'),results)
    assert results['relativeL2']<3e-6 and results['newZeroRgb']==0,results
    print(json.dumps(results),flush=True)


def response_contracts(out,label,smooth=False):
    save(out/(label+'-contracts-source.json'),identity())
    flags = ['--game-surface-boundary','3','--game-photon-sequence','2','--game-cutaway-camera']
    if smooth:flags+=['--game-smooth-global']
    results = {}
    report,rolling = run(out,label+'-light-response',frames=2,extra=[*flags,
        '--light-change-at-frame','2','--light-scale','.5','--capture-frames','1'])
    before,after = [rgba(path)[...,:3].astype('f8') for path in [rolling/'frame-1/finalOutput.exr',rolling/'finalOutput.exr']]
    error = float(np.linalg.norm(after-.5*before)/np.linalg.norm(.5*before))
    results['lightResponse'] = {'relativeL2ToHalfIntensity':error,'generatedFrames':report['sspm']['generatedFrames']}
    save(out/(label+'-response-contracts.json'),results)
    assert error<3e-6 and report['sspm']['generatedFrames']==2
    shutil.copy2(rolling/'desktop-preview.png',out/(label+'-light-response/single-frame.png'))
    clear_rolling(out)
    report,rolling = run(out,label+'-water-warm',frames=2,extra=[*flags,
        '--water-change-at-frame','2','--water-deformation','.025','--capture-frames','1'])
    before,warm = [rgba(path)[...,:3].astype('f8') for path in [rolling/'frame-1/finalOutput.exr',rolling/'finalOutput.exr']]
    results['waterChangeMagnitude'] = float(np.linalg.norm(warm-before)/np.linalg.norm(before))
    shutil.copy2(rolling/'desktop-preview.png',out/(label+'-water-warm/single-frame.png'))
    clear_rolling(out)
    _,rolling = run(out,label+'-water-cold',extra=[*flags,'--water-change-at-frame','1','--water-deformation','.025'])
    cold = rgba(rolling/'finalOutput.exr')[...,:3].astype('f8')
    results['waterWarmColdRelativeL2'] = float(np.linalg.norm(warm-cold)/np.linalg.norm(cold))
    save(out/(label+'-response-contracts.json'),results)
    assert results['waterWarmColdRelativeL2']<3e-6 and results['waterChangeMagnitude']>.001
    clear_rolling(out)
    _,rolling = run(out,label+'-backlit',scene='tests/hrender/fixtures/AdaptiveThinSheetBacklight.pyscene',extra=flags)
    results['backlitMaxAbs'] = float(abs(rgba(rolling/'finalOutput.exr')[...,:3]).max())
    save(out/(label+'-response-contracts.json'),results)
    assert results['backlitMaxAbs']==0
    clear_rolling(out)
    report,_ = run(out,label+'-lifecycle',frames=6,capture=False,extra=[*flags,'--exercise-lifecycle'])
    results['lifecycle'] = {'success':report['success'],'finalSize':[report['width'],report['height']]}
    save(out/(label+'-response-contracts.json'),results)
    print(json.dumps(results),flush=True)


def transport_contracts(out,label,smooth=False):
    save(out/(label+'-transport-source.json'),identity())
    results={}
    for fixture in ['QualityCameraTIR','QualityGlassCamera','AdaptiveTintedGlass','QualityRoughTransmission']:
        scene='tests/hrender/fixtures/'+fixture+'.pyscene'
        flags=['--game-surface-boundary','3','--game-cutaway-camera','--game-photon-sequence','2']
        if smooth:flags+=['--game-smooth-global']
        report,rolling=run(out,label+'-'+fixture,scene=scene,extra=flags)
        a=rgba(rolling/'finalOutput.exr')[...,:3]
        assert np.isfinite(a).all() and (a>=0).all()
        results[fixture]={'vbuffer':report['vbuffer'],'centerMaxAbs':float(abs(a[500:580,920:1000]).max()),
                          'cutawayEnclosures':report['cutawayEnclosureInstances'],'finiteNonnegative':True}
        if fixture=='QualityCameraTIR':
            assert results[fixture]['centerMaxAbs']==0 and report['vbuffer']['reflectionEvents']>0
        save(out/(label+'-transport.json'),results)
        shutil.copy2(rolling/'desktop-preview.png',out/(label+'-'+fixture)/'single-frame.png')
        clear_rolling(out)
    print(json.dumps(results),flush=True)


def budget_probe(out,label):
    save(out/(label+'-budget-source.json'),identity())
    cases = [('c2-control',2,2600000,10),('v1-base',3,2600000,10),
             ('b4-n26',3,2600000,4),('b6-n26',3,2600000,6),('b8-n26',3,2600000,8),('b6-n30',3,3000000,6),
             ('b6-n35',3,3500000,6),('b6-n40',3,4000000,6),('b6-n50',3,5000000,6),
             ('c2-anchor',2,2600000,10)]
    summary = {}
    over_budget=False
    for name,mode,photons,bounces in cases:
        if over_budget and mode==3 and photons>=3000000:
            continue
        flags = ['--game-surface-boundary',str(mode),'--game-photon-sequence','2','--photon-max-bounces',str(bounces),
                 '--profile-gpu','--benchmark-warmup','32','--camera-step-z','.001']
        if mode==3:
            flags += ['--game-cutaway-camera']
        report,_ = run(out,label+'-probe-'+name,photons=photons,frames=96,capture=False,extra=flags)
        assert report['photonMaxBounces']==bounces and report['photonSequence']==2
        values = [row['pipelineGpuMs'] for row in report['performance']['timingFrames'] if row['frame']>32]
        summary[name] = {'p50':percentile(values,.5),'p95':percentile(values,.95),'samples':len(values),
                         'photons':photons,'bounces':bounces,'resourcePayloadBytes':report['sspmSurfaceResources']['payloadBytes']}
        save(out/(label+'-budget-probe.json'),summary)
        print(name+' '+json.dumps(summary[name]),flush=True)
        if mode==3 and bounces==6 and photons>=3000000 and summary[name]['p50']>summary['v1-base']['p50']*1.05:
            # The user 5M/6 observation remains a recorded hypothesis; do not
            # spend more time on already over-budget photon counts in this scan.
            over_budget=True
    storage(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=['prepare', 'repair-fixtures', 'format', 'prune', 'curate-final', 'before', 'views', 'sequence', 'main-parity', 'response-contracts', 'transport-contracts', 'budget-probe'], required=True)
    parser.add_argument('--label', default='candidate')
    parser.add_argument('--boundary', type=int, default=2)
    parser.add_argument('--cutaway', action='store_true')
    parser.add_argument('--smooth', action='store_true')
    parser.add_argument('--sequence-mode', type=int, default=0)
    parser.add_argument('--pose', choices=['all', *POSES], default='all')
    args = parser.parse_args()
    out = args.output.resolve()
    assert out.is_relative_to(Path('E:/HRenderResults').resolve())
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == 'prepare':
        prepare(out)
    elif args.phase == 'repair-fixtures':
        discard_rejected_pose_captures(out)
        write_fixtures(out)
    elif args.phase == 'format':
        restore_formats(out)
    elif args.phase == 'prune':
        prune_development(out)
    elif args.phase == 'curate-final':
        curate_final(out)
    elif args.phase == 'before':
        views(out, 'baseline')
    elif args.phase == 'sequence':
        sequence(out,args.label)
    elif args.phase == 'main-parity':
        main_parity(out,args.label)
    elif args.phase == 'response-contracts':
        response_contracts(out,args.label,args.smooth)
    elif args.phase == 'transport-contracts':
        transport_contracts(out,args.label,args.smooth)
    elif args.phase == 'budget-probe':
        budget_probe(out,args.label)
    else:
        flags = ['--game-photon-sequence', str(args.sequence_mode)]
        if args.cutaway:
            flags += ['--game-cutaway-camera']
        if args.smooth:
            flags += ['--game-smooth-global']
        views(out, args.label, args.boundary, flags, [args.pose] if args.pose!='all' else None)
