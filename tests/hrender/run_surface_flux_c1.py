"""C1 世界面积与能量标定；单帧渲染，独立种子只在 CPU 上评价。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from run_surface_ab import ROOT, RUNTIME, command

sys.path.insert(0, str(ROOT / 'tools/quality'))
from analyze_images import OpenEXR, read

SEEDS = [1337, 2112, 4099, 7301, 104729, 65537, 8191, 12289]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def storage(out):
    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    assert size < 250 * 2**20, f'阶段档案超过 250 MiB：{size/2**20:.1f}'
    assert shutil.disk_usage(out.anchor).free > 8 * 2**30
    return size


def run(out, name, *, scene=None, surface=True, photons=2600000, focal=66,
        frames=1, channels=(), seeds=False, extra=(), capture=True, window=False, timeout=300):
    storage(out)
    d = out / name
    assert not d.exists(), d
    d.mkdir()
    options = ['--game-split-estimate', '--game-statistics-mode', '0']
    if surface:
        options += ['--game-surface-flux']
    options += list(extra)
    cmd = command(d, scene=scene, photons=photons, frames=frames, capture=False, extra=options)
    cmd[cmd.index('--camera-focal-length')+1] = str(focal)
    if window:
        cmd.remove('--headless')
    rolling = out / 'rolling'
    if capture:
        rolling.mkdir(exist_ok=True)
        cmd += ['--capture-no-raw', '--capture-channels', ','.join(channels or ['finalOutput']),
                '--capture-dir', str(rolling)]
    if seeds:
        assert frames == len(SEEDS)
        cmd += ['--game-evidence-seeds', ','.join(map(str, SEEDS)),
                '--capture-frames', ','.join(map(str, range(1, frames)))]
    save(d/'command.json', cmd)
    print('START ' + name, flush=True)
    with (d/'console.log').open('w', encoding='utf-8') as log:
        process = subprocess.run(cmd, cwd=RUNTIME, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    if process.returncode:
        print((d/'console.log').read_text(encoding='utf-8')[-4500:], flush=True)
    assert process.returncode == 0, d
    report = json.loads((d/'result.json').read_text(encoding='utf-8'))
    expected=(317,191) if '--exercise-lifecycle' in cmd else (1920,1080)
    assert report['success'] and (report['width'], report['height']) == expected
    assert report['photonCount'] == photons
    assert not report['denoise'] and not report['vrEnabled']
    assert report['photonNoiseReduction']['surfaceFlux'] == surface
    assert not report['photonNoiseReduction']['imageDenoising']
    assert not report['photonNoiseReduction']['radianceHistory']
    if seeds:
        assert report['photonNoiseReduction']['photonSeed'] == SEEDS[-1]
        assert report['sspm']['frameSinceReset'] == 1
    print('DONE ' + name, flush=True)
    return report, rolling


def rgba(path):
    with OpenEXR.File(str(path), separate_channels=True) as f:
        return np.stack([f.channels()[c].pixels for c in 'RGBA'], axis=-1).astype('f4')


def corner_area_check(report, mask, areas, normal):
    inverse = np.linalg.inv(np.array(report['camera']['viewProjectionIndexedRows'], dtype='f8'))
    camera = np.array(report['camera']['position'], dtype='f8')
    y, x = np.nonzero(mask)
    indices = np.linspace(0, len(x)-1, 257, dtype=int)
    corners = []
    for dx, dy in [(0,0), (1,0), (1,1), (0,1)]:
        clip = np.stack([(x[indices]+dx)/1920*2-1, 1-(y[indices]+dy)/1080*2,
                         np.full(len(indices), .5), np.ones(len(indices))], axis=1)
        world = clip @ inverse.T
        direction = world[:,:3]/world[:,3,None]-camera
        t = -np.dot(camera,normal)/(direction @ normal)
        corners.append(camera+t[:,None]*direction)
    a,b,c,d = corners
    expected = .5*(np.linalg.norm(np.cross(b-a,c-a),axis=1)+np.linalg.norm(np.cross(c-a,d-a),axis=1))
    relative = areas[indices]/expected-1
    assert np.max(np.abs(relative)) < 5e-4, np.max(np.abs(relative))
    return {'samples':len(indices),'method':'inverse projection and four plane intersections; two triangle areas',
            'maxRelativeError':float(np.max(np.abs(relative))), 'meanRelativeError':float(relative.mean())}


def fixture(out, name, *, distance=5, tilt=0, rho=1, intensity=1, spot=False):
    angle = math.radians(tilt)
    tangent = np.array([math.cos(angle), math.sin(angle), 0.])
    normal = np.array([-math.sin(angle), math.cos(angle), 0.])
    positions = [tangent*x + np.array([0., 0., z]) for x, z in [(-2,-2),(2,-2),(-2,2),(2,2)]]
    vector = lambda v: 'float3(' + ','.join(map(str, v)) + ')'
    albedo = np.array([.6, .4, .2]) * rho
    light = np.array([16., 12., 8.]) * intensity
    text = ['from falcor import *', "material=StandardMaterial('C1AnalyticLambert')",
            'material.baseColor=float4(' + ','.join(map(str, [*albedo, 1])) + ')',
            'material.roughness=1.0', 'material.metallic=0.0', 'material.indexOfRefraction=1.0',
            'quad=TriangleMesh()']
    for i, p in enumerate(positions):
        text += [f'quad.addVertex({vector(p)},{vector(normal)},float2({i%2},{i//2}))']
    text += ['quad.addTriangle(0,2,1)', 'quad.addTriangle(1,2,3)',
             'mesh=sceneBuilder.addTriangleMesh(quad,material)',
             "sceneBuilder.addMeshInstance(sceneBuilder.addNode('Receiver',Transform()),mesh)",
             "light=PointLight('C1Point')", 'light.position=float3(0,2,0)',
             'light.intensity='+vector(light)]
    if spot:
        text += ['light.direction=float3(0,-1,0)', 'light.openingAngle=1.0', 'light.penumbraAngle=0.0']
    text += ['sceneBuilder.addLight(light)', 'camera=Camera()',
             f'camera.position=float3(0,{distance},0)', 'camera.target=float3(0,0,0)',
             'camera.up=float3(0,0,-1)', 'camera.focalLength=66.0', 'sceneBuilder.addCamera(camera)']
    directory = out/'fixtures'
    directory.mkdir(exist_ok=True)
    p = directory/(name+'.pyscene')
    assert not p.exists()
    p.write_text('\n'.join(text)+'\n', encoding='utf-8')
    return p, {'tangent': tangent.tolist(), 'normal': normal.tolist(), 'albedo': albedo.tolist(),
               'lightIntensity': light.tolist(), 'lightPosition': [0,2,0], 'distance': distance,
               'worldROI': {'tangent': [-.3,.3], 'z': [-.3,.3]}}


def parity(out):
    result = {}
    for kind, scene in [('water', None), ('plane', 'tests/hrender/fixtures/QualityLambertPlane.pyscene')]:
        _, rolling = run(out, 'control-parity-'+kind, scene=scene, surface=False)
        a, b = read(rolling/'finalOutput.exr'), read(out/('before-'+kind)/'finalOutput.exr')
        result[kind] = {'relativeL2': float(np.linalg.norm(a.astype('f8')-b)/np.linalg.norm(b)),
                        'maxAbs': float(np.max(np.abs(a-b)))}
        assert result[kind]['relativeL2'] < 2e-6
    save(out/'control-parity.json', result)
    _, rolling = run(out, 'surface-smoke-plane', scene='tests/hrender/fixtures/QualityLambertPlane.pyscene',
                     channels=['finalOutput', 'gPosW', 'gPhotonRadiance'])
    for filename in ['finalOutput.exr', 'gPosW.exr', 'gPhotonRadiance.exr', 'desktop-preview.png']:
        shutil.copy2(rolling/filename, out/'surface-smoke-plane'/filename)


def calibration(out):
    cases = [('standard', {}), ('near', {'distance': 3}), ('far', {'distance': 8}),
             ('wide-focal', {'focal': 50}), ('narrow-focal', {'focal': 85}),
             ('tilt30', {'tilt': 30}), ('tilt60', {'tilt': 60}),
             ('half-photons', {'photons': 1300000}), ('double-photons', {'photons': 5200000}),
             ('half-albedo', {'rho': .5}), ('half-light', {'intensity': .5}), ('spot', {'spot': True})]
    results = {}
    for name, parameters in cases:
        options = dict(parameters)
        focal, photons = options.pop('focal',66), options.pop('photons',2600000)
        scene, description = fixture(out, name, **options)
        report, rolling = run(out, 'geometry-'+name, scene=scene, focal=focal, photons=photons,
                              channels=['finalOutput','gPosW','gPhotonRadiance'])
        p = rgba(rolling/'gPosW.exr')
        coordinate = p[...,:3] @ np.array(description['tangent'])
        mask = (p[...,3]>.5) & (np.abs(coordinate)<=.3) & (np.abs(p[...,2])<=.3)
        assert np.count_nonzero(mask)>100
        points = p[...,:3][mask].astype('f8')
        to_light = np.array(description['lightPosition'])-points
        distances = np.linalg.norm(to_light,axis=1)
        expected = np.maximum(to_light @ np.array(description['normal']),0)/distances**3
        expected = expected[:,None]*np.array(description['lightIntensity'])*np.array(description['albedo'])/np.pi
        # 微分面积对照采用逆投影的有限角点切平面四边形，独立于着色器的 z^3 公式。
        areas = rgba(rolling/'gPhotonRadiance.exr')[...,3][mask].astype('f8')
        assert np.isfinite(areas).all() and np.min(areas)>0
        area_stats = {'min':float(areas.min()),'max':float(areas.max()),'mean':float(areas.mean())}
        area_stats['independentCornerCheck'] = corner_area_check(report,mask,areas,np.array(description['normal']))
        means = []
        run(out, 'calibration-'+name, scene=scene, focal=focal, photons=photons,
            frames=len(SEEDS), seeds=True, channels=['finalOutput'])
        for index, seed in enumerate(SEEDS):
            directory = rolling/f'frame-{index+1}' if index+1<len(SEEDS) else rolling
            values = read(directory/'finalOutput.exr')[mask].astype('f8')
            means.append(values.mean(0))
            if index == 0 and name in ['standard','near','far','tilt60']:
                final = out/'final';final.mkdir(exist_ok=True)
                shutil.copy2(directory/'desktop-preview.png',final/('calibration-'+name+'.png'))
            if directory != rolling:
                assert directory.resolve().parent==rolling.resolve()
                shutil.rmtree(directory)
        means=np.array(means)
        mean=means.mean(0);truth=expected.mean(0)
        results[name]={'fixture':description,'focal':focal,'photons':photons,'seeds':SEEDS,
                       'pixels':int(mask.sum()),'referenceMeanRGB':truth.tolist(),'meanRGB':mean.tolist(),
                       'relativeErrorRGB':(mean/truth-1).tolist(),'seedMeanRGB':means.tolist(),
                       'mean95HalfWidthRGB':(2.365*means.std(0,ddof=1)/math.sqrt(len(SEEDS))).tolist(),
                       'worldPixelArea':area_stats,'resourcePayload':report['sspmSurfaceResources']['payloadBytes']}
        if name in ['standard','near','far']:
            run(out,'legacy-calibration-'+name,scene=scene,focal=focal,photons=photons,surface=False,
                frames=len(SEEDS),seeds=True,channels=['finalOutput'])
            legacy=[]
            for index, seed in enumerate(SEEDS):
                directory=rolling/f'frame-{index+1}' if index+1<len(SEEDS) else rolling
                legacy.append(read(directory/'finalOutput.exr')[mask].astype('f8').mean(0))
                if index==0:
                    shutil.copy2(directory/'desktop-preview.png',out/'final'/('legacy-calibration-'+name+'.png'))
                if directory!=rolling:
                    assert directory.resolve().parent==rolling.resolve()
                    shutil.rmtree(directory)
            legacy=np.array(legacy)
            results[name]['legacyMeanRGB']=legacy.mean(0).tolist()
            results[name]['legacySeedMeanRGB']=legacy.tolist()
            results[name]['legacyRelativeErrorRGB']=(legacy.mean(0)/truth-1).tolist()
        save(out/'calibration.json',results)
        print(name,'mean relative error',np.round(mean/truth-1,6),flush=True)
        storage(out)


def performance(out):
    for repeat in range(3):
        for surface in ([False,True] if repeat%2==0 else [True,False]):
            run(out,f'perf-r{repeat}-'+('surface' if surface else 'control'),surface=surface,
                frames=192,capture=False,extra=['--profile-gpu','--benchmark-warmup','48','--camera-step-z','.001'])


def water(out):
    images={}
    for name,flags in [('surface-water',[]),('surface-water-global',['--global-only']),('surface-water-caustic',['--caustic-only'])]:
        report,rolling=run(out,name,channels=['finalOutput','gEmissive'],extra=flags)
        images[name]=read(rolling/'finalOutput.exr').astype('f8')
        shutil.copy2(rolling/'desktop-preview.png',out/name/'desktop-preview.png')
        shutil.copy2(rolling/'finalOutput.exr',out/name/'finalOutput.exr')
        if name=='surface-water':
            emission=read(rolling/'gEmissive.exr').astype('f8')
    full=images['surface-water']
    summed=images['surface-water-global']+images['surface-water-caustic']-emission
    relative=float(np.linalg.norm(full-summed)/max(np.linalg.norm(full),1e-30))
    assert relative<2e-5
    original=read(out/'before-water/finalOutput.exr')
    result={'globalCausticAdditivityRelativeL2':relative,
            'newExactZeroPixels':int(((original.max(2)>1e-6)&(full.max(2)==0)).sum()),
            'meanRGB':full.mean((0,1)).tolist(),'oldMeanRGB':original.astype('f8').mean((0,1)).tolist(),
            'scope':'Same exposure and seed. Lambert receiver approximation and thesis camera policy 2 remain; no reference brightness fit.'}
    save(out/'water.json',result)


def window(out):
    for surface in [False,True]:
        run(out,'window-'+('surface' if surface else 'control'),surface=surface,window=True,
            frames=960,capture=False,extra=['--camera-step-z','.001'])


def lifecycle(out):
    run(out,'surface-lifecycle',frames=6,capture=False,extra=['--exercise-lifecycle'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=['smoke','calibration','performance','water','window','lifecycle'],required=True)
    args=parser.parse_args();out=args.output.resolve()
    assert (out/'before.json').is_file()
    provenance=out/('provenance-'+args.phase+'.json')
    assert not provenance.exists()
    save(provenance,{'sourceHashes':{p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'Source/HRender').rglob('*') if p.is_file()},
                     'executableSha256':sha(RUNTIME/'HRenderNew.exe'),'seeds':SEEDS,'resolution':[1920,1080]})
    {'smoke':parity,'calibration':calibration,'performance':performance,'water':water,'window':window,'lifecycle':lifecycle}[args.phase](out)
    print(f'Archive size: {storage(out)/2**20:.2f} MiB',flush=True)


if __name__=='__main__':
    main()
