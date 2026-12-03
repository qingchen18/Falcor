"""Test fixed screen-space estimators on curved receivers and the published SMS refraction scene."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from analyze_surface_replay import assert_camera, exr, geometry_mask, relative_l2
from run_caustic_scanline import MODES, command
from run_fixed_budget_density import DIMENSIONS, OUTPUT, PHOTON_COUNT, ROOT, RUNTIME, case_scene, read_json, save_json, sha256


# The cylinder bends along X and is flat along Z. The receiver, source spectrum, camera,
# seed and reference crop are fixed independently of the candidates' output.
CENTER = (.40, .20, -.25)
RADIUS = .33
SETUP = f"""
from math import sin, cos, pi
from falcor import float2, float3

def warm(builder, name, position, target, intensity, angle):
    spotlight(builder, name, position, target, (28., 13., 19.), angle)

lens.__globals__['spotlight'] = warm
lens(sceneBuilder)
sceneBuilder.selectedCamera.position = float3(2.23, 2.76, 3.30)
sceneBuilder.selectedCamera.target = float3(.30, .53, -.16)
strip = TriangleMesh()
for i in range(33):
    a = pi*(i/32.-.5)
    for z in (-.5, .5):
        strip.addVertex(float3({RADIUS}*sin(a), {RADIUS}*cos(a), z),
                        float3(sin(a), cos(a), 0.), float2(i/32., z+.5))
    if i:
        j = 2*i-2
        strip.addTriangle(j, j+1, j+2)
        strip.addTriangle(j+1, j+3, j+2)
place(sceneBuilder, 'Curved strip', strip, diffuse('Strip matte', (.57,.57,.57)), {CENTER})
"""

SADDLE_CENTER = (.36, .24, -.23)
SADDLE_SETUP = f"""
from math import sqrt
from falcor import float2, float3

def cool(builder, name, position, target, intensity, angle):
    spotlight(builder, name, position, target, (10., 22., 30.), angle)

lens.__globals__['spotlight'] = cool
lens(sceneBuilder)
sceneBuilder.selectedCamera.position = float3(2.40, 2.31, 3.64)
sceneBuilder.selectedCamera.target = float3(.27, .49, -.19)
saddle = TriangleMesh()
for i in range(25):
    for j in range(25):
        x, z = .94*(i/24.-.5), .94*(j/24.-.5)
        y = .6*x*x-.5*z*z+.15*x*z
        nx, nz = -1.2*x-.15*z, z-.15*x
        inv = 1./sqrt(1.+nx*nx+nz*nz)
        saddle.addVertex(float3(x,y,z),float3(nx*inv,inv,nz*inv),float2(i/24.,j/24.))
        if i and j:
            a = (i-1)*25+j-1
            saddle.addTriangle(a,a+1,a+25)
            saddle.addTriangle(a+1,a+26,a+25)
place(sceneBuilder, 'Saddle', saddle, diffuse('Saddle matte', (.46,.57,.61)), {SADDLE_CENTER})
"""

FIXTURES = {
    'strip': dict(setup=SETUP, file='lens-curved-strip.pyscene', mesh='Curved strip', position=(2.23,2.76,3.30),
                 target=(.30,.53,-.16), emitter=92417, scout=485443, reference=618743),
    'saddle': dict(setup=SADDLE_SETUP, file='lens-saddle.pyscene', mesh='Saddle', position=(2.40,2.31,3.64),
                   target=(.27,.49,-.19), emitter=73793, scout=772711, reference=559277),
}


def glass_clearance(exported,receiver):
    # Exact nearest distance from the sphere centre to the exported receiver triangles.
    glass = next(mesh for mesh in exported['meshes'] if mesh['name']=='Solid glass sphere')
    sheet = next(mesh for mesh in exported['meshes'] if mesh['name']==receiver)
    center = np.asarray(glass['translation'])
    radius = np.linalg.norm(glass['positions'],axis=1).max()
    vertices = np.asarray(sheet['positions'])+sheet['translation']-center
    tri = vertices[np.asarray(sheet['indices']).reshape(-1,3)]
    edge = np.roll(tri,-1,axis=1)-tri
    t = np.clip(-np.sum(tri*edge,axis=2)/np.maximum(np.sum(edge**2,axis=2),1e-30),0,1)
    closest = np.linalg.norm(tri+t[:,:,None]*edge,axis=2).min()
    normal = np.cross(edge[:,0],-edge[:,2])
    n2 = np.sum(normal**2,axis=1)
    foot = normal*(np.sum(normal*tri[:,0],axis=1)/np.maximum(n2,1e-30))[:,None]
    inside = (n2>1e-24) & np.all(np.sum(np.cross(edge,foot[:,None]-tri)*normal[:,None],axis=2)>=0,axis=1)
    if inside.any():
        closest = min(closest,np.linalg.norm(foot[inside],axis=1).min())
    return float(closest-radius), center, radius


def reference_region(directory,run,scratch,fixture):
    from render_density_reference import export_lens, lens_scene, mi, sensor_for

    mi.set_variant('cuda_ad_rgb')
    mi.set_log_level(mi.LogLevel.Error)
    exported = export_lens(directory,fixture['setup'])
    if (exported['light']['intensity'] != run['runtimeLights'][0]['intensity']
            or sum(mesh['name']==fixture['mesh'] for mesh in exported['meshes']) != 1):
        raise ValueError('Runtime and traced fixtures differ')
    gap,glass_center,glass_radius = glass_clearance(exported,fixture['mesh'])
    if fixture['mesh']=='Saddle' and gap<=0:
        raise ValueError('Independent saddle intersects the dielectric lens')
    loaded = lens_scene(exported)
    method = {'type':'ptracer','max_depth':-1,'rr_depth':5,'samples_per_pass':2}
    integrator = mi.load_dict(method)
    owner = np.fromfile(scratch/'sspmTerminalSurface.bin','<u4').reshape(*DIMENSIONS[::-1],2)[...,0]
    p,n,g = [exr(scratch/(name+'.exr'),'RGBA') for name in ('gPosW','sspmTerminalNormal','gDiffuseDepth')]
    if fixture['mesh'] == 'Curved strip':
        radial = np.linalg.norm(p[...,:2]-CENTER[:2],axis=-1)
        surface = (abs(radial-RADIUS) < .001) & (abs(p[...,2]-CENTER[2]) < .501) & (p[...,1]>CENTER[1])
    else:
        x,y,z = np.moveaxis(p[...,:3]-SADDLE_CENTER,-1,0)
        surface = (abs(x)<.471) & (abs(z)<.471) & (abs(y-(.6*x*x-.5*z*z+.15*x*z))<.001)
    mask = geometry_mask(p,n,g,owner) & surface
    ids,counts = np.unique(owner[mask],return_counts=True)
    if not len(ids) or max(counts) < 256:
        raise ValueError('No directly visible curved receiver')
    mask &= owner == ids[counts.argmax()]
    y,x = np.where(mask)
    bounds = [int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]
    sensor,_ = sensor_for(run['camera'],bounds,64)
    scout = np.array(mi.render(loaded,sensor=sensor,integrator=integrator,seed=fixture['scout'],spp=64))
    # Select the strongest 8x8 region on the geometry using a separate reference-only pilot.
    w = (bounds[2]-bounds[0]+7)//8
    cells = (y-bounds[1])//8*w+(x-bounds[0])//8
    lum = scout[y-bounds[1],x-bounds[0]] @ [.2126,.7152,.0722]
    cy,cx = divmod(int(np.bincount(cells,weights=lum).argmax()),w)
    center = np.array(bounds[:2])+[cx*8+4,cy*8+4]
    low = np.clip(center-80,[0,0],np.asarray(DIMENSIONS)-160)
    roi = [*low.tolist(),*(low+160).tolist()]
    x0,y0,x1,y1 = roi
    cropped_mask = mask[y0:y1,x0:x1]
    receiver_points = p[y0:y1,x0:x1,:3][cropped_mask]
    clearance = dict(meshMinimum=float(gap),evaluatedPixelsMinimum=float(np.min(np.linalg.norm(receiver_points-glass_center,axis=1))-glass_radius))
    return roi,cropped_mask,loaded,method,integrator,clearance


def study(directory, modes, spp, fixture):
    from render_density_reference import mi, render_roi, sensor_for

    helpers = ROOT/'data/HRender/scenes/caustic-benchmarks/caustic_scenes.py'
    scene = directory/fixture['file']
    scene.write_text("from runpy import run_path\nfrom falcor import TriangleMesh\n"
                     f"lens = run_path({str(helpers)!r})['lens_focus']\n"
                     "spotlight, place, diffuse = (lens.__globals__[k] for k in ('spotlight','place','diffuse'))\n"
                     + fixture['setup'], encoding='utf-8')
    anchor = None
    images = {}
    for mode in modes:
        folder = directory/mode
        folder.mkdir()
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            scratch = Path(temp)
            cmd = command(scene, '66', mode, 1., fixture['emitter'])
            cmd += ['--frames','1','--headless','--game-statistics-mode','1','--report',str(folder/'result.json'),
                    '--capture-dir',str(scratch),'--capture-no-raw','--capture-channels',
                    'finalOutput,gPosW,gDiffuseDepth,sspmTerminalNormal,sspmTerminalSurface' if anchor is None else 'finalOutput']
            save_json(folder/'command.json',cmd)
            with (folder/'console.log').open('wb') as log:
                subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240)
            run = read_json(folder/'result.json')
            s = run['surfaceBoundary']['causticScanline']
            game = run['gameS2']
            if (not run['success'] or (run['width'],run['height']) != DIMENSIONS or s['mode'] != MODES[mode]
                    or run['sspmNearGuiding']['actualTotalRays'] != PHOTON_COUNT or run['photonMaxBounces'] != 24
                    or not game['freshPhotonsEveryFrame'] or game['imageDenoising'] or game['radianceHistory']):
                raise ValueError('Unmatched holdout configuration')
            if anchor is None:
                anchor = run
                np.testing.assert_allclose(run['camera']['position'], fixture['position'], atol=2e-6)
                np.testing.assert_allclose(run['camera']['target'], fixture['target'], atol=2e-6)
                roi,mask,loaded,method,integrator,clearance = reference_region(directory,run,scratch,fixture)
                x0,y0,x1,y1 = roi
                crop = np.s_[y0:y1,x0:x1]
                if mask.sum() < 256:
                    raise ValueError('Holdout crop does not identify the receiver')
            else:
                assert_camera(run['camera'],anchor['camera'])
                if s['inputFingerprint'] != anchor['surfaceBoundary']['causticScanline']['inputFingerprint']:
                    raise ValueError('Different photon records in holdout')
            images[mode] = exr(scratch/'finalOutput.exr',region=crop).astype('f4')

    sensor,error = sensor_for(anchor['camera'],roi,256)
    reference,conv = render_roi(loaded,integrator,sensor,roi,spp,256,fixture['reference'])
    mi.Bitmap(reference).write(str(directory/'reference.exr'))
    np.savez_compressed(directory/'comparison.npz',reference=reference,mask=mask,**images)
    return dict(roi=roi,receiver=fixture['mesh'],receiverPixels=int(mask.sum()),spp=spp,
                referenceSeed=fixture['reference'],emitterSeed=fixture['emitter'],
                dielectricClearance=clearance,
                cropSelection=dict(renderer='independent particle tracer',spp=64,seed=fixture['scout'],blockSize=8),
                filter='box',integrator=method,convergence=conv,cameraRayMaxError=error,
                sceneSha256=sha256(scene),fixtureHelperSha256=sha256(helpers),
                exportedGeometrySha256=sha256(directory/'lens-inputs.json'),referenceSha256=sha256(directory/'reference.exr'),
                executableSha256=sha256(RUNTIME/'HRenderNew.exe'),
                photonFingerprint=anchor['surfaceBoundary']['causticScanline']['inputFingerprint'],
                methods={k:dict(cropRelativeL2=relative_l2(v,reference),
                                receiverRelativeL2=relative_l2(v[mask],reference[mask])) for k,v in images.items()})


def public_slab(directory, modes, reference_root, seed=1337, work_mode=48, split_depth=6, roulette=3):
    scene,focal = case_scene('sms',directory)
    ref_path = reference_root/'reference-sms-final/reference.json'
    meta = read_json(ref_path)
    if sha256(scene)!=meta['sceneSha256'] or tuple(meta['resolution'])!=DIMENSIONS:
        raise ValueError('The published slab and the independent reference must use the same assets and film')
    evidence = dict(sceneSha256=sha256(scene),referenceSha256=sha256(ref_path),referenceSpp=meta['spp'],seed=seed,
                    executableSha256=sha256(RUNTIME/'HRenderNew.exe'),methods={})
    # Check the asset and camera through the ordinary published-scene preset first.
    control = directory/'published-preset.json'
    with (directory/'published-preset.log').open('wb') as log:
        subprocess.run([os.environ.get('COMSPEC','cmd.exe'),'/d','/c',str(ROOT/'Start-HRender-SSPM-Paper.bat'),
                        '-Scene','SMS','-Headless','-Frames','1','-Report',str(control)],cwd=ROOT,
                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    published = read_json(control)
    settings = published['realtimeSspm']
    if (not published['success'] or settings['emitted']!=PHOTON_COUNT or settings['maxBounces']!=24 or
            (published['width'],published['height'])!=DIMENSIONS or published['denoise']):
        raise ValueError('Published-scene launcher settings differ')
    assert_camera(published['camera'],meta['camera'])
    evidence['publishedPreset'] = dict(renderer=published['renderer'],emitted=settings['emitted'],
                                        maxBounces=settings['maxBounces'],reportSha256=sha256(control))
    samples, fingerprint = {}, None
    for mode in modes:
        folder = directory/mode
        folder.mkdir()
        report,logfile = folder/'result.json',folder/'console.log'
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            cmd = command(scene,focal,mode,1.,seed,work_mode=work_mode,split_depth=split_depth,roulette=roulette)+['--frames','1','--headless','--game-statistics-mode','1',
                       '--report',str(report),'--capture-dir',temp,'--capture-no-raw','--capture-channels','finalOutput']
            save_json(folder/'command.json',cmd)
            with logfile.open('wb') as log:
                result = subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,timeout=180)
            row = evidence['methods'][mode] = dict(exitCode=result.returncode,consoleSha256=sha256(logfile))
            if result.returncode:
                diagnostic = next((line.strip() for line in logfile.read_text(encoding='utf-8',errors='replace').splitlines()
                                   if 'Transport A requires explicit' in line and 'Unsupported material:' in line),None)
                if not diagnostic:
                    raise RuntimeError(f'Unexpected native failure in {logfile}')
                row.update(status='material-rejected',diagnostic=diagnostic)
                continue
            run = read_json(report)
            game = run['gameS2']
            if (not run['success'] or run['seed']!=seed or game['causticScanline']!=MODES[mode] or not game['freshPhotonsEveryFrame'] or
                    game['imageDenoising'] or game['radianceHistory'] or run['photonMaxBounces']!=24 or
                    run['sspmNearGuiding']['actualTotalRays']!=PHOTON_COUNT or (run['width'],run['height'])!=DIMENSIONS):
                raise ValueError(f'Unexpected settings for {mode} in the public scene')
            assert_camera(run['camera'],meta['camera'])
            scan = run['surfaceBoundary']['causticScanline']
            if fingerprint is not None and scan['inputFingerprint'] != fingerprint:
                raise ValueError('Different public-slab beam records')
            fingerprint = scan['inputFingerprint']
            row.update(status='rendered',reportSha256=sha256(report),regions={},emitted=PHOTON_COUNT,
                       beams=scan['beams'],inputFingerprint=fingerprint,spanRecords=scan.get('spanRecords',0))
            for name,region in meta['regions'].items():
                image_path = ref_path.parent/region['image']
                if sha256(image_path)!=region['sha256']:
                    raise ValueError(f'Changed public reference for {name}')
                x0,y0,x1,y1 = region['roi']
                image = exr(Path(temp)/'finalOutput.exr',region=np.s_[y0:y1,x0:x1])
                reference = exr(image_path)
                samples['reference-'+name] = reference
                samples[mode+'-'+name] = image
                row['regions'][name] = dict(relativeL2=relative_l2(image,reference),
                                            meanY=float((image @ [.2126,.7152,.0722]).mean()),
                                            referenceMeanY=float((reference @ [.2126,.7152,.0722]).mean()),
                                            referenceHalvesRelativeL2=region['relativeL2IndependentHalves'])
    if samples:
        np.savez_compressed(directory/'comparison.npz',**samples)
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--modes',nargs='+',choices=MODES,required=True)
    parser.add_argument('--fixture',choices=(*FIXTURES,'public-slab'),default='strip')
    parser.add_argument('--spp',type=int,default=16384)
    parser.add_argument('--reference-root',type=Path,default=OUTPUT/'SSPM-Fixed-Budget-S2-20261110')
    parser.add_argument('--work-mode',type=int,default=48)
    parser.add_argument('--split-depth',type=int,default=6)
    parser.add_argument('--roulette',type=int,default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(OUTPUT) or out.exists() or args.spp < 512 or args.spp % 512:
        parser.error('Use a fresh project output directory and an even number of 256-spp batches')
    out.mkdir(parents=True)
    if args.fixture=='public-slab':
        evidence = public_slab(out,args.modes,args.reference_root,work_mode=args.work_mode,split_depth=args.split_depth,roulette=args.roulette)
    else:
        evidence = study(out,args.modes,args.spp,FIXTURES[args.fixture])
    save_json(out/'evidence.json',evidence)
