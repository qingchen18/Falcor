"""Compare RGB ring caustics to independent light tracing on the same visible floor."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from compare_surface_scatter import LUMA, read, rgba, rgb_error
from render_density_reference import export_lens, lens_scene, mi, render_roi, sensor_for
from run_caustic_scanline import MODES, SIZE, check_camera, command, fixture, run
from run_fixed_budget_density import OUTPUT, read_json, save_json, sha256


def study(directory, modes, spp, work_mode, split_depth, roulette, reuse=None):
    directory.mkdir(parents=True, exist_ok=False)
    scene, focal = fixture('ring-mixed', directory)
    inputs = export_lens(directory, 'lens(sceneBuilder, True)', 'glass_ring')
    geometry_hash = sha256(directory/'lens-inputs.json')
    images = {}
    for mode in modes:
        print('Native RGB /',mode,flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            path = Path(tmp)
            _, report = run(directory/mode, command(scene,focal,mode,1.,1337,work_mode=work_mode,split_depth=split_depth,roulette=roulette), mode, 1, 'quality',
                            path, extra_channels=('gPosW','gPathInfo') if not images else ())
            stamp = report['surfaceBoundary']['causticScanline']['inputFingerprint']
            if images:
                check_camera(camera, report['camera'])
                if stamp != fingerprint:
                    raise ValueError('Unmatched ring light paths')
            else:
                camera, fingerprint = report['camera'], stamp
                if len(report['runtimeLights']) != len(inputs['lights']):
                    raise ValueError('Different light counts')
                for light, runtime in zip(inputs['lights'],report['runtimeLights']):
                    direction = np.subtract(light['target'], light['position'])
                    for v, k in [(direction/np.linalg.norm(direction), 'direction'),(light['position'],'position'),
                                 (light['intensity'],'intensity'),(light['angle'],'openingAngle'),(0.,'penumbraAngle')]:
                        np.testing.assert_allclose(v, runtime[k], rtol=1e-6, atol=1e-6)
                positions = rgba(path/'gPosW.exr')
                transmission = rgba(path/'gPathInfo.exr')[...,2]>.5
                # gPosW is the terminal camera hit and can lie behind the ring.
                floor = (positions[...,3]>.5) & (abs(positions[...,1])<1e-4) & ~transmission
            images[mode] = read(path/'finalOutput.exr')
    if reuse:
        metadata = read_json(reuse/'comparison.json')
        check_camera(camera,metadata['camera'])
        if (metadata['spp']!=spp or sha256(scene)!=metadata['sceneSha256']
                or sha256(reuse/'lens-inputs.json')!=geometry_hash):
            raise ValueError('Different film reference, source geometry, materials or lights')
        region = metadata['roi']
        x,y,x1,y1 = region
        mask = floor[y:y1,x:x1]
        images = {m:i[y:y1,x:x1].copy() for m,i in images.items()}
        with np.load(reuse/'reference-crop.npz') as old:
            np.testing.assert_array_equal(mask,old['mask'])
            reference = old['reference']
        np.savez_compressed(directory/'reference-crop.npz',reference=reference,mask=mask,**images)
        metadata.update(inputFingerprint=fingerprint,geometrySha256=geometry_hash,referenceArchiveSha256=sha256(reuse/'reference-crop.npz'),
                        methods={m:rgb_error(reference[mask],img[mask]) for m,img in images.items()})
        save_json(directory/'comparison.json',metadata)
        return
    print('Registering the native geometry with the offline scene',flush=True)
    mi.set_variant('scalar_rgb')
    mi.set_log_level(mi.LogLevel.Error)
    loaded = lens_scene(inputs)
    sensor,_ = sensor_for(camera,(0,0,*SIZE),1)
    native_glass, offline_glass, differences = [], [], []
    dielectric_index = next(i for i,m in enumerate(inputs['meshes']) if m['name']=='Closed glass ring')
    torus = next(s for s in loaded.shapes() if s.id()==f'mesh{dielectric_index}')
    for y in range(8,SIZE[1],16):
        for x in range(8,SIZE[0],16):
            ray,_ = sensor.sample_ray(0.,.5,mi.Point2f((x+.5)/SIZE[0],(y+.5)/SIZE[1]),mi.Point2f(.5))
            hit = loaded.ray_intersect(ray)
            native_glass.append(transmission[y,x])
            offline_glass.append(hit.is_valid() and hit.shape==torus)
            if floor[y,x] and hit.is_valid():
                differences.append(np.linalg.norm(np.array(hit.p)-positions[y,x,:3]))
    dielectric_pixels = int(np.sum(native_glass))
    silhouette_agreement = float(np.mean(np.equal(native_glass,offline_glass)))
    if dielectric_pixels<128 or silhouette_agreement<.995 or not differences or np.percentile(differences,99)>1e-3:
        raise ValueError(f'Geometry registration failed: {dielectric_pixels} glass hits, agreement {silhouette_agreement}, floor {np.percentile(differences,99)}')
    del hit,sensor,loaded,torus
    mi.set_variant('cuda_ad_rgb')
    loaded = lens_scene(inputs)
    method = dict(type='ptracer', max_depth=-1, rr_depth=5, samples_per_pass=2)
    integrator = mi.load_dict(method)
    # Each scout pixel integrates over an 8x8 block of the original film. Only the
    # independent pilot and native geometry select the crop used by every method.
    scout_size = (SIZE[0]//8,SIZE[1]//8)
    sensor,_ = sensor_for(camera,(0,0,*scout_size),1024,scout_size)
    print('Rendering independent low-resolution feature locator',flush=True)
    scout = np.array(mi.render(loaded,sensor=sensor,integrator=integrator,seed=734191,spp=1024)) @ LUMA
    all_floor = floor.reshape(scout_size[1],8,scout_size[0],8).all(axis=(1,3))
    if not all_floor.any() or not np.isfinite(scout).all() or scout[all_floor].max()<=0:
        raise ValueError('No lit, directly visible floor patch in the scout')
    cy,cx = np.unravel_index(np.where(all_floor,scout,-1).argmax(),scout.shape)
    x,y = np.clip(np.array([cx,cy])*8+4-80,[0,0],np.asarray(SIZE)-160)
    region = (int(x),int(y),int(x)+160,int(y)+160)
    mask = floor[y:y+160,x:x+160]
    images = {m:i[y:y+160,x:x+160].copy() for m,i in images.items()}
    sensor, ray_error = sensor_for(camera,region,64)
    reference, convergence = render_roi(loaded,integrator,sensor,region,spp,64,936827)
    np.savez_compressed(directory/'reference-crop.npz',reference=reference,mask=mask,**images)
    save_json(directory/'comparison.json',dict(spp=spp,roi=region,sceneSha256=sha256(scene),geometrySha256=geometry_hash,floorPixels=int(mask.sum()),
              camera=camera,pilotSeed=734191,referenceSeed=936827,integrator=method,convergence=convergence,
              cameraRayMaxError=ray_error,registeredDielectricPixels=dielectric_pixels,glassSilhouetteAgreement=silhouette_agreement,
              directFloorPositionP99=float(np.percentile(differences,99)),
              inputFingerprint=fingerprint,methods={m:rgb_error(reference[mask],img[mask]) for m,img in images.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--modes', nargs='+', choices=tuple(MODES), required=True)
    parser.add_argument('--spp', type=int, default=8192)
    parser.add_argument('--work-mode', type=int, default=48)
    parser.add_argument('--split-depth', type=int, default=6)
    parser.add_argument('--roulette', type=int, default=3)
    parser.add_argument('--reuse-reference',type=Path)
    args = parser.parse_args()
    dest = args.output.resolve()
    if not dest.is_relative_to(OUTPUT) or dest == OUTPUT or args.spp<128 or args.spp%128:
        parser.error('Choose a new project output and a positive multiple of 128 spp')
    study(dest, args.modes, args.spp, args.work_mode, args.split_depth, args.roulette, args.reuse_reference)
