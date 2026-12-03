"""Register public slab receiver hits, throughput and diffuse albedo to Mitsuba primary paths."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from analyze_surface_replay import exr, relative_l2
from render_density_reference import dr, mi, sensor_for, sms_scene
from run_caustic_scanline import check_camera, command, run
from run_fixed_budget_density import OUTPUT, case_scene, read_json, save_json, sha256


def prefix_radiance(scene,camera,roi,spp,seed,offline_image):
    """Tag ordinary radiance paths by reflections before their first diffuse hit."""
    width,height = roi[2]-roi[0],roi[3]-roi[1]
    batch = 32
    sensor,_ = sensor_for(camera,roi,1)
    integrator = mi.load_dict({'type':'path','max_depth':-1,'rr_depth':5})
    halves = np.zeros((2,2,height,width,3),dtype='f8')
    truncated = 0
    for step in range(spp//batch):
        sampler = mi.load_dict({'type':'independent','sample_count':1})
        size = width*height*batch
        sampler.seed(seed+step*1009,size)
        pixel = dr.arange(mi.UInt32,size)//batch
        jitter = sampler.next_2d()
        uv = mi.Point2f((pixel%width+jitter.x)/width,(pixel//width+jitter.y)/height)
        ray,_ = sensor.sample_ray(0.,.5,uv,mi.Point2f(.5))
        active = dr.full(mi.Bool,True,size)
        terminal,reflected = dr.zeros(mi.Bool,size),dr.zeros(mi.Bool,size)
        weight = dr.full(mi.Color3f,1.,size)
        for _ in range(64):
            si = scene.ray_intersect(ray,active=active)
            active &= si.is_valid()
            bsdf = si.bsdf()
            diffuse = active & mi.has_flag(bsdf.flags(),mi.BSDFFlags.DiffuseReflection)
            terminal |= diffuse
            active &= ~diffuse
            if not dr.any(active): break
            sample,bs_weight = bsdf.sample(mi.BSDFContext(),si,sampler.next_1d(),sampler.next_2d(),active)
            active &= sample.pdf>0.
            alternative,_ = bsdf.sample(mi.BSDFContext(),si,mi.Float(.99999994),mi.Point2f(.5),active)
            reflected |= (active & mi.has_flag(sample.sampled_type,mi.BSDFFlags.DeltaReflection)
                          & mi.has_flag(alternative.sampled_type,mi.BSDFFlags.DeltaTransmission))
            weight = dr.select(active,weight*bs_weight,weight)
            ray = dr.select(active,si.spawn_ray(si.to_world(sample.wo)),ray)
        truncated += int(dr.count(active)[0])
        outgoing,_,_ = integrator.sample(scene,sampler,mi.RayDifferential3f(ray),active=terminal)
        weighted = dr.select(terminal,weight*outgoing,0.)
        for group,tag in enumerate((~reflected,reflected)):
            sums = dr.block_sum(dr.select(tag,weighted,0.),batch)
            halves[int(step >= spp//(2*batch)),group] += np.asarray(sums).T.reshape(height,width,3)/(spp/2)
    if not np.isfinite(halves).all(): raise ValueError('Non-finite reference path contributions')
    luma = np.array([.2126,.7152,.0722])
    means = (halves@luma).mean(axis=(2,3))
    sums = means.sum(axis=1)
    if min(sums)<=0: raise ValueError('Empty independent reference path groups')
    return dict(spp=spp,firstSeed=seed,prefixLimit=64,truncatedRays=truncated,
                meanYWithoutOptionalReflection=float(means[:,0].mean()),
                meanYWithOptionalReflection=float(means[:,1].mean()),
                optionalReflectionEnergyFraction=float(means[:,1].sum()/sums.sum()),
                fractionInIndependentHalves=(means[:,1]/sums).tolist(),meanYInHalves=sums.tolist(),
                archivedReferenceMeanY=float((offline_image@luma).mean()))


def reference_paths(scene, camera, roi):
    x0,y0,x1,y1 = roi
    width,height = x1-x0,y1-y0
    sensor,ray_error = sensor_for(camera,roi,1)
    index = dr.arange(mi.UInt32,width*height)
    uv = mi.Point2f((index%width+.5)/width,(index//width+.5)/height)
    ray,_ = sensor.sample_ray(0.,.5,uv,mi.Point2f(.5))
    active = dr.full(mi.Bool,True,width*height)
    valid = dr.zeros(mi.Bool,width*height)
    position = dr.zeros(mi.Point3f,width*height)
    albedo = dr.zeros(mi.Color3f,width*height)
    thp = dr.full(mi.Color3f,1.,width*height)
    transmissions = dr.zeros(mi.UInt32,width*height)
    for _ in range(24):
        si = scene.ray_intersect(ray,active=active)
        active &= si.is_valid()
        bsdf = si.bsdf()
        diffuse = active & mi.has_flag(bsdf.flags(),mi.BSDFFlags.DiffuseReflection)
        position = dr.select(diffuse,si.p,position)
        albedo = dr.select(diffuse,bsdf.eval_diffuse_reflectance(si,diffuse),albedo)
        valid |= diffuse
        active &= ~diffuse
        if not dr.any(active): break
        # Choose transmission whenever it exists; TIR reflects. The returned
        # BSDF weight contains the inverse discrete selection probability.
        sample,weight = bsdf.sample(mi.BSDFContext(),si,mi.Float(.99999994),mi.Point2f(.5),active)
        active &= sample.pdf>0.
        thp = dr.select(active,thp*weight*sample.pdf,thp)
        transmitted = active & mi.has_flag(sample.sampled_type,mi.BSDFFlags.DeltaTransmission)
        transmissions += dr.select(transmitted,1,0)
        ray = si.spawn_ray(si.to_world(sample.wo))
    def rgb(value):
        return np.asarray(value).reshape(3,height,width).transpose(1,2,0).astype('f8')
    return dict(valid=np.asarray(valid).reshape(height,width),position=rgb(position),albedo=rgb(albedo),
                throughput=rgb(thp),transmissions=np.asarray(transmissions).reshape(height,width)),ray_error


def spatial_error(estimate,truth):
    h,w = truth.shape[:2]
    error = estimate-truth
    power = np.square(error).sum()
    luma = np.array([.2126,.7152,.0722])
    true_y,est_y = truth@luma,estimate@luma
    bright = true_y>=np.quantile(true_y,.90)
    bands = {}
    for side in (2,4,8,16):
        block_means = error.reshape(h//side,side,w//side,side,3).mean(axis=(1,3))
        bands[str(side)] = float(side**2*np.square(block_means).sum()/power)
    return dict(squaredErrorInBlockMeans=bands,brightestReferenceDecilePixels=int(bright.sum()),
                meanLuminanceRatio=float(est_y.mean()/true_y.mean()),
                brightestReferenceDecileRatio=float(est_y[bright].mean()/true_y[bright].mean()))


def optical_width(directory,source,focal,camera,reference,metadata):
    mode = 'held-out-hits'
    results = {}
    count = None
    for scale in (.5,1.,2.):
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            path = Path(temp)
            row,_ = run(directory/f'optical-width-{scale:g}',command(source,focal,mode,scale,1337),
                        mode,1,'quality',path)
            check_camera(row['camera'],camera)
            n = row['scanline']['beams']
            if count is not None and n!=count: raise ValueError('Different emitted footprint count')
            count = n
            r = results[str(scale)] = dict(beams=n,postScaleFingerprint=row['scanline']['inputFingerprint'],regions={})
            for name,meta in metadata.items():
                x0,y0,x1,y1 = meta['roi']
                crop = exr(path/'finalOutput.exr',region=np.s_[y0:y1,x0:x1])
                truth = exr(reference/meta['image'])
                r['regions'][name] = dict(relativeL2=relative_l2(crop,truth),**spatial_error(crop,truth))
    return results


def evaluate(directory, reference_root, prefix_spp):
    directory.mkdir(parents=True)
    source,focal = case_scene('sms',directory)
    ref = reference_root/'reference-sms-final'
    info = read_json(ref/'reference.json')
    if sha256(source)!=info['sceneSha256']: raise ValueError('Slab input differs from the path-traced reference')
    mode = 'receiver-field-active'
    result = dict(sceneSha256=sha256(source),referenceSpp=info['spp'],regions={})
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        path = Path(temp)
        row,_ = run(directory/'native',command(source,focal,mode,1.,1337),mode,1,'quality',path,
                    extra_channels=('gPosW','gPathInfo','gThp','gDiffuseRadianceHitDist','gPhotonImage'))
        check_camera(row['camera'],info['camera'])
        mi.set_variant('cuda_ad_rgb')
        scene = sms_scene(source)
        for name,meta in info['regions'].items():
            roi = meta['roi']
            x0,y0,x1,y1 = roi
            region = np.s_[y0:y1,x0:x1]
            status = exr(path/'gPhotonImage.exr',channels='A',region=region)[...,0]
            if not np.array_equal(status,status.astype('u4')): raise ValueError('Nonintegral surface status')
            flags,counts = np.unique(status,return_counts=True)
            truth,error = reference_paths(scene,row['camera'],roi)
            pos = exr(path/'gPosW.exr',channels='RGBA',region=region)
            rgb = exr(path/'finalOutput.exr',region=region)
            albedo = exr(path/'gDiffuseRadianceHitDist.exr',region=region)
            throughput = exr(path/'gThp.exr',region=region)
            depth = exr(path/'gPathInfo.exr',region=region)[...,2]
            image = ref/meta['image']
            if sha256(image)!=meta['sha256']: raise ValueError('Changed independent radiance reference')
            radiance = exr(image)
            distance = np.linalg.norm(pos[...,:3]-truth['position'],axis=-1)
            hits = (pos[...,3]>.5)&truth['valid']
            same = hits & (distance<=.001) & (depth==truth['transmissions'])
            if not same.any(): raise ValueError(f'No registered paths in {name}')
            material = albedo*throughput
            expected = truth['albedo']*truth['throughput']
            good = same & (material>.0001).all(axis=-1)
            # At a diffuse terminal, test the isolated multiplicative response.
            # This experiment holds incident illumination fixed.
            corrected = rgb[good]*expected[good]/material[good]
            result['regions'][name] = dict(pixels=int(hits.size),bothHits=int(hits.sum()),matchedPaths=int(same.sum()),
                validMitsuba=int(truth['valid'].sum()),validNative=int((pos[...,3]>.5).sum()),
                sameTransmissionCount=int(((depth==truth['transmissions'])&hits).sum()),
                nativeTransmissionRange=[int(depth[hits].min()),int(depth[hits].max())],rayMaxError=error,
                surfaceStatusHistogram={str(int(flag)):int(count) for flag,count in zip(flags,counts)},
                positionErrorWorldP50P99=np.percentile(distance[hits],[50,99]).tolist(),
                terminalAlbedoRelativeL2=relative_l2(albedo[same],truth['albedo'][same]),
                cameraThroughputRelativeL2=relative_l2(throughput[same],truth['throughput'][same]),
                responseCheckPixels=int(good.sum()),originalRadianceRelativeL2=relative_l2(rgb[good],radiance[good]),
                replacedResponseRelativeL2=relative_l2(corrected,radiance[good]),
                fullCropSpatialError=spatial_error(rgb,radiance),
                referenceIndependentHalvesL2=meta['relativeL2IndependentHalves'])
            np.savez_compressed(directory/(name+'.npz'),native=rgb,reference=radiance,matched=same,albedo=albedo,
                                mitsubaAlbedo=truth['albedo'],throughput=throughput,mitsubaThroughput=truth['throughput'])
            save_json(directory/'paths.json',result)
            if prefix_spp:
                result['regions'][name]['referencePrefix'] = prefix_radiance(
                    scene,row['camera'],roi,prefix_spp,573811 if name=='wood' else 841127,radiance)
                save_json(directory/'paths.json',result)
    result['opticalWidth'] = optical_width(directory,source,focal,info['camera'],ref,info['regions'])
    save_json(directory/'paths.json',result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prefix-spp',type=int,default=32768)
    args = p.parse_args()
    root = args.output.resolve()
    if not root.is_relative_to(OUTPUT) or root.exists() or args.prefix_spp<0 or args.prefix_spp%64:
        p.error('Use a fresh project output directory and a nonnegative multiple of 64 spp')
    evaluate(root,args.reference_root,args.prefix_spp)
