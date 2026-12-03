"""Collect matched-frame evidence for the real-time screen-space release and plot the reference crops."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_surface_replay import exr, relative_l2
from compare_surface_scatter import LUMA, crop
from run_caustic_scanline import MODES, check_camera
from run_fixed_budget_density import OUTPUT, read_json, reference_for, save_json, sha256
from run_surface_replay import REFERENCE_BOX
from study_screen_band_impacts import reprojected_motion
from summarize_impact_study import cornell_motion
from summarize_visible_cells import focus_shape
from validate_optical_spans import CONTROL


def moving_lens(directory, methods):
    previous = OUTPUT/'SSPM-Screen-Bands-20261129'
    samples = []
    for frame in (20,21):
        stem = f'moving-focus-{frame}'
        camera = read_json(previous/'release-motion/lens-1-1337/density-filtered'/(stem+'.json'))
        sample = dict(camera=camera,reference=exr(previous/'moving-focus'/f'traced-{frame}.exr'))
        for mode in methods:
            check_camera(camera,read_json(directory/mode/(stem+'.json')))
            with np.load(directory/mode/(stem+'.npz')) as f:
                if 'world' in sample:
                    np.testing.assert_array_equal(f['roi'],sample['roi'])
                    np.testing.assert_allclose(f['world'],sample['world'],atol=2e-5,rtol=0.)
                sample.update(world=f['world'],roi=f['roi'])
                sample[mode] = f['image'].astype(float)
        samples.append(sample)
    return reprojected_motion(*samples,methods,20)


def measure(root, candidate, motion_dir, box):
    modes = (CONTROL,candidate)
    first = read_json(root/'release-window-1/summary.json')
    result = dict(candidate=candidate,photonCount=first['photonCount'],resolution=first['resolution'],
                  maxBounces=first['maxBounces'],history=False,imageDenoising=False,workMode=first['workMode'],
                  splitDepth=first['splitDepth'],roulette=first['roulette'],
                  executableSha256=first['executableSha256'],shaderSha256=first['includeSha256'],
                  environment=[read_json(root/name) for name in ('release-environment.json','release-environment-after.json')],
                  windows={},gpu={},quality={},boxReferenceSha256=sha256(box))
    for i in (1,2):
        directory = root/f'release-window-{i}'
        batch = read_json(directory/'summary.json')
        if (batch['modes']!=list(modes if i==1 else modes[::-1]) or batch['executableSha256']!=result['executableSha256']
                or any(batch[k]!=first[k] for k in ('workMode','splitDepth','roulette','includeSha256'))):
            raise ValueError('Release rounds use different inputs or order')
        for case,rows in batch['cases'].items():
            for m in modes:
                v = rows[m]
                runtime = read_json(directory/case/m/'result.json')
                if v['sampleCount']!=95 or runtime['snapshot'] or runtime['gameS2']['causticScanline']!=MODES[m]:
                    raise ValueError('Incomplete moving window')
                result['windows'].setdefault(case,{}).setdefault(m,[]).append(dict(**v['frameMs'],sampleCount=v['sampleCount']))
    result['bothScenesBothRunsWithinBudget'] = all(t['p95']<=33.3 for rows in result['windows'].values() for t in rows[candidate])
    for case, rows in read_json(root/'release-gpu/summary.json')['cases'].items():
        result['gpu'][case] = {}
        for m in modes:
            runtime = read_json(root/'release-gpu'/case/m/'result.json')
            stages = [s for s in runtime['performance']['sspmStages'] if s['frame']>first['warmupFrames']]
            row = rows[m]
            result['gpu'][case][m]=dict(pipeline=row['pipelineGpuMs'],reconstruction=row['reconstructMs'],
                traceDepositMs=float(np.median([s['traceDepositMs'] for s in stages])),
                coarseDraws=row['scanline']['coarseDraws'],fullDraws=row['scanline']['fullDraws'],
                reconstructionBytes=row['scanline']['bufferBytes'])
    with np.load(OUTPUT/'SSPM-Shared-Film-20261130/sphere-native/sphere-comparison.npz') as f:
        mask,truth = f['sphereInterior'],f['reference']
    for label in ('quality','second-seed'):
        for case,rows in read_json(root/label/'summary.json')['cases'].items():
            pair = result['quality'][case] = {}
            for m in modes:
                s = rows[m]['scanline']
                if s['inputFingerprint']!=rows[CONTROL]['scanline']['inputFingerprint']:
                    raise ValueError('Unmatched light paths')
                pair[m] = {k:v for k,v in rows[m].items() if k.startswith('offline')}
                pair[m]['inputFingerprint'] = s['inputFingerprint']
                pair[m]['beams'] = s['beams']
                d = root/label/case/m
                if (d/'focus-linear.npz').is_file(): pair[m]['focusShape']=focus_shape(d)
                if (d/'curved-linear.npz').is_file():
                    with np.load(d/'curved-linear.npz') as f:
                        pair[m]['sphereInterior'] = relative_l2(f['image'][mask],truth[mask])
            pair['vsControl'] = rows['frames']['1']
    motion = read_json(motion_dir/'summary.json')['cases']['near-1-1337']['motion']
    result['motion'] = cornell_motion(motion_dir/'near-1-1337',motion,modes)
    result['heldCameraP95'] = {k:{m:v['heldP95AbsDeltaY'][m] for m in modes} for k,v in motion.items()}
    result['movingLens'] = moving_lens(motion_dir/'lens-1-1337',modes)
    result['receiverEdges'] = read_json(root/'receiver-edges/edges.json')
    result['ringReference'] = read_json(root/'ring-reference/comparison.json')
    result['publicSlab'] = read_json(root/'public-slab/evidence.json')
    result['launcher'] = {}
    for scene in ('front','ring-mixed'):
        path = root/f'launcher-{scene}.json'
        report = read_json(path)
        launched = report['sspmNearGuiding']
        result['launcher'][scene] = dict(reportSha256=sha256(path),mode=report['gameS2']['causticScanline'],
            resolution=[report['width'],report['height']],maxBounces=report['photonMaxBounces'],
            freshPhotons=report['gameS2']['freshPhotonsEveryFrame'],history=report['gameS2']['radianceHistory'],
            denoising=report['gameS2']['imageDenoising'],pilot=launched['pilotRays'],main=launched['mainRays'],
            actualPaths=launched['actualTotalRays'])
    return result


def figure(root, candidate, box, dest):
    directory = root/'quality/near-1-1337'
    gt = reference_for('cornell',read_json(directory/CONTROL/'result.json'),box)
    sets = []
    for region in ('box','floor'):
        row = []
        for m in (CONTROL,candidate):
            with np.load(directory/m/'room-details.npz') as f:
                row.append(f[region]); bounds = f[region+'XYWH']
        sets.append([crop(gt,bounds),*row])
    with np.load(root/'ring-reference/reference-crop.npz') as f:
        sets.append([np.where(f['mask'][...,None],f[key],0.) for key in ('reference',CONTROL,candidate)])
    fig,axes = plt.subplots(3,3,figsize=(9,6.8),layout='constrained')
    for label,axis in zip(('Offline reference','Optical footprints','Real-time preset'),axes[0]): axis.set_title(label)
    for row,(images,name) in enumerate(zip(sets,('Cornell box','Cornell floor','RGB ring floor'))):
        for ax,rgb in zip(axes[row],images):
            linear = np.maximum(0.,rgb)
            mapped = linear/(1.+linear@LUMA)[...,None]
            display = np.where(mapped<=.0031308,12.92*mapped,1.055*mapped**(1/2.4)-.055)
            ax.imshow(np.clip(display,0.,1.),interpolation='nearest')
            ax.set(xticks=[],yticks=[])
        axes[row,0].set_ylabel(name)
    fig.savefig(dest,dpi=155); plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--candidate',required=True,choices=tuple(MODES))
    p.add_argument('--motion-dir',type=Path)
    p.add_argument('--box-reference',type=Path,default=REFERENCE_BOX)
    args = p.parse_args()
    output = measure(args.root,args.candidate,args.motion_dir or args.root/'motion',args.box_reference)
    args.destination.mkdir(parents=True,exist_ok=True)
    save_json(args.destination/'validation.json',output)
    figure(args.root,args.candidate,args.box_reference,args.destination/'reference-crops.png')
