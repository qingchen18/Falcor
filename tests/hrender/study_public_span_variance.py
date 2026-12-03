"""Measure single-frame variance and persistent reference error on the original SMS slab."""

import argparse
from pathlib import Path

import numpy as np

from run_fixed_budget_density import OUTPUT, read_json, save_json
from study_impact_holdout import public_slab
from validate_optical_spans import select


def study(root,reference):
    selected,_ = select(root)
    destination = root/'slab-seeds'
    destination.mkdir(exist_ok=False)
    folders = [root/'public-mesh-budget']
    for seed in (58013,31727,92417,42257,189733,713293,71953):
        folder = destination/str(seed)
        folder.mkdir()
        save_json(folder/'evidence.json',public_slab(folder,(selected,),reference,seed))
        folders.append(folder)
    cases = [read_json(f/'evidence.json') for f in folders]
    fingerprints = [e['methods'][selected]['inputFingerprint'] for e in cases]
    if (len(set(map(tuple,fingerprints)))!=len(folders) or
        any(len({e[key] for e in cases})!=1 for key in ('sceneSha256','referenceSha256','executableSha256'))):
        raise ValueError('Emission seeds must be distinct with the same scene, reference and Release')
    result = dict(seeds=[e.get('seed',1337) for e in cases],method=selected,inputFingerprints=fingerprints,
                  sceneSha256=cases[0]['sceneSha256'],executableSha256=cases[0]['executableSha256'],regions={})
    samples = {}
    for name in cases[0]['methods'][selected]['regions']:
        images = []
        for folder in folders:
            with np.load(folder/'comparison.npz') as data:
                truth = data['reference-'+name]
                images.append(data[selected+'-'+name])
        images = np.stack(images).astype(float)
        mean = images.mean(axis=0)
        k = len(images)
        power = np.sum(truth**2)
        mean_error = np.sum((mean-truth)**2)/power
        sample_variance = np.sum((images-mean)**2)/((k-1)*power)
        mean_sample_error = np.sum((images-truth)**2)/(k*power)
        np.testing.assert_allclose(mean_error+sample_variance*(k-1)/k,mean_sample_error,rtol=1e-12)
        result['regions'][name] = dict(singleFrameRmsRelative=float(np.sqrt(mean_sample_error)),
            ensembleRelative=float(np.sqrt(mean_error)),noiseRmsRelative=float(np.sqrt(sample_variance)),
            varianceShareOfSingleFrameMse=float(sample_variance/mean_sample_error),
            estimatedSquaredBiasOverReferencePower=float(mean_error-sample_variance/k),
            referenceHalvesRelativeL2=cases[0]['methods'][selected]['regions'][name]['referenceHalvesRelativeL2'])
        samples[name+'-mean'],samples[name+'-reference'] = mean,truth
    np.savez_compressed(destination/'mean.npz',**samples)
    save_json(destination/'variance.json',result)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--reference-root',type=Path,default=OUTPUT/'SSPM-Fixed-Budget-S2-20261110')
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(OUTPUT):
        parser.error('The experiment must be in project output')
    study(root,args.reference_root.resolve())
