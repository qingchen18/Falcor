"""Export small, source-provenanced noise/A+B records for Git publication."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--noise-results', type=Path, required=True)
    parser.add_argument('--ab-results', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    out = args.destination.resolve()
    assert not (out/'summary.json').exists(), 'Refuse to replace a published record.'
    noise = load(args.noise_results/'metrics.json')
    ab = load(args.ab_results/'metrics.json')
    after = load(args.ab_results/'after.json')
    verification = load(args.ab_results/'verification.json')
    root = Path(__file__).resolve().parents[2]
    assert all(sha(root/name)==digest for name,digest in after['sourceHashes'].items())
    out.mkdir(parents=True,exist_ok=True)
    pictures = out/'images'
    pictures.mkdir(exist_ok=True)
    images = {}
    for name in ['A-cost.png','B-water-comparison.png','B-contracts.png']:
        source = args.ab_results/'final'/name
        target = pictures/name
        assert not target.exists()
        shutil.copy2(source,target)
        assert sha(source)==sha(target)
        images[name] = {'sha256':sha(target),'bytes':target.stat().st_size}
    records = {
        'measurementBaseCommit':after['head'],
        'measurementState':'Uncommitted measured renderer sources, identified by sourceHashes; not a claim about the base commit alone.',
        'width':1920,'height':1080,'initialPhotons':3000000,
        'imageDenoising':False,'radianceHistory':False,'vrEnabled':False,
        'defaultReceivers':'Legacy','surfaceBAcceptedAsDefault':False,
        'noiseSampling':{
            'roomGlobalVarianceReduction':noise['sweep']['variants']['balanced']['global']['regions']['room']['varianceReduction'],
            'roomCausticVarianceReduction':noise['sweep']['variants']['balanced']['caustic']['regions']['room']['varianceReduction'],
            'pairedPerformance':noise['performance']['summary']},
        'aStatisticsParity':ab['a-smoke'],
        'aStatisticsPerformance':ab['a-performance'],
        'bCorrectness':ab['b-final']['proofs'],
        'bPerformance':ab['b-final-performance'],
        'bWindowedPerformance':ab['b-extras']['windowed'],
        'bThreeSeedQuality':ab['b-extras']['threeSeedQuality'],
        'bCoverage':ab['b-extras']['coverage'],
        'bDynamicParity':ab['b-extras']['dynamic'],
        'bStatisticsCrossCheck':load(args.ab_results/'cross-counter-check.json'),
        'gates':verification['gates'],'limitations':verification['limitations'],
        'measuredExecutableSha256':after['executableSha256'],
        'sourceHashes':after['sourceHashes'],'images':images,
        'evidenceFiles':{
            f'{folder.name}/{name}':sha(folder/name)
            for folder,names in [(args.noise_results,['metrics.json','after.json']),
                                  (args.ab_results,['metrics.json','after.json','verification.json','cross-counter-check.json'])]
            for name in names}
    }
    (out/'summary.json').write_text(json.dumps(records,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    assert size<3*2**20
    print(json.dumps({'destination':str(out),'bytes':size,'sourceHashCount':len(after['sourceHashes'])}))


if __name__=='__main__':
    main()
