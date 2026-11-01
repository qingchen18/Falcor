"""冻结近景候选并串行验证；正式计时与截图/视频运行分开。"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

from run_surface_flux_c1 import ROOT, RUNTIME, save, sha, storage
from run_view_stability_v1 import identity
from run_near_field_v3 import view
from validate_near_field_v3 import contracts, formal


def freeze(out,label):
    path=out/(label+'-source.json');current=identity()
    for source in (ROOT/'Source/HRender/Shaders').rglob('*'):
        if source.suffix in ['.slang','.slangh']:
            deployed=RUNTIME/'shaders/HRender'/source.relative_to(ROOT/'Source/HRender')
            assert deployed.is_file() and sha(source)==sha(deployed),source
    if path.exists():
        assert json.loads(path.read_text(encoding='utf-8'))==current
    else:
        save(path,current)
        shutil.copy2(RUNTIME/'HRenderNew.exe',out/('HRenderNew-'+label+'.exe'))
        with zipfile.ZipFile(out/(label+'-source.zip'),'w',zipfile.ZIP_DEFLATED) as z:
            for name in current['rendererSources']:z.write(ROOT/name,name)


def environment(out,name):
    result=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,utilization.gpu,memory.used,temperature.gpu,clocks.gr,power.draw',
                           '--format=csv'],capture_output=True,text=True)
    save(out/(name+'.json'),{'command':'nvidia-smi --query-gpu', 'returnCode':result.returncode,
                            'output':result.stdout,'error':result.stderr})


def main(out,phase,label):
    assert out.is_relative_to(Path('E:/HRenderResults').resolve())
    freeze(out,label)
    if phase in ['all','views']:
        for pose in ['near','close']:
            for component in ['combined','global','caustic']:
                assert json.loads((out/f'{label}-{pose}-{component}-source.json').read_text(encoding='utf-8'))==identity()
    if phase in ['all','views']:
        for pose in ['far','near','close','up','side','rotate','transition-a','transition-b','transition-c','mid']:
            if not (out/f'{label}-{pose}-combined/analysis.json').is_file():
                view(out,label,pose,'combined',['--game-surface-boundary','7'])
            stats=json.loads((out/f'{label}-{pose}-combined/analysis.json').read_text(encoding='utf-8'))
            assert stats['unrepresented']==stats['nearChartFallbacks']==0,(pose,stats)
            assert stats['boundary']['capacityOverflow']==stats['boundary']['planeSlotCollisions']==0,(pose,stats['boundary'])
        for pose in ['far','close']:
            if not (out/f'legacy-{label}-{pose}-combined/analysis.json').is_file():
                view(out,'legacy-'+label,pose,'combined',['--game-surface-boundary','4'])
    if phase in ['all','contracts'] and not (out/(label+'-contracts.json')).is_file():
        contracts(out,7,label)
    if phase in ['all','formal']:
        environment(out,'environment-before-formal')
        formal(out,7,label)
        environment(out,'environment-after-formal')
    assert identity()==json.loads((out/(label+'-source.json')).read_text(encoding='utf-8'))
    print('Phase complete',phase,'archive MiB',round(storage(out)/2**20,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['all','views','contracts','formal'],required=True)
    p.add_argument('--candidate',default='f1')
    a=p.parse_args();main(a.output.resolve(),a.phase,a.candidate)
