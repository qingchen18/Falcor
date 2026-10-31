"""保留首次正式计时和对应源码，再隔离屏内/世界密度通道。"""
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/hrender'))
from run_view_stability_v1 import identity
from run_surface_flux_c1 import RUNTIME,save


out=Path(sys.argv[1]).resolve()
assert out==Path('E:/HRenderResults/SSPM-Color-Visibility-V2-20261031').resolve()
target=out/'pre-domain-r2'
assert not target.exists() and target.resolve().parent==out
target.mkdir()
current=identity();save(target/'source.json',current)
shutil.copy2(RUNTIME/'HRenderNew.exe',target/'HRenderNew.exe')
with zipfile.ZipFile(target/'source.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in current['rendererSources']:z.write(ROOT/name,name)
moved=[]
for source in sorted(out.glob('formal-*')):
    destination=target/source.name
    assert source.resolve().parent==out and destination.resolve().parent==target.resolve()
    assert not destination.exists()
    moved.append(source.name);source.rename(destination)
save(target/'retention.json',{'reason':'First formal runs retained. Isolate screen/world programs to remove shared-memory state from the screen-only density path; quality estimator unchanged.',
                             'moved':moved})
