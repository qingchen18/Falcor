"""将全分量缩核原型标记为失败对照；只移动本阶段明确列出的文件。"""
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/hrender'))
from run_surface_flux_c1 import RUNTIME,sha,save


def main(out):
    out=out.resolve()
    assert out==Path('E:/HRenderResults/SSPM-Color-Visibility-V2-20261031').resolve()
    density=RUNTIME/'shaders/HRender/Shaders/SSPM/BoundaryDensity.cs.slang'
    assert density.is_file()
    shutil.copy2(density,out/'r1-all-density-deployed.slang')
    shutil.copy2(RUNTIME/'HRenderNew.exe',out/'HRenderNew-r1-all.exe')
    moves=[(f'v2-final-{p}',f'r1-all-final-{p}') for p in ['side','up','rotate']]
    moves += [('v2-detail-rotate','r1-all-detail-rotate'),
              ('bounded-kernel-loop-parity.json','r1-all-bounded-loop-parity.json'),
              ('final-views-source.json','r1-all-views-source.json')]
    records=[]
    for before,after in moves:
        a,b=out/before,out/after
        assert a.resolve().parent==out and b.resolve().parent==out
        assert a.exists() and not b.exists()
        records.append({'from':before,'to':after})
        a.rename(b)
    save(out/'r1-all-rejection.json',{'reason':'Rescaling indirect Global at 512 chart cells exposed coarse chromatic cells in the upward view. Preserve the V1 Global bandwidth; narrow direct/caustic detail correction is retained separately.',
          'deployedDensitySha256':sha(out/'r1-all-density-deployed.slang'),
          'executableSha256':sha(out/'HRenderNew-r1-all.exe'),'moves':records})


if __name__=='__main__':main(Path(sys.argv[1]))
