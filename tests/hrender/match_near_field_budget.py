"""仅按完整GPU计时选择贴墙预算，冻结后再测八种子合成画质。"""
import argparse
import json
from pathlib import Path
import statistics
import sys

from validate_near_field_v3 import performance
from measure_near_field_v3 import measure
from run_surface_flux_c1 import ROOT, save, storage
from run_view_stability_v1 import identity

sys.path.insert(0,str(ROOT/'tools/quality'))
from summarize_near_field_v3 import quality


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def main(out,candidate):
    assert out.is_relative_to(Path('E:/HRenderResults').resolve())
    source=load(out/(candidate+'-source.json'));assert identity()==source
    target=statistics.median(load(out/f'formal-r{i}-v2-close-gpu-summary.json')['p50'] for i in range(3))
    full=statistics.median(load(out/f'formal-r{i}-{candidate}-close-gpu-summary.json')['p50'] for i in range(3))
    selection=out/'equal-time-selection.json'
    if selection.is_file():
        chosen=load(selection);assert chosen['source']==source
        photons=chosen['photons']
    else:
        performance(out,'equal-screen-half','close',7,False,1300000)
        half=load(out/'equal-screen-half-close-gpu-summary.json')['p50']
        slope=(full-half)/1300000
        fixed=full-slope*2600000
        screens=[{'photons':2600000,'p50':full},{'photons':1300000,'p50':half}]
        if slope<=0 or fixed>=target:
            save(out/'equal-time.json',{'matched':False,'screens':screens,'description':
                '贴墙预算初筛没有得到可信的配平点；当前不能宣称等耗时画质提升。原始计时与失败原因已保留。'})
            return
        photons=max(100000,min(2600000,round((target-fixed)/slope/10000)*10000))
        for attempt in range(3):
            label=f'equal-screen-{attempt}-{photons}'
            performance(out,label,'close',7,False,photons)
            observed=load(out/(label+'-close-gpu-summary.json'))['p50']
            screens.append({'photons':photons,'p50':observed})
            if abs(observed/target-1)<=.04:break
            previous=min((r for r in screens[:-1] if r['photons']!=photons),key=lambda r:abs(r['photons']-photons))
            local_slope=(observed-previous['p50'])/(photons-previous['photons'])
            if local_slope<=0:break
            updated=max(100000,min(2600000,round((photons+(target-observed)/local_slope)/10000)*10000))
            if updated==photons:break
            photons=updated
        save(selection,{'photons':photons,'targetP50':target,'screens':screens,'source':source,
                        'rule':'Selected from timing only; no quality or reference outcomes inspected.'})
    before=[];after=[]
    for repeat in range(3):
        order=[('v2',4,2600000),(candidate,7,photons)]
        if repeat%2:order.reverse()
        for label,mode,count in order:
            key=f'equal-r{repeat}-{label}-{count}'
            performance(out,key,'close',mode,False,count)
            value=load(out/(key+'-close-gpu-summary.json'))['p50']
            (before if label=='v2' else after).append(value)
    ratio=statistics.median(after)/statistics.median(before)-1
    performance(out,'equal-final-'+candidate,'close',7,True,photons)
    if not (out/'equal-close-combined-quality.json').is_file():
        measure(out,'equal','close','combined',7,False,photons)
    current=quality(out,'equal','close','combined');baseline=quality(out,'v2','close','combined')
    window=load(out/f'equal-final-{candidate}-close-window-summary.json')
    matched=abs(ratio)<=.05
    reduction=1-current['meanSingleFrameNrmse']/baseline['meanSingleFrameNrmse']
    text=(f"贴墙成本对照：新版{photons/10000:.0f}万发射路径，三轮GPU P50 "
          f"{statistics.median(after):.2f} vs V2 {statistics.median(before):.2f} ms（{ratio*100:+.2f}%）；"
          f"合成单帧nRMSE {baseline['meanSingleFrameNrmse']:.3f}→{current['meanSingleFrameNrmse']:.3f}，"
          f"独立窗口{window['meanFps']:.1f} FPS。仅贴墙合成验证，此预算不自动用于其它视角。")
    if not matched:text+='实测超出初始5%计时匹配范围。'
    text+='等耗时仅作诊断，不是当前硬门槛；V2仍有覆盖缺陷，这一对照不能当作等画质效率结论。'
    save(out/'equal-time.json',{'matched':matched,'photons':photons,'gpuP50RelativeChange':ratio,
        'timingMatchTolerance':.05,'performanceIsHardGate':False,
        'baselineRoundP50':before,'candidateRoundP50':after,'quality':current,'baselineQuality':baseline,
        'singleFrameNrmseReduction':reduction,'window':window,'description':text,
        'scope':'Close combined only; complete pipeline GPU timing; separate unprofiled window; no quality-based budget tuning.'})
    assert identity()==source
    print(text,flush=True);print('Archive MiB',round(storage(out)/2**20,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--candidate',required=True)
    a=p.parse_args();main(a.output.resolve(),a.candidate)
