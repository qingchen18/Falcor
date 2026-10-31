"""保留少量最终预览和数据，原始HDR/视频只在有界外部档案保存。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/hrender'))
from run_surface_flux_c1 import save,sha,storage


def load(p):return json.loads(p.read_text(encoding='utf-8'))


def package(out,pdf):
    s=load(out/'summary.json');d=ROOT/'docs/delivery/sspm-view-stability-v1'
    d.mkdir(parents=True,exist_ok=True);images=d/'images';images.mkdir(exist_ok=True)
    files=['summary.json','source-after.json','before.json','quality-reference.json',
           'q10-quality.json','q6-quality.json','q8-quality.json','g0-quality.json',
           'final-main-parity.json','final-response-contracts.json','final-transport.json',
           'r4-sequence.json','performance-interference.json','r4-budget-probe.json',
           'formal-gpu.json','formal-window.json','formal-views-performance.json','formal-b0.json','up-kernel.json','pdf-qa.json','launcher-test.json']
    for name in files:shutil.copy2(out/name,d/name)
    for pose in ['side','up','rotate']:
        for name,prefix in [('before','baseline'),('after','v1-final')]:
            folder=out/(f'baseline-{pose}-c2' if name=='before' else f'v1-final-{pose}-candidate')
            shutil.copy2(folder/'analysis.json',d/f'{pose}-{name}.json')
            Image.open(folder/'desktop-preview.png').convert('RGB').save(images/f'{pose}-{name}.jpg',quality=90,subsampling=0)
    for name in ['q10-global-wall','g0-global-wall','g0-combined','up-kernel-old-crop','up-kernel-smooth-crop']:
        Image.open(out/(name+'.png')).convert('RGB').save(images/(name+'.jpg'),quality=92,subsampling=0)
    p=lambda x:f'{x*100:.2f}%'
    delta=lambda x:f'{x*100:+.3f}%'
    kernel=s['kernel']['global'];lines=[]
    perf=s['performance'];perf_rows=[]
    for name in ['c2','v1','g0']:
        g,w=perf['gpu'][name],perf['window'][name]
        perf_rows.append(f"| {name} | {g['p50']:.3f} | {g['p95']:.3f} | {w['meanFps']:.2f} | {w['p95']:.3f} |")
    view_perf_rows=[]
    for pose,v in perf['views'].items():
        view_perf_rows.append(f"| {pose} | {v['gpu']['p50']:.3f} | {v['window']['meanFps']:.2f} | {v['window']['p95']:.3f} | {perf['viewExtraGpuP50Ms'][pose]:+.3f} |")
    for pose in ['side','up','rotate']:
        row=s['views'][pose]
        lines.append(f"| {pose} | {row['before']['unrepresentedTerminals']:,} | {row['after']['unrepresentedTerminals']:,} | {row['after']['validZeroRgb']:,} | {row['after']['boundary']['requestedPatches']:,} |")
    budget=[]
    for bounce in ['10','8','6']:
        b=s['budgetAtSamePhotonCount'][bounce]['components']
        budget.append(f"| {bounce} | {delta(b['combined']['roomMeanChangeVs10'])} | {delta(b['global']['roomMeanChangeVs10'])} | {delta(b['global']['wallMeanChangeVs10'])} | {p(b['combined']['roomSingleFrameRmse'])} |")
    content=f'''# SSPM 视角与单帧质量 V1

2026-10-31，main 基线 `{s['baseCommit']}`，本阶段尚未提交。1920×1080、260万光子、论文兼容BSDF、默认10跳。无VR、NRD、图像降噪或光照历史。

## 当前结论

新增独立候选，不替换旧入口。三类固定姿态的接收缺失已消除，停止后的随机样本切换已修复。Global平滑核保留为可选项，质量检查结果 `kernelQualityOnlyPassed={s['kernelQualityOnlyPassed']}`，预定性能目标全部达标为 `{perf['targetsMet']}`。

初筛时Windows GPU Engine记录《三角洲行动》占用约79.9%-89.5%，`r4-budget-probe.json`永久标为受干扰。随后用户退出游戏，重新测量三轮交错GPU、独立窗口及三个姿态。旧计时不混入正式结果。B1因6/8跳的Global能量损失已超过门槛而不推广，不是通过曝光或更大光子数掩盖偏差。

## 视角问题与实现

C2侧视需要7525块、超过4096容量，造成41897终点缺失；仰视567694、旋转155961个真实终点处于原投影之外。这些固定姿态的BSDF拒绝和非有限事件为0，不应把它们归因于随机朝相机反射。

保留C2屏内映射，屏外/背向真实终点按表面法线选择六个世界正交图。只创建本帧真实终点需要的8×8块，短射线校验实际几何，按世界面积归一化；最多16384块、每块8个平面槽。独立表示的通量估计最终只读取一份，不重复相加。带宽选择不读取亮度。

| 姿态 | C2缺失终点 | V1缺失终点 | V1有效终点零RGB | V1申请块 |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(lines)}

表中“缺失终点”包含全部valid且status有效位未置位的终点，不只统计旧missingReceiver字段(status==2)，也包含投影不成立的status==4。零RGB与接收缺失是不同指标，真实背景、阴影和零光子估计不能补常数。up中有接收表示的零RGB仍单独记录。该表示有容量和局部平面假设，不承诺任意场景与姿态覆盖。

外墙未受光背面另用显式Cutaway camera开关处理，只针对边界处大型静态平面、仅改变相机可见性。光子仍受到整墙遮挡。此选项是研究场景剖视语义，不是任意游戏场景的物理背面修复。

## 运动与静止

原代码CameraMoved时将frameSinceReset清零，移动时反复使用样本0，停止后才推进。现在有旧序列、连续序列、稳定光源样本三种对照；候选始终采用稳定光源/世界编号，每帧仍重追踪、清空并沉积真实光子，不按运动状态切换预算或质量。

停止后16帧、512个固定HDR采样点的归一化亮度波动：旧规则{p(s['sequenceTemporalRms']['0'])}，连续序列{p(s['sequenceTemporalRms']['1'])}，稳定组{p(s['sequenceTemporalRms']['2'])}。这只证明该ROI在此静态测试中的稳定性；不是空间误差消失，也不是冻结光照。

灯光减半相对L2误差{s['responseContracts']['lightResponse']['relativeL2ToHalfIntensity']:.3e}，当帧生成2/2；水面变形冷热启动误差{s['responseContracts']['waterWarmColdRelativeL2']:.3e}；背光薄片0漏光。全反射中心保持应有的黑色，玻璃/染色/粗糙透射输出有限非负。主视角旧核对C2相对L2误差{s['mainParity']['relativeL2']:.3e}，无新增零RGB。

## Global核

只替换间接Global光子密度估计。原半径R等权核改为支持R+1的二次权重，系数匹配原核二阶矩；R=7时a=34/3723，w(x)=1-a*x²。分子通量和分母几何面积同权，零光子单元仍计面积，直接项/Caustic核保留。它不是对最终RGB模糊。

8个独立种子：Global墙面归一化方差下降{p(kernel['wallVarianceReduction'])}，二阶差分下降{p(kernel['wallSecondDifferenceReduction'])}，墙面单帧nRMSE变化{delta(kernel['wallRmse']['relativeRmseChange'])}，房间均值变化{delta(kernel['roomMeanChange'])}。二阶差分也反映细节，不能独立作为块状消除证据。配对种子条件bootstrap区间见summary.json；固定有限采样参考本身仍有噪声。

用户标记的仰视纹理在固定原生像素ROI `[1390,640,1660,900]` 单独比较，两组都已使用V1接收修复，仅改变Global核。8种子的归一化方差下降{p(s['upwardKernel']['varianceReduction'])}，二阶差分下降{p(s['upwardKernel']['secondDifferenceReduction'])}，均值变化{delta(s['upwardKernel']['meanChange'])}。精确8种子ROI浮点值保留在外部NPZ；没有把修复原黑区的收益算作核改进。

## 反弹上限研究 B0

同260万光子、8种子、相机路径上限固定10。亮度变化相对光子10跳。更少反弹的偏差不能用增加光子数、曝光或10/6权重补回。

| 光子最大跳数 | 合成房间均值变化 | Global房间 | Global墙面 | 合成单帧nRMSE |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(budget)}

保留10跳。参考为4种独立16M/20跳、每分量共64M光子的CPU评价均值，属于同一SSPM估计器，非离线PT真值；实时输出全部为独立单帧。`*-quality.json` 的meanImage仅是CPU统计，展示PNG均为seed1337单帧。newBlackPixels表示相对高光子参考的零估计，不等于新引入的几何缺失，尤其不要误读Caustic-only暗区。

## 正式性能

主视角GPU每轮192帧排除前48、三轮交错取各轮P50/P95的中位数；窗口各960帧排除前48，关闭GPU同步计时、捕获和录制。FPS为1000/窗口平均帧时间，不是GPU倒数。

| 配置 | GPU P50 ms | GPU P95 ms | 窗口FPS | 窗口P95 ms |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(perf_rows)}

主视角总GPU P50增量{perf['totalExtraGpuP50Ms']:+.3f}ms，新核相对仅视角修复的点估计{perf['g0ExtraGpuP50Ms']:+.3f}ms。单轮波动与配对差值全部保留，不把小幅FPS差异宣称为确定提速。可选资源载荷比C2增加{(perf['gpu']['g0']['runs'][0]['resourcePayloadBytes']-perf['gpu']['c2']['runs'][0]['resourcePayloadBytes'])/2**20:.2f}MiB，该数不含驱动对齐、完整帧缓冲、场景或着色器缓存。

| 姿态 | 新核GPU P50 ms | 窗口FPS | 窗口P95 ms | 相对该姿态C2的GPU增量 ms |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(view_perf_rows)}

姿态压力各1轮GPU/窗口；它们与三轮主视角结论分开。C2极端视角有接收缺失，其速度仅用作覆盖修复的开销参照。受干扰初筛与较短6/8跳的单轮初测均未替换交错B0结果；formal-b0.json保留6/8/10各三轮。

## 使用与复核

双击 `历史启动入口/06-V1-视角覆盖修复.bat`，260万/10跳/稳定序列，默认包含Global新核；可在UI关闭核作对照。当前入口保持正常不透明遮挡，冻结V1档案曾默认剖视，两者计时不可直接相减。直接调用PowerShell脚本时可显式设置SmoothGlobal开关。`历史启动入口/05-C2-方块边缘修复.bat`保留C2与旧刷新序列。

无需GPU复核：`C:/Python313/python.exe tests/hrender/verify_view_stability_v1.py --output "{out.as_posix()}" --check-source`。

完整档案：`{out.as_posix()}`，只保留阶段最终图、必要HDR、压缩几何/参考、原始日志和命令。被取代过程图删除哈希见retention-events.jsonl。PDF：`{pdf.as_posix()}`，内嵌图片，非外部图链接。Git内只有小型数据和JPEG预览，精确PNG/HDR在外部档案。

## 边界与下一步

继续检查更一般的场景、曲面/多层接收容量与连续灯光/水面联合运动。若本阶段任一成本目标未通过，维持独立候选并按formal数据定位具体通道。Global方块纹理有所减轻但未完全消除；F1只稳定采样图案，不等于降低单帧误差。旧BSDF中的粗糙透射拒绝与TIR路径终止仍原样记录，没有声称已重写所有材质传输。
'''
    review=ROOT/'docs/optimization/SSPM-View-Stability-V1-Results.md'
    review.write_text(content,encoding='utf-8')
    (d/'README.md').write_text('# V1阶段数据\n\n详见 [结果记录](../../optimization/SSPM-View-Stability-V1-Results.md)。用户退出游戏后已重新进行正式性能测量；此前受干扰计时保留并明确标记。JPEG仅供预览，精确图片和HDR位于外部档案。\n',encoding='utf-8')
    entries=[{'path':p.relative_to(out).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)}
             for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ['data-manifest.json','work-status.md']]
    save(out/'data-manifest.json',{'scope':'Retained stage evidence; operational work-status excluded',
        'files':entries,'pdf':{'path':pdf.as_posix(),'bytes':pdf.stat().st_size,'sha256':sha(pdf)}})
    save(d/'data-manifest.json',{'archive':out.as_posix(),'archiveManifestSha256':sha(out/'data-manifest.json'),
        'files':[{'path':p.relative_to(d).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(d.rglob('*')) if p.is_file() and p.name!='data-manifest.json']})
    print('Archive MiB:',storage(out)/2**20)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--pdf',type=Path,required=True)
    a=p.parse_args();package(a.output.resolve(),a.pdf.resolve())
