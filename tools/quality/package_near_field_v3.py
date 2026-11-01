"""导出轻量验收包和中文结果；完整数组/视频保留外部，避免重复大文件。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/hrender'))
from run_view_stability_v1 import identity


def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main(out,pdf):
    s=load(out/'summary.json');v=s['candidate'];source=load(out/(v+'-source.json'))
    assert identity()==source and pdf.is_file() and load(out/'pdf-qa.json')['visualInspection']=='passed'
    delivery=ROOT/'docs/delivery/sspm-near-field-v3'
    assert not delivery.exists(),delivery
    delivery.mkdir(parents=True)
    for name in ['summary.json','performance.csv','registration-equivalence.json','pdf-qa.json']:
        shutil.copy2(out/name,delivery/name)
    for name in ['equal-time.json','equal-time-selection.json']:
        if (out/name).is_file():shutil.copy2(out/name,delivery/name)
    shutil.copy2(out/'motion/validation.json',delivery/'motion-validation.json')
    shutil.copy2(out/(v+'-source.json'),delivery/'source-after.json')
    shutil.copy2(out/'before.json',delivery/'source-before.json')
    shutil.copy2(out/'poses.json',delivery/'poses.json')
    for pose in ['near','close']:
        for component in ['combined','global','caustic']:
            for label,title in [('v2','v2'),(v,'v3')]:
                image=Image.open(out/f'{label}-{pose}-{component}-single.jpg').convert('RGB').crop((780,420,1100,740))
                image.save(delivery/f'{title}-{pose}-{component}-crop.jpg',quality=94,subsampling=0)
    for pose in ['far','up','rotate']:
        image=Image.open(out/f'{v}-{pose}-combined/final.jpg').convert('RGB')
        image.thumbnail((1280,720),Image.Resampling.LANCZOS)
        image.save(delivery/f'v3-{pose}.jpg',quality=91,subsampling=0)
    pct=lambda x:f'{100*x:.2f}%'
    gate_names={'coverageAndCapacity':'映射/容量','globalColorVariance25Percent':'Global方差25%',
                'combinedSingleFrameErrorNoWorse':'合成误差不增加','worldProbeDistanceDrift2Percent':'2%距离稳定性',
                'causticPeakAndWidth5Percent':'5%焦散细节'}
    failed=[title for key,title in gate_names.items() if not s['gates'][key]]
    verdict='未通过：'+'、'.join(failed)+'。' if failed else '本组固定用例的画质门槛均通过，仍待跨场景验收。'
    lines=['# SSPM V3 近景质量结果','',
        'V3保留独立实验入口，默认V2保持不变。近景缺光与彩色噪点明显减少，焦散使用原窄核；距离亮度和焦散剖面的严格目标尚未全部通过，不作为通用游戏画质已经达标的结论。','',
        '固定1920×1080、260万总发射路径、10跳，正常不透明遮挡，稳定发射样本、每帧重追踪。无VR、NRD、RGB图像降噪、累计film或光照历史。根目录启动入口仍是V2；新实验见 `历史启动入口/08-V3-近景引导实验.bat`。','',
        '## 问题与实现','',
        '用户截图的近景z=0.5969与贴墙z=-0.6087均直接命中后墙z=-1。V2终点映射完整；像素世界面积中位数从2.891e-7降至1.736e-8，原固定像素核收集的真实光子变少。贴墙原窄分量只有2688个非零屏幕格，单帧合成有741188个零RGB像素。','',
        '在原有512格世界接收域之外添加独立1024格近景域，复用有界16k补充块。只用首次漫反射相机终点的几何足迹触发细化，折射/反射终点保留既有接收表示。先分配旧域再分配新域，避免新需求挤占原有表示。该方法是屏幕主图加稀疏表面补充，包含世界空间接收表示，不是纯屏幕空间或光照缓存。','',
        '模式7将全部Global（包含首跳D）送入平滑Global密度通道；近景采用有界世界表面支持。Caustic单独保留原7×7屏幕窄核，避免覆盖修复展宽焦散。不新增第三套全屏通量图。Global核宽改变，其方差收益不能当作等带宽采样效率提升；同一表面上的照明边缘仍有核偏差风险。','',
        '总260万内包含162496条先导和2437504条主批射线。独立先导每帧重建每光源64×64发射UV模型，不沉积光照；优先镜面前缀目标，没有该类目标时使用直接照明备用模型，两个模型都空才退回全域。主批保留25%全域、75%引导；两个分支都除以完整混合概率 `p_uv=0.25+0.75*4096*ΔCDF`，解析光源包通量按实际主批配额与方向PDF归一化。没有截断高权重或补亮常数。','',
        'CDF使用整数前缀扫描，浮点归一化限制于[0,1]并严格检查单调与端点；报告记录先导命中、实际预算和选择的模型。当前引导仅用于既有解析点光源，网格发光体保持原采样；本轮没有完成多光源和广泛场景推广。完整Sobol的trace2/4组合尚未验证独立性，模式7显式拒绝；本次全部采用原方向采样trace0。','',
        '接收登记去重：`BoundaryTag::registerNearWave`只合并格点、实例、法线和平面距离完全匹配的线程请求。按8×8组内位置位图选择真正最小像素owner，不假设硬件lane顺序等于像素顺序；仍调用原registerReceiver，保留四格需求、halo和几何检查。失败计数按组内像素数加权。模式4及旧表示不走该合并。仅合并统计计数的先行原型没有显著收益，日志保留。','',
        'WaveMatch向量比较及分组前缀操作遵循[Microsoft Shader Model 6.5规范](https://microsoft.github.io/DirectX-Specs/d3d/HLSL_ShaderModel6_5.html)。登记优化前后只有BoundaryTag源码变化，EXE相同；八种子线性均值与十个固定姿态的图像、状态和几何计数回归见registration-equivalence.json。','',
        '核心实现：`SSPM.cpp::createLightSamples/generatePhotons/readbackStats`、`Generate.rt.slang::rayGen`、`NearGuideCDF.cs.slang`、`NearGuide.slangh`、`BoundaryTag/Build/Density`、`PostProcess`。保留旧模式4与模式6控制。方法背景：[PBRT SPPM](https://pbr-book.org/3ed-2018/Light_Transport_III_Bidirectional_Methods/Stochastic_Progressive_Photon_Mapping)。','',
        '## 单帧质量','',
        '固定ROI为[780,420,1100,740]。8个独立质量种子，每帧重新追踪；独立参考使用另外8个16M光子种子的CPU均值，继承相同10跳SSPM与论文BSDF约定，不是无偏光追真值。展示照片为真实单帧；CPU均值只作评价。','',
        '| 位置 / 分量 | V2单帧nRMSE | V3单帧nRMSE | 下降 |','| --- | ---: | ---: | ---: |']
    for pose,title in [('near','近景'),('close','贴墙')]:
        for component,name in [('combined','合成'),('global','Global'),('caustic','Caustic')]:
            row=s['quality'][pose][component]
            lines.append(f"| {title}/{name} | {row['v2']['meanSingleFrameNrmse']:.5f} | {row[v]['meanSingleFrameNrmse']:.5f} | {pct(row['nrmseReduction'])} |")
    lines+=['','| 指标 | 近景 | 贴墙 |','| --- | ---: | ---: |',
        '| Global颜色方向方差下降 | '+ ' | '.join(pct(s['quality'][p]['global']['colorVarianceReduction']) for p in ['near','close'])+' |',
        '| 合成全画面零RGB，8种子每组 | 0 | 0 |','',
        'Caustic颜色方向方差接近浮点噪声底，主要是亮度颗粒，不报告无意义的百分比“彩噪收益”。参考有限噪声较大，单帧误差包含参考误差、核偏差与采样噪声。','',
        '| 焦散固定剖面 | 参考宽度px | V3宽度px | 峰值比 |','| --- | ---: | ---: | ---: |']
    for pose,title in [('near','近景'),('close','贴墙')]:
        row=s['profiles'][pose];lines.append(f"| {title} | {row['referenceWidthPixels']:.5f} | {row['candidateWidthPixels']:.5f} | {row['peakRatio']:.5f} |")
    drift=s['worldProbes'][v]['closeToNearRgbRelativeChange']
    lines+=['','剖面预先固定为ROI行152:169平均，在参考内部寻找主峰，候选在±20像素内匹配，±40范围用半突出宽度。结果不按通过门槛调参。','',
        '相同17×17世界探针贴墙相对近景的RGB均值变化：'+', '.join(f'{x*100:+.2f}%' for x in drift)+'。严格2%距离门槛仍未全部通过。','',
        '## 淘汰原型与独立场景','',
        'N1的512格表面支持消除了空洞但明显模糊；N2的1024格版本在仰视曾溢出18272块；R3限制首次漫反射终点后无该溢出，但贴墙代表性焦散线从参考8.42展宽至35.39像素。因此保留这些原型而未推广。','',
        '最初仅引导镜面前缀的N3在直接照明平面失败：近景探针约93.3%为零。直接备用引导的F1降低空值但仍约10.6%；最终将首跳Global与Caustic窄核分开，独立平面八种子探针零值降为0。原型源码、日志和失败统计都保留，淘汰原型大数组已压缩。','']
    contracts=s['contracts']
    lines+=['| 独立验证 | 结果 |','| --- | ---: |',
        f"| 灯光减半相对L2 | {contracts['lightHalfRelativeL2']:.3g} |",
        f"| 动态水面冷热启动L2 | {contracts['waterWarmColdRelativeL2']:.3g} |",
        f"| 背光薄片漏光最大值 | {contracts['backlitMaxAbs']} |",
        f"| 生命周期最终尺寸 | {contracts['lifecycleSize']} |",
        '| Lambert已知解RGB均值误差 | '+', '.join(f'{x*100:+.2f}%' for x in contracts['analyticMeanRelativeError'])+' |',
        f"| Lambert近远区域均值L2 | {contracts['analyticDistanceRegionMeanRelativeL2']:.5f} |",'',
        'Lambert距离门槛检查区域均值能量，保留逐样本L2和标准误差；不同像素核中的随机输出无需逐样本相同。全部Global宽核仍可能改变同表面阴影边缘，简单平面通过不代表所有场景无偏。','',
        '## 正式性能','',
        'GPU各128帧、舍32帧，三轮交错，表中为三轮P50的中位数。窗口各480帧、舍32帧，不截图、不录制、不启用同步GPU分析；实际窗口FPS独立测量。','',
        '按用户最新验收口径，等耗时不是当前硬门槛。V2仍有覆盖缺失时，较快计时可能来自少算；计时记录的是该实现的实际开销，不能据此推断等画质效率。当前先确认正确遮挡、受光与能量，再以正确版本建立性能基线。原始数值和初始5%匹配结果保留为诊断记录。','',
        '| 姿态 | V2 GPU P50 | V3 GPU P50 | V2窗口FPS | V3窗口FPS / P95 |','| --- | ---: | ---: | ---: | ---: |']
    for pose,title in [('far','远景'),('near','近景'),('close','贴墙'),('up','仰视')]:
        g=s['gpu'][pose];w=s['window'][pose]
        lines.append(f"| {title} | {g['v2']['p50']:.3f}ms | {g[v]['p50']:.3f}ms | {w['v2']['meanFps']:.2f} | {w[v]['meanFps']:.2f} / {w[v]['p95']:.3f}ms |")
    mib=s['gpu']['close'][v]['resourceBytes']/2**20
    lines+=['',f'可选工作资源载荷约{mib:.2f}MiB，不含所有核心纹理、驱动对齐、延迟释放和程序缓存。逐轮P50/P95、分通道计时及环境记录保留，不能用录制速度代替游戏FPS。','']
    pre=load(out/'pre-wave-performance-01/summary.json')['gpu']['close']['f2']
    post=s['gpu']['close'][v]
    equivalence=load(out/'registration-equivalence.json')
    lines+=[f"登记聚合前F2贴墙GPU P50为{pre['p50']:.3f}ms，聚合后F3为{post['p50']:.3f}ms；receiverCoverage由{pre['stageP50Ms']['receiverCoverageMs']:.3f}降至{post['stageP50Ms']['receiverCoverageMs']:.3f}ms。这是同机不同正式轮次的控制对照，时钟/温度仍可能变化，完整逐轮记录均保留。八种子均值最大相对L2={max(equivalence['qualityMeans'].values()):.3g}，十姿态状态掩码一致。",'']
    up_pre=load(out/'pre-wave-performance-01/summary.json')['gpu']['up']['f2']
    up_post=s['gpu']['up'][v]
    lines+=[f"仰视未获得相同收益：F2跨轮控制为{up_pre['p50']:.3f}ms，F3为{up_post['p50']:.3f}ms，traceDeposit为{up_pre['stageP50Ms']['traceDepositMs']:.3f}→{up_post['stageP50Ms']['traceDepositMs']:.3f}ms。对应末帧的实际发射配额、先导命中和接收计数一致；时钟、页布局及追踪/沉积访问效率尚未分离，不能宣称登记去重使所有视角加速。保留这一退化作为下一阶段优先调查项。",'']
    if (out/'equal-time.json').is_file():lines+=[load(out/'equal-time.json')['description'],'']
    lines+=['## 限制与后续目标','',
        '十个固定/过渡姿态的映射、容量与回退见summary.json。侧视未受照墙背面的零RGB属于正常遮挡，不以补亮常数消除。仰视经水面路径保留既有接收表示，局部模糊和彩色颗粒仍存在；本阶段主要解决首次漫反射终点的近景质量。','',
        '当前保留实验状态。'+verdict+'不把更宽Global核的收益当成纯采样提升，也不把有限参考的近似峰值当成离线光追真值。各项结果见summary.json。','',
        '下一阶段先确认更广视角的受光、遮挡、距离能量与焦散细节，再以正确版本为基线缩减先导、追踪和沉积开销。2%距离与5%细节的研究目标仍需结合参考不确定性解释，不能拟合曝光过关。6跳/10跳先同光子数核查能量，之后才研究预算分配；不改曝光补偿截断能量。60FPS与窗口P95≤16.667ms保留为后续性能优化目标，当前不以等耗时否决正确性修复。NRD/RGB降噪/光照历史继续关闭。','',
        '## 交付与复现','',
        '[轻量验收包](../delivery/sspm-near-field-v3/README.md)包含裁剪插图、结果、逐轮性能和源码身份。完整1920×1080最终图、8种子精确ROI、参考、参数、源码快照、8秒成片与3关键帧在 `E:/HRenderResults/SSPM-NearField-V3-20261101`。手机PDF为 `output/pdf/SSPM-NearField-V3-Mobile.pdf`。','',
        '测试入口：run_near_field_v3.py生成固定姿态；measure_near_field_v3.py采独立种子；validate_near_field_v3.py做独立场景和分离的性能测试；finish_near_field_v3.py冻结源码并串行验证。每个case的command.json是实际完整命令。新实验用新的空输出目录，不重复写冻结档案或重跑一次性curate。','',
        '主工作区继续main，本阶段源码身份以source-after.json为准；入口整理55ec1f8已推送。V3本身尚待验收，不将旧入口预设自动改成新候选。旧项目与V1/V2冻结档案未修改。','']
    (ROOT/'docs/optimization/SSPM-NearField-V3-Results.md').write_text('\n'.join(lines),encoding='utf-8')
    plan=ROOT/'docs/optimization/SSPM-View-Bugs-Next-Stage-Plan.md'
    raw=plan.read_bytes()
    heading='## 2026-11-01 V3近景阶段执行结果与下一步'
    assert heading.encode('utf-8') not in raw and raw.endswith(b'\n')
    continuation=[heading,'',
        '本段更新前文“尚未复现/待实施”的状态；先前方案与冻结V1/V2结果保留。V3已完成近景覆盖研究、八独立种子质量、十姿态几何检查、灯光/水面/薄片/生命周期契约及分开的GPU/窗口计时。详细数值、失败原型、8秒移动视频和严格未通过项见 [V3结果](SSPM-NearField-V3-Results.md)。','',
        f"近景/贴墙合成单帧nRMSE分别下降{pct(s['quality']['near']['combined']['nrmseReduction'])}/{pct(s['quality']['close']['combined']['nrmseReduction'])}；两个位置全部8种子合成零RGB均为0。Global颜色方差分别下降{pct(s['quality']['near']['global']['colorVarianceReduction'])}/{pct(s['quality']['close']['global']['colorVarianceReduction'])}，包含Global带宽变化。Caustic保持原屏幕窄核。",'',
        '接收登记的重复原子请求已按完全相同的几何和格点合并，图像均值、十姿态状态和几何计数通过独立回归。'+verdict+'V3继续使用08独立实验入口，根目录主入口仍为V2。','',
        '| 下一步顺序 | 具体工作与验收 |','| --- | --- |',
        '| 1 能量与参考 | 用相同世界面积积分复核当前17×17探针的2%距离目标；量化有限Caustic参考的误差，再判断5%峰值/宽度偏差。不能为通过门槛拟合曝光或盲目扩核。 |',
        '| 2 细节与极端视角 | 先处理经水面反射/折射后的局部模糊和彩噪；以真实表面微分/支持区核对尺度，不能用直接相机的针孔尺度替代折射路径，也不放宽实例/法线/平面检查。 |',
        '| 3 路径成本 | 正确性稳定后调查仰视traceDeposit的新增成本，分离时钟/页布局与访问效率，再研究无效先导和引导路径后续漫反射。可单独试验“引导分量负责焦散前缀，全域分量负责后续Global”，但必须为两个估计量分别推导完整概率权重，并保留直接照明/无模型回退。属于待验证假设，不预设加速或画质收益。 |',
        '| 4 预算研究 | 冻结入选算法后比较6/8/10跳，先同发射数核查能量，再按完整GPU耗时配平光子数；保留暗部、高反照率、多层折射和全反射压力用例。 |',
        '| 当前验收与后续性能目标 | 先保证正确受光和遮挡，颜色与细节同时受保护，运动、停止同质量。等耗时不是当前硬门槛；旧版本的漏算不能作为速度优势。正确性稳定后再以60FPS、窗口P95≤16.667ms为性能目标。 |','',
        '继续固定1920×1080，不使用VR、NRD、最终RGB降噪、静态累积或光照历史。新实验先独立候选，验收后再决定默认入口。每阶段只留最终截图、短视频、精确必要ROI、参数、源码身份和计时，外部档案目标<250MiB；过程HDR/视频帧不批量保留。','']
    newline=b'\r\n' if raw.endswith(b'\r\n') else b'\n'
    plan.write_bytes(raw+newline+newline.join(line.encode('utf-8') for line in continuation))
    (delivery/'README.md').write_text('# SSPM V3 近景验收小包\n\n'
        '1920×1080、260万总发射路径、10跳，NRD/VR/RGB降噪/光照历史关闭。新入口08为实验候选，默认V2保留。\n\n'
        '结果和未通过项见 [阶段报告](../../optimization/SSPM-NearField-V3-Results.md)。这里的插图是固定ROI裁切/展示缩放，数值由外部完整线性数组计算。\n\n'
        '外部完整档案：`E:/HRenderResults/SSPM-NearField-V3-20261101`；PDF：`output/pdf/SSPM-NearField-V3-Mobile.pdf`。\n',encoding='utf-8')
    files={p.relative_to(delivery).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in delivery.rglob('*') if p.is_file()}
    manifest={'files':files,'pdf':{'path':str(pdf),'sha256':sha(pdf)},'archive':str(out),'sourceIdentity':source}
    (delivery/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    assert sum(p.stat().st_size for p in delivery.rglob('*') if p.is_file())<4*2**20
    print('Delivery',delivery)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--pdf',type=Path,required=True)
    a=p.parse_args();main(a.archive.resolve(),a.pdf.resolve())
