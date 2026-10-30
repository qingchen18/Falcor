"""汇总 C1 的解析标定、逐帧计时与最终单帧对照图；不拟合曝光。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze_images import read, srgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tests/hrender'))
from summarize_stage2 import performance, distribution


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n',encoding='utf-8')


def font(size):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)


def panel(out, name, title, sources, labels):
    width = 600 if len(sources)==3 else 900
    height = round(width*1080/1920)
    result=Image.new('RGB',(width*len(sources),height+136),(16,24,31))
    draw=ImageDraw.Draw(result)
    draw.text((20,10),title,font=font(29),fill='white')
    for i,(source,label) in enumerate(zip(sources,labels)):
        image=Image.open(source) if isinstance(source,Path) else source
        result.paste(image.convert('RGB').resize((width,height),Image.Resampling.LANCZOS),(i*width,98))
        draw.text((i*width+18,63),label,font=font(23),fill=(198,218,233))
    draw.text((20,height+103),'1920×1080 原始渲染 · 同曝光 · 无 NRD / 图像降噪 / 历史光照',font=font(19),fill=(189,206,218))
    result.save(out/name)


def distance_plot(out, calibration):
    cases=[calibration[k] for k in ['near','standard','far']]
    x=np.array([c['fixture']['distance'] for c in cases])
    new=np.array([c['meanRGB'][0] for c in cases])
    old=np.array([c['legacyMeanRGB'][0] for c in cases])
    truth=np.array([c['referenceMeanRGB'][0] for c in cases])
    canvas=Image.new('RGB',(1500,650),'white');draw=ImageDraw.Draw(canvas)
    draw.text((36,16),'固定世界区域的亮度与相机距离',font=font(31),fill=(20,35,46))
    colors=[(22,130,86),(194,68,52),(80,91,105)]
    for column,(series,title,top) in enumerate([
        ([new,old,truth],'线性 HDR 红通道平均值',.9),
        ([new/new[1],old/old[1],np.ones(3)],'各方案相对自身中距离的比例',3.)]):
        left=70+column*750;bottom=478;width=620;height=335
        draw.text((left,83),title,font=font(24),fill=(30,40,48))
        for tick in np.linspace(0,top,6):
            y=bottom-tick/top*height
            draw.line([(left,y),(left+width,y)],fill=(224,229,232),width=1)
            draw.text((left-50,y-12),f'{tick:.2g}',font=font(18),fill=(75,80,85))
        for index,(values,color) in enumerate(zip(series,colors)):
            points=[(left+(v-3)/5*width,bottom-y/top*height) for v,y in zip(x,values)]
            draw.line(points,fill=color,width=1 if index==2 else 4)
            for px,py in points:
                if index==2:draw.ellipse((px-8,py-8,px+8,py+8),outline=color,width=1)
                else:draw.ellipse((px-6,py-6,px+6,py+6),fill=color)
        for value in x:
            px=left+(value-3)/5*width
            draw.text((px-12,bottom+15),f'{value:g}',font=font(20),fill=(40,50,60))
        draw.text((left+190,bottom+48),'相机距接收平面（世界单位）',font=font(20),fill=(40,50,60))
    for x0,text,color in [(90,'SurfaceFlux C1',colors[0]),(540,'原版 Stage 1',colors[1]),(980,'解析参考',colors[2])]:
        draw.line((x0,585,x0+40,585),fill=color,width=4)
        draw.text((x0+50,568),text,font=font(23),fill=(25,35,45))
    draw.text((35,619),'八个独立种子仅供 CPU 评价；右图比例只用于展示距离趋势，未改变渲染曝光。',font=font(18),fill=(70,80,90))
    canvas.save(out/'Distance-Brightness.png')


def summarize(out):
    calibration=load(out/'calibration.json')
    assert len(calibration)==12
    worst=max(max(abs(v) for v in c['relativeErrorRGB']) for c in calibration.values())
    standard=np.array(calibration['standard']['meanRGB'])
    drift={k:(np.array(calibration[k]['meanRGB'])/standard-1).tolist() for k in ['near','far']}
    worst_drift=max(abs(v) for values in drift.values() for v in values)
    timing=performance(out,'perf')
    assert set(timing)=={'surface','control'} and all(len(v['runs'])==3 for v in timing.values())
    delta=timing['surface']['p50GpuMs']-timing['control']['p50GpuMs']
    app={}
    for name in ['control','surface']:
        p=out/('window-'+name)/'result.json'
        if p.exists():
            r=load(p)
            values=[f['appFrameMs'] for f in r['performance']['appFrameIntervals'] if f['completedFrame']>48]
            app[name]=dict(distribution(values),meanFps=1000/float(np.mean(values)))
    parity=load(out/'control-parity.json')
    payload={name:load(out/('perf-r0-'+name)/'result.json')['sspmSurfaceResources']['payloadBytes'] for name in ['control','surface']}
    gates={'analyticMeanError':worst<=.05,'distanceDrift':worst_drift<=.02,
           'controlPreserved':all(v['relativeL2']<2e-6 for v in parity.values()),
           'pipelineP50ExtraAtMost0p3Ms':delta<=.3,'extraResourcePayloadAtMost16MiB':payload['surface']-payload['control']<=16*2**20}
    result={'scope':'C1 radiometry and Lambert calibration; cube artifacts and general BRDF support remain separate stages',
            'resolution':[1920,1080],'calibrationCases':len(calibration),'seedsPerCase':8,
            'worstAnalyticMeanRelativeError':worst,'distanceMeanRelativeDriftRGB':drift,
            'worstDistanceMeanDrift':worst_drift,'gpu':timing,'extraPipelineP50Ms':delta,
            'window':app,'resourcePayload':payload,'extraResourcePayloadBytes':payload['surface']-payload['control'],
            'controlParity':parity,'checks':gates,'allC1TargetsMet':all(gates.values())}
    save(out/'summary.json',result)
    if (out/'surface-water/finalOutput.exr').exists():
        display={}
        for name,directory in [('control','before-water'),('surface','surface-water')]:
            image=read(out/directory/'finalOutput.exr')[26:1046,450:1470]
            display[name]={'anyChannelAboveOneFraction':float((image.max(2)>1).mean()),
                           'maxRGB':image.max((0,1)).tolist()}
        save(out/'water-display.json',{'roiXYXY':[450,26,1470,1046],
             'transform':'Unchanged sRGB display, exposure 0, no tone mapping; HDR metrics precede clipping',
             'variants':display})
    final=out/'final';final.mkdir(exist_ok=True)
    from run_surface_flux_c1 import rgba
    positions=rgba(out/'surface-smoke-plane/gPosW.exr')
    points=positions[...,:3].astype('f8')
    vector=np.array([0,2,0])-points
    distance=np.linalg.norm(vector,axis=2)
    expected=np.array([.6,.4,.2])*np.array([16,12,8])/np.pi
    expected=np.maximum(vector[...,1],0)[...,None]/np.maximum(distance,1e-20)[...,None]**3*expected
    expected[positions[...,3]<=.5]=0
    panel(final,'Plane-Comparison.png','纯漫反射平面 · 真正单帧与解析参考',
          [out/'before-plane/desktop-preview.png',out/'surface-smoke-plane/desktop-preview.png',Image.fromarray(srgb(expected))],
          ['原版 Stage 1','SurfaceFlux C1','解析 Lambert 参考'])
    distance_plot(final,calibration)
    if (out/'surface-water/desktop-preview.png').exists():
        panel(final,'Water-Comparison.png','水面房间 · 能量约定对照',
              [out/'before-water/desktop-preview.png',out/'surface-water/desktop-preview.png'],
              ['原版 Stage 1','SurfaceFlux C1 · 方块伪影留待 C2'])
    print(json.dumps({k:v for k,v in result.items() if k not in ['gpu','controlParity']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    summarize(parser.parse_args().output.resolve())
