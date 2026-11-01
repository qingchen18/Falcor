"""手机验收PDF：真实单帧、固定曝光，参考均值仅用于评价。"""
import argparse
from io import BytesIO
import json
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


def main(out,pdf):
    s=json.loads((out/'summary.json').read_text(encoding='utf-8'));variant=s['candidate']
    q=s['quality'];pdf.parent.mkdir(parents=True,exist_ok=True)
    pdfmetrics.registerFont(TTFont('Hei','C:/Windows/Fonts/simhei.ttf'))
    c=Canvas(str(pdf),pagesize=(480,800),pageCompression=1)
    c.setTitle('SSPM V3 近景质量阶段验收');c.setAuthor('HRenderNew')
    body=ParagraphStyle('body',fontName='Hei',fontSize=11,leading=17,wordWrap='CJK',textColor=HexColor('#263e4e'))
    y=0;number=0
    pct=lambda v:f'{100*v:.2f}%'
    def page(title,subtitle):
        nonlocal y,number
        if number:c.showPage()
        number+=1;c.setFillColor(HexColor('#eaf2f6'));c.rect(0,716,480,84,fill=1,stroke=0)
        c.setFillColor(HexColor('#17394c'));c.setFont('Hei',22);c.drawString(28,757,title)
        c.setFont('Hei',9);c.drawString(28,733,subtitle)
        c.setFillColor(HexColor('#617681'));c.setFont('Hei',9)
        c.drawString(28,18,'HRenderNew | 1920 x 1080 | 2026-11-01');c.drawRightString(452,18,str(number));y=693
    def text(value,size=11):
        nonlocal y
        p=Paragraph(escape(value),ParagraphStyle('local',parent=body,fontSize=size,leading=size+6))
        _,h=p.wrap(424,700);assert y-h>34,(number,value,y,h)
        p.drawOn(c,28,y-h);y-=h+10
    def draw_image(path,x,top,width,height,crop=None):
        im=Image.open(path).convert('RGB')
        if crop:im=im.crop(crop)
        scale=min(width/im.width,height/im.height);w,h=im.width*scale,im.height*scale
        data=BytesIO();im.save(data,format='JPEG',quality=94,subsampling=0);data.seek(0)
        c.drawImage(ImageReader(data),x+(width-w)/2,top-h,w,h)
        return h
    def picture(path,label,height,crop=None):
        nonlocal y
        text(label,10);h=draw_image(path,28,y,424,height,crop)
        assert y-h>34,(number,path,y,h);y-=h+13
    def pair(a,b,label,height=204,crop=None):
        nonlocal y
        text(label,10);h=max(draw_image(a,28,y,204,height,crop),draw_image(b,248,y,204,height,crop))
        assert y-h>34,(number,y,h);y-=h+13
    def table(rows,widths,size=10):
        nonlocal y
        rows=[[Paragraph(escape(str(v)),ParagraphStyle('cell',parent=body,fontSize=size,leading=size+4)) for v in row] for row in rows]
        t=Table(rows,colWidths=widths);t.setStyle(TableStyle([
            ('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),HexColor('#e4eef3')),
            ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
            ('LINEBELOW',(0,0),(-1,-1),.4,HexColor('#cad7df'))]))
        _,h=t.wrap(424,700);assert y-h>34,(number,y,h);t.drawOn(c,28,y-h);y-=h+13
    def plot(pose):
        nonlocal y
        row=s['profiles'][pose];peak=row['referencePeak'];a=max(0,peak-32);b=min(320,peak+33)
        d=Drawing(424,158);p=LinePlot();p.x=40;p.y=27;p.width=374;p.height=108
        p.data=[[(i,values[i]) for i in range(a,b)] for key in ['reference',variant] if (values:=row['curves'][key])]
        p.lines[0].strokeColor=HexColor('#697a89');p.lines[1].strokeColor=HexColor('#007d9f')
        for i in range(len(p.data)):p.lines[i].strokeWidth=1.2
        p.xValueAxis.valueMin=a;p.xValueAxis.valueMax=b-1;p.xValueAxis.valueStep=16
        p.yValueAxis.valueMin=0;p.yValueAxis.valueMax=max(v for series in p.data for _,v in series)*1.08
        for axis in [p.xValueAxis,p.yValueAxis]:axis.labels.fontName='Hei';axis.labels.fontSize=8
        d.add(p);d.add(String(40,145,('贴墙' if pose=='close' else '近景')+'：线性亮度剖面',fontName='Hei',fontSize=10))
        d.add(String(42,5,'灰：128M全域参考   蓝：260万引导（八帧CPU评价均值）',fontName='Hei',fontSize=9))
        assert y-158>34;renderPDF.draw(d,c,28,y-158);y-=166
    roi=(780,420,1100,740)
    image=lambda label,pose,component:out/f'{label}-{pose}-{component}-single.jpg'

    page('SSPM近景质量阶段验收','V3实验候选 | 本帧光子引导，不使用光照历史')
    text('1920×1080、260万总发射路径、10跳。先导预算包含在260万内；不用VR、NRD、最终RGB降噪或静态累积。')
    picture(image(variant,'close','combined'),'新版贴墙单帧，seed1337，原曝光。',238)
    table([['贴墙指定区域，八种子','V2','V3'],
           ['合成单帧nRMSE',f"{q['close']['combined']['v2']['meanSingleFrameNrmse']:.3f}",f"{q['close']['combined'][variant]['meanSingleFrameNrmse']:.3f}"],
           ['合成全画面零RGB',str(round(sum(q['close']['combined']['v2']['zeroRgbPerSeed'])/8)),'0 / 每个种子']], [224,100,100])
    text('近景缺光和彩色颗粒明显改善，焦散细线得到保留。仍有残余噪声，部分严格画质门槛尚未通过；这是独立实验入口，默认V2保持可对照。',10)

    page('贴墙覆盖前后对比','同分辨率、总预算、种子与曝光 | 每张都是单帧')
    picture(image('v2','close','combined'),'V2：固定像素核缩小，光子支持稀疏。',238)
    picture(image(variant,'close','combined'),'V3：本帧引导焦散，表面支持全部Global。',238)
    text('两组终点映射都完整。这里的主要问题是单位世界表面收集到的光子太少，不能用修复映射的数量来解释画质收益。',10)

    page('Global彩噪局部','左V2，右V3 | 固定ROI [780,420,1100,740]')
    pair(image('v2','close','global'),image(variant,'close','global'),'贴墙Global，seed1337。',204,roi)
    pair(image('v2','near','global'),image(variant,'near','global'),'近景Global，seed1337。',204,roi)
    text(f"八种子颜色方向方差：贴墙下降{pct(q['close']['global']['colorVarianceReduction'])}，近景下降{pct(q['near']['global']['colorVarianceReduction'])}。",10)
    text('Global使用有界世界表面支持，核宽与V2不同。上述收益同时包含带宽变化，不能称为等带宽采样效率提升；红绿墙真实颜色反弹仍保留。',10)

    page('焦散细线与参考','焦散保留原屏幕窄核；不套用Global宽核')
    pair(image('v2','close','caustic'),image(variant,'close','caustic'),'贴墙Caustic单帧：左V2，右V3。',160,roi)
    plot('close');plot('near')
    r=s['profiles']['close']
    text(f"贴墙代表线宽{r['referenceWidthPixels']:.2f}→{r['candidateWidthPixels']:.2f} px，峰值比{r['peakRatio']:.3f}。5%峰值/线宽门槛仍须核对；参考也有有限采样噪声。",10)

    page('其它视角与失败原型','最终仰视和旋转单帧 | 扩核原型不推广')
    picture(out/f'{variant}-up-combined/final.jpg','最终仰视：无黑块，仍有颗粒及局部模糊。',160)
    picture(out/f'{variant}-rotate-combined/final.jpg','最终旋转：正常遮挡，红墙保持不透明。',160)
    text('贴墙扩核原型：左N1，中N2，右R3。',10)
    for i,name in enumerate(['n1','n2','r3']):
        draw_image(out/f'{name}-close-combined/final.jpg',28+146*i,y,132,132,roi)
    y-=145
    text('扩核曾把代表线宽8.4拉到35.4 px；N2仰视曾溢出18,272块。最终为首次漫反射终点补充Global；折射路径沿用原有表示，仍有局部模糊。',10)

    page('单帧质量与能量','固定八种子 | 高采样SSPM参考，不是无偏光追真值')
    rows=[['位置 / 分量','V2 nRMSE','V3 nRMSE']]
    for pose,name in [('near','近景'),('close','贴墙')]:
        for component,title in [('combined','合成'),('global','Global'),('caustic','Caustic')]:
            row=q[pose][component];rows.append([name+' / '+title,f"{row['v2']['meanSingleFrameNrmse']:.3f}",f"{row[variant]['meanSingleFrameNrmse']:.3f}"])
    table(rows,[224,100,100])
    for pose,name in [('near','近景'),('close','贴墙')]:
        bias=q[pose]['combined'][variant]['roiMeanRgbRelativeToReference']
        text(name+'合成RGB均值相对参考：'+', '.join(f'{100*v:+.2f}%' for v in bias)+'。',10)
    drift=s['worldProbes'][variant]['closeToNearRgbRelativeChange']
    text('同一组世界探针，贴墙相对近景的RGB均值变化：'+', '.join(f'{100*v:+.2f}%' for v in drift)+'。',10)
    text('参考为8个独立16M光子帧的CPU均值；与质量种子不重用。贴墙Caustic参考均值噪声RMS估计约'+pct(q['close']['caustic'][variant]['referenceMeanNoiseRmsEstimate'])+'。误差包含参考噪声和核偏差，不代表已达到离线光追质量。',10)

    page('正式性能与帧率','GPU三轮交错 | 窗口独立计时，不截图或录制')
    names={'far':'远景','near':'近景','close':'贴墙','up':'仰视'}
    rows=[['GPU P50','V2','V3']]
    for pose,title in names.items():
        rows.append([title,*(f"{s['gpu'][pose][v]['p50']:.2f} ms" for v in ['v2',variant])])
    table(rows,[224,100,100])
    rows=[['实际窗口','V2 FPS','V3 FPS / P95']]
    for pose,title in names.items():
        a=s['window'][pose]['v2'];b=s['window'][pose][variant]
        rows.append([title,f"{a['meanFps']:.1f}",f"{b['meanFps']:.1f} / {b['p95']:.2f} ms"])
    table(rows,[164,90,170])
    resource=s['gpu']['close'][variant]['resourceBytes']/2**20
    text(f'GPU每轮128帧、舍32帧，三轮P50取中位数。窗口每组480帧、舍32帧。可选工作资源约{resource:.1f} MiB，不等于全应用显存。',10)
    equal=out/'equal-time.json'
    if equal.is_file():
        row=json.loads(equal.read_text(encoding='utf-8'))
        text(row['description'],10)
    else:text('本页是同总预算比较。等耗时仅作诊断，当前先保证渲染正确；V2有覆盖缺陷，较快计时不能代表等画质效率。',10)

    page('八秒贴墙前后移动','真实帧缓冲流式编码 | 含移动、停止与再次移动')
    for stamp in ['0.5','4','7.5']:
        picture(out/f'motion/frame-{stamp}s.png',f'{stamp}秒关键帧，原曝光。',135)
    text('视频：motion/dolly-8s.mp4。录制与编码会增加开销，录制速度不当作游戏FPS；正式帧率见上一页。',10)
    text('相机z从-0.3087前进到-0.6087并返回；更远处的离散距离检查另存截图。',10)
    text('保留稳定的光子发射样本，但每帧重新追踪。相机运动和停止不切换预算、核宽或质量模式，不读取上一帧光照。',10)

    page('正确性与后续工作','独立实验入口08 | 默认V2、旧项目和冻结档案保留')
    r=s['contracts']
    table([['验证','结果'],['灯光减半相对L2',f"{r['lightHalfRelativeL2']:.3g}"],
        ['动态水面冷热启动L2',f"{r['waterWarmColdRelativeL2']:.3g}"],['背光薄片漏光最大值',str(r['backlitMaxAbs'])],
        ['生命周期最终分辨率',str(r['lifecycleSize'])],['已知Lambert解RGB误差',', '.join(f'{100*v:+.2f}%' for v in r['analyticMeanRelativeError'])]], [224,200])
    text('解析点光源的先导与主批使用独立随机流；每帧重建64×64方向模型。无镜面前缀时启用直接照明备用模型。25%保留全域，75%引导，两者都除以完整混合PDF；先导不沉积。',10)
    text('接收登记按完全匹配的几何/格点合并线程请求，减少重复原子操作；保持原需求与几何检查。登记优化已单独验证图像与状态等价。',10)
    text('仍有Global低频颜色起伏、参考细节不确定性及引导成本。仰视经水面的路径沿用V2，部分颗粒与局部模糊仍在。固定像素Caustic核没有任意放大下的覆盖保证。',10)
    text('下一步先确认距离能量和折射视角的受光、细节正确，再以正确结果为基线优化追踪与沉积。等耗时与6跳/10跳只作成本诊断，当前不作为硬门槛。继续不用NRD、RGB降噪或光照历史。',10)
    text('入口：历史启动入口/08-V3-近景引导实验.bat。源码、参数、计时和最终文件位于本项目及E:/HRenderResults/SSPM-NearField-V3-20261101。',10)
    text('方法背景：PBRT Stochastic Progressive Photon Mapping，光子通量与核估计。',9)
    c.linkURL('https://pbr-book.org/3ed-2018/Light_Transport_III_Bidirectional_Methods/Stochastic_Progressive_Photon_Mapping',
              (28,y+10,452,y+39),relative=0)
    c.save();print(pdf,'pages',number)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--pdf',type=Path,required=True)
    a=p.parse_args();main(a.archive.resolve(),a.pdf.resolve())
