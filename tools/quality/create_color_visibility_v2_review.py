"""V2手机验收PDF：图片内嵌，实际画面仅排版裁切，曝光保持不变。"""
import argparse
from io import BytesIO
import json
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph,Table,TableStyle


def main(out,pdf):
    s=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    pdf.parent.mkdir(parents=True,exist_ok=True)
    pdfmetrics.registerFont(TTFont('Hei','C:/Windows/Fonts/simhei.ttf'))
    c=Canvas(str(pdf),pagesize=(480,800),pageCompression=1)
    c.setTitle('SSPM V2 画质与可见性验收');c.setAuthor('HRenderNew')
    body=ParagraphStyle('body',fontName='Hei',fontSize=11,leading=17,wordWrap='CJK',textColor=HexColor('#263e4e'))
    y=0;number=0
    def page(title,subtitle):
        nonlocal y,number
        if number:c.showPage()
        number+=1;c.setFillColor(HexColor('#eaf2f6'));c.rect(0,716,480,84,fill=1,stroke=0)
        c.setFillColor(HexColor('#17394c'));c.setFont('Hei',22);c.drawString(28,757,title)
        c.setFont('Hei',10);c.drawString(28,733,subtitle)
        c.setFillColor(HexColor('#617681'));c.setFont('Hei',9)
        c.drawString(28,18,'HRenderNew | 1920 x 1080 | 2026-10-31');c.drawRightString(452,18,str(number));y=693
    def text(value,size=11):
        nonlocal y
        style=ParagraphStyle('local',parent=body,fontSize=size,leading=size+6)
        p=Paragraph(escape(value),style);_,h=p.wrap(424,700)
        assert y-h>34,(number,value,y,h)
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
    def pair(left,right,label,height,crop=None):
        nonlocal y
        text(label,10);a=draw_image(left,28,y,204,height,crop);b=draw_image(right,248,y,204,height,crop)
        h=max(a,b);assert y-h>34;y-=h+14
    def table(rows,widths,size=10):
        nonlocal y
        rows=[[Paragraph(escape(str(value)),ParagraphStyle('cell',parent=body,fontSize=size,leading=size+4)) for value in row] for row in rows]
        t=Table(rows,colWidths=widths)
        t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),HexColor('#e4eef3')),
            ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
            ('LINEBELOW',(0,0),(-1,-1),.4,HexColor('#cad7df'))]))
        _,h=t.wrap(424,700);assert y-h>34,(number,y,h);t.drawOn(c,28,y-h);y-=h+13
    pct=lambda x:f'{x*100:.2f}%'
    g=s['quality']['rr3'];combined=s['quality']['combined']
    names={'main':'正面前后移动','up':'盒内仰视移动','rotate':'盒外旋转姿态移动'}

    page('SSPM V2 阶段验收','正常遮挡、焦散细节与单帧彩噪 | 图片直接内嵌')
    text('本候选保持260万光子、10跳和1920×1080。每帧重新追踪；不用VR、NRD、最终RGB降噪或光照历史。')
    picture(out/'quality-combined-main.jpg','新版单帧，seed1337；仅裁去展示黑边。',330,(440,0,1490,1080))
    text(f"主墙Global彩噪方差下降 {pct(g['colorVarianceReduction'])}；合成单帧nRMSE下降 {pct(-combined['singleFrameNrmseRelativeChange'])}。这些是固定区域八种子的匹配统计，不是整幅画面的主观提升比例。")
    text('保留旧入口作为对照。新入口：Start-HRender-ViewQuality.bat。性能代价与未通过项见后页。',10)

    page('墙背面恢复遮挡','剖视已撤出正常启动默认值')
    picture(out/'domain-final-side/material-visibility.png','材质/几何诊断：红墙背面确实挡住了后方。',225,(350,0,1690,1080))
    picture(out/'domain-final-side/preview.jpg','同一姿态最终光照：背面没有外部光源，会呈暗色。',225,(350,0,1690,1080))
    text('此前默认剖视跳过了不透明墙背面。现在保留真实命中；左侧暗墙不是接收缺失。剖视只保留为显式诊断选项。',10)

    page('右侧模糊条带','同种子、同预算、同继续策略，只改变密度实现')
    pair(out/'v1-normal-rotate/preview.jpg',out/'v2-detail-rotate/preview.jpg',
         '左：原世界图窄核；右：按局部投影尺度换算的窄核。',310,(1640,70,1920,635))
    picture(out/'v1-normal-rotate/receiver-source.png','来源诊断：橙色区域使用世界补充图。',125)
    text('原来的世界格与屏幕像素使用相同格数，却覆盖不同表面范围。现在只修正直接/焦散的细尺度；间接Global仍使用原带宽，避免粗网格放大彩色颗粒。',10)
    text('换算采用局部投影的近似度量。512格表示仍有分辨率限制，尚不能称为所有透射视角都匹配了精确像素足迹。',10)

    page('Global 单帧彩噪','相同核宽与260万光子 | 前两次漫反射保留继续')
    picture(out/'baseline-global-main-crop.jpg','原继续策略，seed1337。',194)
    picture(out/'rr3-global-main-crop.jpg','质量候选：保留前两次漫反射，再用Max RGB随机终止。',194)
    ci=g['pairedSeedJackknife95ReductionInterval']
    text(f"颜色方向方差下降 {pct(g['colorVarianceReduction'])}，八种子配对jackknife近似95%区间 {pct(ci[0])} - {pct(ci[1])}。颜色方向RMS由 {pct(g['colorDirectionRmsBefore'])} 降到 {pct(g['colorDirectionRmsAfter'])}。",10)
    text(f"主墙单帧nRMSE {g['singleFrameNrmseBefore']:.4f} -> {g['singleFrameNrmseAfter']:.4f}。RGB均值变化最大约 {pct(max(abs(x) for x in g['wallMeanRgbRelativeChange']))}。",10)
    text('比较区域：像素[750,450,1250,700]，8个独立种子。参考为此前高光子/更深路径SSPM的CPU评价图，继承同一估计器，不是无偏物理真值。',9)
    if 'upGlobal' in s['quality']:
        up=s['quality']['upGlobal']
        page('仰视Global局部','对应此前标记区域 | 同核宽、同预算、同seed1337')
        picture(out/'baseline-global-up-crop.jpg','原继续策略；此处只显示Global。',225)
        picture(out/'rr3-global-up-crop.jpg','质量候选；保留同一Global核宽。',225)
        text(f"区域[1390,640,1660,900]的八种子彩噪方差下降 {pct(up['colorVarianceReduction'])}；颜色方向RMS {pct(up['colorDirectionRmsBefore'])} -> {pct(up['colorDirectionRmsAfter'])}。仍有可见颜色波动，尚未消除噪声。",10)
        text('该区域没有独立真值，因此不据此判断绝对误差。两组都逐帧重追踪，没有用历史平均生成展示图。',10)

    page('焦散与合成结果','分量分别检验，不把Global结果套到Caustic')
    picture(out/'quality-caustic-main-crop.jpg','主墙Caustic局部：同光子数下八组数据与对照完全相同。',200)
    text('这个白光、水面场景中，该区域的Caustic主要沿固定RGB比例改变亮度；逐像素颜色方向方差约3.65e-16。彩色波动主要来自Global，不能推广到所有材质和场景。',10)
    pair(out/'baseline-combined-main-crop.jpg',out/'quality-combined-main-crop.jpg','合成局部：左对照，右质量候选。',108)
    table([['主墙八种子','对照','质量候选'],['合成nRMSE',f"{combined['singleFrameNrmseBefore']:.4f}",f"{combined['singleFrameNrmseAfter']:.4f}"],
           ['合成彩噪方差比','1.000',f"{1-combined['colorVarianceReduction']:.3f}"]],[184,120,120])
    text('后续诊断发现，先漫反射再经水面/镜面的路径仍归Global。这类路径携带明显有色通量和较高权重，是后续应继续研究的对象。',10)

    page('正式性能与帧率','GPU三轮交错 | 窗口计时独立，不录制')
    rows=[['姿态 / GPU P50','正常V1','细节修正','质量候选']]
    for pose in names:
        r=s['gpu'][pose];rows.append([names[pose],*(f"{r[v]['p50']:.2f} ms" for v in ['v1','detail','quality'])])
    table(rows,[148,92,92,92])
    rows=[['实际窗口','V1 FPS','新版FPS','新版P95']]
    for pose in names:
        w=s['window'][pose];rows.append([names[pose],f"{w['v1']['meanFps']:.1f}",f"{w['quality']['meanFps']:.1f}",f"{w['quality']['p95']:.2f} ms"])
    table(rows,[148,92,92,92])
    samples=s['window']['main']['quality']['samples']
    text(f'GPU：每轮192帧，舍去48帧，三轮P50的中位数。窗口：各960帧，舍去启动48帧，每组{samples}个有效间隔。三组姿态均采用相同z方向平移；旋转演示另有8秒视频。',10)
    text('两组都使用正常不透明遮挡。不能直接与此前包含剖视的历史FPS相减。可选GPU工作buffer载荷均约112.1 MiB；新增诊断统计不参与正式计时。',10)
    text('测试中途检测到浏览器视频的显卡活动，未关闭用户应用。数据对应当时桌面环境；原始三轮结果与环境记录均保留，细小时间差不作为稳定加速结论。',10)
    failed=[names[p] for p,w in s['window'].items() if w['quality']['p95']>16.667]
    text('60 FPS尾帧目标：'+('以下姿态P95仍超过16.667 ms：'+'、'.join(failed)+'。因此保留独立质量候选，未替换通用默认。' if failed else '这三条窗口轨迹P95均在16.667 ms以内。该结果只覆盖已测试轨迹。'),10)
    text('质量提升需要更多真实追踪；没有通过缩减10跳、冻结帧或图像降噪取得结果。',10)

    page('未选入的方案','保留失败证据，不把更平滑或更慢当作成功')
    rows=[['单项初筛','彩噪方差比','GPU P50']]
    for name,label in [('rr1','原策略'),('rr2','延后一次'),('rr3','延后两次'),('rr4','RGB L2'),('scatter3','有界方向分层')]:
        ratio=1 if name=='rr1' else 1-s['quality'][name]['colorVarianceReduction']
        rows.append([label,f'{ratio:.3f}',f"{s['samplingScreen'][name]['p50']:.2f} ms"])
    table(rows,[184,120,120])
    text('此表为历史单项初筛，不是上页最终程序的FPS。方向分层只改善约1%，成本较高，保持关闭。',10)
    picture(out/'r1-all-final-up/preview.jpg','失败原型：Global也一起缩核，仰视出现粗颗粒。',150,(1390,640,1660,900))
    b=s['gpu']['main']['budget'];a=s['gpu']['main']['v1'];delta=b['p50']/a['p50']-1
    text(f"220万光子预算候选：Global彩噪方差下降 {pct(s['quality']['equal-budget']['colorVarianceReduction'])}；正式GPU P50相对对照 {delta*100:+.2f}%。预选名称不是等耗时证明，焦散与合成代价须单独看。",10)
    if 'budget-caustic' in s['quality'] and 'budget-combined' in s['quality']:
        text(f"220万时Caustic单帧nRMSE变化 {s['quality']['budget-caustic']['singleFrameNrmseRelativeChange']*100:+.2f}%，合成变化 {s['quality']['budget-combined']['singleFrameNrmseRelativeChange']*100:+.2f}%。该预算未通过画质保护条件，新质量入口仍用260万。",10)

    page('验收方式与下一步','本阶段结果和剩余问题分开看')
    text('双击 Start-HRender-ViewQuality.bat 启动已构建候选。切换旧ViewStability入口可对照；两者默认均恢复不透明墙背面。默认分辨率1920×1080，最大反弹10，Global和Caustic可单独显示。')
    text('三个固定问题姿态均无未表示终点，容量溢出和槽冲突为0。极端仰视依然能看见世界图的颗粒，细节修正也有采样分辨率限制；尚未达到离线渲染的整体质量。')
    text('优先继续：有色Global路径的高权重与有效覆盖；世界图的局部采样密度和光子沉积；动态视角的尾帧成本。保持现有对照，分别检验，不靠NRD、RGB模糊或光照历史补画面。')
    text(f"等价与响应：间接Global二维/可分离误差 {s['loopParity']['relativeL2']:.2e}；灯光减半误差 {s['contracts']['lightHalfRelativeL2']:.2e}；水面冷热误差 {s['contracts']['waterWarmColdRelativeL2']:.2e}。背光薄片最大漏光0。",10)
    video=out/'video-final/frame-4s.png'
    if video.exists():picture(video,'8秒最终旋转演示关键帧；录像耗时不作为性能数据。',180)
    text('完整记录包含逐帧计时、逐种子ROI、参数、源码哈希、失败原型和最终截图。过程HDR逐批处理；没有保存整段原始视频帧。',10)
    c.save()
    print(f'{number} pages | {pdf.stat().st_size/2**20:.2f} MiB')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.archive.resolve(),a.output.resolve())
