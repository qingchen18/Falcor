"""Create final figures/PDF from measured Global diagnostics, without image retouching."""
import argparse
from io import BytesIO
import json
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont

FONT='C:/Windows/Fonts/simhei.ttf'


def figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname=FONT)
    m=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    final=out/'final';final.mkdir(exist_ok=True)
    panel=Image.new('RGB',(3136,1186),'#111820');draw=ImageDraw.Draw(panel)
    title=ImageFont.truetype(FONT,34);small=ImageFont.truetype(FONT,27)
    draw.text((24,16),'Global 分项 | 相同曝光 | 1920 x 1080 | 300 万光子 | 无 NRD / 无历史',font=title,fill='white')
    paths=[final/'first-direct-desktop-preview.png',final/'first-indirect-desktop-preview.png',
           out/'diagnostics-global-all/desktop-preview.png']
    labels=['首跳直接项','后续反弹项','Global 合计']
    for x,path,label in zip([24,1060,2096],paths,labels):
        draw.text((x,66),label,font=title,fill='#b8deed')
        with Image.open(path) as im:panel.paste(im.convert('RGB').crop((450,26,1470,1046)),(x,110))
    draw.text((24,1144),'图像均为 seed 1337 的真实单帧；噪声占比由 8 个独立种子统计，未进行曝光或均值归一化。',font=small,fill='#d2d9e3')
    panel.save(final/'G2-components.png')

    names=['room','waterEdge','causticWall','contact','floorDetail']
    labels=['整间房','水面边缘','焦散墙的 Global','接触区的 Global','地板细节的 Global']
    fig,ax=plt.subplots(figsize=(9.4,4.8),layout='constrained')
    for offset,key,color,label in [(-.17,'directVarianceFraction','#66788c','Direct'),(.17,'indirectVarianceFraction','#198c83','Indirect')]:
        values=[100*m['variance']['regions'][n][key] for n in names]
        bars=ax.barh([y+offset for y in range(len(names))],values,height=.31,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.2f}%' for v in values],padding=3,fontsize=9)
    ax.set_yticks(range(len(names)),labels,fontproperties=font);ax.invert_yaxis();ax.set_xlim(0,114)
    ax.set_xlabel('占 Global 噪声方差的比例 (%)',fontproperties=font)
    ax.set_title('G2：后续反弹是当前主要噪声来源',fontproperties=font)
    ax.legend(loc='upper left',bbox_to_anchor=(1.01,1.0),frameon=False)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(final/'G2-noise-sources.png',dpi=180);plt.close(fig)

    before=(56*1920*1080+48*16384+8+4*240*135)/2**20
    after=m['memory']['0']['finalResourceUsage']['payloadBytes']/2**20
    fig,ax=plt.subplots(figsize=(9.4,3.4),layout='constrained')
    bars=ax.bar(['Legacy 原全尺寸分配','Legacy 按需分配'],[before,after],color=['#66788c','#198c83'],width=.5)
    for label in ax.get_xticklabels():label.set_fontproperties(font)
    ax.bar_label(bars,labels=[f'{before:.2f} MiB','116 B 类型占位'],padding=6,fontproperties=font)
    ax.set_ylabel('可选接收资源有效载荷 (MiB)',fontproperties=font);ax.set_ylim(0,130)
    ax.set_title('G1：保留按需切换，关闭时释放全尺寸接收资源',fontproperties=font)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(final/'G1-memory.png',dpi=180);plt.close(fig)


def pdf(out):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image as PDFImage
    from pypdf import PdfReader
    m=json.loads((out/'summary.json').read_text(encoding='utf-8'));c=m['checkpointComparison']
    pdfmetrics.registerFont(TTFont('CN',FONT))
    ink=colors.HexColor('#172033');teal=colors.HexColor('#0f766e')
    title=ParagraphStyle('Title',fontName='CN',fontSize=19,leading=26,textColor=ink,spaceAfter=9)
    body=ParagraphStyle('Body',fontName='CN',fontSize=10.5,leading=16,textColor=ink,spaceAfter=8,wordWrap='CJK')
    small=ParagraphStyle('Small',parent=body,fontSize=9,leading=13)
    heading=ParagraphStyle('Heading',parent=body,fontSize=13,leading=19,textColor=teal,spaceBefore=7,spaceAfter=6)
    story=[]
    def p(text,style=body):story.append(Paragraph(text,style))
    def figure(name,width=539):
        with Image.open(out/'final'/name) as im:
            height=width*im.height/im.width;buf=BytesIO()
            im.convert('RGB').save(buf,'JPEG',quality=96,subsampling=0);buf.seek(0)
        story.extend([PDFImage(buf,width=width,height=height),Spacer(1,7)])
    def table(rows,widths):
        t=Table([[Paragraph(str(cell),small) for cell in row] for row in rows],colWidths=widths,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7f4f0')),
            ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
            ('LINEBELOW',(0,0),(-1,0),.7,teal),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d8e0e8'))]))
        story.extend([t,Spacer(1,8)])
    def footer(canvas,doc):
        canvas.setFont('CN',8);canvas.setFillColor(colors.HexColor('#667085'))
        canvas.drawString(28,17,'HRenderNew | main | 2026-10-29 | 1920 x 1080 | 无 NRD')
        canvas.drawRightString(A4[0]-28,17,str(doc.page))

    p('Global 噪声来源诊断',title)
    p('8 个独立种子的结果：整间房 Global 方差约 95.74% 来自后续反弹，直接项约 4.28%。下一轮重点应放在间接 Global 的采样与密度估计。')
    figure('G2-components.png')
    p('首跳直接项指光源首条射线命中接收面；经过水面镜面/透射前缀的首个漫反射仍归 Caustic。图像为单帧，没有 NRD、历史光照或静态累积。',small)
    figure('G2-noise-sources.png')
    p('统计对象仅为 Global。协方差已计入总方差；整房相关项约 -0.022%，直接与间接比例因此不必恰好相加为 100%。整房 Global 相对 RMS 为 5.15%。',small)
    p('本批完成分项诊断与资源减重，画面的残余噪声尚未减少。诊断开关不会改变光照估计：分项相加复现 Global 的 HDR 相对 L2 为 1.16e-7。',small)
    story.append(PageBreak())

    p('资源减重与同场性能验证',title)
    figure('G1-memory.png')
    p('旧值按源代码中的全尺寸分配计算，新值来自实际资源尺寸报告。有效载荷不包含驱动对齐、内存池和延迟释放；116 B 不等于驱动实际占用 116 B 显存。',small)
    table([['同场交错测试','已推送 b3fc43d6','当前版本'],
        ['GPU 管线 P50',f'{c["published"]["p50"]:.3f} ms',f'{c["current"]["p50"]:.3f} ms'],
        ['GPU 管线 P95',f'{c["published"]["p95"]:.3f} ms',f'{c["current"]["p95"]:.3f} ms']], [213,163,163])
    p('三轮交错测试，每次 192 帧，排除前 48 帧，不截图，关闭慢速诊断。未观察到正常路径的明显退化；约 1% 的差异不作为稳定提速结论，本轮未重测窗口 FPS。',small)
    p('正确性与下一步',heading)
    p('Legacy、Surface B 和模式切换均保持原画面，HDR L2 约 2e-8；缩放后释放通过。接收面上的无效下一跳丢失约占 Global 入射包通量 0.00172%，不足以单独解释大量颗粒。这个比例不包含其他无效事件及未来光路损失。',small)
    p('后续先校准光通量与面积，再研究间接 Global 独立表面核，检查均值、接触阴影和焦散细线。继续保持 1920x1080、无 VR、无 NRD、无历史复用。',small)
    p('在 main 上继续开发',heading)
    p('前一阶段已推送至 qingchen18/SSPM，提交 b3fc43d6。本批 G1/G2 改动仍在本地 main，尚未提交或推送。UI 的 Global contribution 可查看直接项、后续反弹和全部 Global；Photon diagnostics 为慢速诊断。',small)
    p('阶段数据与命令：E:/HRenderResults/SSPM-Global-Diagnostics-20261029。每个种子均独立渲染；CPU 在线统计只保留首尾代表帧，阶段材料保持在 256 MiB 内。',small)
    target=out/'final/SSPM-Global-Diagnostics-Review.pdf'
    doc=SimpleDocTemplate(str(target),pagesize=A4,leftMargin=28,rightMargin=28,topMargin=25,bottomMargin=33,
        title='SSPM 资源减重与 Global 噪声诊断',author='HRenderNew')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    reader=PdfReader(target);assert len(reader.pages)==2
    assert all(len(page.extract_text())>200 for page in reader.pages)
    print(json.dumps({'path':str(target),'pages':len(reader.pages),'bytes':target.stat().st_size},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=['figures','pdf'],required=True);args=parser.parse_args()
    figures(args.output.resolve()) if args.phase=='figures' else pdf(args.output.resolve())
