"""将只读噪声诊断和下阶段实验方案排成手机可读PDF。"""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak


def build(out, target):
    data = json.loads((out/'summary.json').read_text(encoding='utf-8'))
    source = json.loads((out/'source.json').read_text(encoding='utf-8'))
    optics = json.loads((out/'wall-optics.json').read_text(encoding='utf-8'))
    pdfmetrics.registerFont(TTFont('ReviewCN', 'C:/Windows/Fonts/simhei.ttf'))
    blue, ink, muted = '#164D63', '#182F3B', '#4F6470'
    styles = {
        'title': ParagraphStyle('title', fontName='ReviewCN', fontSize=25, leading=34, textColor=colors.HexColor(blue), spaceAfter=16, wordWrap='CJK'),
        'h': ParagraphStyle('h', fontName='ReviewCN', fontSize=17, leading=25, textColor=colors.HexColor(blue), spaceBefore=12, spaceAfter=8, wordWrap='CJK'),
        'body': ParagraphStyle('body', fontName='ReviewCN', fontSize=14, leading=22, textColor=colors.HexColor(ink), spaceAfter=10, wordWrap='CJK'),
        'small': ParagraphStyle('small', fontName='ReviewCN', fontSize=10.5, leading=16, textColor=colors.HexColor(muted), spaceAfter=8, wordWrap='CJK'),
        'cell': ParagraphStyle('cell', fontName='ReviewCN', fontSize=12, leading=18, textColor=colors.HexColor(ink), wordWrap='CJK'),
    }
    story = []
    def p(text, style='body'):
        return Paragraph(text, styles[style])
    def add(text, style='body'):
        story.append(p(text, style))
    def heading(title, sub):
        add(title, 'title'); add(sub, 'small')
    def image(name, width=480):
        path = out/name
        assert path.is_file(), path
        from PIL import Image as PILImage
        with PILImage.open(path) as im:
            height = width*im.height/im.width
        return Image(str(path), width=width, height=height)
    def table(rows, widths):
        t = Table([[p(str(x), 'cell') for x in row] for row in rows], colWidths=widths, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND', (0,0), (-1,0), colors.HexColor('#DCEEF3')),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F3F7F8')]),
            ('VALIGN', (0,0), (-1,-1), 'TOP'), ('LEFTPADDING',(0,0),(-1,-1),8),
            ('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
        story.append(t); story.append(Spacer(1,10))
    pct = lambda x: f'{100*x:.1f}%'
    rms = lambda row: pct(row['normalizedLuminanceVariance']**.5)

    heading('绿色斑块与近景颗粒', 'SSPM V3残留噪声诊断及下一阶段方案 | 2026-11-01')
    story.append(image('block-combined-single.jpg'))
    add('复现用户方块视角：最新V3、260万光子、10跳、单帧。图为现状，不是优化后效果。', 'small')
    add('这轮确认的三个问题', 'h')
    add('1. 彩色斑驳主要来自Global的颜色波动；Caustic单独看主要是白色亮度颗粒。二者叠加时，焦散亮度变化也会改变合成颜色。')
    add('2. 方块近景已完全启用V3表面支持，仍有斑驳，说明仅把近景开关打开或再调距离阈值不够。')
    add('3. 隔水看后墙的相机光路不在V3近景增强范围内。当前版本对直接看到的表面和经过水体的表面覆盖不一致。')
    add('结论：下一阶段优先修正接收足迹和采样分配，分别处理颜色噪声与焦散颗粒。现有结果仍未达到实时游戏画面的质量要求。')
    story.append(PageBreak())

    heading('分开看，才能改对', '固定相机与参数；8个独立光子种子；多帧均值只用于CPU评价。')
    tiles = []
    for pose, region, label in [('wall','wall','隔水后墙'), ('block','block','近景方块')]:
        tiles.append([p(label+' / Global', 'small'), p(label+' / Caustic', 'small')])
        tiles.append([image(f'{pose}-global-2600000-single-{region}.jpg',210),
                      image(f'{pose}-caustic-2600000-single-{region}.jpg',210)])
    t = Table(tiles, colWidths=[240,240]);t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),8)]));story.append(t)
    rows = [['固定区域', 'Global颜色RMS', 'Caustic亮度RMS']]
    for key, label in [('wall-wall','隔水后墙'),('block-block','近景方块'),('block-wall','近景旁墙')]:
        row = data['rois'][key]
        rows.append([label, pct(row['global']['colorDirectionRms']), rms(row['caustic'])])
    table(rows,[160,160,160])
    add('颜色RMS：逐像素RGB相对八种子均值方向的垂直波动，再按均值能量归一化。亮度RMS：亮度方差开方并归一化。它们不是物理真值误差或主观评分；暗焦散区域的相对波动可超过100%。', 'small')
    add('各区域Global+Caustic与独立合成首帧的相对L2误差均小于7×10^-8，可用于分量归因。Caustic自身的颜色方向RMS约2×10^-8，接近浮点噪声底。', 'small')
    story.append(PageBreak())

    heading('增加采样能改善多少', '相同估计核、相同场景；1040万光子仅是诊断控制，未设为默认。')
    table([['近景方块 / Global，260万', '同核宽 / 1040万'],
           [f'颜色RMS {pct(data["highCountControls"]["block-global-block"]["low"]["colorDirectionRms"])}',
            f'颜色RMS {pct(data["highCountControls"]["block-global-block"]["high"]["colorDirectionRms"])}']], [240,240])
    t=Table([[image('block-global-2600000-single-block.jpg',230),image('block-global-10400000-single-block.jpg',230)]],colWidths=[240,240]);story.append(t);story.append(Spacer(1,12))
    high=data['highCountControls']['block-global-block']
    add(f'在这个固定区域，颜色方向方差下降{pct(high["colorDirectionVarianceReduction"])}。这证实有限采样是残留彩噪的重要来源；没有更换核宽，也没有在渲染中平均历史帧。')
    highc=data['highCountControls']['wall-caustic-wall']
    add(f'隔水后墙的Caustic亮度RMS由{rms(highc["low"])}降至{rms(highc["high"])}。因此白色颗粒也有明显的采样因素。4倍光子不是当前实时方案的最终答案。')
    add('预算扩大也使先导批从约16万增至65万，提议CDF重新构建。本控制没有单独隔离主批样本数量与引导模型精度。', 'small')
    add('绿色不应被统一抹掉', 'h')
    add('方块观察区域的法线朝向绿色墙一侧。八种子Global区域均值仍有稳定的绿色分量；高光子数控制也不能独自判定它来自正确反弹还是传输模型偏差。')
    add('保留正确的颜色反弹，减少随种子变化的斑块。后续用白墙替换、路径分组和匹配BSDF的参考来检验色偏，不用去饱和、亮点裁剪或曝光拟合过关。')
    add('高光子数结果仍是同一SSPM估计器，不是离线路径追踪真值；本页不能证明物理正确性。', 'small')
    story.append(PageBreak())

    heading('源码证据与待验证假设', '已确认的分支条件，与尚未做隔离实验的原因分开记录。')
    add('已确认：透射终点没有近景增强', 'h')
    add(f'后墙ROI相机命中次数为{optics["pathLength"]}、透射次数为{optics["transmissions"]}。BoundaryTag和PostProcess都用pathLength&lt;1.5限制近景支持；该ROI实测近景混合权重与near状态占比均为0。')
    add('方块ROI则100%走近景表面域，权重为1；旁墙处于约0.46-0.78的过渡带。必须同时解决透射覆盖、过渡质量与已覆盖区域的采样噪声。')
    add('已确认：共享引导优先镜面前缀', 'h')
    add('NearGuideCDF只要有镜面前缀先导命中，就用它建立提议；直接命中仅作备用。主批为25%全域与75%引导的混合，两个分支都除以完整混合PDF。这个加权本身不构成已证实的错误。')
    add('先导在首次漫反射处停止，不直接统计之后的Global漫反弹终点；这也是下一步需要隔离评价的目标差异。', 'small')
    wall=data['wallGuiding']['lights'][0]; block=data['blockGuiding']['lights'][0]
    add(f'后墙视角：镜面前缀命中{wall["specularPrefixHits"]}，直接命中{wall["directHits"]}；仍优先选镜面提议。方块视角镜面命中{block["specularPrefixHits"]}、占用{block["occupiedBins"]}/4096个方向格。', 'small')
    add('待验证：Global分配是否因此不足', 'h')
    add('Global的后续漫反弹不一定与焦散的目标方向一致。共享提议可能放大少数高权重彩色路径的影响，但尚未做同核宽、仅改变提议的对照，不能把相关性写成根因结论。')
    add('NearGuide / NearGuideCDF、Generate的路径分类，Boundary的几何足迹，BoundaryTag与PostProcess的相机路径条件均已核对。本轮未修改生产源码或默认参数。', 'small')
    story.append(PageBreak())

    heading('下一阶段实施顺序', '同一个阶段目标：单帧受光完整、可见彩斑显著下降、保住焦散细线。')
    add('A. 先修正经过水体的接收足迹', 'h')
    add('沿实际相机路径传播几何射线微分，通过反射、折射和全反射得到终点切平面的二维足迹。继续验证实例、法线、平面和遮挡；不能直接删掉pathLength判断，把针孔足迹套到折射终点上。')
    add('为透射后的可见终点建立有界表面支持；按真实投影倍率连续过渡。分支突变、轮廓和微分失效区域保留保守回退。先测后墙、方块边缘、仰视和移动，防止补光变成漏光或局部糊片。')
    add('B. 改Global的采样与路径分配', 'h')
    add('冻结A的接收表示与核宽，做仅改变提议的对照：全域采样、现有75%焦散引导、Global/Caustic分开提议或预算。所有路径保留完整PDF补偿与全域支持；记录有效样本量、单路径贡献尾部及各RGB方差。')
    add('进一步区分普通漫反弹与D之后再次经过镜面的路径。后者可能仍有高频结构，不能因名字叫Global就统一用宽核。先验证分层方向和续追策略，随后再研究6跳与10跳的预算交换。')
    add('C. 针对焦散白点做各向异性足迹', 'h')
    add('把光子微分投影到接收面，试验能量归一化的椭圆足迹：沿焦散线方向增加覆盖，跨线方向保持窄。先做小型原型，限制最大支持、退化足迹与沉积开销；平行保留旧7×7核作对照。')
    add('核在真实接收面上按面积积分，屏外裁剪不能把能量挤回屏内。记录核面积与二阶矩变化，并与细线剖面一起验收，避免把展宽当成采样效率提升。', 'small')
    add('B中若采用分任务光子批，Global与Caustic必须分别推导各自的选择概率和PDF，不能沿用混合权重后再重复乘分支补偿。', 'small')
    story.append(PageBreak())

    heading('如何判断做得更好', '质量门槛先明确；性能如实记录，当前不把等耗时当硬性否决条件。')
    add('阶段验收', 'h')
    add('固定这两个用户视角，并加上远中近、仰视、轮廓和8秒前后移动。主输出始终1920×1080、每帧新光子；不读光照历史，不用NRD或最终RGB降噪。')
    add('方块视角另有近裁剪穿墙条件：相机x=1.0259、右墙x=1，中心射线距墙约0.027，小于实际近裁剪0.1；cutaway已关闭。保留此视角复现噪声，另加墙内相邻位姿验收遮挡，不能据此认定墙材质透明。', 'small')
    add('建议研究目标：同核宽时Global颜色方向方差至少降低30%，焦散亮度方差至少降低30%；这些是拟定目标，不是本轮已经取得的优化收益。')
    add('同时检查稳定受光区域的RGB能量、世界探针随距离变化、阴影/轮廓漏光和焦散剖面宽度。以足够精度且匹配传输模型的参考估计置信区间；参考不足时继续增加评价样本，不为过门槛改曝光。')
    add('零值只在参考确认受光的区域判断；正常阴影继续保留黑色。候选通过验证后统一更新“最新版”入口，内部实验选项留在诊断入口。', 'small')
    add('记录GPU各通道P50/P95、窗口实际FPS、显存、有效光子与沉积成本。当前捕获测试不用于宣称性能提升；正确性确认后再以此建立实时性能基线。')
    add('参考依据', 'h')
    for title,url in [
        ('PBRT：密度估计的带宽、细节与噪声权衡','https://www.pbr-book.org/3ed-2018/Light_Transport_III_Bidirectional_Methods/Stochastic_Progressive_Photon_Mapping'),
        ('Frisvad等，2014：Photon Differential Splatting for Rendering Caustics','https://people.compute.dtu.dk/jerf/papers/diffsplat_lowres.pdf'),
        ('PBRT：Russian Roulette and Splitting，终止策略的方差代价','https://www.pbr-book.org/3ed-2018/Monte_Carlo_Integration/Russian_Roulette_and_Splitting')]:
        add(f'<link href="{escape(url)}" color="{blue}">{escape(title)}</link>', 'small')
    add('光子微分论文为形状自适应、各向异性沉积提供依据；它不保证直接移植后就满足本项目帧率。本文只采用算法研究思路，不引入历史反馈或图像后处理。', 'small')
    add('复现与留档', 'h')
    add(f'源码基线：main / {source["head"][:12]}。测试脚本：tests/hrender/review_residual_noise.py；归因脚本：tools/quality/summarize_residual_noise_review.py。', 'small')
    add('原始证据：E:/HRenderResults/SSPM-Residual-Noise-Review-20261101。保留代表图、8种子ROI、几何、命令、日志、校验值；全幅过程HDR已清理。每次实验使用新目录。', 'small')

    target.parent.mkdir(exist_ok=True, parents=True)
    def footer(canvas, doc):
        canvas.setFont('ReviewCN', 9)
        canvas.setFillColor(colors.HexColor(muted))
        canvas.drawString(36, 25, 'HRenderNew | 单帧SSPM | 1920 x 1080 | 诊断与方案')
        canvas.drawRightString(516, 25, str(doc.page))
    SimpleDocTemplate(str(target), pagesize=(552,960), leftMargin=36, rightMargin=36,
        topMargin=38, bottomMargin=46, title='SSPM残留彩噪诊断与优化方案', author='HRenderNew').build(story, onFirstPage=footer, onLaterPages=footer)
    print(target)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    build(args.archive.resolve(), args.output.resolve())
