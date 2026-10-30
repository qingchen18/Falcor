"""以实际验收数据生成阶段截图和手机可读 PDF；不调整曝光。"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = 'C:/Windows/Fonts/simhei.ttf'


def figures(out):
    final = out / 'final'
    title = ImageFont.truetype(FONT, 27)
    small = ImageFont.truetype(FONT, 23)
    for stem, paths, subtitle in [
        ('Composite-Comparison', ['stage1-composite.png', 'stage2-composite.png'], '合成画面 / 真实单帧 / 相同曝光'),
        ('Global-Comparison', ['final-quality-stage1.png', 'final-quality-stage2.png'], 'Global 单帧 / 不使用图像降噪或历史光照'),
        ('Caustic-Comparison', ['final-caustic-stage1.png', 'final-caustic-stage2.png'], 'Caustic 单帧 / 独立检查噪声与条纹')]:
        canvas = Image.new('RGB', (1480, 824), '#101820')
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 12), subtitle, font=title, fill='white')
        for i, (path, label) in enumerate(zip(paths, ['Stage 1 对照', 'Stage 2 候选'])):
            image = Image.open(final / path).convert('RGB').crop((450, 26, 1470, 1046)).resize((710, 710))
            canvas.paste(image, (20 + i * 740, 98))
            draw.text((20 + i * 740, 57), label, font=small, fill='#c5d8e8')
        canvas.save(final / (stem + '.png'))
    panel = Image.new('RGB', (1440, 560), '#101820')
    draw = ImageDraw.Draw(panel)
    boxes = [('水面边缘', (800, 290, 1100, 440)), ('物体接触区', (600, 890, 900, 1040)),
             ('焦散细节', (900, 540, 1200, 690))]
    for col, (label, box) in enumerate(boxes):
        draw.text((col * 480 + 16, 10), label, font=title, fill='white')
        for row, name in enumerate(['stage1', 'stage2']):
            image = Image.open(final / (name + '-composite.png')).crop(box).resize((460, 230))
            panel.paste(image, (col * 480 + 10, 48 + row * 252))
    panel.save(final / 'Detail-Comparison.png')
    if (out / 'emission-correction.json').is_file():
        panel = Image.new('RGB', (1480, 360), '#101820')
        draw = ImageDraw.Draw(panel)
        draw.text((16, 10), '平面回归：发射相关条纹修复 / 相同曝光', font=title, fill='white')
        paths = [out.parent / 'final/contract-plane-stage1.png',
                 out.parent / 'final/contract-plane-stage2.png', final / 'emission-plane-stage2.png']
        for i, (path, label) in enumerate(zip(paths, ['Stage 1 对照', '已弃用原型：同心条纹', '修复：保留原发射点集'])):
            draw.text((16 + i * 490, 52), label, font=small, fill='#c5d8e8')
            panel.paste(Image.open(path).convert('RGB').resize((476, 268)), (10 + i * 490, 86))
        panel.save(final / 'Emission-Correction.png')


def pdf(out):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as PdfImage, PageBreak

    summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    pdfmetrics.registerFont(TTFont('CN', FONT))
    styles = {name: ParagraphStyle(name, fontName='CN', fontSize=size, leading=leading,
                                  wordWrap='CJK', textColor=colors.HexColor('#172b42'), spaceAfter=8)
              for name, size, leading in [('title', 21, 28), ('heading', 14, 21), ('body', 10.5, 16), ('small', 9, 14)]}
    story = []

    def text(value, kind='body'):
        story.append(Paragraph(value, styles[kind]))

    def image(name, width=523):
        path = out / 'final' / name
        w, h = Image.open(path).size
        story.append(PdfImage(str(path), width=width, height=width * h / w))
        story.append(Spacer(1, 9))

    def table(rows, widths):
        data = [[Paragraph(str(cell), styles['small']) for cell in row] for row in rows]
        t = Table(data, colWidths=widths, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e3edf4')),
                               ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
                               ('TOPPADDING', (0, 0), (-1, -1), 6),
                               ('LINEBELOW', (0, 0), (-1, -1), .4, colors.HexColor('#c7d3df'))]))
        story.append(t)
        story.append(Spacer(1, 10))

    text('SSPM Stage 2 实时单帧验收', 'title')
    text(summary['conclusion'])
    text('1920 x 1080；RTX 4070 Laptop；固定相机、曝光和场景。每帧新追踪光子，VR、NRD、图像降噪和历史光照均关闭。', 'small')
    image('Composite-Comparison.png')
    rows = [['预设', '光子数', '流水线 GPU P50', '流水线 GPU P95']]
    for name, label in [('stage1', 'Stage 1 对照'), ('stage1-nostats', 'Stage 1 关闭计数'), ('stage2', 'Stage 2 候选')]:
        p = summary['performance'][name]
        photons = summary['variants']['stage1' if name == 'stage1-nostats' else name]['photons']
        rows.append([label, f"{photons / 10000:.0f} 万",
                     f"{p['p50GpuMs']:.3f} ms", f"{p['p95GpuMs']:.3f} ms"])
    table(rows, [140, 90, 145, 148])
    text('计时为三轮交错运行，每轮 192 帧，排除前 48 帧，再取各轮分位数的中位数。流水线时间不包含场景更新，不能直接当作窗口 FPS。', 'small')
    text(summary['implementation'], 'small')
    text('静态质量和 GPU 表对应测量版；交付版另修复 CPU 光源布局重复分配。数学着色器字节一致，三分量及灯光变化后的图像验等均通过。窗口表与候选视频使用交付版。', 'small')

    story.append(PageBreak())
    text('Global 噪声和细节', 'title')
    image('Global-Comparison.png')
    rows = [['固定区域', 'Global 方差变化', '亮度变化', '单帧误差变化']]
    labels = {'room': '房间', 'causticWall': '焦散墙 Global', 'waterEdge': '水面边缘', 'contact': '接触区', 'floorDetail': '地板细节'}
    for key, label in labels.items():
        v = summary['quality']['regions']['stage2'][key]
        rows.append([label, f"{100 * (v['varianceRatio'] - 1):+.1f}%",
                     f"{100 * v['meanLuminanceChange']:+.2f}%", f"{100 * (v['nrmseRatio'] - 1):+.1f}%"])
    table(rows, [130, 130, 113, 150])
    text('八个独立种子的统计在离线分析中计算，不参与实时渲染。正式参考采用独立种子 999983、512 批次、相同 BSDF/尺度和表面归一化的窄核结果。它不是物理标定的离线真值。', 'small')
    original = summary['quality']['regions']
    text(f"旧固定核参考含有表面边缘归一化差异。相对它的房间误差为 {100 * original['stage1']['room']['singleFrameNrmseSecondary']:.2f}% / {100 * original['stage2']['room']['singleFrameNrmseSecondary']:.2f}%；仍保留这组结果，不能把参考变更当成画质收益。", 'small')
    if (out / 'emission-correction.json').is_file():
        image('Emission-Correction.png')
        text('首个原型在平面出现 25042 个新增零值像素，已弃用。修复后保留原分层发射点集，单平面 HDR 与 Stage 1 完全一致；后续路径继续使用低差异序列。', 'small')

    story.append(PageBreak())
    text('Caustic 与局部细节', 'title')
    image('Caustic-Comparison.png')
    c = summary['causticQuality']['regions']['stage2']
    widths = [v['widthRelativeChange'] for v in summary['peaks'] if v['candidate']]
    peaks = [abs(v['peakRelativeChange']) for v in summary['peaks'] if v['candidate']]
    text(f"相同 265 万光子：房间 Caustic 方差比为 {c['room']['varianceRatio']:.6f}，平均图相对差异为 {summary['causticMeanParity']['relativeL2']:.2e}。直接光与焦散保持原 7x7 密度核。", 'small')
    width_status = '通过' if summary['detailedChecks']['causticFwhm'] else '未全部通过'
    text(f"预定规则选出的 {len(peaks)} 处峰：峰值最大变化 {100 * max(peaks):.1f}%；半高宽变化 {100 * min(widths):+.1f}% 至 {100 * max(widths):+.1f}%。半高宽目标为 ±10%，本次{width_status}。结果来自八种子有限样本。", 'small')
    image('Detail-Comparison.png')
    text('局部图上排为 Stage 1，下排为 Stage 2，均为真实单帧、相同曝光。依次为水面边缘、接触区和焦散细节。', 'small')

    story.append(PageBreak())
    text('动态结果和验收边界', 'title')
    rows = [['窗口测试', 'Stage 1 P50 / P95', 'Stage 2 P50 / P95']]
    for case, label in [('camera', '镜头连续移动'), ('water', '水面持续形变'), ('light', '灯光突变')]:
        row = [label]
        for name in ['stage1', 'stage2']:
            v = summary['app'][case][name]['appFrameMs']
            row.append(f"{v['p50']:.2f} / {v['p95']:.2f} ms")
        rows.append(row)
    table(rows, [140, 191, 192])
    text('实际窗口各 384 帧，排除前 48 帧；不启用同步 GPU 分析或录制。该短时独立场景测试不代表完整游戏负载。', 'small')
    if summary['lightLayoutBridge']:
        v = summary['lightLayoutBridge']['timing']
        text(f"灯光变化帧：同一交付程序关闭/开启布局复用为 {v['uncached']['changeFrameMs']:.2f} / {v['cached']['changeFrameMs']:.2f} ms。只复用相同编号和整数配额，光子与本帧光照仍重新计算。", 'small')
    rows = [['检查项', '结果']]
    for label, value in summary['checks'].items():
        rows.append([label, '通过' if value else '未达到目标'])
    table(rows, [300, 223])
    text(summary['dynamicConclusion'])
    text(summary['limitations'])
    text('启动与留存', 'heading')
    text('新入口：Start-HRender-Stage2.bat。原 Stage 1、Balanced 与 v6 入口保留。约 8 秒视频采用真实时间轴；录制回读和编码开销不用于性能结论。', 'small')
    text(f"同步录制分别取得 {summary['videos']['stage1']['realRenderedFrames']} / {summary['videos']['stage2']['realRenderedFrames']} 帧，编码为 30 Hz 时保持最近完成帧，不插值或加速。约 9-10 FPS 的采集速度不等于上表的正常窗口帧率。", 'small')
    text(f"阶段材料约 {summary['storageMiB']:.1f} MiB；逐帧视频不落盘。配置、源码哈希、逐帧计时、逐种子统计及失败结果均保存。", 'small')

    path = out / 'final' / 'SSPM-Realtime-Stage2-Review.pdf'

    def footer(canvas, doc):
        canvas.setFont('CN', 8)
        canvas.setFillColor(colors.HexColor('#61758a'))
        canvas.drawString(36, 20, 'SSPM Stage 2 / 当前帧算法验收')
        canvas.drawRightString(559, 20, str(doc.page))

    SimpleDocTemplate(str(path), pagesize=(595.28, 841.89), topMargin=32, bottomMargin=35,
                      leftMargin=36, rightMargin=36).build(story, onFirstPage=footer, onLaterPages=footer)
    print(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pdf', action='store_true')
    a = parser.parse_args()
    figures(a.output)
    if a.pdf:
        pdf(a.output)


if __name__ == '__main__':
    main()
