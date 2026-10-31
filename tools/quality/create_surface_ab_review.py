"""Render measured A/B figures and a compact PDF; no synthetic rendering data."""
import argparse
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path('E:/HRenderResults/SSPM-AB-20261029')
FINAL = OUT/'final'
FONT = 'C:/Windows/Fonts/simhei.ttf'


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname=FONT)
    m = load(OUT/'metrics.json')
    FINAL.mkdir(exist_ok=True)
    f = ImageFont.truetype(FONT, 32)
    small = ImageFont.truetype(FONT, 25)
    canvas = Image.new('RGB', (2092, 1186), '#111820')
    d = ImageDraw.Draw(canvas)
    d.text((24, 16), 'B 阶段：实际单帧对照 | 1920 x 1080 | 300 万初始光子 | 无 NRD / 无历史', font=f, fill='white')
    for x, folder, label in [(24, 'b-final-water-reference', 'Balanced 对照（默认保留）'),
                             (1060, 'b-final-water', 'Surface B 候选（性能门槛未通过）')]:
        d.text((x, 66), label, font=f, fill='#b8deed')
        with Image.open(OUT/folder/'desktop-preview.png') as im:
            canvas.paste(im.convert('RGB').crop((450, 26, 1470, 1046)), (x, 110))
    d.text((24, 1146), '相同曝光、核支持和随机种子 1337；裁去黑色边框，房间区域按原像素显示。', font=small, fill='#d2d9e3')
    canvas.save(FINAL/'B-water-comparison.png')

    canvas = Image.new('RGB', (1600, 1130), '#111820')
    d = ImageDraw.Draw(canvas)
    d.text((20, 14), 'B 定向正确性测试 | 20 万光子压力夹具，不代表主场景画质', font=f, fill='white')
    panels = [('before-thin', '薄片原版：背面漏光，max RGB = 0.411', 20, 70),
              ('b-final-thin', '表面检查：背光不透射，max RGB = 0', 815, 70),
              ('b-final-arrival-coupled', '倾斜法线：原路径丢失 7888 次入射', 20, 605),
              ('b-final-arrival-bent', '独立沉积：回收后与平直法线完全一致', 815, 605)]
    for folder, label, x, y in panels:
        d.text((x, y), label, font=small, fill='#b8deed')
        with Image.open(OUT/folder/'desktop-preview.png') as im:
            # Fixed full-frame scaling, no contrast/exposure changes or smoothing.
            preview = im.convert('RGB').resize((765, 430), Image.Resampling.NEAREST)
            canvas.paste(preview, (x, y+42))
        d.rectangle((x-1, y+41, x+765, y+472), outline='#536172', width=1)
    d.text((20, 1090), '低光子预算夹具中的零 flux 包含采样稀疏；不能把事件计数当作黑像素数量。', font=small, fill='#d2d9e3')
    canvas.save(FINAL/'B-contracts.png')

    a = m['a-performance']
    fig, ax = plt.subplots(figsize=(9.4, 4.7), layout='constrained')
    labels = ['原始原子计数', '关闭计数', 'wave 聚合']
    vals = [a[str(k)]['p50GpuMs'] for k in [1, 0, 2]]
    bars = ax.bar(labels, vals, color=['#66788c', '#198c83', '#ce8737'], width=.55)
    for label in ax.get_xticklabels(): label.set_fontproperties(font)
    ax.set_ylabel('完整 GPU 管线 P50 (ms)', fontproperties=font)
    ax.set_ylim(0, 12)
    ax.set_title('A：三次交错测试的中位数，保持相同光照估计', fontproperties=font)
    ax.bar_label(bars, labels=[f'{v:.3f} ms' for v in vals], padding=5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(FINAL/'A-cost.png', dpi=180)
    plt.close(fig)

    perf = m['b-final-performance']
    baseline = perf['surface0-stats1']['stageP50Ms']
    candidate = perf['surface4-stats1']['stageP50Ms']
    keys = ['traceDepositMs','densityMs','projectionMs','receiverCoverageMs','resolveMs','clearMs','composeMs']
    labels = ['追踪 + 沉积','密度估计','终点投影 / 融合合成','接收覆盖构建','Resolve','清零','独立合成']
    fig, ax = plt.subplots(figsize=(9.4, 4.9), layout='constrained')
    y = list(range(len(keys)))
    for offset, config, color, name in [(-.17, baseline, '#66788c', 'Balanced'), (.17, candidate, '#198c83', 'Surface B')]:
        bars = ax.barh([v+offset for v in y], [config[k] for k in keys], height=.3, color=color, label=name)
        ax.bar_label(bars, labels=[f'{config[k]:.3f}' for k in keys], padding=3, fontsize=8)
    ax.set_yticks(y, labels, fontproperties=font)
    ax.invert_yaxis()
    ax.set_xlim(0, 10)
    ax.set_xlabel('各阶段 P50 (ms)；不能相加代替完整管线', fontproperties=font)
    ax.set_title('B：表面检查的完整成本仍偏高', fontproperties=font)
    ax.legend(loc='lower right')
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(FINAL/'B-cost.png', dpi=180)
    plt.close(fig)
    print(json.dumps({'figures': [p.name for p in FINAL.glob('*.png')]}, ensure_ascii=False))


def pdf():
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as PDFImage, PageBreak
    from pypdf import PdfReader
    pdfmetrics.registerFont(TTFont('CN', FONT))
    ink, teal = colors.HexColor('#172033'), colors.HexColor('#0f766e')
    title = ParagraphStyle('Title', fontName='CN', fontSize=19, leading=26, textColor=ink, spaceAfter=9)
    body = ParagraphStyle('Body', fontName='CN', fontSize=10.5, leading=16, textColor=ink, spaceAfter=8, wordWrap='CJK')
    small = ParagraphStyle('Small', parent=body, fontSize=9, leading=13)
    heading = ParagraphStyle('Heading', parent=body, fontSize=13, leading=19, textColor=teal, spaceBefore=7, spaceAfter=6)
    story = []

    def p(text, style=body): story.append(Paragraph(text, style))

    def table(rows, widths):
        t = Table([[Paragraph(str(c), small) for c in row] for row in rows], colWidths=widths, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7f4f0')),
            ('VALIGN',(0,0),(-1,-1),'MIDDLE'), ('TOPPADDING',(0,0),(-1,-1),6),
            ('BOTTOMPADDING',(0,0),(-1,-1),6), ('LINEBELOW',(0,0),(-1,0),.7,teal),
            ('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d8e0e8'))]))
        story.extend([t, Spacer(1, 8)])

    def figure(name, width=539):
        with Image.open(FINAL/name) as im:
            h = width*im.height/im.width
            buf = BytesIO()
            im.convert('RGB').save(buf, 'JPEG', quality=96, subsampling=0)
            buf.seek(0)
        story.extend([PDFImage(buf, width=width, height=h), Spacer(1, 7)])

    def footer(c, doc):
        c.setFont('CN',8)
        c.setFillColor(colors.HexColor('#667085'))
        c.drawString(28,17,'HRenderNew | main | 2026-10-29 | 1920 x 1080 | 无 NRD')
        c.drawRightString(A4[0]-28,17,str(doc.page))

    p('SSPM A+B 实施验收', title)
    p('代码已实现；性能验收未全通过', heading)
    p('新增计时、统计开关、表面检查和独立入射沉积。保持 300 万光子、每帧重新追踪；没有图像降噪、历史光照或静态累积。')
    table([['关键结果','Balanced 对照','Surface B 候选'],
        ['薄片背面 max RGB','0.411（漏光）','0（通过）'],
        ['标准镜头新增黑点','对照','3 个种子均为 0'],
        ['移动镜头 GPU P50','10.19 ms','13.06 ms（+28.22%）'],
        ['实际窗口约 FPS','93.9','73.5']], [213,163,163])
    figure('B-water-comparison.png')
    p('两幅均为真实单帧。Surface B 修正接收面归属，但尚未显著降低剩余颗粒；默认一键启动继续保留 Balanced。', small)
    p('当前不把“超过 60 FPS”当作游戏预算验收通过，也不把回收能量后的亮度变化当作更接近真值的证明。', small)
    story.append(PageBreak())

    p('A：先测清实际成本', title)
    figure('A-cost.png')
    table([['测试方式','GPU P50 / P95','验证'],
        ['原始原子计数','10.131 / 10.416 ms','复现冻结 Balanced'],
        ['关闭计数','9.956 / 10.237 ms','HDR 差异约 2e-8；事件字段 null'],
        ['wave 聚合','10.340 / 10.650 ms','原始八类事件计数逐项一致']], [160,169,210])
    p('新增七项内部计时', heading)
    p('清零、追踪与沉积、Resolve、密度估计、终点投影、最终合成、接收覆盖构建。子项用于解释 SSPM 成本，不能再次加进完整 GPU 管线。')
    p('A 阶段追踪与沉积约 7.73 ms，是主要成本；其中仍混合了射线遍历、材料计算和 CAS，尚不能认定原子竞争是首要瓶颈。关闭统计收益约 1.73%，wave 聚合反而变慢，因此没有更换默认统计方式。')
    p('测试为三次交错运行，每次 192 帧，排除前 48 帧；相同相机与采样策略。统计开关不改变光照估计。', small)
    story.append(PageBreak())

    p('B：修复当前接收事件', title)
    p('沉积、7x7 汇总和最终投影均检查实例、朝向、平面残差与距离；利用已有命中信息，不加四条角点射线。', body)
    figure('B-contracts.png')
    p('薄片测试与纯漫反射入射测试通过', heading)
    p('后续 BSDF 方向无效时，仍保留已到达纯漫反射接收面的入射事件。倾斜法线夹具回收 7888 次事件后，与平直法线图完全一致。混合与透射材质保留原策略。')
    p('主水面场景材料带镜面分量，独立沉积路径未编译启用；不能把这项夹具收益套到主场景。低预算夹具的采样稀疏也不能当作最终画质示例。', small)
    p('折射覆盖采用本帧第二层 + 最多 16384 个稀疏接收包。标准帧分配 6441 个，溢出 0，最终仅 9 个像素走边界原始光子查询；不会复制邻居最终颜色来补亮。', small)
    story.append(PageBreak())

    p('性能代价与下一步', title)
    figure('B-cost.png')
    table([['配对统计开配置','Balanced','Surface B'],
        ['GPU P50 / P95','10.19 / 10.40 ms','13.06 / 13.43 ms'],
        ['窗口 P50 / P95','10.65 / 11.24 ms','13.60 / 14.49 ms']], [213,163,163])
    p('P50 增幅 28.22%，超过原定 5% 目标；窗口帧间隔也超过初始目标。因此保留候选开关，默认不替换。房间方差只减少约 0.24%，水面边缘方差增加约 7.67%，不能宣称进一步降噪成功。', small)
    p('已验证：三种子、近远镜头、变灯/水面当帧与冷启动一致；120 帧相机和水面运动跑通。连续运动只检查最后一帧覆盖，尚未完成完整动态验收。近镜头仍有旧版同样存在的 11 个投影域外终点。', small)
    p('新增资源有效载荷约 111.6 MiB，当前 Legacy 也会分配。下一步先减少全屏覆盖构建、几何查询和 RT 有效负载成本，并改为按需分配；随后再单独实施能量标定及 Global/Caustic 分项核。', small)
    p('如何对照', heading)
    p('历史启动入口/01-S2-初始对照.bat -Receivers SurfaceB<br/>历史启动入口/01-S2-初始对照.bat -Receivers Legacy<br/>UI：A/B: Surface B candidate / A/B: Balanced control', small)
    p('完整指标、阶段截图、运行命令与保留清单位于 E:/HRenderResults/SSPM-AB-20261029；源码说明为 docs/optimization/SSPM-AB-Implementation-Review.md。未提交或推送代码，旧 stash 保留。', small)
    target = FINAL/'SSPM-AB-Review.pdf'
    doc = SimpleDocTemplate(str(target), pagesize=A4, leftMargin=28, rightMargin=28, topMargin=25, bottomMargin=33,
        title='SSPM A+B 实施与验收', author='HRenderNew')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    reader = PdfReader(target)
    assert len(reader.pages)==4, len(reader.pages)
    assert all(len(page.extract_text())>200 for page in reader.pages)
    print(json.dumps({'pdf':str(target),'pages':len(reader.pages),'bytes':target.stat().st_size},ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['figures','pdf'], required=True)
    a = p.parse_args()
    figures() if a.phase=='figures' else pdf()
