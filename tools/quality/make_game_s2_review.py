"""Small mobile-readable PDF from measured S2 evidence; embeds the final figures."""
import argparse
import json
import statistics
from pathlib import Path

from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT

ROOT = Path(__file__).resolve().parents[2]
W, H = 595.28, 841.89
INK = colors.HexColor('#14243b')
MUTED = colors.HexColor('#4a6178')
TEAL = colors.HexColor('#007f86')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    r = json.loads((a.root/'metrics.json').read_text(encoding='utf-8'))
    assert r['contracts']['passed'] and len(r['quality']) == 12 and len(r['performance']['cases']) == 20
    assert all(v['passed'] for v in r['dynamicContracts'].values())
    pdfmetrics.registerFont(TTFont('Hei', 'C:/Windows/Fonts/simhei.ttf'))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(a.output), pagesize=(W, H), pageCompression=1)
    c.setTitle('SSPM 游戏路线 S2：计划与阶段结果')
    c.setAuthor('HRenderNew / SSPM study')
    style = ParagraphStyle('body', fontName='Hei', fontSize=11, leading=17, textColor=INK,
                           wordWrap='CJK', alignment=TA_LEFT)
    small = ParagraphStyle('small', parent=style, fontSize=9.5, leading=14, textColor=MUTED)

    def text(s, y, kind=style, x=36, width=W-72):
        paragraph = Paragraph(s, kind)
        _, height = paragraph.wrap(width, H)
        assert y-height > 43, (s, y, height)
        paragraph.drawOn(c, x, y-height)
        return y-height-12

    def page(number, title, subtitle):
        c.setFillColor(TEAL)
        c.rect(36, H-43, 34, 4, fill=1, stroke=0)
        c.setFont('Hei', 21)
        c.setFillColor(INK)
        c.drawString(36, H-78, title)
        text(subtitle, H-94, small)
        c.setStrokeColor(colors.HexColor('#dce5ed'))
        c.line(36, 39, W-36, 39)
        c.setFillColor(MUTED)
        c.setFont('Hei', 8)
        c.drawString(36, 25, 'HRenderNew  |  2026-10-28  |  1920 x 1080  |  单帧 / 无 NRD')
        c.drawRightString(W-36, 25, f'{number} / 5')

    def table(data, y, widths):
        rows = [[Paragraph(str(v), small) for v in row] for row in data]
        t = Table(rows, colWidths=widths)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8f4f4')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f6f8fb'), colors.white]),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 8), ('RIGHTPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8), ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ]))
        _, height = t.wrap(W-72, H)
        assert y-height > 43
        t.drawOn(c, 36, y-height)
        return y-height-18

    page(1, 'SSPM 游戏路线：S2 阶段结果', '局部黑点修复已实现；整体画质尚未验收通过。旧论文移植版与 v6 保留。')
    y = text('本轮以论文的屏幕直接沉积流程为底座，增加可切换的相机散射策略和直接合成。保持逐帧重新追踪光子，不使用图像降噪、历史光照或静态累积。', 705)
    h = r['contracts']['historical']
    y = table([['固定历史场景，首帧 300 万光子', '论文移植版', 'S2 候选'],
               ['相机 BSDF 采样拒绝', h['legacy']['vbuffer']['rejectedSamples'], h['deterministicThesis']['vbuffer']['rejectedSamples']],
               ['固定房间 ROI 全黑像素（含边界）', h['legacy']['black']['roomExactZero'], h['deterministicThesis']['black']['roomExactZero']],
               ['有终点但输出为零的像素', h['legacy']['black']['zeroWithTerminal'], h['deterministicThesis']['black']['zeroWithTerminal']]], y, [307, 108, 108])
    y = text('这些统计不等于所有黑点均已解决。全黑像素包含边界与物理零辐射路径；画面仍可见颗粒、亮度误差和焦散细节损失。', y)
    y = text('默认候选保留论文的透射权重，只对适用的理想透明材质稳定选支，并保留全反射。它省略非全反射情况下的相机反射贡献，是有偏实时近似。另一种 Fresnel / eta^2 权重模式会使旧归一化流程明显变暗，因此只保留为诊断选项。', y)
    y = text('下一步顺序', y, ParagraphStyle('sub', parent=style, fontSize=14, leading=21, textColor=TEAL))
    for s in ['S2：统一沉积域与折射终点域；检查表面门限、核归一化和三角形接缝。',
              'S3：单独比较分层或低差异发射，在相同光子数和 GPU 时间下验收。',
              'S4：优化原子竞争、冗余读写和无效投射；S5 再验收连续运动、遮挡与光源变化。']:
        y = text(s, y)
    text('目标：完整渲染帧不超过 16.67 ms，SSPM 专项争取 4-6 ms；这些是后续目标，并非本轮已经全部达标。', y, small)
    c.showPage()

    for number, title, case, caption in [
        (2, '对照：论文移植版', 'sanity/legacy', '保留修改过 BSDF 的论文研究流程；未开 NRD。'),
        (3, '候选：确定性论文透射', 'continuity/deterministic', '相机采样拒绝减少，平均 RGB 相对对照变化小于 1%；颗粒和细节损失仍然存在。')]:
        page(number, title, '同一历史场景、首帧、300 万主光子、seed 1337、固定曝光。')
        image = Image.open(a.root/case/'desktop-preview.png').convert('RGB')
        assert image.size == (1920, 1080)
        image = image.crop((450, 26, 1470, 1046))
        c.drawImage(ImageReader(image), 36, 185, width=523, height=523)
        y = text(caption, 162)
        text('图中仅裁出完整房间 ROI 方便手机查看；实际渲染分辨率保持 1920 x 1080。未改变曝光，未做后期降噪。', y, small)
        c.showPage()

    page(4, '质量与耗时：不掩盖退化', 'RTX 4070 Laptop；相机每帧沿 z 移动 0.001；三次交错运行；剔除前 48 帧。')
    data = [['主光子预算 / 模式', 'GPU P50 ms', 'GPU P95 ms']]
    for photons in [200000, 3000000]:
        for variant, name in [('legacy', '论文移植版'), ('deterministic', 'S2 候选')]:
            row = next(x for x in r['performance']['summary'] if x['photons'] == photons and x['variant'] == variant)
            data.append([f'{photons//10000} 万 / {name}', f'{row["medianOfRunP50GpuMs"]:.3f}', f'{row["medianOfRunP95GpuMs"]:.3f}'])
    y = table(data, 705, [307, 108, 108])
    y = text('GPU 数值为渲染 pass 时间之和，P50/P95 取三轮各自分位数的中位数；不含整套应用的全部开销。300 万光子下候选略慢，本轮没有测得速度收益。', y)
    for variant, name in [('legacy', '论文移植版'), ('deterministic', 'S2 候选')]:
        row = next(x for x in r['performance']['cases'] if x['variant'] == variant and not x['gpuProfiling'])
        y = text(f'无截图、无 profiling 的独立 headless 移动运行：{name}的帧间隔 P50 为 {row["appFrameMs"]["p50"]:.2f} ms。它不能直接当作有窗口游戏 FPS 的验收结果。', y, small)
    y = text('独立参考检查', y, ParagraphStyle('sub2', parent=style, fontSize=14, leading=21, textColor=TEAL))
    data = [['校准场景，三种子中位数', '论文移植版', 'S2 候选']]
    for title, field in [('整房间 nRMSE', 'room'), ('焦散墙 nRMSE', 'causticWall')]:
        values = [statistics.median(x['referenceMetrics'][field]['nrmse'] for x in r['quality'] if x['scene'] == 'calibration' and x['variant'] == v) for v in ['legacy', 'deterministic']]
        data.append([title, f'{values[0]:.4f}', f'{values[1]:.4f}'])
    y = table(data, y, [307, 108, 108])
    y = text('误差仍很大，整房间误差略有增加，不能宣称已接近离线参考。旧光子流程沿用研究归一化，后续必须用解析场景核对通量、接收面积和相机权重，不能通过调曝光拟合。', y)
    text('参考为既有 PBRT SPPM 高采样图，尚未认证收敛。只用于材质/相机对应的校准场景，不拿它给历史场景排名。三种子为 1337、2112、4099。', y, small)
    c.showPage()

    page(5, '动态检查与文件保留', '本轮验证变化后首帧；连续运动闪烁、遮挡和窗口性能仍属于后续验收。')
    image = Image.open(a.root/'final/S2-motion-endpoints.png')
    c.drawImage(ImageReader(image), 36, 389, width=523, height=316)
    y = text('上排镜头靠近、下排远离；左侧论文移植版，右侧 S2。连续移动期间仍逐帧重新追踪光子。', 372, small)
    y = text('光源变化、水面变形、两者同时变化的第二帧均与同状态的全新渲染一致（允许浮点原子加法顺序差异）；未观察到依赖历史光照造成的延迟。此项不证明运动画质已达标。', y)
    y = text('保存阶段最终 PNG、少量最终 HDR、逐帧性能、指标、命令、代码快照与校验值。重复 BIN、诊断贴图和多余截图在分析后按精确清单删除；本轮未生成视频帧。', y)
    y = text('空间约束：实验输出上限 1 GiB；临时采集上限 512 MiB；D 盘至少保留 12 GiB，E 盘至少保留 8 GiB。清理明细与实际大小见阶段目录的 storage-final.json。', y, small)
    text('入口：tools/run-sspm-game.ps1。完整计划与结果分别在 docs/review/SSPM-Game-Development-Plan.md、docs/optimization/SSPM-Game-S2-Review.md；证据目录为 E:/HRenderResults/SSPM-Game-S2-20261028。', y, small)
    c.save()
    print(json.dumps({'pdf': str(a.output), 'pages': 5, 'bytes': a.output.stat().st_size}))


if __name__ == '__main__':
    main()
