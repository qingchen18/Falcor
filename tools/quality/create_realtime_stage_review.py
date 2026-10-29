"""Scientific image comparisons and compact PDF from measured SSPM evidence."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

FONT='C:/Windows/Fonts/simhei.ttf'


def load(p):return json.loads(p.read_text(encoding='utf-8'))


def figures(out):
    final=out/'final';final.mkdir(exist_ok=True)
    title=ImageFont.truetype(FONT,32);small=ImageFont.truetype(FONT,25)
    for name,paths,subtitle in [
        ('Composite-Comparison.png',[out/'contracts-balanced/desktop-preview.png',out/'contracts-budget/desktop-preview.png'],
         '合成画面 | 真实单帧 | 相同曝光 | 无 NRD / 图像降噪 / 历史光照'),
        ('Global-Comparison.png',[final/'final-quality-balanced.png',final/'final-quality-budget.png'],
         'Global 分量 | 房间方差下降 66.3% | 8 个独立种子统计')]:
        panel=Image.new('RGB',(2112,1186),'#111820');d=ImageDraw.Draw(panel)
        d.text((24,15),subtitle,font=title,fill='white')
        labels=['Balanced 对照 / 300 万光子','Stage 1 帧预算档 / 260 万光子']
        for x,path,label in zip([24,1060],paths,labels):
            d.text((x,67),label,font=title,fill='#a9d9e8')
            with Image.open(path) as im:panel.paste(im.convert('RGB').crop((450,26,1470,1046)),(x,110))
        d.text((24,1145),'原始渲染均为 1920 x 1080；固定相同房间裁剪。seed 1337；未调曝光或进行亮度归一化。',font=small,fill='#d2d9e3')
        panel.save(final/name)
    panel=Image.new('RGB',(1512,866),'#111820');d=ImageDraw.Draw(panel)
    d.text((24,16),'局部细节 | 相同 300 万光子 | 焦散保持窄核，只有间接 Global 扩大表面光子邻域',font=small,fill='white')
    for x,label in [(24,'Balanced 对照'),(768,'Stage 1 画质档')]:d.text((x,60),label,font=title,fill='#a9d9e8')
    for col,variant in enumerate(['balanced','quality']):
        with Image.open(out/f'contracts-{variant}/desktop-preview.png') as image:
            for row,box in enumerate([(880,450,1190,598),(590,880,900,1028)]):
                crop=image.crop(box)
                panel.paste(crop.resize((720,344),Image.Resampling.NEAREST),(24+col*744,110+row*365))
    panel.save(final/'Detail-Comparison.png')


def pdf(out):
    from reportlab.pdfgen import canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.utils import ImageReader
    from reportlab.lib.colors import HexColor
    pdfmetrics.registerFont(TTFont('Chinese',FONT))
    m=load(out/'summary.json');f=out/'final';path=f/'SSPM-Realtime-Stage1-Review.pdf'
    c=canvas.Canvas(str(path),pagesize=(595,842));c.setTitle('SSPM 实时单帧画质阶段验收')
    def text(x,y,s,size=11,color='#243547'):
        c.setFillColor(HexColor(color));c.setFont('Chinese',size);c.drawString(x,y,s)
    def page(title,index):
        c.setFillColor(HexColor('#f7f9fc'));c.rect(0,0,595,842,fill=1,stroke=0)
        text(28,805,title,21);text(28,783,'1920 x 1080 | RTX 4070 Laptop | 无 VR / NRD / 图像降噪 / 历史光照',9)
        text(28,23,'SSPM 实时算法 | 2026-10-29 | main 本地候选，保留现有对照',8)
        text(550,23,f'{index}/3',8)
    def image(path,x,y,w):
        with Image.open(path) as im:
            rgb=im.convert('RGB');h=w*rgb.height/rgb.width
            b=BytesIO();rgb.save(b,format='JPEG',quality=93,subsampling=0);b.seek(0)
            c.drawImage(ImageReader(b),x,y-h,width=w,height=h)
            return y-h
    def lines(y,values,size=10.5,gap=19):
        for s in values:text(28,y,s,size);y-=gap
        return y
    page('SSPM 实时单帧画质阶段验收',1)
    y=lines(751,['帧预算档：房间 Global 方差降低 66.3%，总 GPU 中位耗时增加约 1.4%。',
        '保留 300 万光子的画质档：Global 方差降低 70.7%，约 11.30 ms。',
        '两档都直接估计当前帧光子密度；尚未替换原始启动入口。'])
    y=image(f/'Composite-Comparison.png',28,y-2,539)-23
    text(28,y,'相同 GPU 成本与相同光子数分别对比',14);y-=28
    rows=[('模式','光子数','GPU P50','GPU P95','房间 Global 方差'),
          ('Balanced 对照','300 万','10.11 ms','10.46 ms','100%'),
          ('Stage 1 帧预算','260 万','10.25 ms','10.94 ms','33.7%'),
          ('Stage 1 画质','300 万','11.30 ms','12.06 ms','29.3%')]
    for r,row in enumerate(rows):
        for x,s in zip([28,174,259,343,432],row):text(x,y,s,10)
        c.setStrokeColor(HexColor('#cbd5e1'));c.line(28,y-9,567,y-9);y-=29
    lines(y-5,['耗时：3 轮交错测试，每轮 192 帧，剔除前 48 帧；报告三轮中位数。',
        'P95 为每轮 P95 的中位数。时钟/温度波动保留在原始 JSON 中。',
        'GPU 数值为渲染流水线计时，不等同于窗口实测 FPS。'],9.5,18)
    c.showPage();page('Global 质量与细节保留',2)
    y=image(f/'Global-Comparison.png',28,756,539)-21
    labels={'room':'房间整体','causticWall':'焦散墙的 Global','waterEdge':'水面边缘','contact':'接触区','floorDetail':'地板细节'}
    text(28,y,'帧预算档的 Global 方差下降 / 区域平均亮度变化',13);y-=25
    for name,label in labels.items():
        v=m['quality']['regions']['budget'][name]
        text(28,y,label,10);text(215,y,f'{100*(1-v["varianceRatioToControl"]):.1f}%',10)
        text(360,y,f'{100*v["meanLuminanceChange"]:+.2f}%',10);y-=20
    y=lines(y-5,['Caustic 和首跳直接项保持原 7 x 7 核；相同 300 万光子单独验等。',
        '间接核仅按位置、法线、表面身份和固定带宽选光子；不按亮度选带宽。',
        '更大的间接光核仍有带宽偏差；同区域均值通过不等于逐像素离线真值。'],9,18)
    text(28,y-15,'实施中的取舍',14);y-=43
    lines(y,['仅改变方向序列：房间方差约降低 1.6%，局部结果不稳定，未选用。',
        '完整二维大邻域：画质改善，但总 GPU 约 16.6 ms，未选用。',
        '最终采用可分离表面估计，并融合投影与合成，减少逐像素工作。',
        '每个像素最多检查两组 15 个间接光邻居，直接与焦散继续使用窄核。',
        '八个独立种子的统计仅在 CPU 上离线计算；渲染程序不做帧间平均。'],10,21)
    c.showPage();page('细节、运动与启动方式',3)
    checks=m.get('contracts',{});dyn=checks.get('dynamicCold',{})
    y=image(f/'Detail-Comparison.png',28,756,539)-18
    text(28,y-8,'已完成的检查',14);y-=37
    for kind,label in [('camera','镜头变化'),('light','灯光突变'),('water','水面变形')]:
        row=dyn.get(kind,{})
        text(28,y,f'{label}后与同状态冷启动对比：相对 L2 {row.get("relativeL2",float("nan")):.3g}',10);y-=21
    cpar=checks.get('causticParity',{})
    text(28,y,f'同光子数 Caustic 验等：相对 L2 {cpar.get("relativeL2",float("nan")):.3g}',10);y-=21
    text(28,y,'主场景、近远视角、平面、薄片、遮挡与分离表面：检查有限值及新黑点。',9.5);y-=26
    text(28,y,'遮挡测试的 20 个新暗像素经几何验证，全部属于去除完全阴影中的串光。',9);y-=19
    y=lines(y,['8 秒前后移动视频直接流式编码，原始视频帧未落盘。',
        '视频含读取和编码开销；性能结论取自独立的不录制运行。',
        '当前两档额外光子与水平中间资源有效载荷约 55.4 MiB，关闭时按需释放。'],9.5,18)
    text(28,y-7,'启动与保留',14);y-=33
    y=lines(y,['新入口：D:\\Thesis\\HRenderNew\\Start-HRender-Stage1.bat',
        '原入口：Start-HRender.bat，仍启动 Balanced 对照。',
        'UI 提供四种预设；入口及 FPS 已实测，预设参数通过命令行回归。'],9.5,18)
    text(28,y-6,'限制',14);y-=30
    lines(y,['帧预算档减少了约 13% 发射光子，Caustic 的采样噪声可能略有增加。',
        '屏幕空间不可见接收面、复杂折射覆盖及原版 BSDF 的偏差仍有既有限制。',
        '一次持续运行帧时间突增未归因，三组重复未复现；原记录保留。',
        '检查范围是当前场景与回归场景；复杂游戏场景仍需泛化验证。'],9.5,18)
    c.save();print(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pdf',action='store_true');a=p.parse_args();figures(a.output)
    if a.pdf:pdf(a.output)


if __name__=='__main__':main()
