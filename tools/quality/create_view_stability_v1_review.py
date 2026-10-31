"""生成图片内嵌的手机验收PDF；图像仅排版/裁切，不改变曝光或执行降噪。"""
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


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def main(out,pdf):
    s=load(out/'summary.json');pdf.parent.mkdir(parents=True,exist_ok=True)
    pdfmetrics.registerFont(TTFont('Hei','C:/Windows/Fonts/simhei.ttf'))
    c=Canvas(str(pdf),pagesize=(480,800),pageCompression=1)
    c.setTitle('SSPM 视角与单帧质量阶段验收');c.setAuthor('HRenderNew')
    style=ParagraphStyle('body',fontName='Hei',fontSize=11,leading=17,wordWrap='CJK',textColor=HexColor('#263e4e'))
    y=0;page_number=0
    def page(title,kicker):
        nonlocal y,page_number
        if page_number:c.showPage()
        page_number+=1;c.setFillColor(HexColor('#ebf3f7'));c.rect(0,716,480,84,fill=1,stroke=0)
        c.setFillColor(HexColor('#17394c'));c.setFont('Hei',22);c.drawString(28,757,title)
        c.setFont('Hei',10);c.drawString(28,733,kicker)
        c.setFillColor(HexColor('#5b6e78'));c.setFont('Hei',9)
        c.drawString(28,18,'HRenderNew | 1920 x 1080 | 2026-10-31');c.drawRightString(452,18,str(page_number))
        y=693
    def text(value,size=11):
        nonlocal y
        local=ParagraphStyle('local',parent=style,fontSize=size,leading=size+6)
        p=Paragraph(escape(value),local);_,h=p.wrap(424,700)
        assert y-h>34,(page_number,value,y,h)
        p.drawOn(c,28,y-h);y-=h+10
    def picture(path,label,height=225,crop=None):
        nonlocal y
        text(label,10)
        im=Image.open(path).convert('RGB')
        if crop:im=im.crop(crop)
        scale=min(424/im.width,height/im.height);w,h=im.width*scale,im.height*scale
        data=BytesIO();im.save(data,format='JPEG',quality=92,subsampling=0);data.seek(0)
        assert y-h>34,(page_number,y,h)
        c.drawImage(ImageReader(data),(480-w)/2,y-h,w,h);y-=h+14
    def table(rows,widths):
        nonlocal y
        t=Table(rows,colWidths=widths)
        t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Hei'),('FONTSIZE',(0,0),(-1,-1),10),
             ('LEADING',(0,0),(-1,-1),15),('BACKGROUND',(0,0),(-1,0),HexColor('#e4eef3')),
             ('TEXTCOLOR',(0,0),(-1,-1),HexColor('#263e4e')),('BOTTOMPADDING',(0,0),(-1,-1),10),
             ('TOPPADDING',(0,0),(-1,-1),8),('LINEBELOW',(0,0),(-1,-1),.4,HexColor('#c6d5df'))]))
        _,h=t.wrap(424,700);assert y-h>34;t.drawOn(c,28,y-h);y-=h+16
    pct=lambda x:f'{x*100:.2f}%'
    signed=lambda x:f'{x*100:+.3f}%'

    page('SSPM 视角与单帧质量','本阶段画质与性能验收 | 三轮交错GPU与独立窗口实测')
    text('保留已发布的 C2 对照，新增独立候选。逐帧重追踪真实光子，不使用 VR、NRD、图像降噪或光照历史。')
    text('本次重点：修复侧视、仰视、旋转中的接收缺失；统一运动与静止采样；研究反弹预算并比较 Global 平滑密度核。')
    picture(out/'g0-combined.png','新版主视角：260 万光子、10 跳、单帧；不是累计图。',300,(430,0,1490,1080))
    text(f"主视角完整GPU P50：C2 {s['performance']['gpu']['c2']['p50']:.3f} ms，新核候选 {s['performance']['gpu']['g0']['p50']:.3f} ms。窗口实测与极端视角见最后一页。")
    text('新候选启动：Start-HRender-ViewStability.bat；默认包含Global新核，可在UI关闭作对照。旧入口保留。',10)

    names={'side':'盒外侧视','up':'盒内仰视','rotate':'盒外旋转'}
    for pose,name in names.items():
        page(name,'同一截图相机姿态 | 相同分辨率、曝光和光子数')
        picture(out/f'baseline-{pose}-c2/desktop-preview.png','此前 C2',220)
        picture(out/f'v1-final-{pose}-candidate/desktop-preview.png','本阶段候选（Global 核状态以原始数据为准）',220)
        a,b=s['views'][pose]['before'],s['views'][pose]['after']
        text(f"未能读取接收表示的真实终点：{a['unrepresentedTerminals']:,} -> {b['unrepresentedTerminals']:,}；容量溢出：{b['boundary']['capacityOverflow']}；平面槽冲突：{b['boundary']['planeSlotCollisions']}。",10)
        if pose=='side':text('外墙背面属于另一个可见性问题。本候选显式开启盒体剖视，只跳过相机看到的外层静态平面背面，光子遮挡保持完整。',10)
        elif pose=='up':text(f"原有 {a['outsideProjection']:,} 个真实终点在屏外。现在使用本帧稀疏表面图接收真实光子；有接收表示的零RGB像素仍单独记录，不以补色掩盖。",10)
        else:text('屏内继续沿用 C2 接收图；只有原投影之外的真实终点使用世界空间补充。没有按黑色像素补亮。',10)

    page('停止后的闪烁','采样生命周期修复 | 每帧光子生成仍开启')
    table([['策略','停止后归一化亮度波动'],['原规则',pct(s['sequenceTemporalRms']['0'])],
           ['连续序列',pct(s['sequenceTemporalRms']['1'])],['稳定光源样本',pct(s['sequenceTemporalRms']['2'])]],[210,214])
    text('旧代码在相机移动时反复把样本序号清零，停下后才推进随机序列。新候选在运动和静止时都使用同一组光源/世界样本编号，每帧重新追踪和沉积。')
    text('统计范围：停止后的16帧、墙面固定512个线性HDR采样点。零波动不代表整幅画面无空间误差；固定噪声图案也不等于更准确。')
    r=s['responseContracts']
    text(f"当帧响应检查：灯光减半误差 {r['lightResponse']['relativeL2ToHalfIntensity']:.2e}；水面变形的冷热启动误差 {r['waterWarmColdRelativeL2']:.2e}；背光薄片最大漏光 {r['backlitMaxAbs']:.1f}。")
    text('全反射测试仍保留应有的黑色中心；玻璃、染色透射和粗糙透射输出均为有限非负值。没有关闭真实全反射来消除黑块。')
    text(f"主视角旧核数值回归：相对L2误差 {s['mainParity']['relativeL2']:.2e}，新增全黑像素 {s['mainParity']['newZeroRgb']}。")

    page('Global 方块纹理','光子密度核比较 | 不处理最终RGB图像')
    picture(out/'q10-global-wall.png','旧方形等权核：同一个独立种子的墙面局部',170)
    picture(out/'g0-global-wall.png','平滑权重核：相同光子数、路径上限与有效二阶宽度',170)
    k=s['kernel']['global']
    text(f"八种子墙面方差下降 {pct(k['wallVarianceReduction'])}；二阶差分下降 {pct(k['wallSecondDifferenceReduction'])}；墙面单帧nRMSE变化 {signed(k['wallRmse']['relativeRmseChange'])}。",11)
    text(f"房间平均亮度变化 {signed(k['roomMeanChange'])}。仅平滑间接Global的密度核，直接项和焦散的原核保留。该项仍是独立开关，成本见最后一页。",10)
    text('平滑只减轻此类块状变化，不能据此宣称所有纹理、投影放大或接收块接缝都已解决。二阶差分同时反映细节，必须与参考误差一起看。',10)

    page('你标记的仰视局部','单独显示Global | 两组均使用相同的视角修复')
    picture(out/'up-kernel-old-crop.png','旧Global等权核：seed1337，原始像素局部',190)
    picture(out/'up-kernel-smooth-crop.png','Global平滑权重核：相同种子、光子数和最大跳数',190)
    u=s['upwardKernel']
    text(f"八种子局部归一化方差下降 {pct(u['varianceReduction'])}；二阶差分下降 {pct(u['secondDifferenceReduction'])}；均值变化 {signed(u['meanChange'])}。")
    text('固定原生像素区域为x=1390..1659、y=640..899，对应你标记的纹理区域。两组都已修复屏外接收，因此这里主要比较核本身；没有把补回黑区的收益算进来。',10)

    page('反弹预算的取舍','同为260万光子 | 先检查能量，再考虑增加数量')
    rows=[['最大跳数','合成亮度变化','Global亮度变化','合成单帧nRMSE']]
    for bounce in ['10','8','6']:
        b=s['budgetAtSamePhotonCount'][bounce]['components']
        rows.append([bounce,signed(b['combined']['roomMeanChangeVs10']),signed(b['global']['roomMeanChangeVs10']),pct(b['combined']['roomSingleFrameRmse'])])
    table(rows,[65,118,126,115])
    b0=s['performance']['b0']
    text(f"同光子数的GPU P50（三轮交错）：6跳 {b0['6']['p50']:.3f} ms，8跳 {b0['8']['p50']:.3f} ms，10跳 {b0['10']['p50']:.3f} ms。",10)
    picture(out/'q10-combined-wall.png','10跳：seed1337单帧墙面',100)
    picture(out/'q6-combined-wall.png','6跳：同一个种子；曝光保持一致',100)
    text('6/8跳的Global亮度损失超过门槛，当前保留10跳。增加光子数能降低采样方差，不能补回被截断的路径能量。',10)
    text('参考为四个独立1600万光子/20跳的CPU评价均值，属于同一SSPM估计器，非离线PT真值。实时图像均为独立单帧。',10)

    page('实际性能与边界','游戏退出后重新测量 | 受干扰初筛已排除')
    perf=s['performance'];rows=[['主视角','GPU P50/P95 ms','窗口实测FPS']]
    for name,label in [('c2','C2对照'),('v1','视角修复'),('g0','增加Global新核')]:
        g,w=perf['gpu'][name],perf['window'][name]
        rows.append([label,f"{g['p50']:.3f} / {g['p95']:.3f}",f"{w['meanFps']:.2f}"])
    table(rows,[130,164,130])
    text(f"三轮交错，GPU每轮192帧排除前48；窗口各960帧，关闭GPU计时和录制。新核相对仅视角修复的GPU P50增量 {perf['g0ExtraGpuP50Ms']:+.3f} ms。",10)
    rows=[['候选持续平移','GPU P50 ms','窗口FPS / P95 ms']]
    for pose,label in names.items():
        v=perf['views'][pose]
        rows.append([label,f"{v['gpu']['p50']:.3f}",f"{v['window']['meanFps']:.2f} / {v['window']['p95']:.3f}"])
    table(rows,[130,112,182])
    text('GPU时间不能直接当作实际FPS；上表FPS来自独立窗口运行。极端视角C2对照仍有缺失黑块，其速度只作为修复开销参照。',10)
    text('单轮存在频率/调度波动，主视角窗口各测一次。小幅FPS差异不能当作确定的提速；新核成本要结合各轮与密度阶段数据判断。',10)
    text(f"预定性能目标：{'全部通过' if perf['targetsMet'] else '未全部通过'}。各姿态相对C2的增量、资源载荷和单轮波动均保留在原始数据中。",10)
    text('覆盖仍受块容量和局部平面假设限制，剖视规则只适用于大型静态边界平面。Global块状纹理尚未完全消失；稳定样本也保留空间噪声。旧项目和对照入口均保留。',10)
    c.save();print(pdf)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--pdf',type=Path,required=True)
    a=p.parse_args();main(a.output.resolve(),a.pdf.resolve())
