"""阶段 G 的最终证据包；不改写历史 F 交付件。"""
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT=Path(__file__).resolve().parents[2]
BASE=Path('E:/HRenderResults/SSPM-Receiver-Culling-G-20261106')
OUT=ROOT/'docs/delivery/sspm-beam-performance-g'
RUNTIME=ROOT/'build/windows-vs2022/bin/Release'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def collect():
    OUT.mkdir(parents=True,exist_ok=True)
    windows=read(BASE/'final-windows/windows.json')
    parity=read(BASE/'depth-parity/parity.json')
    gpu=[read(BASE/f'final-performance/{i}/profile.json') for i in range(2)]
    motion={name:read(BASE/f'final-motion/{name}-motion.json') for name in ['capacity-control','G']}
    contracts=read(BASE/'final-contracts/contracts.json')
    fallback=read(BASE/'final-fallback-verified/fallback.json')
    launcher=read(BASE/'latest-launcher.json')
    assert launcher['success'] and launcher['gameS2']['worldFootprint']==2
    assert launcher['photonCount']==2600000 and launcher['photonMaxBounces']==24
    assert (launcher['width'],launcher['height'])==(1920,1080)
    assert not launcher['denoise'] and not launcher['referenceFilmMean']['enabled']
    assert not launcher['photonNoiseReduction']['radianceHistory']
    assert not launcher['photonNoiseReduction']['imageDenoising'] and not launcher['vrEnabled']
    assert launcher['surfaceBoundary']['beamRecordsOverflow']==0
    assert contracts['lifecycleCompleted'] and max(fallback['relativeL2PerFrame'])<2e-5
    assert len(parity)==6 and all(v['newZeroPixels']==0 and v['relativeL2']<.0012 for v in parity.values())
    for pose in ['front','nearbox']:
        expected_camera=read(BASE/f'depth-parity/G-{pose}/result.json')['camera']
        for mode in ['F','capacity-control','G']:
            r=read(BASE/f'final-windows/{mode}-{pose}/result.json')
            assert not r['performance']['gpuProfiling']
            assert r['frames']==320 and r['photonCount']==2600000 and r['photonMaxBounces']==24
            for key in ['position','target','focalLength','aspectRatio']:
                assert r['camera'][key]==expected_camera[key],(mode,pose,key)
    source={}
    for p in (ROOT/'Source/HRender/Shaders').rglob('*'):
        if not p.is_file():continue
        deployed=RUNTIME/'shaders/HRender/Shaders'/p.relative_to(ROOT/'Source/HRender/Shaders')
        assert sha(p)==sha(deployed),p
        source[p.relative_to(ROOT).as_posix()]=sha(p)
    for p in [ROOT/'Source/HRender/Passes/SSPM.cpp',ROOT/'Source/HRender/Passes/SSPM.h',
              ROOT/'Source/HRender/App/HRenderApp.cpp',ROOT/'tools/run-sspm-game.ps1',ROOT/'启动HRender-最新版.bat']:
        source[p.relative_to(ROOT).as_posix()]=sha(p)
    assets={
        'G-front.jpg':BASE/'final-windows/G-front.jpg',
        'F-front.jpg':BASE/'final-windows/F-front.jpg',
        'F-nearbox.jpg':BASE/'final-windows/F-nearbox.jpg',
        'G-nearbox.jpg':BASE/'final-windows/G-nearbox.jpg',
        'G-floor.jpg':BASE/'depth-parity/G-floor.jpg',
    }
    for name,p in assets.items():
        with PILImage.open(p) as img:assert img.size==(1920,1080)
        shutil.copy2(p,OUT/name)
    result={
        'stage':'G full-capacity caustics and current-frame drawing optimization',
        'adapter':launcher['adapter'],
        'configuration':{'resolution':[1920,1080],'emittedPaths':2600000,'maxSegments':24,
                         'NRD':False,'imageDenoising':False,'lightingHistory':False,'filmAccumulation':False,'VR':False},
        'windows':windows,'gpuRuns':gpu,'qualityParityAgainstCapacityControl':parity,
        'repeatabilityBefore':read(BASE/'repeatability/repeatability.json'),
        'repeatabilityFullCapacity':read(BASE/'capacity-repeat/repeatability.json'),
        'motion':{label:{route:{'regions':value['regions'],'scope':value['scope'],'frames':value['frames']}
                        for route,value in routes.items()} for label,routes in motion.items()},
        'contracts':contracts,'dynamicScene':read(BASE/'final-contracts/dynamic-scene.json'),
        'coloredFallback':fallback,'launcher':{'worldFootprint':launcher['gameS2']['worldFootprint'],
            'beamRecords':launcher['surfaceBoundary']['beamRecordsDrawn'],
            'overflow':launcher['surfaceBoundary']['beamRecordsOverflow']},
        'GResources':launcher['surfaceBoundary']['exactMonochromeFlux'],
        'beamRecordBytes':launcher['surfaceBoundary']['beamStorageBytes'],
        'timingScope':'Window: unprofiled application intervals, 320 frames, first 64 excluded. GPU: two opposing orders, 80 frames, first 16 excluded. Nested beam times are already included in densityMs.',
        'limits':['Historical F overflows at the front view, so its FPS does not represent the same reconstruction.',
                  'This is not a 60 FPS acceptance or a new ground-truth quality alignment.',
                  'Existing diffuse color blotches, optical-kernel bias and refracted-camera motion remain open.',
                  'Motion registration covers matching visible first-diffuse world points, not arbitrary refraction.'],
        'gitHead':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'workingTreeChangesIncluded':True,'runtimeExecutableSHA256':sha(RUNTIME/'HRenderNew.exe'),
        'sourceAndDeployedShaderSHA256':source,
    }
    (OUT/'measurements.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def document(data):
    pdfmetrics.registerFont(TTFont('YaHei','C:/Windows/Fonts/msyh.ttc'))
    pdfmetrics.registerFont(TTFont('YaHeiBold','C:/Windows/Fonts/msyhbd.ttc'))
    pdfmetrics.registerFontFamily('YaHei',normal='YaHei',bold='YaHeiBold')
    ink=colors.HexColor('#173d43'); teal=colors.HexColor('#147e7a'); gray=colors.HexColor('#52636a')
    styles={
        'title':ParagraphStyle('title',fontName='YaHeiBold',fontSize=23,leading=32,textColor=ink,spaceAfter=12),
        'h':ParagraphStyle('h',fontName='YaHeiBold',fontSize=14,leading=21,textColor=teal,spaceBefore=10,spaceAfter=7),
        'body':ParagraphStyle('body',fontName='YaHei',fontSize=10.3,leading=17,textColor=ink,spaceAfter=8,wordWrap='CJK'),
        'small':ParagraphStyle('small',fontName='YaHei',fontSize=8.8,leading=14,textColor=gray,spaceAfter=7,wordWrap='CJK'),
        'cell':ParagraphStyle('cell',fontName='YaHei',fontSize=9,leading=14,textColor=ink,wordWrap='CJK',alignment=TA_LEFT),
    }
    story=[]
    def p(text,style='body'):story.append(Paragraph(text,styles[style]))
    def photo(name,width=523):
        story.append(Image(str(OUT/name),width=width,height=width*1080/1920));story.append(Spacer(1,7))
    def table(rows,widths):
        t=Table([[Paragraph(str(x),styles['cell']) for x in row] for row in rows],colWidths=widths,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dfeeed')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f4f7f7')]),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),8),
            ('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
        story.append(t);story.append(Spacer(1,9))
    w=data['windows']
    p('SSPM G · 本阶段验收','title')
    p('足量光束记录与绘制优化。1920 × 1080；每帧 260 万条新光路；24 段路径上限。NRD、图像降噪和光照历史关闭。')
    p('实际窗口帧率','h')
    rows=[['版本','正面 FPS / P95 ms','近景 FPS / P95 ms']]
    for label,title in [('F','原 F（含容量溢出）'),('capacity-control','足量容量对照'),('G','新版 G')]:
        rows.append([title,*[f"{w[f'{label}-{pose}']['fpsFromMedian']:.2f} / {w[f'{label}-{pose}']['p95Ms']:.2f}" for pose in ['front','nearbox']]])
    table(rows,[193,165,165])
    p('同一 RTX 4070 Laptop GPU；各运行 320 帧，剔除前 64 帧。FPS 来自未开启 GPU 分段计时的实际帧间隔中位数。','small')
    photo('G-front.jpg',500)
    p('原 F 正面申请 2,072,560 条光束，只有 1,048,576 条进入光束核，其余退回点核。G 消除溢出；代价必须计入。正面不能用旧 F 的帧率宣称同画质加速。','small')
    story.append(PageBreak())
    p('正面画面 · 容量修正的取舍','title')
    p('同一机位和参数。原 F 的部分光束进入点核；G 完整使用世界表面光束核。正面 G 比原 F 慢，但比足量容量对照快。','small')
    p('F · 原容量与点核回退','h');photo('F-front.jpg',500)
    p('G · 无光束记录溢出','h');photo('G-front.jpg',500)
    p('这一组说明为什么不能只比较 FPS。G 修正了容量触发的重建混用，尚不代表整个光照算法已与 ground truth 对齐。','small')
    story.append(PageBreak())
    p('近景画面 · 保留 F 对照','title')
    p('同一机位、曝光、材质、光子预算。此机位原 F 本就没有容量溢出，因此可以直接比较优化前后。','small')
    p('F · 上一版世界表面焦散','h');photo('F-nearbox.jpg',500)
    p('G · 足量容量与绘制优化','h');photo('G-nearbox.jpg',500)
    p('本轮保持原来的光学核与表面估计。绿色色块、模糊光斑及材质观感并未因此全部解决，不把相同画面误报为新的画质提升。','small')
    story.append(PageBreak())
    p('正确性与场景变化验证','title')
    p('用“足量容量、关闭 G 加速”的对照隔离性能改动。以下为线性 RGB 的相对 L2 差异，并非相对 ground truth 的误差。')
    names={'front':'正面','nearbox':'盒子近景','outside':'盒外侧面','water-up':'盒内仰视','floor':'地面','close-wall':'贴墙近景'}
    table([['视角','相对 L2','平均 RGB 变化','新黑洞像素']]+
          [[names[k],f"{v['relativeL2']*100:.6f}%",f"{v['relativeMeanChange']*100:.6f}%",v['newZeroPixels']] for k,v in data['qualityParityAgainstCapacityControl'].items()],
          [100,110,203,110])
    p('对照自身在固定种子重复启动时也有约 0.039% 的 L2 波动。六视角通过 0.12% 的回归上界、0.01% 的均值上界与零新增黑洞检查；不宣称位级一致。','small')
    p('已验证：彩色光源自动使用完整 RGB；关灯后当帧清零；灯光翻倍与水面形变及时生效；317 × 191 尺寸切换完成。')
    photo('G-floor.jpg',500)
    p('地面截图保留原曝光。局部高亮和原有偏差依然可见，这张图不作为“与离线参考完全对齐”的证据。','small')
    story.append(PageBreak())
    p('性能收益与实现范围','title')
    p('GPU 分段耗时 · 毫秒','h')
    rows=[['视角 / 版本','焦散所在密度阶段','SSPM 阶段合计']]
    for pose in ['front','nearbox']:
        for label,title in [('capacity-control','足量容量对照'),('G','G')]:
            values=[r[f'{label}-{pose}'] for r in data['gpuRuns']]
            rows.append([names[pose]+' / '+title,f"{statistics.mean(v['densityMs'] for v in values):.2f}",
                         f"{statistics.mean(v['sumMs'] for v in values):.2f}"])
    table(rows,[253,145,125])
    p('两轮顺序互换，每项 80 帧、剔除前 16 帧；表中为两轮中位数的平均值。GPU 同步计时与第 1 页实际窗口 FPS 范围不同，不混合相加。','small')
    p('改动范围','h')
    p('按真实主批预算分配记录，避免随机退回旧核；提前排除无可见主接收面的光束；波次合并预约；每束复用投影并只绘制非零权重的阶段；保守深度提前拒绝遮挡片元。精确无彩色通量使用 FP32 单通道累加，任一有色光束出现即回退完整 RGB。')
    p('取舍','h')
    p('这轮先修正容量，并对同等完整的重建工作减小开销。原 F 的低容量路径仍可通过历史入口 14 启动。G 的所有优化已在最新版入口默认打开，不需要逐项寻找开关。')
    story.append(PageBreak())
    p('镜头运动与剩余问题','title')
    motion_rows=[['路线 / 区域','对照亮度 RMS','G 亮度 RMS']]
    for route,short in [('inside-turn','转头'),('inside-translate','平移')]:
        control=data['motion']['capacity-control'][route]['regions']
        current=data['motion']['G'][route]['regions']
        for region in control:
            motion_rows.append([short+' / '+region,f"{control[region]['motionRmsY']:.6f}",f"{current[region]['motionRmsY']:.6f}"])
    table(motion_rows,[253,135,135])
    p('仅匹配同一可见首个漫反射世界点；折射后的路径不参与这个配准。远近移动另保留起止截图，不对无共同可见点的路径给出虚假的整体 RMS。','small')
    p('尚未达到 60 FPS。下一阶段应集中处理焦散的大量重复片元和接收面上的冗余光束，建立保持能量与核宽的聚合方法；继续检查近景色块、模糊及折射视角闪烁。不能再把仅改变实现开销的工作当作这些画质问题已解决。')
    extra=data['GResources']['extraBytes']/2**20
    record_extra=(data['beamRecordBytes']-67108896)/2**20
    p(f'资源代价：G 专用缓冲与纹理约 {extra:.1f} MiB；足量光束记录另比原 F 多约 {record_extra:.1f} MiB。数据包保留阶段最终截图和测量，不保留视频帧。测量对应工作区版本，发布记录以 Git 提交为准。','small')
    def footer(canvas,doc):
        canvas.setFillColor(gray);canvas.setFont('YaHei',8)
        canvas.drawString(36,22,'HRenderNew  /  SSPM G  /  2026-11-06')
        canvas.drawRightString(A4[0]-36,22,str(doc.page))
    path=OUT/'SSPM-Beam-Performance-G.pdf'
    SimpleDocTemplate(str(path),pagesize=A4,rightMargin=36,leftMargin=36,topMargin=32,bottomMargin=37,
                      title='SSPM G 阶段验收',author='HRenderNew').build(story,onFirstPage=footer,onLaterPages=footer)
    print(path)


if __name__=='__main__':
    document(collect())
