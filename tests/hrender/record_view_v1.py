"""三类姿态的8秒最终视频；真实时间戳，视频帧不落盘。"""
import argparse
from pathlib import Path
import subprocess
import sys
import json
from PIL import Image,ImageDraw,ImageFont

from run_surface_flux_c1 import ROOT,save,sha,storage


def main(out):
    flags=['--game-split-estimate','--game-surface-flux','--game-surface-boundary','3',
           '--game-cutaway-camera','--game-photon-sequence','2','--game-smooth-global',
           '--game-statistics-mode','0','--photon-max-bounces','10']
    for pose in ['side','up','rotate']:
        validation=out/('video-'+pose)/'validation.json'
        if validation.is_file():
            data=json.loads(validation.read_text(encoding='utf-8'))
            assert data['passed'] and sha(validation.parent/'dolly-8s.mp4')==data['videoSha256']
            continue
        variant=out/f'video-{pose}-variant.json'
        save(variant,{'scene':str(out/'fixtures'/(pose+'.pyscene')),'photons':2600000,
             'args':[*flags,'--dolly-motion-mode','2' if pose=='rotate' else '1']})
        cmd=[sys.executable,str(ROOT/'tests/hrender/record_stage_dolly.py'),
             '--output',str(out/('video-'+pose)),'--preset','balanced','--encoder','nvenc','--variant',str(variant)]
        subprocess.run(cmd,cwd=ROOT,check=True)
        storage(out)
    sheet=Image.new('RGB',(1920,1212),'#edf3f7');draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/simhei.ttf',24)
    for row,(pose,title) in enumerate([('side','盒外侧视'),('up','盒内仰视'),('rotate','盒外旋转')]):
        for column,(stamp,label) in enumerate([('0.5s','静止'),('4s','移动后停止'),('7.5s','再次移动')]):
            folder=out/('video-'+pose);path=folder/f'frame-{stamp}.jpg'
            if not path.exists():path=folder/f'frame-{stamp}.png'
            with Image.open(path) as frame:frame=frame.convert('RGB').resize((640,360),Image.Resampling.LANCZOS)
            x,y=column*640,row*404
            draw.text((x+12,y+9),title+' / '+label,font=font,fill='#16394b');sheet.paste(frame,(x,y+44))
    sheet.save(out/'video-contact.jpg',quality=90,subsampling=0)
    storage(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output.resolve())
