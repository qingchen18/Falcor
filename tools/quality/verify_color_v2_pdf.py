"""Poppler逐页渲染和PDF结构核对；检查后只保留最终联系表。"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess

from PIL import Image,ImageDraw
from pypdf import PdfReader


def main(pdf,out,archive):
    out.mkdir(parents=True,exist_ok=True)
    reader=PdfReader(str(pdf));assert len(reader.pages)==9
    texts=[p.extract_text() or '' for p in reader.pages]
    assert all(len(t)>80 for t in texts)
    images=sum(len(p.images) for p in reader.pages);assert images>=14,images
    poppler=Path('C:/Users/qingc/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe')
    assert poppler.is_file()
    sheet=Image.new('RGB',(1080,1836),'#dce7ee');draw=ImageDraw.Draw(sheet)
    for i in range(1,10):
        result=subprocess.run([str(poppler),'-f',str(i),'-l',str(i),'-r','90','-singlefile','-png',str(pdf)],capture_output=True,check=True)
        im=Image.open(BytesIO(result.stdout)).convert('RGB')
        assert im.width>=590 and im.height>=990
        im.save(out/f'page-{i}.png')
        preview=im.resize((360,600),Image.Resampling.LANCZOS)
        x=((i-1)%3)*360;y=((i-1)//3)*612
        sheet.paste(preview,(x,y+12));draw.text((x+5,y),str(i),fill='#16394b')
    sheet.save(archive/'pdf-contact.jpg',quality=91,subsampling=0)
    summary={'pages':len(reader.pages),'embeddedImages':images,'pageTextLengths':[len(x) for x in texts],
             'pagePoints':[list(p.mediabox)[2:] for p in reader.pages],
             'renderedPages':9,'renderDpi':90,'visualInspection':'pending'}
    (archive/'pdf-qa.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pdf',type=Path,required=True);p.add_argument('--temporary',type=Path,required=True);p.add_argument('--archive',type=Path,required=True)
    a=p.parse_args();main(a.pdf.resolve(),a.temporary.resolve(),a.archive.resolve())
