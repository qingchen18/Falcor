"""核对PDF结构并逐页用Poppler渲染，最终只留小联系表。"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image, ImageDraw
from pypdf import PdfReader


def main(pdf, temporary, archive):
    reader = PdfReader(str(pdf))
    headings = ['绿色斑块与近景颗粒', '分开看，才能改对', '增加采样能改善多少',
                '源码证据与待验证假设', '下一阶段实施顺序', '如何判断做得更好']
    text = [p.extract_text() or '' for p in reader.pages]
    assert len(text) == len(headings), {'actualPages': len(text), 'pageStarts': [t[:50] for t in text]}
    assert all(h in t for h, t in zip(headings, text))
    assert all(len(t) > 250 for t in text)
    links = []
    for page in reader.pages:
        for ref in page.get('/Annots', []):
            annotation = ref.get_object()
            action = annotation.get('/A', {})
            if action.get('/URI'):
                links.append(str(action['/URI']))
    assert len(links) == 3, links
    temporary.mkdir(exist_ok=True, parents=True)
    poppler = Path('C:/Users/qingc/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe')
    sheet = Image.new('RGB', (1104, 1304), '#DCE7EE')
    draw = ImageDraw.Draw(sheet)
    for index in range(1, len(text)+1):
        result = subprocess.run([str(poppler), '-f', str(index), '-l', str(index), '-r', '144',
                                 '-singlefile', '-png', str(pdf)], capture_output=True, check=True)
        image = Image.open(BytesIO(result.stdout)).convert('RGB')
        assert image.size == (1104, 1920), image.size
        image.save(temporary/f'page-{index}.png')
        preview = image.resize((368, 640), Image.Resampling.LANCZOS)
        x, y = ((index-1)%3)*368, ((index-1)//3)*652
        sheet.paste(preview, (x, y+12))
        draw.text((x+5, y), str(index), fill='#16394B')
    sheet.save(archive/'pdf-contact.jpg', quality=94)
    result = {'pages': len(text), 'pageTextLengths': [len(t) for t in text],
              'externalLinks': links, 'renderDpi': 144, 'visualInspection': 'pending'}
    (archive/'pdf-qa.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


def accept_visual(pdf, temporary, archive):
    root = Path(__file__).resolve().parents[2]
    assert temporary == (root/'tmp/pdfs/residual-review-20261101').resolve()
    assert archive.is_relative_to(Path('E:/HRenderResults').resolve())
    assert not (archive/'finalization.json').exists()
    assert not (archive/'rolling').exists()
    qa = json.loads((archive/'pdf-qa.json').read_text(encoding='utf-8'))
    assert qa['pages'] == 6 and qa['visualInspection'] == 'pending'
    pages = [temporary/f'page-{index}.png' for index in range(1, 7)]
    assert set(temporary.iterdir()) == set(pages)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    qa.update({'visualInspection': 'passed; all six pages checked in contact sheet; detailed pages 2, 4, 5, 6 readable, no clipping or missing glyphs',
               'pdfPath': str(pdf), 'pdfSha256': digest(pdf), 'pdfBytes': pdf.stat().st_size})
    (archive/'pdf-qa.json').write_text(json.dumps(qa, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    removed = [{'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest(path)} for path in pages]
    # 精确校验这一轮目录与6个页图后，只删除已查看的页图；保留最终PDF和联系表。
    for path in pages:
        path.unlink()
    temporary.rmdir()
    scripts = ['tests/hrender/review_residual_noise.py', 'tools/quality/summarize_residual_noise_review.py',
               'tools/quality/build_residual_noise_review_pdf.py', 'tools/quality/verify_residual_noise_pdf.py']
    folder = archive/'reproduction-scripts'
    folder.mkdir()
    for script in scripts:
        shutil.copy2(root/script, folder/Path(script).name)
    result = {'rendererChanged': False, 'visualQaPassed': True, 'removedTemporaryPages': removed,
              'retainedPdf': qa, 'scriptSources': scripts,
              'scope': 'Research only. No production shader, executable, launcher, or default changes.'}
    (archive/'finalization.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    manifest = {'files': {path.relative_to(archive).as_posix(): {'bytes': path.stat().st_size, 'sha256': digest(path)}
                for path in archive.rglob('*') if path.is_file() and path.name != 'manifest.json'}, 'pdf': qa}
    (archive/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    size = sum(path.stat().st_size for path in archive.rglob('*') if path.is_file())
    assert size < 100*2**20, size
    print(json.dumps({'archiveMiB': size/2**20, 'pdfMiB': pdf.stat().st_size/2**20,
                      'removedPageMiB': sum(row['bytes'] for row in removed)/2**20}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf', type=Path, required=True)
    parser.add_argument('--temporary', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--accept-visual', action='store_true')
    args = parser.parse_args()
    method = accept_visual if args.accept_visual else main
    method(args.pdf.resolve(), args.temporary.resolve(), args.archive.resolve())
