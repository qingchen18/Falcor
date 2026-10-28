"""Scientific comparison panel: fixed ROI and identical Reinhard/sRGB mapping."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy', type=Path, required=True)
    parser.add_argument('--sspm', type=Path, required=True)
    parser.add_argument('--sspm-raw', type=Path, required=True)
    parser.add_argument('--rtpm', type=Path, required=True)
    parser.add_argument('--legacy-rtpm', type=Path)
    parser.add_argument('--rtpm-raw', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # Frozen before new captures: the legacy water-box terminal-surface bounding box.
    box = (486, 504, 836, 854)
    font_path = Path('C:/Windows/Fonts/arial.ttf')
    font = ImageFont.truetype(str(font_path), 18) if font_path.exists() else ImageFont.load_default()
    small = ImageFont.truetype(str(font_path), 14) if font_path.exists() else font
    if bool(args.legacy_rtpm) != bool(args.rtpm_raw):
        parser.error('--legacy-rtpm and --rtpm-raw must be supplied together')
    extended = args.legacy_rtpm is not None
    panel = Image.new('RGB', (752, 1232 if extended else 846), '#f1f3f5')
    draw = ImageDraw.Draw(panel)
    draw.text((16, 10), 'HRender desktop migration | 3M photons | frame 32', fill='#17202a', font=font)
    draw.text((16, 38), 'Fixed legacy ROI (350x350); identical Reinhard + sRGB; no exposure adjustment', fill='#404b58', font=small)
    entries = [(args.legacy, 'Falcor 5.2 / SSPM + NRD'), (args.sspm, 'Falcor 9.0 / SSPM + NRD'),
               (args.sspm_raw, 'Falcor 9.0 / SSPM, NRD off'), (args.rtpm, 'Falcor 9.0 / RTPM + NRD')]
    if extended:
        entries = [(args.legacy, 'Falcor 5.2 / SSPM + NRD'), (args.sspm, 'Falcor 9.0 / SSPM + NRD'),
                   (args.sspm_raw, 'Falcor 9.0 / SSPM, NRD off'), (args.rtpm_raw, 'Falcor 9.0 / RTPM, NRD off'),
                   (args.legacy_rtpm, 'Falcor 5.2 / RTPM + NRD'), (args.rtpm, 'Falcor 9.0 / RTPM + NRD')]
    for index, (path, title) in enumerate(entries):
        source = Image.open(path).convert('RGB')
        assert source.size == (1322, 1362), (path, source.size)
        x = 16 + index % 2 * 376
        y = 70 + index // 2 * 386
        draw.text((x, y), title, fill='#17202a', font=font)
        panel.paste(source.crop(box), (x, y + 26))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    panel.save(args.output)


if __name__ == '__main__':
    main()
