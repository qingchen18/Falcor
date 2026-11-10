"""Record the O256 and paper prototype at the same near-field camera pose."""

import argparse
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

from capture_sspm_paper import ESTIMATOR
from record_stage_dolly import ffmpeg_executable, verify_video
from run_fps_gate_m import options_for
from run_fixed_budget_density import PHOTON_COUNT, ROOT, case_scene, read_json, save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT/'output') or out.exists():
        parser.error('--output must be a new project output folder')
    out.mkdir()
    scene, focal = case_scene('cornell', out)
    control, _, _ = options_for('planar-global-grid256', 'nearbox')
    control += ['--game-split-estimate', '--game-surface-flux', '--game-statistics-mode', '0']
    variants = {'O256': ('sspm-game', control),
                'Prototype-A': ('sspm-realtime', ['--realtime-density-gpu', '2', '--camera-focal-length', focal, *ESTIMATOR])}
    streams = []
    metadata = {}
    for name, (renderer, settings) in variants.items():
        variant = out/f'{name}.json'
        save_json(variant, {'renderer': renderer, 'args': settings, 'photons': PHOTON_COUNT, 'scene': str(scene)})
        print(f'Record {name}', flush=True)
        destination = out/name
        subprocess.run([sys.executable, str(Path(__file__).with_name('record_stage_dolly.py')),
                        '--output', str(destination), '--preset', 'budget', '--motion', '1', '--variant', str(variant)],
                       cwd=ROOT, check=True, timeout=180)
        metadata[name] = read_json(destination/'validation.json')
        streams.append(destination/'dolly-8s.mp4')
    output = out/'SSPM-Near-Motion-O256-vs-A.mp4'
    ffmpeg = ffmpeg_executable()
    header = out/'comparison-header.png'
    image = Image.new('RGB', (1920, 46), '#172733')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 24)
    draw.text((22, 7), 'O256  /  CURRENT LAUNCHER', font=font, fill='white')
    draw.text((982, 7), 'A  /  FIXED-BUDGET GPU PROTOTYPE', font=font, fill='white')
    image.save(header)
    comparison = ('[0:v]scale=960:540,setsar=1[a];[1:v]scale=960:540,setsar=1[b];'
                  '[a][b]hstack[pair];[2:v][pair]vstack=shortest=1[v]')
    subprocess.run([ffmpeg, '-v', 'error', '-i', str(streams[0]), '-i', str(streams[1]), '-loop', '1',
                    '-framerate', '30', '-i', str(header), '-filter_complex', comparison,
                    '-map', '[v]', '-an', '-c:v', 'libx264', '-crf', '17', '-pix_fmt', 'yuv420p',
                    '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                    '-movflags', '+faststart', str(output)], check=True, timeout=90)
    count, seconds = verify_video(ffmpeg, output)
    assert count == 240 and abs(seconds-8) < .05
    save_json(out/'comparison.json', {'left': 'O256', 'right': 'Prototype-A', 'frames': count, 'seconds': seconds,
              'renderedFrames': {name: info['realRenderedFrames'] for name, info in metadata.items()},
              'output': output.name, 'sha256': sha256(output), 'rawFrameDiskBytes': 0})
    for stream in streams:
        stream.unlink()
    header.unlink()
    print(output)


if __name__ == '__main__':
    main()
