"""限制最终视频体积；保留相机/帧时间记录、代表预览与无损画质数据。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
from run_surface_flux_c1 import save,sha,storage
sys.path.insert(0,'E:/BuildTmp/sspm-video-tools')
import imageio_ffmpeg


def main(out):
    records=[];ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    for pose in ['side','up','rotate']:
        folder=out/('video-'+pose);video=folder/'dolly-8s.mp4'
        if not video.is_file():continue
        assert video.resolve().is_relative_to(out)
        validation=json.loads((folder/'validation.json').read_text(encoding='utf-8'))
        assert validation['passed'] and sha(video)==validation['videoSha256']
        if video.stat().st_size>18*2**20:
            temporary=folder/'compressed.mp4';assert not temporary.exists()
            command=[ffmpeg,'-hide_banner','-loglevel','error','-i',str(video),'-an',
                     '-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','20','-b:v','0',
                     '-maxrate','12M','-bufsize','24M','-bf','0','-pix_fmt','yuv420p',
                     '-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
                     '-movflags','+faststart',str(temporary)]
            subprocess.run(command,check=True)
            count,seconds=imageio_ffmpeg.count_frames_and_secs(str(temporary))
            check=subprocess.run([ffmpeg,'-v','error','-i',str(temporary),'-f','null','-'],capture_output=True)
            assert count==240 and abs(seconds-8)<.05 and check.returncode==0 and not check.stderr
            records.append({'path':video.relative_to(out).as_posix(),'bytes':video.stat().st_size,'sha256':sha(video)})
            validation['initialVideoSha256']=validation['videoSha256']
            validation['boundedReencoding']={'command':command,'sameFramesAndDuration':True,
                'note':'Lossy display video only; all quality metrics use independent linear HDR captures, not video.'}
            temporary.replace(video)
            validation['videoSha256']=sha(video)
            save(folder/'validation.json',validation)
        for path in folder.glob('frame-*.png'):
            assert path.resolve().parent==folder.resolve()
            with Image.open(path) as im:
                size=im.size;im.convert('RGB').save(path.with_suffix('.jpg'),quality=90,subsampling=0)
            with Image.open(path.with_suffix('.jpg')) as im:assert im.size==size
            records.append({'path':path.relative_to(out).as_posix(),'bytes':path.stat().st_size,'sha256':sha(path)})
            path.unlink()
    for label in ['old','smooth']:
        path=out/f'up-kernel-{label}.png'
        if path.exists():
            assert (out/f'up-kernel-{label}-crop.png').is_file() and (out/f'up-kernel-{label}-roi.npz').is_file()
            records.append({'path':path.name,'bytes':path.stat().st_size,'sha256':sha(path)})
            path.unlink()
    with (out/'retention-events.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps({'action':'Bound video bitrate, JPEG keyframes, retain lossless final pose/HDR and exact eight-seed ROI values','files':records})+'\n')
    print('Archive MiB:',storage(out)/2**20)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output.resolve())
