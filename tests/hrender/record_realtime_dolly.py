"""Encode actual RT review framebuffer frames at their measured wall timestamps."""
import argparse
import bisect
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0,'E:/BuildTmp/sspm-video-tools')
import imageio_ffmpeg

ROOT=Path(__file__).resolve().parents[2]
FRAME_BYTES=1920*1080*4

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variant',choices=['v6','r20-raw','r20-dynamic','rt1','strata','footprints'],required=True)
    p.add_argument('--exe',type=Path,default=ROOT/'build/windows-vs2022/bin/Release/HRenderRTRecorder.exe')
    a=p.parse_args();out=a.output.resolve();assert not out.exists();out.mkdir(parents=True)
    exe=a.exe.resolve();raw=out/'frames.bgra';report_path=out/'capture.json';video=out/'dolly-8s.mp4'
    renderer='sspm-v6' if a.variant=='v6' else ('sspm-quality' if a.variant.startswith('r20') else 'sspm-realtime')
    command=[str(exe),'--renderer',renderer,'--no-nrd','--headless','--frames','100000',
        '--width','1920','--height','1080','--scene',str(ROOT/'data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene'),
        '--camera-focal-length','66','--camera-target-y','.990944','--camera-target-z','0',
        '--photon-count','200000','--seed','1337','--quality-radius-c','.015','--quality-radius-g','.05',
        '--report',str(report_path)]
    if renderer=='sspm-realtime':command+=['--realtime-mode',str({'rt1':0,'strata':1,'footprints':2}[a.variant])]
    if renderer=='sspm-quality':
        command+=['--quality-no-accumulate','--quality-fixed-radius']
        if a.variant=='r20-raw':command+=['--quality-no-filter','--quality-no-temporal']
    if renderer=='sspm-v6':command+=['--v6-aux-cell-bins','--regenerate-every-frame']
    def write(name,data):(out/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    write('invocation.json',{'command':command,'executableSha256':sha(exe),
        'captureWrapper':'Copied app frontend only; actual candidate passes and shaders. Source is retained alongside the review evidence.'})
    with (out/'capture.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,cwd=exe.parent,env={**os.environ,'HR_RT_RAW':str(raw)},stdout=log,stderr=subprocess.STDOUT)
        try:code=process.wait(timeout=300)
        except subprocess.TimeoutExpired:
            process.kill();process.wait();raise
    assert code==0,('capture failed',code,str(out/'capture.log'))
    r=json.loads(report_path.read_text(encoding='utf-8'))
    assert r['success'] and not r['denoise'] and not r['vrEnabled']
    assert (r['width'],r['height'])==(1920,1080)
    if renderer=='sspm-realtime':
        q=r['realtimeSspm'];assert q['valid'] and not q['radianceHistoryRead'] and not q['imageDenoisingExecuted'] and q['historySamples']==0
    rows=r['dollyVideo']['frames'];times=[x['ptsSeconds'] for x in rows]
    assert times[-1]>=8 and all(b>a for a,b in zip(times,times[1:]))
    assert raw.stat().st_size==len(rows)*FRAME_BYTES
    assert max(x['offset'] for x in rows)>1.08
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    encode=[ffmpeg,'-hide_banner','-loglevel','warning','-f','rawvideo','-pixel_format','bgra',
        '-video_size','1920x1080','-framerate','30','-i','pipe:0','-an',
        '-vf','scale=out_color_matrix=bt709:out_range=tv','-c:v','libx264','-preset','slow','-crf','18',
        '-pix_fmt','yuv420p','-profile:v','high','-level:v','4.1','-color_range','tv','-colorspace','bt709',
        '-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(video)]
    selected=[]
    with (out/'encode.log').open('w',encoding='utf-8') as log,raw.open('rb') as source:
        encoder=subprocess.Popen(encode,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT)
        last=-2;frame=None
        try:
            for n in range(240):
                index=bisect.bisect_right(times,n/30)-1
                if index!=last:
                    if index<0: frame=bytes(FRAME_BYTES)
                    else:
                        source.seek(index*FRAME_BYTES);frame=source.read(FRAME_BYTES)
                    assert len(frame)==FRAME_BYTES;last=index
                encoder.stdin.write(frame);selected.append(index)
            encoder.stdin.close();assert encoder.wait(timeout=180)==0
        finally:
            if encoder.poll() is None:encoder.kill();encoder.wait()
        for seconds in [.5,2,4,6,7.9]:
            index=max(0,bisect.bisect_right(times,seconds)-1)
            source.seek(index*FRAME_BYTES)
            pixels=np.frombuffer(source.read(FRAME_BYTES),np.uint8).reshape(1080,1920,4)
            Image.fromarray(pixels[...,[2,1,0]]).save(out/f'frame-{seconds:.1f}s.png')
    verification=subprocess.run([ffmpeg,'-v','error','-i',str(video),'-f','null','-'],capture_output=True,text=True,timeout=90)
    assert verification.returncode==0 and not verification.stderr.strip()
    frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(video));assert frames==240 and abs(seconds-8)<.05
    validation={'passed':True,'variant':a.variant,'path':str(video),'sha256':sha(video),'width':1920,'height':1080,
        'durationSeconds':seconds,'encodedFrames':frames,'encodedFps':30,'realFrames':len(rows),
        'distinctDisplayedFrames':len({i for i in selected if i>=0}),'recordingMeanFps':(len(rows)-1)/(times[-1]-times[0]),
        'firstCompletionSeconds':times[0],'lastPoseTimeSeconds':rows[-1]['poseTimeSeconds'],
        'playback':'Black until the first completed framebuffer, then hold the latest completed real frame; no acceleration, frame interpolation, or motion smoothing.',
        'performanceScope':'Recording includes readback and disk I/O; separate uncaptured runs determine performance.',
        'radianceHistory':a.variant=='r20-dynamic','imageDenoising':a.variant=='r20-dynamic','nrd':False,'vr':False,
        'emissionPhotonsPerFrame':200000,'internalResolution':[1920,1080]}
    write('video-validation.json',validation);print(json.dumps(validation),flush=True)

if __name__=='__main__':main()
