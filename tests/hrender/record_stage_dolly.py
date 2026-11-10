"""Stream real framebuffers to an eight-second video without raw frames on disk."""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import threading
import uuid

import numpy as np
from PIL import Image
from run_surface_ab import RUNTIME,command
from run_realtime_stage import save,sha,sources

SIZE=1920*1080*4
kernel=ct.WinDLL('kernel32',use_last_error=True)
kernel.CreateNamedPipeW.argtypes=[wt.LPCWSTR,wt.DWORD,wt.DWORD,wt.DWORD,wt.DWORD,wt.DWORD,wt.DWORD,ct.c_void_p]
kernel.CreateNamedPipeW.restype=wt.HANDLE
kernel.ConnectNamedPipe.argtypes=[wt.HANDLE,ct.c_void_p]
kernel.ReadFile.argtypes=[wt.HANDLE,ct.c_void_p,wt.DWORD,ct.POINTER(wt.DWORD),ct.c_void_p]
kernel.CloseHandle.argtypes=[wt.HANDLE]


def ffmpeg_executable():
    candidates = (os.environ.get('IMAGEIO_FFMPEG_EXE'), shutil.which('ffmpeg'),
                  'E:/BuildTmp/sspm-video-tools/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe')
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise FileNotFoundError('Install ffmpeg or set IMAGEIO_FFMPEG_EXE to its executable path.')


def verify_video(ffmpeg, video):
    check = subprocess.run([ffmpeg, '-v', 'error', '-progress', 'pipe:1', '-i', str(video),
                            '-map', '0:v:0', '-f', 'null', '-'], capture_output=True, text=True, timeout=90, check=True)
    assert not check.stderr.strip()
    stats = dict(line.split('=', 1) for line in check.stdout.splitlines() if '=' in line)
    return int(stats['frame']), int(stats['out_time_us']) / 1e6


def exact(handle,count):
    result=bytearray()
    capacity=min(count,2**20);buf=ct.create_string_buffer(capacity);got=wt.DWORD()
    while len(result)<count:
        size=min(count-len(result),capacity)
        ok=kernel.ReadFile(handle,buf,size,ct.byref(got),None)
        if not ok:
            if ct.get_last_error() in [109,232] and not result:return None
            raise ct.WinError(ct.get_last_error())
        if not got.value:raise EOFError('incomplete recording frame')
        result.extend(ct.string_at(buf,got.value))
    return bytes(result)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preset',choices=['balanced','budget','quality'],required=True)
    p.add_argument('--variant',type=Path,help='Optional explicit single-frame variant; preserve the old presets.')
    p.add_argument('--encoder',choices=['software','nvenc'],default='software')
    p.add_argument('--motion',type=int,choices=range(3),default=0)
    a=p.parse_args();out=a.output.resolve();assert not out.exists();out.mkdir()
    frozen=sources();exe=sha(RUNTIME/'HRenderNew.exe')
    pipe=r'\\.\pipe\HRenderSSPM-'+uuid.uuid4().hex
    handle=kernel.CreateNamedPipeW(pipe,1,0,1,2**20,2**20,0,None)
    assert handle not in [None,wt.HANDLE(-1).value]
    args=[] if a.preset=='balanced' else ['--game-split-estimate']
    photons=2600000 if a.preset=='budget' else 3000000
    scene=None
    renderer='sspm-game'
    if a.variant:
        variant=json.loads(a.variant.read_text(encoding='utf-8'))
        args=variant['args'];photons=variant['photons']
        scene=variant.get('scene')
        renderer=variant.get('renderer',renderer)
    motion=['--dolly-video-pipe',pipe,'--dolly-motion-mode',str(a.motion)]
    if renderer=='sspm-realtime':
        cmd=[str(RUNTIME/'HRenderNew.exe'),'--headless','--renderer',renderer,'--width','1920','--height','1080',
             '--frames','100000','--photon-count',str(photons),'--no-nrd','--report',str(out/'result.json')]
        if scene is not None:cmd += ['--scene',str(Path(scene).resolve())]
        cmd += args+motion
    else:
        assert renderer=='sspm-game'
        cmd=command(out,frames=100000,capture=False,photons=photons,scene=scene,extra=args+motion)
    save(out/'command.json',{'command':cmd,'sourceHashes':frozen,'executableSha256':exe})
    ffmpeg=ffmpeg_executable();video=out/'dolly-8s.mp4'
    encode=[ffmpeg,'-hide_banner','-loglevel','warning','-f','rawvideo','-pixel_format','bgra',
        '-video_size','1920x1080','-framerate','30','-i','pipe:0','-an','-vf','scale=out_color_matrix=bt709:out_range=tv',
        '-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-color_range','tv','-colorspace','bt709',
        '-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(video)]
    if a.encoder=='nvenc':
        first=encode.index('-c:v');last=encode.index('-pix_fmt')
        encode[first:last]=['-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','20','-b:v','0',
                            '-maxrate','12M','-bufsize','24M','-bf','0']
    connected=threading.Event();connect_error=[]
    def connect():
        if not kernel.ConnectNamedPipe(handle,None) and ct.get_last_error()!=535:
            connect_error.append(ct.get_last_error())
        connected.set()
    thread=threading.Thread(target=connect,daemon=True);thread.start()
    rows=[];chosen=[];n=0;first=None;previous=None;previous_index=None
    with (out/'console.log').open('w',encoding='utf-8') as log,(out/'encode.log').open('w',encoding='utf-8') as enc_log:
        app=subprocess.Popen(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT)
        encoder=subprocess.Popen(encode,stdin=subprocess.PIPE,stdout=enc_log,stderr=subprocess.STDOUT)
        try:
            assert connected.wait(120) and not connect_error,'renderer did not connect'
            while True:
                header=exact(handle,16)
                if header is None:break
                pts,offset,frame=struct.unpack('<dfI',header);pixels=exact(handle,SIZE)
                assert pixels is not None and (not rows or pts>rows[-1]['pts'])
                if first is None:first=pts
                elapsed=pts-first
                while previous is not None and n<240 and n/30<elapsed:
                    encoder.stdin.write(previous);chosen.append(previous_index)
                    if n in [15,120,225]:
                        rgb=np.frombuffer(previous,np.uint8).reshape(1080,1920,4)[...,[2,1,0]]
                        Image.fromarray(rgb).save(out/f'frame-{n/30:g}s.png')
                    n+=1
                rows.append({'pts':pts,'frame':frame,'offset':offset})
                previous=pixels;previous_index=len(rows)-1
            while n<240:
                assert previous is not None
                encoder.stdin.write(previous);chosen.append(previous_index);n+=1
            encoder.stdin.close();assert encoder.wait(timeout=90)==0
            assert app.wait(timeout=90)==0
        finally:
            if app.poll() is None:app.kill();app.wait()
            if encoder.poll() is None:encoder.kill();encoder.wait()
            kernel.CloseHandle(handle)
    result=json.loads((out/'result.json').read_text(encoding='utf-8'))
    assert result['success'] and not result['denoise']
    if renderer=='sspm-realtime':
        realtime=result['realtimeSspm']
        assert not realtime['radianceHistoryRead'] and not realtime['imageDenoisingExecuted'] and not realtime['stickyFailureBits']
    else:
        assert not result['photonNoiseReduction']['radianceHistory']
    assert (result['width'],result['height'])==(1920,1080) and not result['vrEnabled']
    assert not result['referenceFilmMean']['enabled']
    frames,seconds=verify_video(ffmpeg,video)
    assert frames==240 and abs(seconds-8)<.05
    assert min(r['offset'] for r in rows)<-.29 and abs(rows[-1]['offset'])<.002
    save(out/'validation.json',{'passed':True,'preset':a.preset,'width':1920,'height':1080,'seconds':seconds,
        'encoder':a.encoder,'renderer':renderer,'motion':a.motion,
        'encodedFrames':frames,'realRenderedFrames':len(rows),'distinctDisplayedFrames':len(set(chosen)),
        'rawFrameDiskBytes':0,'radianceHistory':False,'imageDenoising':False,'nrd':False,'vr':False,
        'videoSha256':sha(video),'sourceHashes':frozen,'executableSha256':exe,
        'timestampOrigin':'First completed framebuffer. Hold latest completed frame on the 30-Hz grid; no speedup or interpolation.',
        'performanceScope':'Includes readback, pipe and video encoding. Use separate uncaptured GPU runs for timing.',
        'frames':rows,'selectedSourceFrames':chosen})
    assert sources()==frozen and sha(RUNTIME/'HRenderNew.exe')==exe
    print(video,flush=True)


if __name__=='__main__':main()
