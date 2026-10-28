"""Reuse the verified 8-second capture frontend without changing renderer code."""
import hashlib
import json
from pathlib import Path
import shutil

from run_bsdf_restart import ROOT, DEFAULT_OUT

source = Path('C:/Users/qingc/Documents/Codex/outputs/SSPM-RT0-RT2-20261025/recorder')
dest = DEFAULT_OUT / 'recorder'
dest.mkdir(exist_ok=False)
text = (source / 'HRenderApp.cpp').read_text(encoding='utf-8')
current = (ROOT / 'Source/HRender/App/HRenderApp.cpp').read_text(encoding='utf-8')


def replace_once(old, new):
    global text
    assert text.count(old) == 1, old
    text = text.replace(old, new, 1)


line = next(s for s in current.splitlines() if 'args::ValueFlag<uint32_t> realtimeCamera(' in s)
anchor = next(s for s in text.splitlines() if 'args::ValueFlag<uint32_t> realtimeMode(' in s)
replace_once(anchor, anchor + '\n' + line)
start = current.index('    options.realtime.cameraPolicy =')
end = current.index('    options.realtime.sampleOffset =', start)
replace_once('    options.realtime.mode = args::get(realtimeMode);',
             '    options.realtime.mode = args::get(realtimeMode);\n' + current[start:end].rstrip())
replace_once('fmt::format("RT / mode {}",mOptions.realtime.mode)',
             'fmt::format("RT / camera policy {}",mOptions.realtime.cameraPolicy)')
replace_once('200k photons/frame | NRD OFF', '{} photons/frame | NRD OFF')
replace_once('        mode,fps,mpRealtime?', '        mode,mOptions.photonCount,fps,mpRealtime?')
(dest / 'HRenderApp.cpp').write_text(text, encoding='utf-8', newline='\n')
shutil.copy2(source / 'HRenderApp.h', dest / 'HRenderApp.h')
cmake = (source / 'recorder.cmake').read_text(encoding='utf-8')
cmake = cmake.replace('HRenderRTRecorder', 'HRenderBSDFRecorder').replace(source.as_posix(), dest.as_posix())
(dest / 'recorder.cmake').write_text(cmake, encoding='utf-8', newline='\n')
recorder = (ROOT / 'tests/hrender/record_realtime_dolly.py').read_text(encoding='utf-8')
recorder = recorder.replace("choices=['v6','r20-raw','r20-dynamic','rt1','strata','footprints']", "choices=['original','legacy-single','transmission-single']")
old = "    if renderer=='sspm-realtime':command+=['--realtime-mode',str({'rt1':0,'strata':1,'footprints':2}[a.variant])]"
new = "    if renderer=='sspm-realtime':command+=['--realtime-mode','0','--realtime-camera-policy',str({'original':0,'legacy-single':1,'transmission-single':3}[a.variant])]"
assert recorder.count(old) == 1
recorder = recorder.replace(old, new, 1)
old_root = "ROOT=Path(__file__).resolve().parents[2]"
assert recorder.count(old_root) == 1
recorder = recorder.replace(old_root, f"ROOT=Path({str(ROOT.as_posix())!r})", 1)
recorder = recorder.replace('HRenderRTRecorder.exe', 'HRenderBSDFRecorder.exe')
(dest / 'record_bsdf_dolly.py').write_text(recorder, encoding='utf-8', newline='\n')
manifest = {'scope': 'Copied capture frontend, shared current passes and shaders; no offline frame synthesis',
            'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir() if p.is_file()}}
(dest / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
print(dest)
