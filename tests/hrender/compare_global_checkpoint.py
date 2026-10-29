"""Interleave published and current programs in one runtime, restoring it on exit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile

from run_surface_ab import ROOT,RUNTIME,command
from run_global_diagnostics import source_hashes,storage,save,load


def digest(data):return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    exe=RUNTIME/'HRenderNew.exe'
    shader=RUNTIME/'shaders/HRender/Shaders/SSPM/Generate.rt.slang'
    reference=Path('E:/HRenderResults/SSPM-AB-20261029')
    old=load(reference/'after.json')
    current_exe=exe.read_bytes();current_shader=shader.read_bytes()
    assert digest(current_shader)==digest((ROOT/'Source/HRender/Shaders/SSPM/Generate.rt.slang').read_bytes())
    old_exe=(reference/'HRenderNew-final.exe').read_bytes()
    with zipfile.ZipFile(reference/'source-after.zip') as z:
        old_shader=z.read('Source/HRender/Shaders/SSPM/Generate.rt.slang')
    assert digest(old_exe)==old['executableSha256']
    assert digest(old_shader)==old['sourceHashes']['Source/HRender/Shaders/SSPM/Generate.rt.slang']
    frozen=source_hashes()
    backup=out/'runtime-restore';backup.mkdir()
    (backup/'HRenderNew.exe').write_bytes(current_exe)
    (backup/'Generate.rt.slang').write_bytes(current_shader)
    save(backup/'hashes.json',{'exe':digest(current_exe),'shader':digest(current_shader)})
    save(out/'checkpoint-comparison-provenance.json',{'currentSourceHashes':frozen,
        'currentExecutableSha256':digest(current_exe),'publishedExecutableSha256':digest(old_exe),
        'currentGenerateSha256':digest(current_shader),'publishedGenerateSha256':digest(old_shader),
        'environment':{'FALCOR_DEVMODE':'0'},'scope':'Same runtime libraries. Executable and Generate shader swapped serially; restored in finally. No source-tree files changed.'})
    env=os.environ.copy();env['FALCOR_DEVMODE']='0'
    try:
        for repeat in range(3):
            order=['published','current'] if repeat%2==0 else ['current','published']
            for version in order:
                storage(out)
                exe.write_bytes(old_exe if version=='published' else current_exe)
                shader.write_bytes(old_shader if version=='published' else current_shader)
                name=f'checkpoint-r{repeat}-{version}'
                directory=out/name;directory.mkdir()
                cmd=command(directory,frames=192,capture=False,extra=['--game-surface-mode','0',
                    '--game-independent-deposit','--profile-gpu','--benchmark-warmup','48','--camera-step-z','.001'])
                save(directory/'command.json',cmd)
                print('START '+name,flush=True)
                with (directory/'console.log').open('w',encoding='utf-8') as log:
                    proc=subprocess.run(cmd,cwd=RUNTIME,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
                assert proc.returncode==0,directory
                r=load(directory/'result.json')
                assert r['success'] and not r['denoise'] and not r['photonNoiseReduction']['radianceHistory']
                print('DONE '+name,flush=True)
    finally:
        exe.write_bytes(current_exe);shader.write_bytes(current_shader)
        assert digest(exe.read_bytes())==digest(current_exe) and digest(shader.read_bytes())==digest(current_shader)
        save(out/'runtime-restored.json',{'executableSha256':digest(exe.read_bytes()),'generateSha256':digest(shader.read_bytes())})
    assert source_hashes()==frozen


if __name__=='__main__':main()
