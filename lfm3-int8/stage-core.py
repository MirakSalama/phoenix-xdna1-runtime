"""Stage a development Bionic engine beside Core. Never modify installed packs."""
import json, hashlib
from pathlib import Path
import shutil

import os
RUNTIME=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ['PHOENIX_CORE_HOME']).resolve(strict=True)
if not (ROOT/'gateway.py').is_file():
    raise ValueError('Set PHOENIX_CORE_HOME to the Phoenix Core source directory')
AI=ROOT.parent/'Phoenix AI'
BASE=AI/'experiments/163_integration/phoenix-lfm3-int8-win-x86_64-avx2-0.7.1'
PACK=ROOT/'dev/phoenix-core-lfm3-win-x86_64-avx2-1.0.0'


INSTALLED=ROOT.parent.parent/'BionicData/.lmstudio/extensions/backends'/PACK.name

def stage():
    PACK.mkdir(parents=True,exist_ok=True)
    if (PACK/'phoenix-auto.exe').exists():
        raise ValueError('Refusing a mixed-provider pack')
    def read(name):
        return json.loads((BASE/name).read_text(encoding='utf8'))
    def write(name,data):
        (PACK/name).write_text(json.dumps(data,indent=2),encoding='utf8')
    manifest=read('backend-manifest.json')
    manifest.update(name='phoenix-core-lfm3-win-x86_64-avx2',version='1.0.0')
    write('backend-manifest.json',manifest)
    display=read('display-data.json')
    display[0][1].update(displayName='Phoenix Core 1.0 · LFM3 NPU',
        description='Local LFM3 QAD Q4_0 mapping to the verified 1024-position INT8 NPU model. Greedy text only.')
    write('display-data.json',display)
    artifacts=read('engine-protocol-server-artifacts.json')
    # Reuse the job-bound launcher. Its unsupported-model branch has no executable.
    files=['llama-server.exe','bridge.py','portable.txt','core.txt']
    # Keep Bionic's declared ABI bindings. The launcher only accepts the verified
    # LFM3 checkpoint. Do not include the older hybrid fallback executable.
    lock=json.loads((RUNTIME/'runtime/runtime-lock.json').read_text())['vulkanFiles']
    binaries={name:digest for name,digest in lock.items() if name.endswith(('.node','.dll'))}
    binaries['llama-server.exe']='2721207465C075C60646D3198ECAC408124DC33911562BEECDA503BA325C7AAE'
    for name,digest in binaries.items():
        if Path(name).name!=name or hashlib.sha256((BASE/name).read_bytes()).hexdigest().upper()!=digest:
            raise ValueError('Unexpected pinned Bionic file '+name)
        shutil.copyfile(BASE/name,PACK/name)
    assert all(t['name'] in binaries for t in manifest['target_libraries'])
    artifacts['files']=[dict(relative_path=f,executable=f.endswith('.exe')) for f in sorted(set(files)|binaries.keys())]
    write('engine-protocol-server-artifacts.json',artifacts)
    shutil.copyfile(RUNTIME/'lfm3-int8/bridge.py',PACK/'bridge.py')
    (PACK/'core.txt').write_text(str(ROOT),encoding='utf8')
    (PACK/'portable.txt').write_text(str(AI/'dist/Phoenix-AI-Portable-win-x64/App'),encoding='utf8')
    for artifact in artifacts['files']:
        if not (PACK/artifact['relative_path']).is_file(): raise FileNotFoundError(artifact)
    return PACK


if __name__=='__main__':
    print(stage().name)
