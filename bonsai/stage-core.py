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
PACK=ROOT/'dev/phoenix-core-bonsai-win-x86_64-avx2-1.0.0'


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
    manifest.update(name='phoenix-core-bonsai-win-x86_64-avx2',version='1.0.0')
    write('backend-manifest.json',manifest)
    display=read('display-data.json')
    display[0][1].update(displayName='Phoenix Core 1.0 · Bonsai NPU',
        description='Ternary Bonsai 2B, 4B, 9B and 27B PTQ1_0. NPU text only, greedy, up to 1024 positions.')
    write('display-data.json',display)
    artifacts=read('engine-protocol-server-artifacts.json')
    # The Bonsai bridge admits only registered PTQ1 checkpoints.
    files=['llama-server.exe','bridge.py','portable.txt','core.txt']
    lock=json.loads((RUNTIME/'runtime/runtime-lock.json').read_text())['vulkanFiles']
    binaries={name:digest for name,digest in lock.items() if name.endswith(('.node','.dll'))}
    binaries['llama-server.exe']='A46761D615528DA63DBF3008F0E441F11064D30A9D7A513F5129B043953EF364'
    for name,digest in binaries.items():
        source=(RUNTIME/'bonsai' if name=='llama-server.exe' else BASE)/name
        if Path(name).name!=name or hashlib.sha256(source.read_bytes()).hexdigest().upper()!=digest:
            raise ValueError('Unexpected pinned Bionic file '+name)
        shutil.copyfile(source,PACK/name)
    assert all(t['name'] in binaries for t in manifest['target_libraries'])
    artifacts['files']=[dict(relative_path=f,executable=f.endswith('.exe')) for f in sorted(set(files)|binaries.keys())]
    write('engine-protocol-server-artifacts.json',artifacts)
    shutil.copyfile(RUNTIME/'bonsai/bridge.py',PACK/'bridge.py')
    (PACK/'core.txt').write_text(str(ROOT),encoding='utf8')
    (PACK/'portable.txt').write_text(str(AI/'dist/Phoenix-AI-Portable-win-x64/App'),encoding='utf8')
    for artifact in artifacts['files']:
        if not (PACK/artifact['relative_path']).is_file(): raise FileNotFoundError(artifact)
    return PACK


if __name__=='__main__':
    print(stage().name)
