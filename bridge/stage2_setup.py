"""CPU-only staging inside a new HF box. Reuse the pretokenized archive."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from huggingface_hub import hf_hub_download
from cloud_setup import qwen, DDIR, DR, DS, QDIR, DATA, HERE, digest


def sidecar(which):
    for f in ('config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json'):
        hf_hub_download(DS,f,revision=DR,local_dir=DDIR)
    subprocess.run([sys.executable,'-u',str(HERE/'fetch_layer.py'),'--donor-layer',which],check=True)


def staged_data():
    target=DATA/'phase2'
    ref=json.loads((HERE/'checks/phase2-manifest.json').read_text())
    if not (target/'manifest.json').exists():
        package=Path('/tmp/phase2.tar.gz')
        if digest(package)!=(HERE/'checks/phase2.sha256').read_text().split()[0]:
            raise ValueError('wrong pretokenized archive')
        subprocess.run(['tar','-xzf',str(package),'--no-same-owner','-C',str(DATA)],check=True)
    if json.loads((target/'manifest.json').read_text())!=ref:
        raise ValueError('wrong stage 2 manifest')
    for file,expected in ref['files'].items():
        if digest(target/file)!=expected:
            raise ValueError(f'bad data digest: {file}')
    print('Verified stage 2 corpus and QA',flush=True)


if __name__=='__main__':
    for path in [DDIR,QDIR,DATA]:
        path.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3) as pool:
        pending=[pool.submit(qwen),pool.submit(sidecar,sys.argv[1]),pool.submit(staged_data)]
        for future in pending:
            future.result()
