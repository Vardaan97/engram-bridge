"""Hugging Face staging, CPU only. All model and dataset revisions are pinned."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen
from huggingface_hub import hf_hub_download, snapshot_download

DS='deepseek-ai/DeepSeek-V4.1-Flash-1214'
DR='1589ebaad349c28fa53ee02584ff0b48c1728522'
QW='Qwen/Qwen4-35B-A3B'
QR='c93e56b88723044caa5fb44d752795e41f7a0cc8'
SHARD='model-00047-of-00048.safetensors'
DIGEST='d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf'
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'engram'
QDIR=Path(os.environ.get('ENGRAM_BRIDGE_ROOT', '/data')) / 'models/Qwen4-35B-A3B-BF16'
DDIR=ROOT/'dsv41-1214'
DATA=ROOT/'data'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def donor():
    snapshot_download(DS,revision=DR,local_dir=DDIR,allow_patterns=[
        SHARD,'config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json'],
        max_workers=3)
    receipt=DDIR/'sha256.txt'
    if not receipt.exists() or receipt.stat().st_mtime<(DDIR/SHARD).stat().st_mtime:
        actual=digest(DDIR/SHARD)
        if actual!=DIGEST:
            raise ValueError('incorrect donor SHA256')
        receipt.write_text(f'{actual}  {SHARD}\n')
    print('Donor staged',flush=True)


def qwen():
    index=hf_hub_download(QW,'model.safetensors.index.json',revision=QR,local_dir=QDIR)
    m=json.loads(Path(index).read_text())['weight_map']
    parts=sorted({v for k,v in m.items() if k.startswith('model.language_model.') or k=='lm_head.weight'})
    if len(parts)!=33:
        raise ValueError('unexpected Qwen shard count')
    snapshot_download(QW,revision=QR,local_dir=QDIR,allow_patterns=parts+[
        'config.json','tokenizer-compat/tokenizer.json','model.safetensors.index.json'],max_workers=5)
    print('Qwen staged',flush=True)


def data(workers):
    q=hf_hub_download(QW,'tokenizer-compat/tokenizer.json',revision=QR,local_dir=QDIR)
    d=hf_hub_download(DS,'tokenizer.json',revision=DR,local_dir=DDIR)
    ref=json.loads((HERE/'checks/data-manifest.json').read_text())
    target=DATA/'v1'
    if not (target/'manifest.json').exists():
        raw=DATA/'raw'
        raw.mkdir(exist_ok=True,parents=True)
        for name,m in ref['sources'].items():
            url=m['url']
            if '/datasets/' in url:
                repo,tail=url.split('/datasets/')[1].split('/resolve/')
                revision,filename=tail.split('/',1)
                p=Path(hf_hub_download(repo,filename,repo_type='dataset',revision=revision,local_dir=raw/repo))
                if not (raw/name).exists():
                    (raw/name).symlink_to(p.resolve())
            else:
                if name!='python.tgz' or not url.startswith('https://www.python.org/ftp/python/'):
                    raise ValueError('unexpected public code source')
                if not (raw/name).exists():
                    with urlopen(url,timeout=120) as response,(raw/(name+'.tmp')).open('wb') as f:
                        shutil.copyfileobj(response,f)
                    (raw/(name+'.tmp')).replace(raw/name)
            if digest(raw/name)!=m['sha256']:
                raise ValueError('dataset hash mismatch '+name)
        (raw/'sources.json').write_text(json.dumps(ref['sources'],indent=2)+'\n')
        subprocess.run([sys.executable,'-u',str(HERE/'prepare.py'),'--raw',str(raw),'--out',str(target),
                        '--q',q,'--d',d,'--workers',str(workers)],check=True)
    if json.loads((target/'manifest.json').read_text())!=ref:
        raise ValueError('prepared data differs from the checked CPU run')
    print('Public data staged',flush=True)


if __name__=='__main__':
    for folder in (DDIR,QDIR,DATA):
        folder.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        tasks=[pool.submit(data,8),pool.submit(qwen),pool.submit(donor)]
        for t in concurrent.futures.as_completed(tasks):
            t.result()
