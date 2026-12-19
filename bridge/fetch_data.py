"""Pinned, bounded public inputs. No private datasets or credentials used."""
from pathlib import Path
import argparse, hashlib, json, subprocess, os

WIKI = "https://huggingface.co/datasets/"
SOURCES = {
    'en.parquet': (WIKI+'Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/train-00000-of-00002.parquet','CC BY-SA 3.0','WikiText-103 / Wikipedia contributors'),
    'hi.parquet': (WIKI+'wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.hi/train-00000-of-00002.parquet','CC BY-SA 3.0','Hindi Wikipedia contributors, 2023-11-01'),
    'qa.parquet': (WIKI+'rajpurkar/squad/resolve/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text/validation-00000-of-00001.parquet','CC BY-SA 4.0','SQuAD 1.1 validation, Rajpurkar et al.'),
    'python.tgz': ('https://www.python.org/ftp/python/3.12.8/Python-3.12.8.tgz','PSF License v2, see included LICENSE','Python Software Foundation, CPython 3.12.8 Lib/*.py')
}

def fetch(root):
    root.mkdir(exist_ok=True,parents=True)
    manifest={}
    for name,(url,license_,credit) in SOURCES.items():
        p=root/name
        if not p.exists():
            tmp=p.with_suffix('.partial')
            subprocess.run(['curl','--fail','--silent','--show-error','--location','--retry','4',
                '--max-time','600','--max-filesize','800000000','--output',str(tmp),url], check=True)
            os.replace(tmp,p)
        with p.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        manifest[name] = dict(url=url,license=license_,attribution=credit,sha256=digest,bytes=p.stat().st_size)
        print(name,digest,p.stat().st_size,flush=True)
    path=root/'sources.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('source manifest changed, check hashes')
    path.write_text(json.dumps(manifest,indent=2)+'\n')

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dir',type=Path)
    fetch(ap.parse_args().dir)
