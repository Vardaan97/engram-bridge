"""Build independent 257-token records with exact causal windows, documented origins and splits."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import tarfile
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from address import Sidecar

os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def documents(raw, domain):
    if domain == 'code':
        with tarfile.open(raw/'python.tgz', 'r:gz') as tar:
            for member in tar:
                if not re.fullmatch(r'Python-3\.12\.8/Lib/[A-Za-z_]\w*\.py', member.name):
                    continue
                if member.size > 800000 or member.name.endswith(('antigravity.py','this.py')):
                    continue
                yield member.name, tar.extractfile(member).read().decode('utf8')
        return
    pf = pq.ParquetFile(raw/f'{domain}.parquet')
    title, lines = None, []
    for batch in pf.iter_batches(batch_size=512):
        for row in batch.to_pylist():
            text = row['text'].strip()
            if domain == 'hi':
                yield row['url'], text
            elif text.startswith('= ') and not text.startswith('= =') and text.endswith(' ='):
                if title:
                    yield title, '\n'.join(lines)
                title, lines = text.strip('= '), []
            elif text:
                lines.append(text)
    if title:
        yield title, '\n'.join(lines)


def key(title):
    return re.sub(r'\W+', '', title.lower().replace('_', ''))


def questions(raw, limit=512):
    result, titles = [], {}
    rows = pq.read_table(raw/'qa.parquet').to_pylist()
    np.random.default_rng(71).shuffle(rows)
    for r in rows:
        answers = list(dict.fromkeys(x.strip() for x in r['answers']['text'] if x.strip()))
        if titles.get(r['title'], 0) >= 16 or not answers or len(answers[0]) > 70:
            continue
        q = r['question'].strip()
        if not 16 <= len(q) <= 240:
            continue
        titles[r['title']] = titles.get(r['title'], 0) + 1
        result.append(dict(id=r['id'], title=r['title'], question=q, answers=answers))
        if len(result) == limit:
            break
    return result


def jobs(raw, counts, length, qa):
    forbidden = {key(r['title']) for r in qa}
    seen = set()
    for domain, train, val in counts:
        left = {'train': train, 'eval': val}
        for title, text in documents(raw, domain):
            identity = domain+'|'+key(title)
            if identity in seen or key(title) in forbidden:
                continue
            seen.add(identity)
            h = hashlib.sha256(identity.encode()).digest()
            split = 'eval' if h[0] < 36 else 'train'
            if not left[split]:
                continue
            ids = sc.ids(text)
            start = 0
            used = 0
            while start+length < len(ids) and left[split] and used < (24 if split=='train' else 6):
                block = ids[start:start+length+1]
                start += length+1
                if max(block) >= 248044:
                    continue
                try:
                    b''.join(sc.piece(i) for i in block[:1]).decode()
                except UnicodeDecodeError:
                    # Skip continuation bytes, allow a leading partial scalar that will complete.
                    if sc.piece(block[0])[0] & 0xC0 == 0x80:
                        continue
                yield (split, domain, title, start-length-1, block)
                used += 1
                left[split] -= 1
            if not any(left.values()):
                break
        if any(left.values()):
            raise RuntimeError(f'Not enough {domain} examples: {left}')


def align(job):
    split, domain, title, start, ids = job
    win, mask = sc.align(ids[:-1])
    return split, dict(domain=domain, doc=title, offset=start), ids, win, mask


def main():
    global sc
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--q', type=Path, required=True)
    ap.add_argument('--d', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--length', type=int, default=256)
    ap.add_argument('--scale', type=int, default=1, choices=(1, 2))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/'manifest.json').exists():
        raise FileExistsError("choose a fresh --out")
    sc = Sidecar(args.q,args.d)
    qa = questions(args.raw)
    assert len(qa) >= 100
    counts = [('en',5120*args.scale,160),('hi',2048*args.scale,96),('code',1024*args.scale,64)]
    records = {'train': [], 'eval': []}
    # Linux fork shares the immutable maps. Only the parent reads parquet.
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, (split,*record) in enumerate(pool.imap(align,jobs(args.raw,counts,args.length,qa),chunksize=8)):
            records[split].append(record)
            if i % 256 == 0:
                print(i, split, record[0]['domain'], flush=True)
    files = {}
    for split, rows in records.items():
        np.random.default_rng(71).shuffle(rows)
        meta, ids, win, valid = zip(*rows)
        for k, array in [('ids',np.asarray(ids,dtype=np.int32)), ('win',np.stack(win)), ('valid',np.stack(valid))]:
            p = args.out/f'{split}.{k}.npy'
            np.save(p, array)
            files[p.name] = digest(p)
        p = args.out/f'{split}.json'
        p.write_text(json.dumps(meta,ensure_ascii=False))
        files[p.name] = digest(p)
        print(split, len(rows)*args.length, 'valid',float(np.mean(valid)),flush=True)
    p = args.out/'qa.json'
    p.write_text(json.dumps(qa,ensure_ascii=False))
    files[p.name] = digest(p)
    manifest = dict(version=1,length=args.length,counts=counts,qa=len(qa),
                    q_sha=digest(args.q),d_sha=digest(args.d),files=files,
                    sources=json.loads((args.raw/'sources.json').read_text()))
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__ == '__main__':
    main()
