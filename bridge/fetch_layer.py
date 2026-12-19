"""Box only. Fetch explicitly selected 1214 tables and validate their LFS digests."""
import argparse
from pathlib import Path
from cloud_setup import DS,DR,DDIR,digest
from donors import layers,SHARDS,DIGESTS
from huggingface_hub import hf_hub_download


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--donor-layer',required=True,choices=['1','14','both'])
    args=p.parse_args()
    for layer in layers(args.donor_layer):
        shard=DDIR/SHARDS[layer]
        receipt=DDIR/('sha256.txt' if layer==1 else 'sha256-14.txt')
        if (shard.is_file() and receipt.is_file() and receipt.stat().st_mtime>=shard.stat().st_mtime
                and receipt.read_text().split()[0]==DIGESTS[layer]):
            continue
        path=Path(hf_hub_download(DS,SHARDS[layer],revision=DR,local_dir=DDIR))
        if digest(path)!=DIGESTS[layer]:
            raise ValueError(f'wrong digest for layer {layer}')
        receipt.write_text(f'{DIGESTS[layer]}  {path.name}\n')


if __name__=='__main__':
    main()
