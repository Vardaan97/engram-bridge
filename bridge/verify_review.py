"""Recheck numerical statements in the independent review using the Stage 1 artifacts."""
import json
import torch
import numpy as np
from pathlib import Path
from torch.nn import functional as F
from memory import Reader

torch.set_num_threads(2)
path=Path('../results/stage1/main')
rec=json.loads((path/'losses.json').read_text())
loss={k:np.asarray(v) for k,v in rec['losses'].items()}
print('correlation',np.corrcoef(loss['real']-loss['bypass'],loss['permuted']-loss['bypass'])[0,1])
for d in ['en','hi','code']:
    idx=[i for i,r in enumerate(rec['metadata']) if r['domain']==d]
    delta=(loss['real']-loss['permuted'])[idx]
    print(d,'mean, median, win',delta.mean(),np.median(delta),np.mean(delta<0))
cos=lambda a,b: F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item()
torch.manual_seed(71)
initial=Reader()
x=torch.randn(8192,6144)
cs=[]
for k in ['real','permuted']:
    saved=torch.load(path/f'{k}.pt',map_location='cpu',weights_only=True)
    r=Reader()
    r.load_state_dict(saved['reader'])
    a=(r.project[0].weight-initial.project[0].weight).detach()
    b=(r.project[2].weight-initial.project[2].weight).detach()
    print(k,'step',saved['step'],'alpha',r.alpha.tolist(),'bias',r.bias.tolist(),'B ratio',float(b.norm()/initial.project[2].weight.detach().norm()))
    for name,m in [('A',a),('B_v',b[-2048:])]:
        s=torch.linalg.svdvals(m)
        print(name,'energy',float(s[0]**2/(s@s)),'sv',s[:2].tolist())
    with torch.no_grad():
        v=F.linear(F.silu(r.project[0](x)),r.project[2].weight[-2048:])
        cs.append((r.alpha-.025,r.bias+2,torch.linalg.svd(a,full_matrices=False)[2][0],b[-2048:],v.mean(0)))
        print('random inputs, mean norm, deviation',v.mean(0).norm().item(),(v-v.mean(0)).norm(dim=1).mean().item())
print('cosine alpha bias topA Bv mean_random_v',[cos(u.detach(),v.detach()) for u,v in zip(*cs)])
for row in json.loads((path/'qa-records.json').read_text()):
    if row['arms']['bypass']['em'] and not row['arms']['real']['em']:
        print(row['id'],[v['prediction'] for v in row['arms'].values()])
np.save('.inspect/top-directions.npy',torch.stack([v[2] for v in cs]).detach().numpy())
qa=json.loads((path/'qa-records.json').read_text())
delta=np.array([r['arms']['real']['gold_logp']-r['arms']['permuted']['gold_logp'] for r in qa])
print('QA delta and iid standard error',delta.mean(),delta.std(ddof=1)/len(delta)**.5)
