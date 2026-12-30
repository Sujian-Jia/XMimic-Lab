import csv, hashlib, json, math, re, sys
from pathlib import Path
import numpy as np

d=Path(sys.argv[1]).resolve()
r=int(sys.argv[2])
run=d.parent
its=list(range(50,601,50))
def rows(p):
    with p.open() as f:
        result=list(csv.DictReader(f))
    assert [int(x["iteration"]) for x in result]==its
    return result
t=rows(run/"train_log.csv")
assert all(int(x['nonfinite'])==0 and all(math.isfinite(float(x[k])) for k in ('wm','wm8','pi','v')) for x in t)
assert 'it=200 from here on 64 imagined steps' in (run/'train.log').read_text()
data=rows(d/f'eval_jax_r{r}.csv')
assert json.loads((d/'measure.json').read_text())['exit']==0
assert sum(map(int,re.findall(r'group of (\d+) checkpoints x '+str(r)+r' reps x 40 clips', (d/'eval.log').read_text())))==12
for i,x in zip(its,data):
    p=run/f'ckpt_{i:06d}.npz'
    assert (d/p.name).resolve()==p
    with np.load(p) as z:
        m=json.loads(str(z['meta']))
        assert m['iteration']==i and m['args']['iterations']==600
    assert all(math.isfinite(float(x[k])) for k in ('norm_return','norm_return_framew','n_failed'))
    assert 0<=float(x['n_failed'])<=40
    if r==1:
        assert len(set(filter(None,x['failed'].split('|'))))==float(x['n_failed'])
ranked=sorted(data,key=lambda x:(-float(x['norm_return']),float(x['n_failed']),int(x['iteration'])))
for x in ranked:
    print(x['iteration'],x['norm_return'],x['n_failed'])
best=run/f"ckpt_{int(ranked[0]['iteration']):06d}.npz"
print(best,hashlib.sha256(best.read_bytes()).hexdigest())
link=d/'best.npz'
if not link.is_symlink():
    link.symlink_to(best.name)
assert link.resolve()==best
