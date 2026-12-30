import csv,json,math,sys,hashlib
from pathlib import Path
d=Path(sys.argv[1]).resolve()
p,=d.glob("ckpt_*.npz")
assert p.resolve()==d.parent/p.name
digests={name:h for h,name in (s.split() for s in (d.parent/'weights.sha256').read_text().splitlines())}
assert hashlib.sha256(p.read_bytes()).hexdigest()==digests[p.name]
assert json.loads((d/'measure.json').read_text())['exit']==0
assert '1 checkpoints x 1 reps x 40 clips = 40 worlds' in (d/'eval.log').read_text()
row,=csv.DictReader((d/'eval_jax_r1.csv').open())
assert int(row['iteration'])==int(p.stem.split('_')[1]) and all(math.isfinite(float(row[k])) for k in ('norm_return','norm_return_framew'))
names=set(json.loads((d.parents[2]/'xmimic/data/lafan1_compact/compact/meta.json').read_text())['names'])
failed=set(filter(None,row['failed'].split('|')))
assert len(names)==40 and failed<=names and len(failed)==float(row['n_failed'])
print('passed',len(names-failed),'failed',len(failed),'return',row['norm_return'])
