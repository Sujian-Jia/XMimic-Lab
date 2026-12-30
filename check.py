import csv,sys,json,hashlib,math
from pathlib import Path
import numpy as np
d=Path(sys.argv[1])
rows=list(csv.DictReader((d/'train_log.csv').open()))
assert [int(x['iteration']) for x in rows]==list(range(50,251,50))
assert all(int(row['nonfinite'])==0 and all(math.isfinite(float(row[k])) for k in ['wm','wm8','pi','v']) for row in rows)
p,q=[d/f'ckpt_{i:06}.npz' for i in [50,250]]
a,b=np.load(p),np.load(q)
for z,i,path in [(a,50,p),(b,250,q)]:
    m=json.loads(str(z['meta']))
    assert m['iteration']==i
    print(path,hashlib.sha256(path.read_bytes()).hexdigest(),m['wall_time'])
cfg=m['args']
assert cfg['horizon']==32 and cfg['horizon_late']==f"200,64,{cfg['pi_batch']}" and cfg['seed']==0
assert 'it=200 from here on 64 imagined steps' in (d/'train.log').read_text()
params=lambda z: {k for k in z if k.startswith(('enc.','dec.'))}
assert params(a)==params(b)
diff={}
for k in sorted(params(a)):
    assert a[k].shape==b[k].shape
    diff[k]=float(np.max(np.abs(a[k].astype(float)-b[k].astype(float))))
assert all(map(math.isfinite,diff.values())) and max(diff.values())>0
print(len(diff),max(diff,key=diff.get),max(diff.values()))
(d/'diff.json').write_text(json.dumps(diff,indent=2))
