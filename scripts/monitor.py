import sys,subprocess as sp,time,json
from pathlib import Path
d=Path(sys.argv[1])
def smi(mode,cols):
    return sp.check_output(['nvidia-smi','-i','0','--query-'+mode+'='+cols,'--format=csv,noheader,nounits'],text=True).strip()
busy=smi('compute-apps','pid')
if busy: sys.exit('GPU busy '+busy)
t=time.monotonic()
with (d/'gpu.csv').open('w',buffering=1) as f:
    f.write('elapsed,total_used_MiB,process_MiB\n')
    peak=own=0
    p=sp.Popen(sys.argv[2:])
    while p.poll() is None:
        used=int(smi('gpu','memory.used'))
        proc=max([int(i.split(',')[1]) for i in smi('compute-apps','pid,used_memory').splitlines() if i.split(',')[0]==str(p.pid)] or [0])
        f.write(f'{time.monotonic()-t:.3f},{used},{proc}\n')
        peak=max(peak,used)
        own=max(own,proc)
        time.sleep(.45)
stats=dict(seconds=time.monotonic()-t,peak_MiB=peak,process_MiB=own,exit=p.returncode)
print(stats)
(d/'measure.json').write_text(json.dumps(stats))
sys.exit(p.returncode)
