#!/bin/bash
set -eo pipefail
test -f "$XM_FAST/ok" && test -x "$XM_FAST/venv/bin/python" || exit 2
source tools/fast_env.sh
export LD_LIBRARY_PATH="$R/lib"
monitor="$R/scripts/monitor.py"
sha256sum -c --quiet tools/data_sha256.txt
if [[ $# == 0 ]]; then set -- subject{5..1} jumps dance fight run walk fall; fi
for key; do
  [[ $key =~ ^(subject[1-5]|jumps|dance|fight|run|walk|fall)$ ]]
  dir="$D/folds/$key"
  test -f "$dir/store/selection.json"
  if [[ -f "$dir/completed" ]]; then
    (cd "$(cat "$dir/completed")"; sha256sum -c --quiet weights.sha256)
    continue
  fi
  log=$(mktemp -d "$dir/train-XXXXXXXX")
  echo "Starting $key $log"
  python "$monitor" "$log" "$PY_TRAIN" train.py --form lafan1 --seed 0 --log_dir "$log" --iterations 600 \
    --max_minutes 0 --num_envs 1024 --buffer_steps 128 --wm_batch 512 --pi_batch 512 --critic_rollouts 512 \
    --horizon 32 --horizon_late 200,64,512 --bones_store "$dir/store" 2>&1 | tee "$log/train.log"
  python - "$key" "$log" <<'PY'
import os,sys,numpy as np,json,csv
from pathlib import Path
key,log=sys.argv[1],Path(sys.argv[2])
spec=json.loads((Path(os.environ['D'])/'folds.json').read_text())[key]
cfg=json.loads((log/'args.json').read_text())
base=json.loads((Path(os.environ['SRC'])/'args.json').read_text())
assert {k for k in base.keys()|cfg.keys() if cfg.get(k)!=base.get(k)}=={'bones_store','log_dir'}
assert cfg['bones_store']==str(log.parent/'store')
assert f"{spec['clips']} clips, {spec['frames']} frames, {spec['intervals']} bins, sha={spec['states_sha256'][:12]}" in (log/'train.log').read_text()
rows=list(csv.DictReader((log/'train_log.csv').open()))
assert [int(r['iteration']) for r in rows]==list(range(50,601,50))
assert all(float(r['nonfinite'])==0 and all(np.isfinite(float(r[k])) for k in ('wm','wm8','pi','v')) for r in rows)
with np.load(log/'ckpt_000600.npz') as z:
    meta=json.loads(str(z['meta']))
    assert meta['iteration']==600 and meta['args']['bones_store']==str(log.parent/'store')
    assert all(np.isfinite(z[k]).all() for k in z if k!='meta')
print('Verified',key)
PY
  (cd "$log" && sha256sum ckpt_*.npz >weights.sha256)
  echo "$log" > "$dir/completed"
done
