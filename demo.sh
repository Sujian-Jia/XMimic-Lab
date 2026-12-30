#!/bin/bash
# Run from the reproduction repository after training, with EGL available.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$root"
if [[ ${1:-} != --isolated ]]; then
  exec env -i HOME="$root/.home" TMPDIR="$root/tmp" PATH="$root/eval/bin:/usr/bin:/bin" \
    LD_LIBRARY_PATH="$root/lib" MUJOCO_GL=egl JAX_PLATFORMS=cpu PYTHONPATH="$root/xmimic" \
    LANG=C.UTF-8 /bin/bash --noprofile --norc "$root/demo.sh" --isolated
fi
run=$(cat runs/last-600)
(cd "$run" && sha256sum -c weights.sha256)
mkdir -p tmp/synthetic
python scripts/reference.py
# The pinned CPU example omits the network options and the velocity prior.
# Match xmimic/evaluate.py in a temporary copy, leaving the source alone.
sed '/a = meta_ck\["args"\]/a\    nets.configure(a)
 /fq, fd =/a\    ref = ref + (a["action_prior_rho"], jnp.asarray(-m.actuator_biasprm[act,2]/m.actuator_gainprm[act,0],jnp.float32))' xmimic/tools/rollout_cpu.py >tmp/demo_cpu.py
python tmp/demo_cpu.py "$run/ckpt_000600.npz" --clip reach --start 0 \
    --seconds 6 --motion_dir tmp/synthetic --out tmp/reach.npz
python -c 'import numpy as np; assert np.load("tmp/reach.npz")["alive"].all(), "Tracking terminated early"'
python scripts/render.py
echo "Saved tmp/tracking.gif"
