#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
cd "$root"
if [[ ${1:-} != --isolated ]]; then
  exec env -i HOME="$root/.home" TMPDIR="$root/tmp" PATH="$root/eval/bin:/usr/bin:/bin" \
    LD_LIBRARY_PATH="$root/lib" MUJOCO_GL=egl JAX_PLATFORMS=cpu PYTHONPATH="$root/xmimic" \
    OPENBLAS_NUM_THREADS=1 LANG=C.UTF-8 /bin/bash --noprofile --norc "$root/scripts/lafan/run.sh" --isolated
fi
run=$(cat runs/last-600)
(cd "$run" && sha256sum -c weights.sha256)
(cd xmimic && sha256sum -c --quiet tools/data_sha256.txt)
out=tmp/showcase
mkdir -p "$out"
# Match the published evaluator's network configuration and action prior.
sed '/a = meta_ck\["args"\]/a\    nets.configure(a)
 /fq, fd =/a\    ref = ref + (a["action_prior_rho"], jnp.asarray(-m.actuator_biasprm[act,2]/m.actuator_gainprm[act,0],jnp.float32))' xmimic/tools/rollout_cpu.py >"$out/cpu.py"
python scripts/lafan/render.py --list >"$out/shots.txt"
while read -r clip start; do
  mkdir -p "$out/$clip"
  ln -sfn "$root/xmimic/data/lafan1_g1/$clip.csv" "$out/$clip/$clip.csv"
  python "$out/cpu.py" "$run/ckpt_000600.npz" --clip "$clip" --start "$start" \
    --seconds 5 --motion_dir "$out/$clip" --out "$out/$clip.npz"
done <"$out/shots.txt"
python scripts/lafan/render.py
