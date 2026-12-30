#!/bin/bash
# Run from any directory after the 600-iteration experiment.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
cd "$root"
if [[ ${1:-} != --isolated ]]; then
  exec env -i HOME="$root/.home" TMPDIR="$root/tmp" PATH="$root/eval/bin:/usr/bin:/bin" \
    LD_LIBRARY_PATH="$root/lib" MUJOCO_GL=egl JAX_PLATFORMS=cpu PYTHONPATH="$root/xmimic" \
    LANG=C.UTF-8 /bin/bash --noprofile --norc "$root/scripts/gallery/run.sh" --isolated
fi
run=$(cat runs/last-600)
(cd "$run" && sha256sum -c weights.sha256)
out=tmp/gallery
mkdir -p "$out"
python scripts/gallery/motions.py
# Apply the same options as the pinned JAX evaluator to a private CPU example.
sed '/a = meta_ck\["args"\]/a\    nets.configure(a)
 /fq, fd =/a\    ref = ref + (a["action_prior_rho"], jnp.asarray(-m.actuator_biasprm[act,2]/m.actuator_gainprm[act,0],jnp.float32))' xmimic/tools/rollout_cpu.py >"$out/rollout.py"
for name in step punch sway press stride bow; do
  python "$out/rollout.py" "$run/ckpt_000600.npz" --clip "$name" --start 0 \
    --seconds 6 --motion_dir "$out/refs" --out "$out/$name.npz"
done
python scripts/gallery/draw.py
echo "Saved six animations in $out"
