set -eo pipefail
case $1 in
toolchain) tmp/mm create -y -p "$XM_FAST/cuda" -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-version=12.8 gxx_linux-64;;
fetch) bash "$R/scripts/fetch.sh";;
deps)
test -x eval/bin/python || uv venv --python 3.11 eval
test -x fast/venv/bin/python || uv venv --python 3.12 fast/venv
uv pip install --python eval/bin/python -r xmimic/requirements.txt -c "$R/configs/eval-pins.txt"
uv pip install --python fast/venv/bin/python -r xmimic/requirements.txt -c "$R/configs/train-pins.txt"
uv pip install --python fast/venv/bin/python --no-deps nablaengine==1.0.5
test -x fast/cuda/bin/nvcc && touch fast/ok;;
pack)
cd xmimic
sha256sum -c tools/data_sha256.txt
"$XM_FAST/venv/bin/python" tools/pack_lafan.py
python -c 'import json; m=json.load(open("data/lafan1_compact/compact/meta.json"));print(m);assert (len(m["names"]),m["num_frames"],m["num_joints"])==(40,441140,29)' ;;
build|probe|smoke|train|train600|check|eval|sweep)
cd xmimic
test -x "$XM_FAST/cuda/bin/nvcc"
test -x "$XM_FAST/venv/bin/python"
source tools/fast_env.sh
export LD_LIBRARY_PATH="$R/lib"
export PYTHONPATH="$PWD"
ulimit -c 0
case $1 in
build)
"$NVCC" --version
which python nvcc g++
for py in "$PY_TRAIN" "$R/eval/bin/python"; do uv pip freeze --python "$py" > "$R/logs/freeze-$("$py" -V|cut -d' ' -f2)"; done
time bash native/build_xmk.sh "$XM_FAST/venv";;
probe)
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
python "$R/scripts/probe.py"
"$PY_TRAIN" "$R/scripts/probe.py";;
smoke|train|train600)
n=${2:-1024}
[[ "$n" == 1024 || "$n" == 512 ]] || exit 2
b=$((n/2))
it=250
if [[ $1 == train600 ]]; then it=600; sha256sum -c --quiet tools/data_sha256.txt; fi
extra=()
if [[ $1 == smoke ]]; then it=1; extra=(--log_every 1); fi
mkdir -p "$R/runs"
d=$(mktemp -d "$R/runs/$1-$n-XXXXXXXX")
echo "$d"
python "$R/scripts/monitor.py" "$d" "$PY_TRAIN" train.py --form lafan1 --seed 0 --log_dir "$d" --iterations "$it" --max_minutes 0 --num_envs "$n" --buffer_steps 128 --wm_batch "$b" --pi_batch "$b" --critic_rollouts "$b" --horizon 32 --horizon_late "200,64,$b" "${extra[@]}" 2>&1 | tee "$d/train.log"
if [[ $1 == train600 ]]; then (cd "$d" && sha256sum ckpt_*.npz >weights.sha256); echo "$d" > "$R/runs/last-600"; fi
if [[ $1 == train ]]; then (cd "$d" && sha256sum ckpt_000250.npz >weights.sha256); echo "$d" > "$R/runs/last-train"; fi;;
check) set -- check "$(realpath -e "$2")"; python "$R/scripts/check.py" "$2" | tee "$2/check.log";;
sweep) bash "$R/scripts/sweep.sh" "$2" "${3:-4}" "${4:-12}";;
eval)
run=$(realpath -e "$2")
[[ "$run" == "$R/runs/"* ]] || exit 2
it=${3:-250}
[[ "$it" =~ ^[1-9][0-9]{0,2}$ ]] || exit 2
name=$(printf 'ckpt_%06d.npz' "$it")
p=$(realpath -e "$run/$name")
[[ "$p" == "$run/$name" ]] || exit 2
if test -f "$run/weights.sha256"; then (cd "$run" && sha256sum -c weights.sha256); fi
sha256sum -c --quiet tools/data_sha256.txt
d=$(mktemp -d "$run/eval-XXXXXXXX")
ln -s "$p" "$d/$name"
sha256sum "$p" "$d/$name" | tee "$d/input.sha256"
python -c 'import numpy as np,sys,json;assert json.loads(str(np.load(sys.argv[1])["meta"]))["iteration"]==int(sys.argv[2])' "$p" "$it"
python "$R/scripts/monitor.py" "$d" "$R/eval/bin/python" -m xmimic.evaluate "$d" --reps 1 2>&1 | tee "$d/eval.log"
python "$R/scripts/verify_eval.py" "$d";;
esac;;
*) exit 2;;
esac
