#!/bin/bash
# Dispatch only via ./run so the commands share the same isolated environment.
set -euo pipefail
monitor="$R/scripts/monitor.py"
mkdir -p "$D/logs"
gpu() {
  local tag=$1 log
  shift
  log=$(mktemp -d "$D/logs/$tag-XXXXXXXX")
  env -u JAX_PLATFORMS python "$monitor" "$log" "$@" 2>&1 | tee "$log/run.log"
}
score() {
  python "$V/score.py" "$@"
}
warp() {
  local mode=$1 reps=$2 path="$D/warp/$1-r$2"
  if [[ ! -f "$path/run.json" ]]; then
    gpu "warp-$mode-r$reps" python "$V/warp_audit.py" "$mode" --reps "$reps"
  fi
}
cpu_only() {
  CUDA_VISIBLE_DEVICES="" MJLAB_WARP_QUIET=1 "$@"
}
cmd=${1:-help}
if [[ $# -gt 0 ]]; then shift; fi
case $cmd in
  native)
    bash "$V/build.sh"
    python "$V/native.py" --iterations 250 500 600
    score "$D/native"
    python "$V/oracle.py" ;;
  robust)
    bash "$V/build.sh"
    python "$V/native.py" --iterations 600 --cases all
    score "$D/native"
    python "$V/replay.py" ;;
  warp)
    warp folds 4
    warp full 4
    warp repeat 4
    warp solo 4
    warp solo 1 ;;
  confirm)
    env -u JAX_PLATFORMS python "$V/confirm.py" ;;
  mjlab)
    py="$D/mjgpu/bin/python"
    gpu parity "$py" "$V/parity.py" cuda:0
    gpu mjlab "$py" "$V/mjlab_eval.py" --device cuda:0 --iterations 600 500 250 --reps 4 --folder mjlab-gpu
    score "$D/mjlab-gpu" ;;
  mjlab-cpu)
    py="$D/mjenv/bin/python"
    cpu_only "$py" "$V/parity.py" cpu
    for it in 600 500 250; do
      cpu_only "$py" "$V/mjlab_eval.py" --device cpu --iterations "$it" --folder mjlab-cpu
      score "$D/mjlab-cpu/$it"
    done ;;
  paired)
    for mode in paired mjenv; do
      py="$D/$mode/bin/python"
      if [[ $mode == paired ]]; then folder=torch-native; else folder=torch-mj311; fi
      bash "$V/build.sh" "$py"
      cpu_only "$py" "$V/paired.py" --device cpu --iterations 600 500 250 --folder "$folder"
      score "$D/$folder"
    done ;;
  physx)
    py="$D/isaac/bin/python"
    python "$V/export_g1.py"
    cpu_only "$py" "$V/check_physx.py"
    for it in 600 500 250; do
      cpu_only "$py" "$V/isaac_eval.py" --device cpu --iterations "$it" --folder physx-cpu
      score "$D/physx-cpu"
    done ;;
  placement)
    cpu_only "$D/isaac/bin/python" "$V/isaac_eval.py" --device cpu --iterations 600 --reps 40 \
      --clips jumps1_subject2 --folder physx-placement
    score "$D/physx-placement" ;;
  physx-gpu)
    for it in 600 500 250; do
      gpu "physx-$it" "$D/isaac/bin/python" "$V/isaac_eval.py" --device cuda:0 --iterations "$it" --folder physx-gpu
      score "$D/physx-gpu/$it"
    done ;;
  demo)
    bash "$V/build.sh"
    python "$V/challenges.py"
    score "$D/challenges"
    bash "$V/render.sh"
    if [[ -f "$D/torch-native/600/base/score.json" && -f "$D/physx-cpu/600/base/score.json" ]]; then
      bash "$V/render.sh" --platform
    fi ;;
  score)
    score "$D/native" "$D/torch-native" "$D/torch-mj311" "$D/mjlab-gpu" "$D/mjlab-cpu" "$D/physx-cpu" "$D/physx-gpu" "$D/physx-placement" "$D/challenges" "$@" ;;
  report)
    python "$V/summary.py" "$@"
    if [[ $# == 0 ]]; then
      python "$V/verify.py"
      python "$V/sole.py"
      python "$V/report.py"
    fi ;;
  *)
    echo "Usage: run new [source] | run RUN_DIR {prepare|install|native|robust|train|warp|confirm|mjlab|mjlab-cpu|paired|physx|physx-gpu|placement|demo|score|report}"
    exit 2 ;;
esac
