#!/bin/bash
# Run via validation/run. Installs only into the selected experiment directory.
set -euo pipefail
export UV_HTTP_TIMEOUT=360 UV_CONCURRENT_DOWNLOADS=4
for name in "${@:?select mjgpu, isaac, mjenv or paired}"; do
  case $name in
    mjgpu|mjenv|isaac|paired) ;;
    *) echo "Unknown environment $name" >&2; exit 2 ;;
  esac
  target="$D/$name"
  test -f "$target/pyvenv.cfg" || uv venv --python "$R/fast/venv/bin/python" "$target"
  python_bin="$target/bin/python"
  "$python_bin" -c 'import sys; assert sys.version_info[:2]==(3,12)'
  uv pip install --python "$python_bin" --no-deps --requirement "$V/pins/$name.txt"
  uv pip freeze --python "$python_bin" >"$D/$name.txt"
  if [[ $name == mjenv ]]; then
    # Optional CPU-only simulation subset. RL and telemetry dependencies are omitted.
    CUDA_VISIBLE_DEVICES="" "$python_bin" -c 'from mjlab.sim import Simulation'
  else
    uv pip check --python "$python_bin"
  fi
done
