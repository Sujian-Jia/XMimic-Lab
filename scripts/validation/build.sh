#!/bin/bash
# Compile against the exact headers and library loaded by the selected interpreter.
set -euo pipefail
py=${1:-python}
mj=$("$py" -c 'import pathlib,mujoco;print(pathlib.Path(mujoco.__file__).parent)')
version=$("$py" -c 'import mujoco,sys;print(mujoco.__version__+"-"+sys.implementation.cache_tag)')
out="$D/batch-$version.so"
tmp=$(mktemp "$D/build-XXXXXXXX.so")
/usr/bin/gcc -std=c11 -O3 -Wall -Wextra -fPIC -shared -fopenmp -I"$mj/include" "$V/batch.c" \
  "$mj"/libmujoco.so.* -lm -Wl,-rpath,"$mj" -o "$tmp"
mv "$tmp" "$out"
