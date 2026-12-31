#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES="" LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 EGL_PLATFORM=surfaceless
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
test -f "$__EGL_VENDOR_LIBRARY_FILENAMES"
exec python "$V/render_challenges.py" "$@"
