#!/bin/bash
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
mkdir -p tmp .home logs bin fast/mm
export HOME="$PWD/.home" TMPDIR="$PWD/tmp" PATH="$PWD/bin:/usr/bin:/bin"
rev=63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb
test -f tmp/source.tar.gz || curl -fLsS --retry 3 "https://codeload.github.com/nico-bohlinger/xmimic/tar.gz/$rev" -o tmp/source.tar.gz
test -f tmp/uv.zip || curl -fLsS --retry 3 "$(cat configs/uvurl)" -o tmp/uv.zip
test -f tmp/mm || curl -fLsS --retry 3 https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64 -o tmp/mm
head -3 configs/archives.sha256 | sha256sum -c -
test "$(gzip -dc tmp/source.tar.gz | git get-tar-commit-id)" = "$rev"
if [[ ! -d xmimic ]]; then tar xzf tmp/source.tar.gz; mv "xmimic-$rev" xmimic; fi
sha256sum -c configs/archives.sha256
if [[ ! -x bin/uv ]]; then unzip -p tmp/uv.zip '*/scripts/uv' >bin/uv; chmod +x bin/uv; fi
chmod +x tmp/mm
uv python install 3.11.18 3.12.16
test -x fast/cuda/bin/nvcc || ./lab toolchain
for c in gcc g++; do ln -sf "$PWD/fast/cuda/bin/x86_64-conda-linux-gnu-$c" "bin/$c"; done
mkdir -p lib
for l in libstdc++.so.6 libgcc_s.so.1; do ln -sf "$PWD/fast/cuda/lib/$l" lib/; done
./lab deps
./lab fetch
./lab pack
./lab build
./lab probe
