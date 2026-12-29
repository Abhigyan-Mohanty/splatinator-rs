#!/bin/bash
# Installs COLMAP (CUDA 12.9), ffmpeg and Brush into tools/, then builds Splatinator. No sudo. About 4.5 GB.
# CUDA must stay on 12.x: CUDA 13 dropped Pascal cards such as the MX330.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p tools
if [ ! -x tools/env/bin/colmap ]; then
  U=https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
  curl -fsSLo "$T/micromamba" $U; curl -fsSLo "$T/sum" $U.sha256
  echo "$(awk '{print $1}' "$T/sum")  $T/micromamba" | sha256sum -c
  chmod +x "$T/micromamba"
  MAMBA_ROOT_PREFIX="$T/root" CONDA_OVERRIDE_CUDA=12.9 "$T/micromamba" create -y --no-rc -p "$PWD/tools/env" \
    -c conda-forge --override-channels 'colmap=4.2.1=cuda_129*' ffmpeg
fi
if [ ! -x tools/brush/brush_app ]; then
  F=brush-app-x86_64-unknown-linux-gnu.tar.xz
  curl -fsSLo "$T/$F" https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/$F
  echo "4f0f9a8785d1951c62df26aae247c02c5bba32b00f40b06df4e1c9b867399e20  $T/$F" | sha256sum -c
  mkdir -p tools/brush; tar xf "$T/$F" --strip-components=1 -C tools/brush
fi
CARGO=$HOME/.cargo/bin/cargo; [ -x "$CARGO" ] || CARGO=cargo
"$CARGO" build --release
./target/release/splatinator check
