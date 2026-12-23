#!/usr/bin/env bash
# Run after activating akku. Build the reference revision without switching branches.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_HOME="${FLASH_CUDA_HOME:-/usr/local/cuda-11.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export CC="${FLASH_CC:-gcc-11}" CXX="${FLASH_CXX:-g++-11}" MAX_JOBS="${MAX_JOBS:-2}"
workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
git archive 3702610f2cabb286587b46b09a4ec9f23818f785 | tar -x -C "$workdir"
(cd "$workdir" && python setup.py build_ext --inplace)
python -m benchmarks.compare --baseline "$workdir"/flash_acc_reg/_C*.so \
    --out benchmarks/results/compare.csv
python -m benchmarks.plot
python -m benchmarks.compare --baseline "$workdir"/flash_acc_reg/_C*.so \
    --sdpa-backend auto --dims 32 80 96 160 192 224 --seqlens 2048 \
    --out benchmarks/results/extra.csv
