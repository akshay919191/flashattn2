#!/usr/bin/env bash
# Run from a checkout. Existing environments keep their installed dependencies.
set -eo pipefail
cd "$(dirname "$0")"
if ! command -v conda >/dev/null; then
    echo "Install Conda or activate your own Python environment and build with pip." >&2
    exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda activate akku 2>/dev/null; then
    conda env create -f environment.yml
    conda activate akku
fi

set -u
export CUDA_HOME="${FLASH_CUDA_HOME:-/usr/local/cuda-11.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export CC="${FLASH_CC:-gcc-11}"
export CXX="${FLASH_CXX:-g++-11}"
export MAX_JOBS="${MAX_JOBS:-2}"
for tool in "$CUDA_HOME/bin/nvcc" "$CC" "$CXX"; do
    command -v "$tool" >/dev/null || { echo "Missing build tool $tool" >&2; exit 1; }
done
python - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
    raise SystemExit("A CUDA GPU with compute capability 8.0 or later is required.")
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
PY
python -m pip install -e . --no-build-isolation
echo "Build complete. Run conda activate akku in your shell."
