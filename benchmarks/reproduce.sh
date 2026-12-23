#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m benchmarks.compare --out benchmarks/results/compare.csv "$@"
python -m benchmarks.plot
