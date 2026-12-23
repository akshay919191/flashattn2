#!/usr/bin/env bash
# Install into the current Python environment.
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation
