#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export REVA_CONFIG="${REVA_CONFIG:-$ROOT/configs/local.json}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "${REVA_PYTHON:-python}" -u -B "$ROOT/scripts/train_generator.py" "$@"
