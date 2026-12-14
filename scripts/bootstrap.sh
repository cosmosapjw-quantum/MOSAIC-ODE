#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON="$ROOT/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi
"$PYTHON" setup.py build_ext --inplace
"$PYTHON" harness/tools/validate_harness.py
printf 'MOSAIC-ODE bootstrap complete (python=%s). Run ./scripts/verify_preproduct.sh for the full proof gate.\n' "$PYTHON"
