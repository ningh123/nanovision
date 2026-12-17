#!/usr/bin/env bash
# Full test suite + import sanity + CLI smoke checks.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=".venv/bin/python"

echo "== pytest =="
"$PYTHON" -m pytest -q "$@"

echo "== import sanity =="
"$PYTHON" -c "
import nanovision
import nanovision.models, nanovision.config, nanovision.db
print('version:', nanovision.__version__)
"

echo "== CLI =="
"$PYTHON" -m nanovision version
"$PYTHON" -m nanovision doctor | head -20

echo "== smoke OK =="
