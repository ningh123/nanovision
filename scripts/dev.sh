#!/usr/bin/env bash
# Start NanoVision in development mode (plain server; add cameras in the UI).
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=".venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  echo "venv missing — run: uv venv --python 3.12 .venv && uv pip install -p .venv/bin/python -e '.[dev]'" >&2
  exit 1
fi

case "${1:-serve}" in
  serve)
    exec "$PYTHON" -m nanovision serve "${@:2}"
    ;;
  doctor)
    exec "$PYTHON" -m nanovision doctor
    ;;
  *)
    echo "usage: scripts/dev.sh [serve|doctor] [--host H] [--port P]" >&2
    exit 2
    ;;
esac
