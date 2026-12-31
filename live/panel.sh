#!/usr/bin/env bash
# Floating text-input panel for FlashCUA (Linux/X11).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export DISPLAY="${DISPLAY:-:0}"
exec "$ROOT/.venv/bin/python" -u "$ROOT/live/panel.py" "$@"
