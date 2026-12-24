#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d="runs/$1"
mkdir "$d"
exec >"$d/run.log" 2>&1
echo "START $(date -Iseconds)"
./run tests/acceptance.py "$d/rgb" isaac rtx-speed >"$d/rgb.jsonl"
echo "RGB $(date -Iseconds)"
./run tests/clips.py "$d/rgb"
./run tests/panel_smoke.py >"$d/manual.log"
echo "PANEL $(date -Iseconds)"
./run tests/views.py "$d/views" demo
echo "DONE $(date -Iseconds)"
