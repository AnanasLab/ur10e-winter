#!/bin/bash
# Use a fresh results directory. Only virtual Isaac Sim episodes run here.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-runs/seeded-check}
mkdir "$out"
exec > "$out/check.log" 2>&1
echo "start $(date -Iseconds)"
./run tests/gift_rules.py >"$out/rules.log" 2>&1
./run -m sorbonne_control examples/observe.py "$out/participant" --seed 0 --repeat 2 --limit 3 >"$out/participant.log"
echo "policy $(date -Iseconds)"
./run -m sorbonne_control examples/observe.py "$out/compact" --seed 1 --camera right --no-save-frames --limit 3 >"$out/compact.log"
echo "compact $(date -Iseconds)"
./run -m sorbonne_control examples/seed0_oval.py "$out/oval" --seed 0 --limit 14 --camera shoulder_down --video >"$out/oval.log"
echo "oval $(date -Iseconds)"
./run tests/seeded_score.py isaac >"$out/score.jsonl"
echo "scoring $(date -Iseconds)"
./run tests/panel_smoke.py >"$out/panel.log"
echo "panel $(date -Iseconds)"
./run tests/seeded_validate.py "$out"
echo "done $(date -Iseconds)"
