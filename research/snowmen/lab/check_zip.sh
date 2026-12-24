#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
sha256sum --check Snowmen.zip.sha256
test -s runs/submission/200/project/agent.py
P="runs/submission/200/project"
for f in project/*; do cmp "$f" "$P/$(basename "$f")"; done
./py "$PWD/lab/feedback.py" > runs/f_feedback.log
for task in scan_cases seat_geometry recheck validate_rgb calibration check_slow; do
   echo "$(date -u +%T) $task"
   ./py "$PWD/lab/check_work.py" "$P" "$task" > "runs/f_$task.log"
done
echo 'complete'
