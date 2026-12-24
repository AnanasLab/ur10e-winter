set -eu
cd "$(dirname "$0")/.."
for f in work versions/wide; do PR="$f" ./py "$PWD/lab/tilt_replay.py" >"runs/test_${f##*/}_tilts.log";done
