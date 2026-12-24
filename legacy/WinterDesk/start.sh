#!/usr/bin/env bash
# Install a private copy; preserve the upstream Winter tree.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
base="$PWD"
mode="${1:-sim}"
if [[ "$mode" != sim && "$mode" != stand ]]; then echo "Use sim or stand"; exit 2; fi
if (( $# > 0 )); then shift; fi
export SORBONNE_PYTHON="${SORBONNE_PYTHON:-$HOME/sorbonne-sim/.venv/bin/python}"
scene="${WINTER_TWIN:-$HOME/sorbonne-sim/winter-20261216/scene}"
data="${WINTER_DATA:-$base/var}"
mkdir -p "$data"
data="$(cd "$data" && pwd)"
winter="$data/Winter"
if [[ ! -e "$data/.ready" ]]; then
    echo "5137c3c0834dc712eb1fb0a1e1065dea060e7d9a3bc87127c674e199713d4352  Winter-30.zip" | sha256sum --quiet -c -
    if [[ -e "$winter" ]]; then echo "Incomplete installation. Set WINTER_DATA to a new directory."; exit 1; fi
    unzip -q Winter-30.zip -d "$data"
    (cd "$winter" && sha256sum --quiet -c winter.sha256)
    "$SORBONNE_PYTHON" "$winter/prepare_assets.py" "$scene"
    "$SORBONNE_PYTHON" enable_logs.py "$winter"
    touch "$data/.ready"
fi
exec bash "$winter/run" "$base/server.py" --mode "$mode" --data "$data/$mode" --winter "$winter" "$@"
