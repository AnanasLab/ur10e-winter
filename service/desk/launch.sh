#!/bin/bash
# Keep Desk, its Isaac subprocesses and the physical observer on one commit.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
repo="$PWD"
base="$(dirname "$repo")"
export SORBONNE_PYTHON="${SORBONNE_PYTHON:-$base/.venv/bin/python}"
test "$(git branch --show-current)" = main
rev="$(git rev-parse --verify HEAD)"
dir="$base/desk-runtime/$rev"
mkdir -p "$base/desk-runtime"
(
    flock -x 9
    if [[ ! -e "$dir" ]]; then
        git worktree add --quiet --detach "$dir" "$rev"
    fi
    cd "$dir"
    test "$(git rev-parse HEAD)" = "$rev"
    test -z "$(git branch --show-current)"
    test -z "$(git status --porcelain --untracked-files=normal)"
    "$SORBONNE_PYTHON" prepare_assets.py "$repo/scene"
    sha256sum --quiet -c winter.sha256
) 9>"$base/desk-runtime/prepare.lock"
cd "$dir"
export SORBONNE_SCENE="$dir/scene"
if [[ "${1:-}" = --prepare ]]; then
    ./run tests/release_identity.py
    exit
fi
# Use only the shared data location of this deployment.
test -d "$repo/runs/desk/shared"
set -- ./run -m service.desk "$@" --data "$repo/runs/desk/shared"
if [[ -n ${WINTER_SERVO_CPU+x} ]]; then
    exec ./service/desk/servo-core.sh "$WINTER_SERVO_CPU" "$@"
fi
exec "$@"
