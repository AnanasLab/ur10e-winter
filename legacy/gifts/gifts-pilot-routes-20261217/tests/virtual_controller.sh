#!/usr/bin/env bash
# Only a new isolated e-series simulator. No host ports or device mounts.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd -P)
target=${1:?path for new logs}
mkdir "$target"
target=$(cd "$target" && pwd -P)
runtime=real2sim/geometry:sm120
mkdir "$target/artifacts"
cp -L scene/artifacts/{scene,robot,rig,table,stand,pieces,extrinsics}.json "$target/artifacts/"
common=(
 --rm --pull=never --user "$(id -u):$(id -g)"
 --read-only --tmpfs /tmp:rw,exec,nosuid,size=768m --cap-drop ALL --security-opt=no-new-privileges
 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e HOME=/run/test -e PYTHONDONTWRITEBYTECODE=1
 -e PYTHONPATH=/run/task:/run/task/scene:/run/task/GiftsPilot:/run/packages
 -e MUJOCO_GL=disable
 -v "$here:/run/task/GiftsPilot:ro"
 -v "$PWD/sorbonne_control:/run/task/sorbonne_control:ro"
 -v "$PWD/scene/sorbonne:/run/task/scene/sorbonne:ro"
 -v "$target/artifacts:/run/task/scene/artifacts:ro"
 -v "$(realpath ../.venv/lib/python3.12/site-packages):/run/packages:ro"
 -v "$(realpath ~/chess-play/current/live):/run/test/chess-play/current/live:ro"
 -v "$(realpath ~/basketball/deps):/run/test/basketball/deps:ro"
 -v "$(realpath ~/basketball/basketball_policy):/run/test/basketball/basketball_policy:ro"
 -v "$target:/report:rw"
 -w /run/task/GiftsPilot --entrypoint /usr/bin/python3
)
if [[ ${2:-} == check ]]; then
    exec docker run --network none "${common[@]}" "$runtime" -u station.py check
fi
if [[ ${2:-} == replay ]]; then
    capture=$(cd "${3:?recorded stand_twin output}" && pwd -P)
    test -s "$capture/journal.jsonl"
    test -s "$capture/view-001/frame.json"
    common+=(-v "$capture:/capture:ro")
    set -- "$target" replay
fi
cid=$(docker run --pull=never --detach --network none --hostname ursim --add-host ursim:127.0.0.1 --env ROBOT_MODEL=UR10 universalrobots/ursim_e-series:5.22)
cleanup() {
  docker exec "$cid" tail -n 90 /ursim/URControl.log /ursim/log_history.txt >"$target/controller.log" || true
  docker logs --tail 60 "$cid" >"$target/startup.log" 2>&1 || true
  docker rm -f "$cid" >/dev/null
}
trap cleanup EXIT
test "$(docker inspect -f '{{.HostConfig.NetworkMode}}' "$cid")" = none
docker inspect -f '{{.Image}}' "$cid" >"$target/image.txt"
shift
docker run --network "container:$cid" "${common[@]}" "$runtime" -u tests/virtual_controller.py "$@"
