#!/bin/bash
# Linux cgroup v2. Each reservation lives exactly as long as its systemd unit.
set -euo pipefail
umask 077
if [[ $1 != --inside ]]; then
    cpu=$1
    shift
    [[ $cpu =~ ^[0-9]+$ && -r /sys/devices/system/cpu/cpu$cpu/topology/thread_siblings_list ]]
    mode=--pipe
    if [[ -t 0 && -t 1 ]]; then mode=--pty; fi
    exec sudo -n systemd-run --quiet --collect --wait "$mode" --unit=winterdesk-cpu"$cpu" \
        --slice=-.slice --property=Delegate=cpuset --property=DelegateSubgroup=desk \
        --property=KillMode=mixed --property=KillSignal=SIGINT --property=UMask=0077 \
        --uid="$(id -un)" --working-directory="$PWD" \
        --setenv=WINTER_SERVO_CPU="$cpu" --setenv=SORBONNE_PYTHON="$SORBONNE_PYTHON" \
        --setenv=SORBONNE_SCENE="${SORBONNE_SCENE:-$PWD/scene}" \
        --setenv=XDG_RUNTIME_DIR="/run/user/$(id -u)" \
        /bin/bash "$PWD/service/desk/servo-core.sh" --inside "$@"
fi
shift
cpu=$WINTER_SERVO_CPU
[[ $cpu =~ ^[0-9]+$ && $(cat /proc/self/cgroup) == "0::/winterdesk-cpu$cpu.service/desk" ]]
core=$(cat "/sys/devices/system/cpu/cpu$cpu/topology/thread_siblings_list")
(
    cd "/sys/fs/cgroup/winterdesk-cpu$cpu.service"
    echo +cpuset > cgroup.subtree_control
    mkdir servo
    echo "$core" | sudo -n tee cpuset.cpus.exclusive >/dev/null
    echo "$core" > servo/cpuset.cpus
    echo "$core" > servo/cpuset.cpus.exclusive
    echo isolated | sudo -n tee servo/cpuset.cpus.partition >/dev/null
    test "$(cat servo/cpuset.cpus.partition)" = isolated
    test "$(cat servo/cpuset.cpus.effective)" = "$core"
    echo "WinterServo CPU $cpu, isolated $core, Desk $(cat desk/cpuset.cpus.effective)"
)
exec "$@"
