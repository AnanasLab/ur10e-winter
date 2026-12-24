#!/bin/bash
set -eu
g=$PWD/gp_textures_1216
runpair() {
  sleep "$1"
  shift
  for seed in "$@"; do
    bash "$g/arc3/tests/pair.sh" arc3 "$g/arc3" "$seed"
    bash "$g/arc3/tests/pair.sh" sideRepeat "$PWD/gifts-pilot-side-20261217" "$seed"
  done
}
runpair 0 34013 34005 &
runpair 6 85307 85309 &
runpair 12 34003 34011 &
runpair 18 34009 34017 &
runpair 24 34001 85305 &
runpair 30 85303 85301 &
runpair 36 34007 34015 &
wait
echo finished

