#!/bin/bash
# Simulation only. Run from the Gifts environment folder.
set -eu
base=$PWD/gp_textures_1216
export SORBONNE_SCENE="$base/fir2"
tag=$1
code=$2
shift 2
mkdir -p "$base/twin/$tag"
for seed in "$@"; do
   out="$base/twin/$tag/run-$seed"
   log="$base/log/$tag-$seed.log"
   mkdir "$out"
   if test "$seed" -gt 80000; then
     ./run -u "$code/tests/box_twin.py" "$base/sources" "$out" "$seed" --split test --measure --seconds 420 --speed 22 >"$log" 2>&1 || echo "incomplete $tag $seed"
   else
     ./run -u "$code/tests/stand_twin.py" "$out" "$seed" --raster --follow --measure --seconds 420 --speed 22 >"$log" 2>&1 || echo "incomplete $tag $seed"
   fi
   tail -1 "$log"
done

