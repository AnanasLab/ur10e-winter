set -eu
M=$(MUJOCO_GL=disable "$1" -c 'import mujoco as m;print(m.__path__[0])')
D=$(dirname "$0")
case "$(uname)" in
Darwin) lib="$M"/libmujoco.*.dylib; link="-dynamiclib" ;;
*) lib="$M"/libmujoco.so.*; link="-shared" ;;
esac
c++ -O3 -std=c++17 -fPIC $link -I"$M/include" "$D/sweep.cpp" $lib -Wl,-rpath,"$M" -o "$D/aperture.so.$$"
mv "$D/aperture.so.$$" "$D/aperture.so"
