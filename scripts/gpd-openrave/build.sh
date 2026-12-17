#!/usr/bin/env bash
# Prerequisite: upstream OpenRAVE source/ and CMake build/ with oderave.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "${GPD_OPENRAVE_ROOT:?point this at the isolated build root}"
mkdir -p bin
if test -f env.sh; then source env.sh; fi
PYTHONPATH="$PWD/source" python3 "$here/generate.py" bin
for order in ZYX ZYZ; do
    g++ -std=c++17 -O2 -fPIC -shared -Isource/python -Ibin -DSOLVER="\"$order.cpp\"" \
        "$here/ik.cpp" -o "bin/$order.so"
done
g++ -std=c++17 -O2 -Isource/include -Ibuild/include -Isource/src/libopenrave-core \
    "$here/check.cpp" -Lbuild/src/libopenrave -Lbuild/src/libopenrave-core \
    -lopenrave0.174-core -lopenrave0.174 -o bin/check
