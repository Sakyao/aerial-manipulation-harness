#!/usr/bin/env bash
# Build a private CPU solver. No changes to the shared acados checkout or defaults.
set -euo pipefail
if [[ $# != 2 || ! $2 =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: $0 NEW_DIRECTORY THREADS" >&2
    exit 2
fi
src=${ACADOS_SOURCE_DIR:-/home/ljf/wrj/acados}
threads=$2
[[ -x "$src/bin/t_renderer" && -f "$src/external/hpipm/CMakeLists.txt" ]] || {
    echo "Expected a complete acados source tree and bin/t_renderer in $src" >&2
    exit 1
}
# CMake writes generated metadata inside the source tree, even for out-of-tree builds.
mkdir -- "$1"
dest=$(cd -- "$1" && pwd -P)
cp -a "$src"/{CMakeLists.txt,LICENSE,acados,cmake,interfaces,external,bin} "$dest/"
cd "$dest"
cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$dest" -DCMAKE_BUILD_TYPE=Release \
    -DACADOS_WITH_OPENMP=ON -DACADOS_NUM_THREADS="$threads" \
    -DBLASFEO_TARGET=X64_AUTOMATIC -DHPIPM_TARGET=GENERIC
cmake --build build --parallel 3 --target install
grep -qx 'ACADOS_WITH_OPENMP:BOOL=ON' build/CMakeCache.txt
grep -Eq -- "-DACADOS_NUM_THREADS=$threads([[:space:]]|$)" build/acados/CMakeFiles/acados.dir/flags.make
ldd lib/libacados.so | grep -E 'lib(gomp|omp)\.'
sha256sum lib/lib{acados,hpipm,blasfeo}.so > libraries.sha256
printf '%s\n' "$threads" > solver-threads
printf 'ACADOS_SOURCE_DIR=%q AIRVLA_MPC_CACHE=%q OMP_WAIT_POLICY=PASSIVE\n' "$dest" "$dest/airvla-cache"
