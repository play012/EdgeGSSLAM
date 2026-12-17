#!/bin/bash
# Builds the native part of EdgeGSSLAM inside the active conda environment:
#   1. g2o, FBoW and stella_vslam (pinned versions) -> third_party/install
#   2. the pybind11 bridge                          -> edgegsslam/stella_py*.so
#
# Usage:  conda activate EdgeGSSLAM && scripts/build.sh
# An existing stella_vslam install can be reused instead of step 1:
#         STELLA_INSTALL=/path/to/install scripts/build.sh
set -euo pipefail

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "Activate the conda environment first: conda activate EdgeGSSLAM" >&2
  exit 1
fi
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TP=$ROOT/third_party
JOBS=${JOBS:-$(nproc)}

G2O_VERSION=20230223_git
FBOW_COMMIT=c6e3c29
STELLA_COMMIT=e445b54

# conda's libraries only: system copies of Eigen / SuiteSparse / OpenCV must not mix in
COMMON=(-G Ninja -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_IGNORE_PREFIX_PATH=/usr -DCMAKE_IGNORE_PATH=/usr/include/suitesparse)

fetch() {  # fetch <url> <dir> <ref>
  if [[ ! -d "$2/.git" ]]; then
    git clone --quiet "$1" "$2"
  fi
  git -C "$2" fetch --quiet --tags origin
  git -C "$2" checkout --quiet "$3"
}

if [[ -z "${STELLA_INSTALL:-}" ]]; then
  STELLA_INSTALL=$TP/install
  if [[ ! -f "$STELLA_INSTALL/lib/cmake/stella_vslam/stella_vslamConfig.cmake" ]]; then
    mkdir -p "$TP"
    DEPS=("${COMMON[@]}" -DCMAKE_INSTALL_PREFIX="$STELLA_INSTALL"
          -DCMAKE_PREFIX_PATH="$STELLA_INSTALL;$CONDA_PREFIX"
          -DCMAKE_INSTALL_RPATH="$STELLA_INSTALL/lib;$CONDA_PREFIX/lib"
          -DCMAKE_BUILD_RPATH="$STELLA_INSTALL/lib;$CONDA_PREFIX/lib")

    echo "== g2o $G2O_VERSION"
    fetch https://github.com/RainerKuemmerle/g2o.git "$TP/g2o" "$G2O_VERSION"
    cmake -S "$TP/g2o" -B "$TP/g2o/build" "${DEPS[@]}" -DBUILD_SHARED_LIBS=ON -DBUILD_UNITTESTS=OFF \
      -DG2O_USE_CHOLMOD=OFF -DG2O_USE_CSPARSE=ON -DG2O_USE_OPENGL=OFF -DCMAKE_DISABLE_FIND_PACKAGE_OpenGL=ON \
      -DG2O_USE_OPENMP=OFF -DG2O_BUILD_APPS=OFF -DG2O_BUILD_EXAMPLES=OFF -DG2O_BUILD_LINKED_APPS=OFF
    cmake --build "$TP/g2o/build" -j"$JOBS" && cmake --install "$TP/g2o/build"
    # g2o is built without OpenGL, but its installed config still asks for it
    sed -i 's/^find_dependency(OpenGL)/# find_dependency(OpenGL)/' "$STELLA_INSTALL/lib/cmake/g2o/g2oConfig.cmake"

    echo "== FBoW $FBOW_COMMIT"
    fetch https://github.com/stella-cv/FBoW.git "$TP/FBoW" "$FBOW_COMMIT"
    cmake -S "$TP/FBoW" -B "$TP/FBoW/build" "${DEPS[@]}" -DBUILD_TESTS=OFF -DUSE_AVX=ON
    cmake --build "$TP/FBoW/build" -j"$JOBS" && cmake --install "$TP/FBoW/build"

    echo "== stella_vslam $STELLA_COMMIT"
    fetch https://github.com/stella-cv/stella_vslam.git "$TP/stella_vslam" "$STELLA_COMMIT"
    git -C "$TP/stella_vslam" submodule update --init --recursive --quiet
    cmake -S "$TP/stella_vslam" -B "$TP/stella_vslam/build" "${DEPS[@]}" -Dg2o_DIR="$STELLA_INSTALL/lib/cmake/g2o"
    cmake --build "$TP/stella_vslam/build" -j"$JOBS" && cmake --install "$TP/stella_vslam/build"
  else
    echo "== stella_vslam already built in $STELLA_INSTALL"
  fi
fi

echo "== bridge (stella_vslam from $STELLA_INSTALL)"
cmake -S "$ROOT/bridge" -B "$ROOT/bridge/build" "${COMMON[@]}" \
  -DCMAKE_PREFIX_PATH="$STELLA_INSTALL;$CONDA_PREFIX" \
  -Dg2o_DIR="$STELLA_INSTALL/lib/cmake/g2o" \
  -DPython_EXECUTABLE="$(command -v python)" \
  -DCMAKE_BUILD_RPATH="$STELLA_INSTALL/lib;$CONDA_PREFIX/lib" \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$ROOT/edgegsslam"
cmake --build "$ROOT/bridge/build" -j"$JOBS"
echo "== done: $(ls "$ROOT"/edgegsslam/stella_py*.so)"
