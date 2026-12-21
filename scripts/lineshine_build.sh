#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Auto-source Shenzhen LineShine official HPCKit (BiSheng clang++ + HMPI) if present
HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  echo "[he2e_build] Sourcing official HPCKit environment: $HPCKIT_ENV"
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

mkdir -p bin
ARCH="$(uname -m)"

if [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]]; then
  CXX="${CXX:-clang++}"
  MPICXX="${MPICXX:-mpicxx}"
  ARCH_FLAGS="-march=armv8-a+sve"
else
  CXX="${CXX:-g++}"
  MPICXX="${MPICXX:-mpicxx}"
  ARCH_FLAGS="-march=native"
fi

CXXFLAGS="-std=c++17 -O3 ${ARCH_FLAGS} -fcx-limited-range -fopenmp -Wall -Wextra -Iinclude"
echo "[he2e_build] HostArch=${ARCH} CXX=${CXX} FLAGS='${CXXFLAGS}'"

"$CXX" $CXXFLAGS src/qprop2e_ellip_core.cpp src/main_2e_ellip.cpp -o bin/qprop2e_ellip -lm
"$CXX" $CXXFLAGS src/qprop1e_core.cpp src/main_1e.cpp -o bin/qprop1e -lm

if command -v "$MPICXX" >/dev/null 2>&1; then
  echo "[he2e_build] Building hybrid MPI+OpenMP targets with ${MPICXX}"
  "$MPICXX" $CXXFLAGS -DUSE_MPI src/qprop2e_ellip_core.cpp src/main_2e_ellip.cpp -o bin/qprop2e_ellip_mpi -lm
  "$MPICXX" $CXXFLAGS -DUSE_MPI src/qprop1e_core.cpp src/main_1e.cpp -o bin/qprop1e_mpi -lm
else
  echo "[he2e_build] Note: ${MPICXX} not found on this host (non-MPI targets built cleanly)."
fi

echo "[he2e_build] Build complete:"
ls -lh bin/
