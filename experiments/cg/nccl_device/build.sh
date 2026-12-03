#!/usr/bin/env bash
# Build devapi_test against the NCCL that torch uses (the venv's, 2.29.3):
#
#   ./build.sh [ARCH]      ARCH: sm_80 (A100, default) or sm_90 (H100)
#
# Needs nvcc and an MPI (mpicc's flags are used). On MareNostrum 5, source
# ../mn5/env.sh first.
set -euo pipefail
cd "$(dirname "$0")"
ARCH=${1:-sm_80}
NCCL=${NCCL:-$(cd ../../.. && pwd)/.venv/lib/python3.12/site-packages/nvidia/nccl}
[[ -d $NCCL ]] || NCCL=$ABOLETH/.venv/lib/python3.12/site-packages/nvidia/nccl
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
# Open MPI's include and library directories, without the gcc-only flags
# (-pthread, -Wl,...) that nvcc rejects.
MPI_INC=$(for d in $(mpicc --showme:incdirs); do printf -- '-I%s ' "$d"; done)
MPI_LIB=$(for d in $(mpicc --showme:libdirs); do printf -- '-L%s -Xlinker -rpath -Xlinker %s ' "$d" "$d"; done)
MPI_LIB+=$(for l in $(mpicc --showme:libs); do printf -- '-l%s ' "$l"; done)
"$NVCC" -std=c++17 -O2 -arch="$ARCH" -I"$NCCL/include" $MPI_INC \
  devapi_test.cu -o devapi_test \
  -L"$NCCL/lib" -Xlinker -l:libnccl.so.2 -Xlinker -rpath -Xlinker "$NCCL/lib" $MPI_LIB
echo "built $(pwd)/devapi_test for $ARCH with $("$NVCC" --version | tail -1)"
