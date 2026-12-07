#!/usr/bin/env bash
# Build nccl_triton against the NCCL that torch uses (the venv's, 2.29.3):
#
#   ./build.sh bitcode   nccl_triton_sm80.bc and nccl_triton_sm90.bc (clang)
#   ./build.sh host      libnccl_triton_host.so (nvcc)
#   ./build.sh           both
#
# The bitcode is portable: build it here and copy it to MareNostrum 5.
# Prefer Triton's bundled clang++ with CUDA >= 12.8 (e.g. /usr/local/cuda) so
# NCCL's DOCA GDAKI headers emit real PTX fence.acquire/fence.release instead
# of the pre-12.8 fallback; CLANG and CLANG_CUDA override the defaults.
# Flush-to-zero matches the nvvm-reflect-ftz module flag Triton sets (LLVM
# refuses to link differing overrides); the wrappers do no FP arithmetic.
# Build the host library on each machine (on MareNostrum 5, source
# ../mn5/env.sh first).
set -euo pipefail
cd "$(dirname "$0")"
WHAT=${1:-all}
REPO=$(cd ../../.. && pwd)
NCCL=${NCCL:-$REPO/.venv/lib/python3.12/site-packages/nvidia/nccl}
[[ -d $NCCL ]] || NCCL=$ABOLETH/.venv/lib/python3.12/site-packages/nvidia/nccl

if [[ $WHAT == bitcode || $WHAT == all ]]; then
  if [[ -z ${CLANG:-} ]]; then
    TRITON_CLANG=$(ls -d "$REPO"/.triton/.triton/llvm/*/bin/clang++ 2>/dev/null | head -n1 || true)
    CLANG=${TRITON_CLANG:-clang-20}
  fi
  if [[ -z ${CLANG_CUDA:-} ]]; then
    if [[ -d /usr/local/cuda/include ]]; then
      CLANG_CUDA=/usr/local/cuda
    else
      CLANG_CUDA=/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/cuda/12.2
    fi
  fi
  EXTRA_INC=()
  # CUDA 13 moved CCCL (<cuda/atomic>) under include/cccl and unbundled cuRAND.
  [[ -d $CLANG_CUDA/include/cccl ]] && EXTRA_INC+=(-I"$CLANG_CUDA/include/cccl")
  CURAND_INC=$(dirname "$NCCL")/curand/include
  [[ -d $CURAND_INC ]] && EXTRA_INC+=(-I"$CURAND_INC")
  MATH=$(dirname "$(dirname "$CLANG_CUDA")")/math_libs/$(basename "$CLANG_CUDA")/include
  [[ -d $MATH ]] && EXTRA_INC+=(-I"$MATH")
  for arch in 80 90; do
    "$CLANG" -x cuda --cuda-device-only --cuda-gpu-arch=sm_$arch \
      --cuda-path="$CLANG_CUDA" --no-cuda-version-check -std=gnu++17 -O2 \
      -fgpu-flush-denormals-to-zero \
      -emit-llvm -c -I"$NCCL/include" "${EXTRA_INC[@]}" \
      nccl_triton.cu -o nccl_triton_sm$arch.bc
    echo "built $(pwd)/nccl_triton_sm$arch.bc (with $CLANG, CUDA $CLANG_CUDA)"
  done
fi

if [[ $WHAT == host || $WHAT == all ]]; then
  NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
  "$NVCC" -std=c++17 -O2 -shared -Xcompiler -fPIC -I"$NCCL/include" \
    nccl_host.cu -o libnccl_triton_host.so \
    -L"$NCCL/lib" -Xlinker -l:libnccl.so.2 -Xlinker -rpath -Xlinker "$NCCL/lib"
  echo "built $(pwd)/libnccl_triton_host.so"
fi
