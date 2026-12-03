#!/usr/bin/env bash
# Build nccl_triton against the NCCL that torch uses (the venv's, 2.29.3):
#
#   ./build.sh bitcode   nccl_triton_sm80.bc and nccl_triton_sm90.bc (clang)
#   ./build.sh host      libnccl_triton_host.so (nvcc)
#   ./build.sh           both
#
# The bitcode is portable: build it here and copy it to MareNostrum 5. It
# needs a clang with CUDA support and a CUDA 12 toolkit for clang's CUDA
# wrapper headers (CUDA 13 dropped ones it includes): CLANG and CLANG_CUDA
# override the defaults. Flush-to-zero matches the nvvm-reflect-ftz module
# flag Triton sets (LLVM refuses to link differing overrides); the wrappers
# do no floating-point math. Build the host library on each machine (on
# MareNostrum 5, source ../mn5/env.sh first).
set -euo pipefail
cd "$(dirname "$0")"
WHAT=${1:-all}
NCCL=${NCCL:-$(cd ../../.. && pwd)/.venv/lib/python3.12/site-packages/nvidia/nccl}
[[ -d $NCCL ]] || NCCL=$ABOLETH/.venv/lib/python3.12/site-packages/nvidia/nccl

if [[ $WHAT == bitcode || $WHAT == all ]]; then
  CLANG=${CLANG:-clang-20}
  CLANG_CUDA=${CLANG_CUDA:-/opt/nvidia/hpc_sdk/Linux_x86_64/23.9/cuda/12.2}
  # The HPC SDK keeps cuRAND's headers, which clang's wrapper includes, apart.
  MATH=$(dirname "$(dirname "$CLANG_CUDA")")/math_libs/$(basename "$CLANG_CUDA")/include
  for arch in 80 90; do
    "$CLANG" -x cuda --cuda-device-only --cuda-gpu-arch=sm_$arch \
      --cuda-path="$CLANG_CUDA" -Wno-unknown-cuda-version -std=gnu++17 -O2 \
      -fgpu-flush-denormals-to-zero \
      -emit-llvm -c -I"$NCCL/include" -I"$MATH" \
      nccl_triton.cu -o nccl_triton_sm$arch.bc
    echo "built $(pwd)/nccl_triton_sm$arch.bc"
  done
fi

if [[ $WHAT == host || $WHAT == all ]]; then
  NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
  "$NVCC" -std=c++17 -O2 -shared -Xcompiler -fPIC -I"$NCCL/include" \
    nccl_host.cu -o libnccl_triton_host.so \
    -L"$NCCL/lib" -Xlinker -l:libnccl.so.2 -Xlinker -rpath -Xlinker "$NCCL/lib"
  echo "built $(pwd)/libnccl_triton_host.so"
fi
