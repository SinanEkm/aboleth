#!/bin/bash
# Build Aboleth on MareNostrum 5 without internet access, as
# repro/bootstrap.sh does, then run its GPU smoke tests.
#
# MN5's login nodes reach neither PyPI nor GitHub, so everything the
# bootstrap would download is copied in first, from a machine where
# repro/bootstrap.sh has run (glibc 2.34 or older for the LLVM binaries;
# MN5 has 2.34):
#   - the source: `git ls-files --recurse-submodules` (Triton submodule included)
#   - .tools/bin/uv and .uv/python/cpython-3.12.13-linux-x86_64-gnu
#   - .triton/.triton (Triton's pinned LLVM, CUDA tools and JSON; Triton's
#     build reuses them when their version.txt matches)
# and the Python packages come from a wheelhouse holding every wheel in
# repro/requirements.freeze.txt (WHEELS, default ~/aboleth-wheelhouse).
#
#   sbatch -A etur02 -q acc_debug -p acc --nodes=1 --ntasks-per-node=1 \
#     --cpus-per-task=80 --gres=gpu:4 --time=02:00:00 \
#     --export=ALL,ROOT=/gpfs/projects/etur02/sekmekcibasi/aboleth \
#     experiments/cg/mn5/build_aboleth.sbatch
#
# STEPS selects "venv triton aboleth smoke" (default: all).
#SBATCH --job-name=aboleth-build
#SBATCH --output=%x-%j.out
set -euo pipefail

ROOT=${ROOT:-/gpfs/projects/etur02/sekmekcibasi/aboleth}
WHEELS=${WHEELS:-$HOME/aboleth-wheelhouse}
JOBS=${JOBS:-${SLURM_CPUS_PER_TASK:-16}}
STEPS=" ${STEPS:-venv triton aboleth smoke} "
BUILD_DIR=$ROOT/build

module load gcc/13.2.0 cuda/12.8 >/dev/null 2>&1
cd "$ROOT"
echo "job ${SLURM_JOB_ID:-local} on $(hostname): steps$STEPS, $JOBS jobs ($(date +%T))"

export UV_PYTHON_INSTALL_DIR=$ROOT/.uv/python
export UV_OFFLINE=1
export UV_CACHE_DIR=$ROOT/.uv/cache
export TRITON_HOME=$ROOT/.triton
UV=$ROOT/.tools/bin/uv
PYTHON=$ROOT/.venv/bin/python
STANDALONE=$ROOT/.uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12

if [[ $STEPS == *" venv "* ]]; then
  echo "=== venv ($(date +%T))"
  "$UV" venv --clear --python "$STANDALONE" "$ROOT/.venv"
  # The freeze file names PyPI and the PyTorch index; --no-index ignores
  # them and takes every pinned wheel from the wheelhouse.
  "$UV" pip sync --python "$PYTHON" --no-index --find-links "$WHEELS" \
    "$ROOT/repro/requirements.freeze.txt"
fi
export PATH=$ROOT/.venv/bin:$PATH

if [[ $STEPS == *" triton "* ]]; then
  echo "=== triton ($(date +%T))"
  # Triton's C++ unit tests fetch googletest from GitHub; Aboleth needs
  # none of them.
  TRITON_APPEND_CMAKE_ARGS="-DTRITON_BUILD_UT=OFF" \
  MAX_JOBS=$JOBS "$ROOT/scripts/build-triton.sh" \
    --source "$ROOT/third_party/triton" \
    --build-dir "$BUILD_DIR/deps/triton-build" \
    --prefix "$BUILD_DIR/deps/triton" \
    --python "$PYTHON" --jobs "$JOBS"
  "$PYTHON" -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, triton.__file__)"
fi

if [[ $STEPS == *" aboleth "* ]]; then
  echo "=== aboleth ($(date +%T))"
  # H100 (sm_90a, the default bitcode target); system rdma-core (mlx5).
  # The NCCL GIN comparison benchmarks need a GIN-capable NCCL install.
  "$ROOT/.venv/bin/cmake" -S "$ROOT" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_MAKE_PROGRAM="$ROOT/.venv/bin/ninja" \
    -DPython_EXECUTABLE="$PYTHON" \
    -DTriton_ROOT="$BUILD_DIR/deps/triton" \
    -DABOLETH_ENABLE_EFA=OFF \
    -DABOLETH_ENABLE_NCCL_GIN_BENCHMARKS=OFF
  "$ROOT/.venv/bin/cmake" --build "$BUILD_DIR" --parallel "$JOBS"
  "$UV" pip install --python "$PYTHON" --no-index --no-build-isolation \
    --no-deps --editable "$ROOT"
fi

if [[ $STEPS == *" smoke "* ]]; then
  echo "=== smoke ($(date +%T))"
  nvidia-smi -L
  "$ROOT/.venv/bin/ctest" --test-dir "$BUILD_DIR" --output-on-failure \
    --timeout 300 -L smoke || echo "smoke tests failed: exit $?"
fi
echo "=== done ($(date +%T))"
