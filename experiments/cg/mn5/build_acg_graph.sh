#!/bin/bash
# Build the SC'26 artifact's aCG with acg-bicgstab-graph.patch, which adds
# the solver acg-pipelined-bicgstab-rr-graph: aCG's pipelined BiCGStab with
# residual replacement, with each iteration and each replacement replayed as
# a CUDA graph. Everything else in the binary is the artifact's. With
# ACG_SRC set, the aCG source tree there is built instead, without that
# patch (an aCG that has its own acg-pipelined-bicgstab-rr-graph).
#
# This follows the artifact's scripts/marenostrum5/build-acg-cuda.sh: the
# same environment (NVHPC 25.5, CUDA 12.9), flags and marenostrum5.patch,
# applied to a copy of the artifact's src/aCG. The artifact is only read;
# the copy, the build and the binary go to $DEST (default
# $WORK/acg-graph), the binary to $DEST/bin/acg-cuda.
#
# Usage, on a MareNostrum 5 accelerated-partition login node:
#   experiments/cg/mn5/build_acg_graph.sh
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK=${WORK:-/gpfs/scratch/etur02/koc037305/cg-scaling}
ARTIFACT=${ARTIFACT:-/gpfs/scratch/etur02/koc037305/sc26-artifact-v4}
DEST=${DEST:-$WORK/acg-graph}

# The packages the artifact's binary was built with (its build.log finds
# METIS there; ~/pkgs holds a copy whose PETSc points at another project).
export ACG_PKGS_DIR=${ACG_PKGS_DIR:-/gpfs/projects/etur02/sekmekcibasi/pkgs}

cd "$ARTIFACT"
. scripts/marenostrum5/envsetup-marenostrum5.sh --force

SRC_DIR=$DEST/src
BUILD_DIR=$DEST/build
rm -rf "$SRC_DIR" "$BUILD_DIR"
mkdir -p "$SRC_DIR" "$DEST/bin"
cp -R "${ACG_SRC:-src/aCG}/." "$SRC_DIR"
patch -d "$SRC_DIR" -p1 < scripts/marenostrum5/marenostrum5.patch
[[ -n ${ACG_SRC:-} ]] || patch -d "$SRC_DIR" -p1 < "$HERE/acg-bicgstab-graph.patch"

CC=nvc cmake -S "$SRC_DIR/cuda" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE= \
    -DCMAKE_C_FLAGS=-w \
    -DCMAKE_CUDA_FLAGS=-w
cmake --build "$BUILD_DIR" -j 16

cp "$BUILD_DIR/acg-cuda" "$DEST/bin/acg-cuda"
echo "installed $DEST/bin/acg-cuda"
