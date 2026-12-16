# Environment for the CG runs on MareNostrum 5 (ACC partition, 4 H100 per
# node). Sourced by the job scripts; see HANDOFF.md and RESULTS.md.

module load gcc/13.2.0 cuda/12.8 openmpi/4.1.5-gcc >/dev/null 2>&1

# The Aboleth checkout whose .venv (torch 2.13, Triton 3.8, NCCL 2.29.3)
# runs the Triton solver, and the work directory with code, matrices,
# partitions, the aCG build and all outputs.
ABOLETH=${ABOLETH:-$HOME/repos/aboleth}
WORK=${WORK:-/gpfs/scratch/etur02/koc037305/cg-scaling}
CODE=${CODE:-$WORK/code}
ACG=$WORK/acg-build/acg-cuda
MATRICES=$WORK/matrices
# Outputs; RESULTS can point elsewhere (e.g. home when scratch is full).
RESULTS=${RESULTS:-$WORK/results}

# aCG links the venv's NCCL, so both solvers use the same NCCL.
NCCL_LIB=$ABOLETH/.venv/lib/python3.12/site-packages/nvidia/nccl/lib
export PATH=$ABOLETH/.venv/bin:$PATH
export LD_LIBRARY_PATH=$NCCL_LIB:$HOME/opt/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
# Open MPI's UCX warns on stdout that it is older than the system's libucp;
# MPI only sets up aCG, NCCL does its communication.
export UCX_LOG_LEVEL=error
