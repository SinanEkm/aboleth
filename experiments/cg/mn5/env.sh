# Environment for the CG runs on MareNostrum 5 (ACC partition, 4 H100 per
# node). Sourced by the job scripts; see HANDOFF.md and RESULTS.md.

module load gcc/13.2.0 cuda/12.8 openmpi/4.1.5-gcc >/dev/null 2>&1

# The Aboleth checkout in the project folder (mn5/build_aboleth.sbatch),
# whose .venv (torch 2.13, Triton 3.8, NCCL 2.29.3) runs the Triton solvers
# and whose experiments/cg is the code; the scratch work directory with the
# matrices, partitions and the aCG build; outputs and logs in the project
# folder.
PROJECT=${PROJECT:-/gpfs/projects/etur02/sekmekcibasi}
ABOLETH=${ABOLETH:-$PROJECT/aboleth}
WORK=${WORK:-/gpfs/scratch/etur02/koc037305/cg-scaling}
CODE=${CODE:-$ABOLETH/experiments/cg}
ACG=$WORK/acg-build/acg-cuda
MATRICES=$WORK/matrices
# The cardiac dataset (aCG's binary matrices and mtxpartition partitions)
# and heart12's per-rank pieces for the Triton solvers (partition_heart.sbatch).
CARDIAC=${CARDIAC:-/gpfs/scratch/etur02/dataset/cardiacep}
HEART_MATRIX=$CARDIAC/mtxbin32/heart12_uniform_backward_dt0100_fe_A_rcm.mtxbin32
HEART=${HEART:-$PROJECT/matrices/heart12}
RESULTS=${RESULTS:-$PROJECT/cg-results}
LOGS=${LOGS:-$PROJECT/cg-logs}

# aCG links the venv's NCCL, so both solvers use the same NCCL.
NCCL_LIB=$ABOLETH/.venv/lib/python3.12/site-packages/nvidia/nccl/lib
export PATH=$ABOLETH/.venv/bin:$PATH
export LD_LIBRARY_PATH=$NCCL_LIB:$HOME/opt/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
# Open MPI's UCX warns on stdout that it is older than the system's libucp;
# MPI only sets up aCG, NCCL does its communication.
export UCX_LOG_LEVEL=error
