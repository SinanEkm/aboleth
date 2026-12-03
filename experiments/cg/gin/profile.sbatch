#!/usr/bin/env bash
#SBATCH --job-name=gin-profile
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gpus-per-node=4
#SBATCH --time=00:20:00
#SBATCH --output=/gpfs/scratch/etur02/koc037305/cg-scaling/logs/%x-%j.out

# Kernel times of cg_gin.py on GPUS GPUs (MATRIX, default Bump_2911), 500
# iterations, with each node of the CUDA graph traced, one report per rank:
#
#   sbatch --nodes=8 --export=ALL,GPUS=32 gin/profile.sbatch
#
# Then: python gin/kernel_times.py <out>/*.sqlite. Submit from $WORK/code.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"
m=${MATRIX:-Bump_2911}
out=$WORK/results/$m/np$GPUS/profile-gin
mkdir -p "$out"
srun --ntasks="$GPUS" mn5/rank.sh nsys profile --trace=cuda,nvtx \
  --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true \
  -o "$out/gin.%q{SLURM_PROCID}" python cg_gin.py "$MATRICES/$m/parts/$m-parts$GPUS" \
  --b "$MATRICES/$m/b.mtx" --tol 0 --maxiter 500 --nvtx > "$out/gin.log" 2>&1
echo "exit $?: $(grep -h 'ranks=' "$out/gin.log")"
ls "$out"/*.nsys-rep | xargs -P 16 -I{} sh -c \
  'nsys export -t sqlite -f true -o "${1%.nsys-rep}.sqlite" "$1" > /dev/null 2>&1' _ {}
python gin/kernel_times.py "$out"/gin.*.sqlite
