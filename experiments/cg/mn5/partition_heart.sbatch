#!/usr/bin/env bash
#SBATCH --job-name=heart-partition
#SBATCH --account=etur02
#SBATCH --qos=acc_debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --time=02:00:00

# Split heart12 (139.6M rows, 1.14G stored nonzeros, symmetric) into the
# per-rank pieces cg_dist.py reads, for each of PARTS (default
# "32 256 128 64") with the dataset's mtxpartition partitions (a gzipped
# one is unpacked into $HEART first), one after
# another (each read needs about 150 GB; a GPU node for its 512 GB). CPU
# only. The pieces go to $HEART/heart12-parts<N>/, with a log beside them.
# Submit from $CODE (env.sh):
#
#   sbatch --output=$LOGS/%x-%j.out mn5/partition_heart.sbatch
set -uo pipefail
source "$SLURM_SUBMIT_DIR/mn5/env.sh"
cd "$CODE"
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST: parts ${PARTS:-32 256 128 64}"
mkdir -p "$HEART"
for n in ${PARTS:-32 256 128 64}; do
  parts=$(printf "%s/heart12_uniform_backward_dt0100_fe_A_rcm_%04d_parts.mtx" \
    "$CARDIAC/partitions" "$n")
  if [[ ! -f $parts ]]; then
    gunzip -c "$parts.gz" > "$HEART/${parts##*/}" || { echo "no $parts(.gz)"; continue; }
    parts=$HEART/${parts##*/}
  fi
  /usr/bin/time -v python partition.py "$HEART_MATRIX" "$parts" \
    --out "$HEART/heart12-parts$n" > "$HEART/heart12-parts$n.log" 2>&1
  echo "parts=$n exit $?: $(grep -hE '^matrix=|split into|checked in' "$HEART/heart12-parts$n.log" | tr '\n' ' ')"
  grep -h "Maximum resident" "$HEART/heart12-parts$n.log"
done
du -sh "$HEART"/heart12-parts*/
echo "=== done ($(date +%T))"
