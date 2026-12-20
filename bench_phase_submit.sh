#!/bin/bash
# Our method on ONE world as phased jobs (bench_phase.sbatch, CHAIN=1). Only the first phase is submitted here; each
# phase starts the next itself once its work is finished (no Slurm dependency), and every job continues itself
# after a time limit:
#   a: SHARDS jobs (node extraction + chain walk)  ->  b: 1 job (grouping + names)
#   ->  c: SHARDS jobs (did it happen, implied, connect)  ->  FINAL
# With FROM=<run dir> the nodes and story graphs are copied from that run and the chain starts at phase b.
#   WORLD=asrs_nmac_ifr GRID=grid_asrs TEXTS_TAG=v1 TIME_B=06:00:00 TIME_C=06:00:00 FINAL=bench_asrs_final.sbatch bash bench_phase_submit.sh
#   WORLD, GRID required; GEN (gemma), DEC (llm), TEXTS_TAG (v9), STORIES (stories_v9), SHARDS (4), K (8)
#   TIME_A, TIME_B, TIME_C: time limit of a job of that phase (default 03:00:00); MAX_ROUNDS: continuations per job (5)
#   STOP_AFTER=b: the chain ends after grouping + names (no did it happen, implied, connect)
#   FINAL: closing job (bench_final.sbatch: benchmark judge; bench_asrs_final.sbatch: matrix, pack, push, no judge)
set -euo pipefail
WORLD=${WORLD:?WORLD}; GRID=${GRID:?GRID}; GEN=${GEN:-gemma}; DEC=${DEC:-llm}; SHARDS=${SHARDS:-4}
TEXTS_TAG=${TEXTS_TAG:-v9}; STORIES=${STORIES:-stories_v9}; K=${K:-8}; FROM=${FROM:-}; MAX_ROUNDS=${MAX_ROUNDS:-5}
TIME_A=${TIME_A:-03:00:00}; TIME_B=${TIME_B:-03:00:00}; TIME_C=${TIME_C:-03:00:00}; FINAL=${FINAL:-bench_final.sbatch}
X="--exclude=${EXCLUDE:-kn133,kn036,kn101,kn125}"
E="ALL,CHAIN=1,ROUND=1,WORLD=$WORLD,GRID=$GRID,GEN=$GEN,DEC=$DEC,TEXTS_TAG=$TEXTS_TAG,K=$K,SHARDS=$SHARDS,FROM=$FROM,FINAL=$FINAL"
E="$E,STORIES=$STORIES,TIME_A=$TIME_A,TIME_B=$TIME_B,TIME_C=$TIME_C,MAX_ROUNDS=$MAX_ROUNDS,STOP_AFTER=${STOP_AFTER:-}"
if [ -z "$FROM" ]; then
  for i in $(seq 0 $(( SHARDS - 1 ))); do
    echo "a shard $i/$SHARDS: job $(sbatch --parsable $X --time=$TIME_A --export=$E,PHASE=a,SHARD=$i/$SHARDS bench_phase.sbatch)"; done
  echo "the last phase-a job to finish submits phase b, which submits the $SHARDS phase-c jobs, the last of which submits $FINAL"
else
  echo "b (grouping, names): job $(sbatch --parsable $X --time=$TIME_B --export=$E,PHASE=b,SHARD= bench_phase.sbatch)"
  echo "phase b submits the $SHARDS phase-c jobs, the last of which submits $FINAL"
fi
