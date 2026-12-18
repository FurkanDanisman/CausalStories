#!/bin/bash
# Submits our method on ONE world as phased jobs (bench_phase.sbatch), each phase after the previous one (afterok):
#   a: SHARDS jobs (node extraction + chain walk)  ->  b: 1 job (grouping in choice form + names)
#   ->  c: SHARDS jobs (did it happen, implied, connect)  ->  bench_final.sbatch (matrix, judge, pack, push)
# With FROM=<run dir> the nodes and story graphs are copied from that run and phase a is skipped.
#   WORLD=mental_health GRID=grid_choice FROM=grid_v13/mental_health__gemma__llm bash bench_phase_submit.sh
#   WORLD, GRID required; GEN (gemma), DEC (llm), TEXTS_TAG (v9), STORIES (stories_v9), SHARDS (4), K (8)
set -euo pipefail
WORLD=${WORLD:?WORLD}; GRID=${GRID:?GRID}; GEN=${GEN:-gemma}; DEC=${DEC:-llm}; SHARDS=${SHARDS:-4}
TEXTS_TAG=${TEXTS_TAG:-v9}; STORIES=${STORIES:-stories_v9}; K=${K:-8}; FROM=${FROM:-}
X="--exclude=${EXCLUDE:-kn133,kn036,kn101}"
E="ALL,WORLD=$WORLD,GRID=$GRID,GEN=$GEN,DEC=$DEC,TEXTS_TAG=$TEXTS_TAG,K=$K${FROM:+,FROM=$FROM}"
dep=""
if [ -z "$FROM" ]; then
  ids=""; for i in $(seq 0 $(( SHARDS - 1 ))); do
    j=$(sbatch --parsable $X --export=$E,PHASE=a,SHARD=$i/$SHARDS bench_phase.sbatch); ids="$ids:$j"; echo "a shard $i/$SHARDS: job $j"; done
  dep="--dependency=afterok$ids"
fi
b=$(sbatch --parsable $X $dep --export=$E,PHASE=b bench_phase.sbatch); echo "b (grouping, names): job $b"
ids=""; for i in $(seq 0 $(( SHARDS - 1 ))); do
  j=$(sbatch --parsable $X --dependency=afterok:$b --export=$E,PHASE=c,SHARD=$i/$SHARDS bench_phase.sbatch); ids="$ids:$j"; echo "c shard $i/$SHARDS: job $j"; done
f=$(sbatch --parsable $X --dependency=afterok$ids --export=ALL,GRID=$GRID,STORIES=$STORIES,PUSH=1 bench_final.sbatch); echo "final (matrix, judge, push): job $f"
