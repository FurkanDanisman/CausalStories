#!/bin/bash
# Grouping in choice form (merge-choice) on every reported benchmark run (3 worlds x 4 generators, the generator also
# the decision model): each run reuses the nodes and story graphs of its reported run (addiction, mental health:
# grid_v13; eyewitness: grid_v14) and runs grouping, names, did it happen, implied and connect in one job
# (bench_phase.sbatch PHASE=bc, no influence questions), into grid_choice; then bench_final (matrix, judge, pack,
# push) after all of them (afterany: a failed run is skipped by bench_final, the others are still judged).
# Run on the login node:   bash bench_choice_submit.sh          (SKIP="mental_health:gemma" by default: already done)
#   ONLY="addiction:qwen eyewitness:gemma": just these runs;  GRID: output folder (default grid_choice)
set -euo pipefail
cd "$(dirname "$0")"
X=--exclude=kn133,kn036,kn101,kn125   # kn125: /cvmfs unreadable on 2026-12-18
SKIP=${SKIP:-mental_health:gemma}; ONLY=${ONLY:-}; GRID=${GRID:-grid_choice}
J=""
for W in addiction mental_health eyewitness; do
  SRC=grid_v13; [ $W = eyewitness ] && SRC=grid_v14
  for G in gemma qwen llama70 gptoss; do
    [[ " $SKIP " == *" $W:$G "* ]] && { echo "skip $W $G"; continue; }
    [ -n "$ONLY" ] && [[ " $ONLY " != *" $W:$G "* ]] && continue
    EXTRA=""; [ $G = gptoss ] && EXTRA=",OR_REASONING=low"        # gpt-oss reasons before every answer
    id=$(sbatch --parsable $X --export=ALL,PHASE=bc,WORLD=$W,GEN=$G,DEC=llm,GRID=$GRID,TEXTS_TAG=v9,K=8,FROM=$SRC/${W}__${G}__llm$EXTRA bench_phase.sbatch)
    J="$J:$id"; echo "$W $G: job $id"
  done
done
id=$(sbatch --parsable $X --dependency=afterany$J --export=ALL,GRID=$GRID,STORIES=stories_v9,PUSH=1 bench_final.sbatch)
echo "final (matrix, judge, push): job $id"
