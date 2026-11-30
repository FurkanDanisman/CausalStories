#!/bin/bash
# Per-story prompting (C1) and Causal Map (C5) again, now told to include participants (baselines.py, PARTICIPANTS),
# for all three v9 worlds and all 4 generators, into grid_v15; then bench_final (Causal Map clustering, judge,
# packs, commit + push) as a dependent job. Run on the login node (it only submits jobs):
#   bash bench_v15_submit.sh
set -euo pipefail
cd "$(dirname "$0")"
X=--exclude=kn133,kn036,kn101
COMMON="DEC=llm,GRID=grid_v15,TEXTS_TAG=v9,WORLDS=mental_health+addiction+eyewitness,METHODS=C1+C5,K=8"
J=""
for G in gemma qwen llama70 gptoss; do
  EXTRA=""; [ $G = gptoss ] && EXTRA=",OR_REASONING=low"
  id=$(sbatch --parsable $X --export=ALL,GEN=$G,$COMMON$EXTRA bench_run.sbatch); J="$J:$id"; echo "C1 + C5 with $G: job $id"
done
id=$(sbatch --parsable $X --dependency=afterany$J --export=ALL,GRID=grid_v15,STORIES=stories_v9,PUSH=1 bench_final.sbatch)
echo "final (clustering, judge, push): job $id, after${J//:/ }"
