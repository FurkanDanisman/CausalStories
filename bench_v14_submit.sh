#!/bin/bash
# The eyewitness world (benchmark v9) with all 4 generators, every method (Causal Stories, Per-story prompting C1,
# Causal Map C5, Whole-corpus prompting C6), into grid_v14; then bench_final (Causal Map clustering, Steps 5-6 with the
# same-name rule, the judge, packs, commit + push) as a dependent job. Run on the login node (it only submits jobs):
#   bash bench_v14_submit.sh
set -euo pipefail
cd "$(dirname "$0")"
X=--exclude=kn133,kn036,kn101
COMMON="DEC=llm,GRID=grid_v14,TEXTS_TAG=v9,WORLDS=eyewitness,METHODS=ours+C1+C5+C6,K=8"
J=""
for G in gemma qwen llama70 gptoss; do
  EXTRA=""; [ $G = gptoss ] && EXTRA=",OR_REASONING=low"           # gpt-oss reasons before every answer
  id=$(sbatch --parsable $X --export=ALL,GEN=$G,$COMMON$EXTRA bench_run.sbatch); J="$J:$id"; echo "run $G: job $id"
done
id=$(sbatch --parsable $X --dependency=afterany$J --export=ALL,GRID=grid_v14,STORIES=stories_v9,PUSH=1 bench_final.sbatch)
echo "final (clustering, matrix, judge, push): job $id, after${J//:/ }"
