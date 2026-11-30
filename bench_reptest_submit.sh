#!/bin/bash
# Repeatability test: the full pipeline of every method (Causal Stories, Per-story prompting C1, Causal Map C5,
# Whole-corpus prompting C6) with Gemma on mental health, twice with identical settings (temperature 0), into
# grid_rep1 and grid_rep2; then bench_final for each (clustering, matrix, judge, push), the second after the first.
# Comparing the two runs shows how far temperature-0 answers vary between runs. Run on the login node:
#   bash bench_reptest_submit.sh
set -euo pipefail
cd "$(dirname "$0")"
X=--exclude=kn133,kn036,kn101
COMMON="GEN=gemma,DEC=llm,TEXTS_TAG=v9,WORLDS=mental_health,METHODS=ours+C1+C5+C6,K=8"
r1=$(sbatch --parsable $X --export=ALL,$COMMON,GRID=grid_rep1 bench_run.sbatch); echo "run 1: job $r1"
r2=$(sbatch --parsable $X --export=ALL,$COMMON,GRID=grid_rep2 bench_run.sbatch); echo "run 2: job $r2"
f1=$(sbatch --parsable $X --dependency=afterany:$r1:$r2 --export=ALL,GRID=grid_rep1,STORIES=stories_v9,PUSH=1 bench_final.sbatch); echo "final 1: job $f1"
f2=$(sbatch --parsable $X --dependency=afterany:$f1 --export=ALL,GRID=grid_rep2,STORIES=stories_v9,PUSH=1 bench_final.sbatch); echo "final 2: job $f2"
