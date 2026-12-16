#!/bin/bash
# Real-data application: Causal Stories with Gemma 4 31B (it also answers the decision questions) on GD3 question 18
# ("What has been the most noticeable change in your daily life, if any, as a result of AI in the past year?",
# English version of every answer), one run per participant profile (gd3_profiles.py), event limit K = 8, into
# grid_gd3; the five profiles run as five parallel jobs. Then bench_gd3_final.sbatch (Steps 5-7, packs, push).
# Run on the login node (it only submits jobs):   bash bench_gd3_submit.sh
set -euo pipefail
cd "$(dirname "$0")"
X=--exclude=kn133,kn036,kn101
J=""
for P in confident_adopters ambivalent_adopters nonregular_optimists skeptical_users intermediate; do
  id=$(sbatch --parsable $X --export=ALL,GEN=gemma,DEC=llm,GRID=grid_gd3,TEXTS_TAG=v1,WORLDS=gd3_q18_$P,METHODS=ours,K=8 bench_run.sbatch)
  J="$J:$id"; echo "$P: job $id"
done
id=$(sbatch --parsable $X --dependency=afterany$J bench_gd3_final.sbatch); echo "final (Steps 5-7, packs, push): job $id"
