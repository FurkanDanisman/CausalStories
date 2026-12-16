#!/bin/bash
# Decision-model comparison (bench_dec.sbatch): one job per open decision model, same world (addiction), same Gemma
# nodes; then bench_final.sbatch on grid_dec (Steps 5-6 with the same-name rule, the judge's node matching, packs,
# push). bench_final waits by itself for the run jobs of grid_dec (it resubmits itself after them).
# First, once, on the login node:   bash decision_models_setup.sh
# Smoke test (first 2 stories, no closing job):   N=2 bash bench_dec_submit.sh
# Full comparison:                                bash bench_dec_submit.sh            (DECS="kev9b clef-flash" for a subset)
set -euo pipefail
cd "$(dirname "$0")"
X=--exclude=kn133,kn036,kn101; G=grid_dec${N:+_smoke}
for D in ${DECS:-kev9b clef-flash elephant1}; do
  id=$(sbatch --parsable $X --export=ALL,GRID=$G,DEC=$D${N:+,N=$N} bench_dec.sbatch); echo "$D: job $id"
done
[ -n "${N:-}" ] && { echo "smoke test: no closing job"; exit 0; }
id=$(sbatch --parsable $X --begin=now+30minutes --export=ALL,GRID=$G,STORIES=stories_v9,PUSH=1 bench_final.sbatch); echo "final (matrix, judge, packs, push): job $id"
