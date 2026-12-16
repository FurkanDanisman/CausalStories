#!/bin/bash
# Real-data application 2: Causal Stories with Gemma 4 31B (it also answers the decision questions) on NASA ASRS near
# midair collision reports (asrs_nmac_groups.py), two groups by the reporting aircraft's flight rules: ifr (1,061
# reports) and vfr (1,658); event limit K = 8; into grid_asrs; the two groups run as two parallel jobs. Then
# bench_asrs_final.sbatch (Steps 5-7, packs, push), submitted to start in 3 hours; it checks itself whether both runs
# are done and otherwise resubmits itself 20 minutes later (no Slurm dependency).
# Timing test first (first N reports per group):   N=30 bash bench_asrs_submit.sh
# Run on the login node (it only submits jobs):     bash bench_asrs_submit.sh
set -euo pipefail
cd "$(dirname "$0")"
X=--exclude=kn133,kn036,kn101
for P in ifr vfr; do
  id=$(sbatch --parsable $X --export=ALL,GEN=gemma,DEC=llm,GRID=grid_asrs${N:+_n$N},TEXTS_TAG=v1,WORLDS=asrs_nmac_$P,METHODS=ours,K=8${N:+,N=$N} bench_run.sbatch)
  echo "$P: job $id"
done
[ -n "${N:-}" ] && { echo "timing test: no closing job"; exit 0; }
id=$(sbatch --parsable $X --begin=now+3hours bench_asrs_final.sbatch); echo "final (Steps 5-7, packs, push): job $id"
