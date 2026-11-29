#!/bin/bash
#SBATCH --account=aip-rgrosse
#SBATCH --job-name=bench-v13-judge
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=bench-v13-judge-%j.out
# After the four bench_v13.sbatch jobs: Steps 5-6 with the same-name rule (run.py --mode matrix) for every finished
# v13 run, then the judge at every cut and the packs (bench_rejudge.sbatch, GRIDS=grid_v13).
#   sbatch --exclude=kn133,kn036,kn101 bench_v13_judge.sbatch
#   then: git add results_cluster/grid_v13 && git commit -m "v13: judged" && git push
set -uo pipefail
source .venv/bin/activate
for R in grid_v13/*__llm; do
  [ -f "$R/.done_connect" ] || { echo "--- skip $R (connect not finished)"; continue; }
  [ -f "$R/.done_matrix" ] && continue
  python run.py --mode matrix --graphs-glob "$R/*__gemma-kev.chain.json" --outdir "$R" > "$R/matrix.log" 2>&1 \
    && touch "$R/.done_matrix" && echo "--- $R: matrix done" || echo "!!! $R: matrix failed (see $R/matrix.log)"
done
export GRIDS=grid_v13 STORIES=stories_v9          # addiction exists only in v9; mental_health.json there = v8
exec bash bench_rejudge.sbatch
