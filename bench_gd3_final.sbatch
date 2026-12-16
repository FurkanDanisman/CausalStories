#!/bin/bash
#SBATCH --account=aip-rgrosse
#SBATCH --job-name=bench-gd3-final
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=bench-gd3-final-%j.out
# After the five GD3 profile runs (bench_gd3_submit.sh): Steps 5-7 with the same-name rule (run.py --mode matrix) for
# every run, then packs (results_cluster/grid_gd3), commit and push. No judge: real answers have no true world.
# If a run has not finished connect and a run job (or its requeued round) is still queued, this job submits itself
# again 20 minutes later and stops.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
missing=0
for P in confident_adopters ambivalent_adopters nonregular_optimists skeptical_users intermediate; do
  [ -f grid_gd3/gd3_q18_${P}__gemma__llm/.done_connect ] || { echo "--- not finished: $P"; missing=1; }
done
if [ $missing = 1 ]; then
  if squeue -u "$USER" -h -o "%j" | grep -q '^bench-run$'; then
    echo "########## run jobs still queued or running: submitting this job again in 20 minutes"
    sbatch --exclude=kn133,kn036,kn101 --begin=now+20minutes bench_gd3_final.sbatch
  else
    echo "!!! a run is unfinished and no run job is queued: check the bench-run-*.out logs"
  fi
  exit 0
fi
for R in grid_gd3/*__llm; do
  [ -f "$R/.done_matrix" ] && continue
  python run.py --mode matrix --graphs-glob "$R/*__gemma-kev.chain.json" --outdir "$R" > "$R/matrix.log" 2>&1 \
    && touch "$R/.done_matrix" && echo "--- $R: matrix done" || echo "!!! $R: matrix failed (see $R/matrix.log)"
done
GRID=grid_gd3 bash bench_pack.sh | tail -1
git add -f results_cluster/grid_gd3 && git commit -q -m "grid_gd3: GD3 q18 profiles, Causal Stories with Gemma" && timeout 300 git push \
  && echo "########## grid_gd3 results pushed" \
  || echo "!!! push failed: on the login node: git add -f results_cluster/grid_gd3 && git commit -m 'grid_gd3' && git push"
