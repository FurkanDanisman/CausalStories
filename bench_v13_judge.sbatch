#!/bin/bash
#SBATCH --account=aip-rgrosse
#SBATCH --job-name=bench-v13-judge
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=bench-v13-judge-%j.out
# After the four bench_v13.sbatch jobs: Steps 5-6 with the same-name rule (run.py --mode matrix) for every v13 run,
# then the judge at every cut and the packs (bench_rejudge.sbatch, GRIDS=grid_v13), then commit and push the packs.
# If a v13 run has not finished connect yet and a v13 job (or its requeued bench-run round) is still queued, this job
# submits itself again 20 minutes later and stops.
#   sbatch --exclude=kn133,kn036,kn101 bench_v13_judge.sbatch
#   GENS: the generators to wait for and judge (default all four; '+' between names), e.g. GENS=gemma+qwen+gptoss now
#   and GENS=llama70 later; runs of other generators are left as they are.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
GENS=${GENS:-gemma+qwen+llama70+gptoss}; GENS=${GENS//+/ }
missing=0
for W in mental_health addiction; do for G in $GENS; do
  [ -f grid_v13/${W}__${G}__llm/.done_connect ] || { echo "--- not finished: grid_v13/${W}__${G}__llm"; missing=1; }
done; done
if [ $missing = 1 ]; then
  if squeue -u "$USER" -h -o "%j" | grep -q '^bench-v13$\|^bench-run$'; then
    echo "########## v13 jobs still queued or running: submitting this job again in 20 minutes"
    sbatch --exclude=kn133,kn036,kn101 --begin=now+20minutes --export=ALL,GENS=${GENS// /+} bench_v13_judge.sbatch
  else
    echo "!!! a v13 run is unfinished and no v13 job is queued: check the bench-v13-*.out / bench-run-*.out logs"
  fi
  exit 0
fi
for R in $(for G in $GENS; do ls -d grid_v13/*__${G}__llm 2>/dev/null; done); do
  [ -f "$R/.done_matrix" ] && continue
  python run.py --mode matrix --graphs-glob "$R/*__gemma-kev.chain.json" --outdir "$R" > "$R/matrix.log" 2>&1 \
    && touch "$R/.done_matrix" && echo "--- $R: matrix done" || echo "!!! $R: matrix failed (see $R/matrix.log)"
done
export GRIDS=grid_v13 STORIES=stories_v9          # addiction exists only in v9; mental_health.json there = v8
bash bench_rejudge.sbatch
git add -f results_cluster/grid_v13 && git commit -q -m "v13: Causal Stories rerun from grouping on, judged" \
  && timeout 300 git push && echo "########## v13 results pushed" \
  || echo "!!! commit or push failed: run on the login node: git add -f results_cluster/grid_v13 && git commit -m 'v13: judged' && git push"
