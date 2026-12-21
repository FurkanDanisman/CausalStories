#!/bin/bash
#SBATCH --account=aip-rgrosse
#SBATCH --job-name=bench-asrs-final
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=bench-asrs-final-%j.out
# After the two ASRS near midair collision runs (bench_asrs_submit.sh): Steps 5-7 with the same-name rule (run.py --mode matrix) for
# every run, then packs (results_cluster/$GRID), commit and push. No judge: real answers have no true world.
# If a run has not finished connect and a run job (or its requeued round) is still queued, this job submits itself
# again 20 minutes later and stops. ONLY=asrs_nmac_ifr (bench_phase_submit.sh FINAL=bench_asrs_final.sbatch): that run, no waiting.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
GRID=${GRID:-grid_asrs}                          # run folder (bench_phase_submit.sh passes it)
source .venv/bin/activate
if [ -n "${ONLY:-}" ]; then                     # chained after one run's phase-c jobs (bench_phase_submit.sh): that run only
  [ -f $GRID/${ONLY}__gemma__llm/.done_connect ] || { echo "!!! $ONLY: connect not done (check the bench-phase-*.out logs)"; exit 1; }
else
missing=0
for P in ifr vfr; do
  [ -f $GRID/asrs_nmac_${P}__gemma__llm/.done_connect ] || { echo "--- not finished: $P"; missing=1; }
done
if [ $missing = 1 ]; then
  if squeue -u "$USER" -h -o "%j" | grep -q '^bench-run$'; then
    echo "########## run jobs still queued or running: submitting this job again in 20 minutes"
    sbatch --exclude=kn133,kn036,kn101 --begin=now+20minutes bench_asrs_final.sbatch
  else
    echo "!!! a run is unfinished and no run job is queued: check the bench-run-*.out logs"
  fi
  exit 0
fi
fi
for R in $GRID/*__llm; do
  [ -f "$R/.done_matrix" ] && continue
  python run.py --mode matrix --graphs-glob "$R/*__gemma-kev.chain.json" --outdir "$R" > "$R/matrix.log" 2>&1 \
    && touch "$R/.done_matrix" && echo "--- $R: matrix done" || echo "!!! $R: matrix failed (see $R/matrix.log)"
done
GRID=$GRID bash bench_pack.sh | tail -1
git add -f results_cluster/$GRID && git commit -q -m "$GRID: ASRS NMAC ${ONLY:-ifr and vfr}, Causal Stories with Gemma" && timeout 300 git push \
  && echo "########## $GRID results pushed" \
  || echo "!!! push failed: on the login node: git add -f results_cluster/$GRID && git commit -m '$GRID' && git push"
