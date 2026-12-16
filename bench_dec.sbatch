#!/bin/bash
#SBATCH --account=aip-rgrosse
#SBATCH --job-name=bench-run
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=bench-dec-%j.out
#SBATCH --signal=B:USR1@600
#
# Decision-model comparison: Causal Stories on ONE world (addiction, stories_v9) with Gemma 4 31B as generator and the
# open decision model DEC answering every decision question (chain walk, grouping, did it happen, connect). All runs
# start from the same extracted nodes: those of the current Gemma run (grid_v12/addiction__gemma__llm, the nodes of
# grid_v13). Everything from the chain walk on is redone with DEC. Gemma as its own decision model (DEC=llm) is the
# reference: grid_v13/addiction__gemma__llm. Submitted by bench_dec_submit.sh; then the same as bench_run.sbatch
# (resumable; requeues itself 10 min before the time limit).
#   sbatch --exclude=kn133,kn036,kn101 --export=ALL,GRID=grid_dec,DEC=clef-flash bench_dec.sbatch   (DEC: kev9b | clef-flash | elephant1)
set -uo pipefail
DEC=${DEC:?DEC}; GRID=${GRID:-grid_dec}; W=addiction
S=grid_v12/${W}__gemma__llm; R=$GRID/${W}__gemma__${DEC}${N:+_n$N}
[ -f "$S/chain_nodes.json" ] || { echo "!!! $S/chain_nodes.json missing"; exit 1; }
if [ ! -f "$R/.done_nodes" ]; then
  mkdir -p "$R"
  if [ -n "${N:-}" ]; then python -c "import json; json.dump(json.load(open('$S/chain_nodes.json'))[:$N], open('$R/chain_nodes.json', 'w'))"
  else cp "$S/chain_nodes.json" "$R/"; fi
  touch "$R/.done_nodes"; echo "--- $R: nodes copied from $S"
fi
export GEN=gemma DEC GRID METHODS=ours WORLDS=$W TEXTS_TAG=v9
exec bash bench_run.sbatch
