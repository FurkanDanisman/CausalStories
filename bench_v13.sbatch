#!/bin/bash
#SBATCH --account=aip-rgrosse
#SBATCH --job-name=bench-v13
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=bench-v13-%j.out
#SBATCH --signal=B:USR1@600
#
# v13: Causal Stories again from Step 1 (grouping) on, with the same nodes and story graphs as the current runs
# (mental health: grid_v11, addiction: grid_v12), for ONE generator (it also answers the decision questions, DEC=llm).
# What changed: the tie question shows a group the node is the opposite of as its opposite; the usage cut counts only
# the stories that name a group; an arrow the stories cannot test is kept by the shortcut check; same-named groups
# with the same arrows (or an arrow between them) are one group (run.py --mode matrix, in bench_v13_judge.sbatch).
#   sbatch --exclude=kn133,kn036,kn101 --export=ALL,GEN=gemma bench_v13.sbatch      (GEN: gemma | qwen | llama70 | gptoss)
# Then the same as bench_run.sbatch (resumable; requeues itself 10 min before the time limit).
set -uo pipefail
GEN=${GEN:?GEN}
for pair in mental_health:grid_v11 addiction:grid_v12; do
  W=${pair%%:*}; S=${pair#*:}/${W}__${GEN}__llm; R=grid_v13/${W}__${GEN}__llm
  [ -f "$R/.done_chain_walk" ] && continue
  [ -f "$S/.done_chain_walk" ] || { echo "!!! $S has no finished chain walk"; exit 1; }
  mkdir -p "$R" && cp "$S"/chain_nodes.json "$S"/*__gemma-kev.chain.json "$R/" && touch "$R/.done_nodes" "$R/.done_chain_walk"
  echo "--- $R: nodes and story graphs copied from $S"
done
export GEN DEC=llm GRID=grid_v13 METHODS=ours WORLDS="mental_health addiction"
exec bash bench_run.sbatch
