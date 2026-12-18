#!/bin/bash
#SBATCH --account=aip-rgrosse
#SBATCH --job-name=bench-phase
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=bench-phase-%j.out
#
# Our method on ONE world in three phases, so the per-story steps are shared by several jobs (bench_phase_submit.sh
# submits them in order with afterok):
#   PHASE=a  SHARD=i/n   GEN node extraction, then DEC chain walk, for stories i, i+n, ...
#   PHASE=b              DEC grouping (run.py --mode merge-kev, the original procedure with GROUP_TOPK=10 closest groups and
#                        GROUP_SHOW=20 central members (repeats kept); resumes after a time limit), then GEN group names
#   PHASE=c  SHARD=i/n   DEC did it happen, implied, connect, for stories i, i+n, ...; the last shard to finish
#                        marks the run's connect as done (.done_connect) for bench_final.sbatch
#   PHASE=bc             b then c in one job, no shards (small runs: one model load instead of five)
# No influence questions (INFLUENCE=0). Finished steps leave .done_<step>[.s<i>of<n>] and are skipped when a job is
# submitted again. Times: <run>/timing.tsv (one line per step and shard).
#   WORLD, GEN (gemma ...), DEC (llm | kev9b | clef-flash ...), GRID, TEXTS_TAG (stories <world>_<tag>.json), K (8)
#   FROM=<run dir>: copy that run's nodes and story graphs (phase a is then not needed)
set -uo pipefail
PHASE=${PHASE:?PHASE}; WORLD=${WORLD:?WORLD}; GEN=${GEN:-gemma}; DEC=${DEC:-llm}
GRID=${GRID:?GRID}; TEXTS_TAG=${TEXTS_TAG:-v9}; K=${K:-8}; SHARD=${SHARD:-}
R=$GRID/${WORLD}__${GEN}__${DEC}; mkdir -p "$R"
OUT=$GRID/_logs/${WORLD}__${GEN}__${DEC}__phase$PHASE${SHARD:+_${SHARD/\//of}}; mkdir -p "$OUT"
source bench_lib.sh
export INFLUENCE=0 MAX_EVENTS=$K
S=${SHARD:+.s${SHARD/\//of}}                     # marker suffix of this shard
SH=${SHARD:+--shard $SHARD}
FAILS=0
step() {                                         # step <name> <command...>: skip if done; time it
  local s=$1; shift
  [ -f "$R/.done_$s" ] && { echo "--- skip $R $s (done)"; return 0; }
  echo "--- $R $s"; local t=$(date +%s)
  INFER_LOG="$PWD/$R/inference.jsonl" INFER_STEP="$s" "$@" & wait $! && { touch "$R/.done_$s"; printf "%s\t%s\n" "$s" $(( $(date +%s) - t )) >> "$R/timing.tsv"; } \
    || { echo "!!! FAILED $R $s"; FAILS=$(( FAILS + 1 )); }
}
dec_up() { if [ "$DEC" = llm ] && [ -n "${LLM_PID:-}" ] && kill -0 $LLM_PID 2>/dev/null; then   # the generator is the
    export KEV_MODEL=llm:llm; KEV_URL=http://127.0.0.1:$LLM_PORT; KEV_PIDS=$LLM_PID              # decision model:
  else start_kev; fi; }                                                                         # keep its server
dec_down() { [ "$DEC" = llm ] && return 0; stop_kev; }
G="$R/*__gemma-kev.chain.json"

if [ -n "${FROM:-}" ] && [ ! -f "$R/.done_chain_walk" ]; then
  [ -f "$FROM/chain_nodes.json" ] || { echo "!!! $FROM/chain_nodes.json missing"; exit 1; }
  cp "$FROM/chain_nodes.json" "$FROM"/*__gemma-kev.chain.json "$R/" && touch "$R/.done_nodes" "$R/.done_chain_walk"
  echo "--- $R: nodes and story graphs copied from $FROM"
fi

phase_a() {
  [ -f "$R/.done_chain_walk" ] && { echo "chain walk already done"; return 0; }
  start_llm "$GEN" 65536
  step nodes$S python run.py --mode chain-nodes --backend openai --base-url "http://127.0.0.1:$LLM_PORT/v1" --model llm \
    --texts-file ${WORLD}_${TEXTS_TAG}.json --max-nodes $K --outdir "$R" --workers 16 $SH
  [ "$DEC" = llm ] || stop_llm
  dec_up
  NF=$R/chain_nodes.json; [ -n "$SHARD" ] && NF=$R/chain_nodes.shard${SHARD/\//of}.json
  step chain_walk$S python run.py --mode chain-kev --kev-url "$KEV_URL" --nodes-file "$NF" --tag gemma-kev --outdir "$R" --workers ${KEV_WORKERS:-32}
}
phase_b() {
  python run.py --mode merge-shards --outdir "$R"
  dec_up
  export GROUP_TOPK=${GROUP_TOPK:-10} GROUP_SHOW=${GROUP_SHOW:-20}   # original grouping, 10 closest groups, 20 central members
  LLM_ASK_THREADS=16 step groups python run.py --mode merge-kev --kev-url "$KEV_URL" --graphs-glob "$G" --outdir "$R"   # 16 parallel questions: grouping only
  dec_down
  [ "$DEC" = llm ] || start_llm "$GEN" 65536
  [ -f "$R/.done_groups" ] && step names python run.py --mode name-groups --backend openai --base-url "http://127.0.0.1:$LLM_PORT/v1" --model llm --outdir "$R"
}
phase_c() {
  [ -f "$R/.done_names" ] || { echo "!!! $R: groups are not named yet (phase b)"; FAILS=$(( FAILS + 1 )); return 1; }
  [ "$DEC" != llm ] && [ -n "${LLM_PID:-}" ] && kill -0 $LLM_PID 2>/dev/null && stop_llm   # after phase b in the same job
  dec_up
  for M in node-happened implied connect; do
    step $M$S python run.py --mode $M --kev-url "$KEV_URL" --graphs-glob "$G" --outdir "$R" --workers ${KEV_WORKERS:-32} $SH
  done
  if [ -n "$SHARD" ]; then                       # every shard's connect done: the run's connect is done
    n=${SHARD#*/}; k=0; for i in $(seq 0 $(( n - 1 ))); do [ -f "$R/.done_connect.s${i}of$n" ] && k=$(( k + 1 )); done
    [ $k = $n ] && python run.py --mode merge-shards --outdir "$R" && touch "$R/.done_node-happened" "$R/.done_implied" "$R/.done_connect" \
      && echo "--- $R: all $n shards connected"
  fi
}
case $PHASE in
  a) phase_a ;;
  b) phase_b ;;
  c) phase_c ;;
  bc) phase_b; phase_c ;;                          # one job, no shards: grouping, names, then did it happen .. connect
  *) echo "unknown PHASE $PHASE"; exit 1 ;;
esac
echo "########## phase $PHASE${SHARD:+ shard $SHARD} done ($FAILS failed steps)"
[ "$FAILS" = 0 ]
