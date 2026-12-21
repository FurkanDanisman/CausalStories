#!/bin/bash
#SBATCH --account=aip-rgrosse
#SBATCH --job-name=bench-phase
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=bench-phase-%j.out
#SBATCH --signal=B:USR1@600
#
# Our method on ONE world in three phases, so the per-story steps are shared by several jobs. With CHAIN=1
# (bench_phase_submit.sh) each phase starts the next itself, once its work is really finished (no Slurm dependency):
# the last phase-a shard to finish submits phase b, phase b submits the SHARDS phase-c jobs, the last phase-c shard
# submits FINAL (with ONLY=<world>); a lock directory (<run>/.next_<phase>) makes each submission happen once.
# Time limit: 10 minutes before it, a job submits itself again (same settings, ROUND+1, at most MAX_ROUNDS rounds) and
# stops; the new job skips finished steps and resumes the unfinished one (chain walk and connect: per story;
# grouping: from grouping_state.json). Phases:
#   PHASE=a  SHARD=i/n   GEN node extraction, then DEC chain walk, for stories i, i+n, ...
#   PHASE=b              DEC grouping (run.py --mode merge-kev, the original procedure with GROUP_TOPK=10 closest groups and
#                        GROUP_SHOW=20 central members (repeats kept); resumes after a time limit), then GEN group names
#   PHASE=c1 SHARD=i/n   DEC did it happen, implied, for stories i, i+n, ...; the last shard to finish merges implied
#                        and submits c2 (connect needs implied of every story: usage counts named or implied groups)
#   PHASE=c2 SHARD=i/n   DEC connect (groups with usage >= CONNECT_MIN_USAGE, 5%), for stories i, i+n, ...; the last
#                        shard marks the run's connect as done (.done_connect) and submits FINAL
#   PHASE=c              did it happen, implied, connect in one job, no shards
#   PHASE=bc             b then c in one job, no shards (small runs: one model load instead of five)
# No influence questions (INFLUENCE=0). Finished steps leave .done_<step>[.s<i>of<n>] and are skipped when a job is
# submitted again. Times: <run>/timing.tsv (one line per step and shard).
#   WORLD, GEN (gemma ...), DEC (llm | kev9b | clef-flash ...), GRID, TEXTS_TAG (stories <world>_<tag>.json), K (8)
#   FROM=<run dir>: copy that run's nodes and story graphs (phase a is then not needed)
set -uo pipefail
PHASE=${PHASE:?PHASE}; WORLD=${WORLD:?WORLD}; GEN=${GEN:-gemma}; DEC=${DEC:-llm}
GRID=${GRID:?GRID}; TEXTS_TAG=${TEXTS_TAG:-v9}; K=${K:-8}; SHARD=${SHARD:-}
CHAIN=${CHAIN:-}; SHARDS=${SHARDS:-4}; FROM=${FROM:-}; FINAL=${FINAL:-}; STORIES=${STORIES:-stories_v9}
TIME_A=${TIME_A:-03:00:00}; TIME_B=${TIME_B:-03:00:00}; TIME_C=${TIME_C:-03:00:00}
ROUND=${ROUND:-1}; MAX_ROUNDS=${MAX_ROUNDS:-5}; STOP_AFTER=${STOP_AFTER:-}   # STOP_AFTER=b: the chain ends after grouping + names
R=$GRID/${WORLD}__${GEN}__${DEC}; mkdir -p "$R"
OUT=$GRID/_logs/${WORLD}__${GEN}__${DEC}__phase$PHASE${SHARD:+_${SHARD/\//of}}; mkdir -p "$OUT"
source bench_lib.sh
export INFLUENCE=0 MAX_EVENTS=$K
S=${SHARD:+.s${SHARD/\//of}}                     # marker suffix of this shard
SH=${SHARD:+--shard $SHARD}
FAILS=0; STEP_PID=""
X="--exclude=${EXCLUDE:-kn133,kn036,kn101,kn125}"
submit() {                                       # submit <phase> <shard or ""> <time> <round>: this script again
  local e="ALL,PHASE=$1,SHARD=$2,ROUND=$4,WORLD=$WORLD,GEN=$GEN,DEC=$DEC,GRID=$GRID,TEXTS_TAG=$TEXTS_TAG,K=$K,CHAIN=$CHAIN,SHARDS=$SHARDS"
  e="$e,FROM=$FROM,FINAL=$FINAL,STOP_AFTER=$STOP_AFTER,STORIES=$STORIES,TIME_A=$TIME_A,TIME_B=$TIME_B,TIME_C=$TIME_C,MAX_ROUNDS=$MAX_ROUNDS,GROUP_TOPK=${GROUP_TOPK:-10},GROUP_SHOW=${GROUP_SHOW:-20}"
  [ -n "${OR_REASONING:-}" ] && e="$e,OR_REASONING=$OR_REASONING"
  (cd "${SLURM_SUBMIT_DIR:-.}" && env $(env | grep -o '^SLURM_[A-Z_]*' | sed 's/^/-u /') sbatch --parsable $X --time=$3 --export=$e bench_phase.sbatch)
}
time_of() { case $1 in a) echo $TIME_A;; b) echo $TIME_B;; *) echo $TIME_C;; esac; }
requeue() {                                      # USR1, 10 minutes before the time limit
  trap - USR1
  if [ "$ROUND" -lt "$MAX_ROUNDS" ]; then
    echo "########## time limit: phase $PHASE${SHARD:+ shard $SHARD} continues as job $(submit $PHASE "$SHARD" $(time_of $PHASE) $(( ROUND + 1 ))) (round $(( ROUND + 1 )))"
  else echo "!!! time limit in round $ROUND of $MAX_ROUNDS: not resubmitting"; fi
  [ -n "$STEP_PID" ] && kill $STEP_PID 2>/dev/null; kill ${LLM_PID:-} ${KEV_PIDS:-} 2>/dev/null; exit 0
}
trap requeue USR1
once() { mkdir "$R/.next_$1" 2>/dev/null; }    # true for the first job only: the next phase is submitted once
step() {                                         # step <name> <command...>: skip if done; time it
  local s=$1; shift
  [ -f "$R/.done_$s" ] && { echo "--- skip $R $s (done)"; return 0; }
  echo "--- $R $s"; local t=$(date +%s)
  INFER_LOG="$PWD/$R/inference.jsonl" INFER_STEP="$s" "$@" & STEP_PID=$!; wait $STEP_PID && { touch "$R/.done_$s"; printf "%s\t%s\n" "$s" $(( $(date +%s) - t )) >> "$R/timing.tsv"; } \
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
  if [ -n "$SHARD" ]; then                       # every shard's chain walk done: the run's chain walk is done
    n=${SHARD#*/}; k=0; for i in $(seq 0 $(( n - 1 ))); do [ -f "$R/.done_chain_walk.s${i}of$n" ] && k=$(( k + 1 )); done
    [ $k = $n ] && touch "$R/.done_nodes" "$R/.done_chain_walk" && echo "--- $R: all $n shards walked"
  fi
  [ -n "$CHAIN" ] && [ -f "$R/.done_chain_walk" ] && once b && echo "########## phase b: job $(submit b "" $TIME_B 1)"
}
phase_b() {
  python run.py --mode merge-shards --outdir "$R"
  dec_up
  export GROUP_TOPK=${GROUP_TOPK:-10} GROUP_SHOW=${GROUP_SHOW:-20}   # original grouping, 10 closest groups, 20 central members
  LLM_ASK_THREADS=16 step groups python run.py --mode merge-kev --kev-url "$KEV_URL" --graphs-glob "$G" --outdir "$R"   # 16 parallel questions: grouping only
  dec_down
  [ "$DEC" = llm ] || start_llm "$GEN" 65536
  [ -f "$R/.done_groups" ] && step names python run.py --mode name-groups --backend openai --base-url "http://127.0.0.1:$LLM_PORT/v1" --model llm --outdir "$R"
  if [ -n "$CHAIN" ] && [ "$PHASE" = b ] && [ "$STOP_AFTER" != b ] && [ -f "$R/.done_names" ] && once c1; then
    for i in $(seq 0 $(( SHARDS - 1 ))); do echo "########## phase c1 shard $i/$SHARDS: job $(submit c1 $i/$SHARDS $TIME_C 1)"; done
  fi
}
all_shards() {                                   # all_shards <step>: every shard of this run has finished <step>
  local n=${SHARD#*/} k=0 i
  for i in $(seq 0 $(( n - 1 ))); do [ -f "$R/.done_$1.s${i}of$n" ] && k=$(( k + 1 )); done
  [ $k = $n ]
}
need_names() { [ -f "$R/.done_names" ] || { echo "!!! $R: groups are not named yet (phase b)"; FAILS=$(( FAILS + 1 )); return 1; }; }
phase_c1() {                                     # did it happen + implied (connect needs implied of EVERY story: usage)
  need_names || return 1
  dec_up
  for M in node-happened implied; do
    step $M$S python run.py --mode $M --kev-url "$KEV_URL" --graphs-glob "$G" --outdir "$R" --workers ${KEV_WORKERS:-32} $SH
  done
  all_shards implied && python run.py --mode merge-shards --outdir "$R" && touch "$R/.done_node-happened" "$R/.done_implied" \
    && echo "--- $R: implied done in all shards"
  if [ -n "$CHAIN" ] && [ "$STOP_AFTER" != c1 ] && [ -f "$R/.done_implied" ] && once c2; then
    for i in $(seq 0 $(( SHARDS - 1 ))); do echo "########## phase c2 shard $i/$SHARDS: job $(submit c2 $i/$SHARDS $TIME_C 1)"; done
  fi
}
phase_c2() {                                     # connect, only groups with usage >= CONNECT_MIN_USAGE (run.py)
  [ -f "$R/.done_implied" ] || { echo "!!! $R: implied not done in every shard (phase c1)"; FAILS=$(( FAILS + 1 )); return 1; }
  dec_up
  step connect$S python run.py --mode connect --kev-url "$KEV_URL" --graphs-glob "$G" --outdir "$R" --workers ${KEV_WORKERS:-32} $SH
  all_shards connect && touch "$R/.done_connect" && echo "--- $R: all shards connected"
  if [ -n "$CHAIN" ] && [ -n "$FINAL" ] && [ -f "$R/.done_connect" ] && once final; then
    echo "########## closing job: $(cd "${SLURM_SUBMIT_DIR:-.}" && env $(env | grep -o '^SLURM_[A-Z_]*' | sed 's/^/-u /') sbatch --parsable $X --export=ALL,GRID=$GRID,STORIES=$STORIES,PUSH=1,ONLY=$WORLD $FINAL)"
  fi
}
phase_c() {                                      # one job, no shards: did it happen, implied, connect in order
  need_names || return 1
  [ "$DEC" != llm ] && [ -n "${LLM_PID:-}" ] && kill -0 $LLM_PID 2>/dev/null && stop_llm   # after phase b in the same job
  dec_up
  for M in node-happened implied connect; do
    step $M python run.py --mode $M --kev-url "$KEV_URL" --graphs-glob "$G" --outdir "$R" --workers ${KEV_WORKERS:-32}
  done
}
case $PHASE in
  a) phase_a ;;
  b) phase_b ;;
  c1) phase_c1 ;;
  c2) phase_c2 ;;
  c) phase_c ;;
  bc) phase_b; phase_c ;;                          # one job, no shards: grouping, names, then did it happen .. connect
  *) echo "unknown PHASE $PHASE"; exit 1 ;;
esac
echo "########## phase $PHASE${SHARD:+ shard $SHARD} done ($FAILS failed steps)"
[ "$FAILS" = 0 ]
