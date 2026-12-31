#!/bin/bash
# Everything on aurora (no scheduler): our method and the three competing methods on the 600 new stories with Qwen,
# Llama and Gemma, one model after the other on one free GPU, then the scores of all three with Gemma as judge.
# Finished steps are skipped, so it can be started again; a model whose files are incomplete is skipped with a message.
#   nohup bash benchmark/run_aurora.sh > ../progress.log 2>&1 &
#   SHARE_GPU=5 ...      Qwen may also run next to someone's small program on this GPU, using at most 77% of its memory
#   MODELS="gemma" ...   only some of the models (Gemma is always loaded for the scores)
cd "$(dirname "$0")/.." || exit 1
B=${B:-/tmp/furkanbd}; E=${E:-$B/vllm-env/bin}; PORT=${PORT:-8011}; WEIGHTS=${WEIGHTS:-/mfs1/model_weights}
MODELS=${MODELS:-"qwen llama70 gemma"}; JUDGE_MODEL=gemma
setup() {                                              # setup <model>: its name, folders and server settings
  EXTRA=; LEN=65536
  case $1 in
    gemma) NAME=gemma-4-31b-it; DIR="$B/gemma4";;
    qwen) NAME=qwen3.6-27b; DIR="$B/qwen3.6 $WEIGHTS/models--Qwen--Qwen3.6-27B/snapshots/*"
      EXTRA="--language-model-only --max-num-seqs 256 --attention-backend TRITON_ATTN";;   # text only: the image part does not start on aurora
    llama70) NAME=llama-3.3-70b-instruct    # ~140 GB, quantised to FP8 on load as in the earlier runs: fits on one GPU
      DIR="$B/llama3.3 $WEIGHTS/models--meta-llama--Llama-3.3-70B-Instruct/snapshots/* $WEIGHTS/text_only/Llama-3.3-70B-Instruct"
      EXTRA="--quantization fp8 --enforce-eager --attention-backend TRITON_ATTN"; LEN=45056;;
    *) echo "unknown model $1"; return 1;;
  esac
}
S="bin/vllm serv[e]"; me=${USER:-$(id -un)}; V=
if pgrep -u "$me" -f "benchmark/(direct_run|baselines|score_v10).py" > /dev/null; then echo "ALREADY RUNNING, nothing started"; exit 1; fi
if pgrep -u "$me" -f "$S" > /dev/null; then echo "a model server of yours is already running, nothing started"; exit 1; fi
now() { date +%H:%M; }
stop() { [ -n "$V" ] && { kill "$V" 2>/dev/null; wait "$V" 2>/dev/null; V=; sleep "${WAIT:-10}"; }; }
trap stop EXIT                                         # the GPU is freed however the script ends

folder() {                                             # the first folder of a model that has every file it needs
  local d
  for d in $DIR; do
    [ -d "$d" ] || continue
    "$E/python" - "$d" <<'P' && { echo "$d"; return 0; }
import json, os, sys
d = sys.argv[1]; has = lambda f: os.path.isfile(f"{d}/{f}") and os.access(f"{d}/{f}", os.R_OK)
need = ["config.json", "tokenizer_config.json", "tokenizer.json"]
if has("model.safetensors.index.json"):
    need += sorted(set(json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"].values()))
else:
    need.append("model.safetensors")
miss = [f for f in need if not has(f)]
if miss:
    print(f"  {d}: {len(miss)} file(s) missing, e.g. {miss[0]}", file=sys.stderr); sys.exit(1)
P
  done; return 1
}
up() {                                                 # up <folder> <gpu> <log> [more settings]: start the server, wait until it answers
  local d=$1 g=$2 log=$3; shift 3
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$g "$E/vllm" serve "$d" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
    --max-model-len "$LEN" --gpu-memory-utilization "$SHARE" $EXTRA "$@" > "$log" 2>&1 &
  V=$!
  until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
    kill -0 "$V" 2>/dev/null || { V=; return 1; }
    sleep "${WAIT:-10}"
  done
}
answers() {                                            # does the server write a short answer?
  curl -s -m 300 "http://127.0.0.1:$PORT/v1/completions" -H "Content-Type: application/json" \
    -d "{\"model\":\"$NAME\",\"prompt\":\"hello\",\"max_tokens\":50,\"ignore_eos\":true}" | grep -q '"choices"'
}
why() { grep Error "$1" | grep -v "Engine core init" | tail -n 3 | cut -c1-300; }
serve() {                                              # serve <model>: its server on a free GPU (waits for one, GPU_WAIT x 180 seconds)
  local d g i log
  setup "$1" || return 1
  d=$(folder "$1") || { echo "$(now) $1 SKIPPED, model files incomplete"; return 1; }
  SHARE=0.92
  for i in $(seq 1 180); do
    g=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', *' '$2 < 1000 {print $1; exit}')
    [ -n "$g" ] && break
    if [ "$1" = qwen ] && [ -n "$SHARE_GPU" ]; then     # no empty GPU: the shared one, if 80 GB of it are free
      g=$(nvidia-smi -i "$SHARE_GPU" --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', *' '$2 >= 80000 {print $1; exit}')
      [ -n "$g" ] && { SHARE=0.77; break; }
    fi
    [ "$i" = 1 ] && echo "$(now) $1 waiting for a free GPU"; sleep "${GPU_WAIT:-60}"
  done
  [ -n "$g" ] || { echo "$(now) $1 SKIPPED, no free GPU in time"; return 1; }
  mkdir -p "runs_v10_$1/logs"; log=runs_v10_$1/logs/server.log
  if [ "$1" != "$JUDGE_MODEL" ]; then                  # a quick start with made-up weights first: loading the real ones takes 10-25 minutes
    echo "$(now) $1 quick test on GPU $g (memory share $SHARE)"
    if up "$d" "$g" "${log%.log}_test.log" --load-format dummy && answers; then echo "$(now) $1 quick test ok"; stop
    else echo "$(now) $1 SKIPPED, the quick test failed"; stop; why "${log%.log}_test.log"; return 1; fi
  fi
  echo "$(now) $1 loading on GPU $g (memory share $SHARE)"
  up "$d" "$g" "$log" || { echo "$(now) $1 server stopped while loading"; why "$log"; return 2; }
  echo "$(now) $1 ready"
  export GEMMA_URL=http://127.0.0.1:$PORT/v1 LLM_URL=http://127.0.0.1:$PORT/v1/chat/completions LLM_MODEL=$NAME
}
start() {                                              # start <model>: serve, again on the next free GPU if it stopped while loading (at most 3 times)
  local n rc
  for n in 1 2 3; do serve "$1"; rc=$?; [ $rc = 2 ] || return $rc; done
  echo "$(now) $1 SKIPPED, its server stopped 3 times"; return 1
}
step() {                                               # step <name> <command...>
  local n=$1 t rc; shift
  [ -f "$OUT/logs/$n.done" ] && return 0
  t=$(date +%s); "$@" > "$OUT/logs/$n.log" 2>&1; rc=$?
  if [ $rc = 0 ]; then touch "$OUT/logs/$n.done"; echo "$(now) $M $n ok $(( $(date +%s) - t ))s"
  else echo "$(now) $M $n FAILED"; tail -n 3 "$OUT/logs/$n.log"; fi
  return $rc
}
finished() { [ "$(find "runs_v10_$1/logs" -name '*.done' 2>/dev/null | wc -l)" -ge 21 ]; }
methods() {                                            # all methods, all worlds, with the model that is being served
  M=$1; OUT=runs_v10_$1; local w s m T R
  for w in mental_health addiction eyewitness; do
    T=${w}_v10.json; R=$OUT/$w
    for s in story group implied build; do step "$w.ours.$s" "$E/python" benchmark/direct_run.py stories "$T" "$R/ours" "$s" || break; done
    for m in C1 C5 C6; do step "$w.$m" "$E/python" benchmark/baselines.py "$m" "$T" "$R/$m"; done
  done
}
export HF_HOME=$B/hf
for m in $MODELS; do setup "$m" || exit 1; if d=$(folder "$m"); then echo "$m files complete"; else echo "$m files INCOMPLETE, it will be skipped"; fi; done
for m in $MODELS; do
  [ "$m" = "$JUDGE_MODEL" ] && continue                # Gemma comes last and stays loaded as the judge
  if finished "$m"; then echo "$(now) $m already done"; continue; fi
  start "$m" && methods "$m"; stop
done
if start "$JUDGE_MODEL"; then
  case " $MODELS " in *" $JUDGE_MODEL "*) if finished $JUDGE_MODEL; then echo "$(now) $JUDGE_MODEL already done"; else methods $JUDGE_MODEL; fi;; esac
  echo "$(now) scoring"
  export JUDGE_URL=$LLM_URL JUDGE=$NAME JUDGE_SLUG=$NAME
  "$E/python" benchmark/score_v10.py runs_v10_gemma runs_v10_qwen runs_v10_llama70 2> score_errors.log || { echo "SCORING FAILED"; tail -n 3 score_errors.log; }
else echo "NO SCORES, the judge did not start"; fi
echo "$(now) ALL DONE"
