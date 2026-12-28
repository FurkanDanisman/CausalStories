#!/bin/bash
# Everything for one model on aurora (no scheduler): start the server on one free GPU, our method and the three
# competing methods on the 600 new stories, then the scores with the same model as judge. Finished steps are skipped,
# so it can be started again. Start in the background:
#   nohup bash benchmark/run_aurora.sh > ../progress.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
B=${B:-/tmp/furkanbd}; E=${E:-$B/vllm-env/bin}; GPU=${GPU:-1}; PORT=${PORT:-8011}
MODEL_DIR=${MODEL_DIR:-$B/gemma4}; NAME=${NAME:-gemma-4-31b-it}; OUT=${OUT:-runs_v10_gemma}
S="bin/vllm serv[e]"; me=${USER:-$(id -un)}
if pgrep -u "$me" -f "benchmark/(direct_run|baselines|score_v10).py" > /dev/null; then echo "ALREADY RUNNING, nothing started"; exit 1; fi
if pgrep -u "$me" -f "$S" > /dev/null; then echo "a model server of yours is already running, nothing started"; exit 1; fi
used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
if [ "$used" -ge 1000 ]; then echo "GPU $GPU is in use, nothing started"; exit 1; fi
mkdir -p "$OUT/logs"
CUDA_VISIBLE_DEVICES=$GPU "$E/vllm" serve "$MODEL_DIR" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
  --max-model-len 65536 --gpu-memory-utilization 0.92 > "$OUT/logs/server.log" 2>&1 &
V=$!
trap 'kill $V 2>/dev/null' EXIT                        # the GPU is freed however the script ends
echo "$(date +%H:%M) model loading"
until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
  kill -0 $V 2>/dev/null || { echo "THE MODEL SERVER STOPPED"; tail -n 5 "$OUT/logs/server.log"; exit 1; }
  sleep "${WAIT:-10}"
done
echo "$(date +%H:%M) model ready"
export GEMMA_URL=http://127.0.0.1:$PORT/v1 LLM_URL=http://127.0.0.1:$PORT/v1/chat/completions LLM_MODEL=$NAME
export HF_HOME=$B/hf JUDGE_URL=$LLM_URL JUDGE=$NAME JUDGE_SLUG=$NAME

step() {                                               # step <name> <command...>
  local n=$1 t rc; shift
  [ -f "$OUT/logs/$n.done" ] && { echo "$n: already done"; return 0; }
  t=$(date +%s); "$@" > "$OUT/logs/$n.log" 2>&1; rc=$?
  if [ $rc = 0 ]; then touch "$OUT/logs/$n.done"; echo "$(date +%H:%M) $n ok $(( $(date +%s) - t ))s"
  else echo "$(date +%H:%M) $n FAILED"; tail -n 3 "$OUT/logs/$n.log"; fi
  return $rc
}
for w in mental_health addiction eyewitness; do
  T=${w}_v10.json; R=$OUT/$w
  for s in story group implied build; do step "$w.ours.$s" "$E/python" benchmark/direct_run.py stories "$T" "$R/ours" "$s" || break; done
  for m in C1 C5 C6; do step "$w.$m" "$E/python" benchmark/baselines.py "$m" "$T" "$R/$m"; done
done
echo "$(date +%H:%M) scoring"
"$E/python" benchmark/score_v10.py "$OUT" 2> "$OUT/logs/score_errors.log"
echo "$(date +%H:%M) ALL DONE"
