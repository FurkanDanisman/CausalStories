#!/bin/bash
# Shared helpers for the benchmark jobs (bench_*.sbatch). One model on the 2 GPUs at a time:
# an LLM through a vLLM OpenAI-compatible server (tensor-parallel over both GPUs), or Kev-27B through
# kev_serve_2gpu.py. Source this file from a job script.

module load gcc opencv
module load cuda 2>/dev/null || true      # vLLM compiles its sampling kernel at start-up and needs nvcc / CUDA_HOME
if command -v nvcc >/dev/null; then export CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
else export VLLM_USE_FLASHINFER_SAMPLER=0; fi   # no compiler: use vLLM's built-in sampler (same sampling, no compile)
echo "CUDA_HOME=${CUDA_HOME:-none}  VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-default}"
source .venv/bin/activate
BASE=$HOME/projects/aip-rgrosse/furkanbd
export HF_HOME=$BASE/hf_cache
export HF_HUB_OFFLINE=1
KEV_DIR=$BASE/kev
PIPE=$PWD
DEC=${DEC:-kev9b}                         # decision model: kev9b (default; 1 GPU, Kev's server, batched) | kev27b (2 GPUs, split server, one request at a time) | clef-flash | elephant1 (decision_serve.py)
declare -A KEVS=([kev27b]=jaredpalmer/kev-27b [kev9b]=jaredpalmer/kev-9b [llm]="the generator LLM (no decision model)"
                [clef-flash]=Cloudflare/clef-flash [elephant1]=baselabs/elephant-1)
# open decision models other than Kev (decision_serve.py, same /v1/systemone contract; one copy per GPU), each in its
# own environment from decision_models_setup.sh: $BASE/decenv/<DEC>/.venv
declare -A DEC_BACKEND=([clef-flash]=clef [elephant1]=elephant)
P0=$(( 20000 + ${SLURM_JOB_ID:-0} % 4000 * 4 ))   # ports from the job id: two jobs on one node never talk to each other's servers
LLM_PORT=$P0; KEV_PORT=$((P0 + 1)); KEV_PORT2=$((P0 + 2))
KEV_URL=http://127.0.0.1:$KEV_PORT
export LLM_URL=http://127.0.0.1:$LLM_PORT/v1/chat/completions
export ST_MODEL=/model-weights/all-MiniLM-L6-v2   # C5 clustering (offline compute nodes)
export LLM_MODEL=llm                      # served model name used by baselines.py / the judge
declare -A MODELS=(
  [gemma]=$BASE/model-weights/gemma-4-31B-it
  [qwen]=/model-weights/Qwen3.5-27B
  [llama]=/model-weights/Meta-Llama-3.1-8B-Instruct
  [gptoss]=/model-weights/gpt-oss-20b
  [llama70]=/model-weights/Llama-3.3-70B-Instruct
  [olmo]=/model-weights/Olmo-3-7B-Instruct
)
# per-model vLLM settings: Llama-3.3-70B (~140 GB in bf16) is quantised to FP8 on load (weights ~70 GB) with an FP8 KV
# cache, and a 32k context (enough for every prompt, including Whole-corpus prompting's 200 stories)
declare -A VLLM_EXTRA=([llama70]="--quantization fp8 --kv-cache-dtype fp8 --gpu-memory-utilization 0.90 --enforce-eager"
                       [olmo]="--model-impl transformers")   # vLLM 0.25's own OLMo-3 code fails on its rope config
declare -A MAX_LEN=([llama70]=32768)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_COUNT=$(nvidia-smi -L | wc -l)

start_llm() {                             # start_llm <gemma|qwen|llama|gptoss> [max_len]
  local path=${MODELS[$1]} len=${MAX_LEN[$1]:-${2:-32768}}
  python -m vllm.entrypoints.openai.api_server --model "$path" --served-model-name llm \
    --tensor-parallel-size 2 --max-model-len "$len" --port $LLM_PORT ${VLLM_EXTRA[$1]:-} > "$OUT/llm_server_$1.log" 2>&1 &
  LLM_PID=$!; local t=$(date +%s)
  for i in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$LLM_PORT/v1/models" >/dev/null && { printf "load\t%s\t%s\n" "$1" $(( $(date +%s) - t )) >> "$OUT/model_loads.tsv"; return 0; }
    kill -0 $LLM_PID 2>/dev/null || { echo "LLM server died:"; tail -n 40 "$OUT/llm_server_$1.log"; exit 1; }
    sleep 10
  done
  echo "LLM server did not start"; exit 1
}
gpu_free() {                              # wait (up to 3 min) until every GPU has less than 1 GiB in use
  for i in $(seq 1 36); do
    local used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
    [ -z "$used" ] || [ "$used" -lt 1024 ] && return 0; sleep 5
  done; echo "GPU memory still in use after 3 min: ${used} MiB"; }
stop_llm() { kill $LLM_PID 2>/dev/null; wait $LLM_PID 2>/dev/null; sleep 5; gpu_free; }

start_kev() {
  if [ "$DEC" = llm ]; then                # no decision model: the generator answers the decision questions
    start_llm "$GEN" 65536                 # (pipeline/kev_client.py, "llm:" mode: option probabilities from logprobs)
    export KEV_MODEL=llm:llm; KEV_URL=http://127.0.0.1:$LLM_PORT; KEV_PIDS=$LLM_PID; return 0
  fi
  if [ -n "${DEC_BACKEND[$DEC]:-}" ]; then  # Clef-flash / elephant-1 (9B each: one copy per L40S)
    local env=$BASE/decenv/$DEC/.venv; [ -x "$env/bin/python" ] || { echo "!!! $env missing: run decision_models_setup.sh on the login node"; exit 1; }
    CUDA_VISIBLE_DEVICES=0 setsid "$env/bin/python" "$PIPE/decision_serve.py" --backend ${DEC_BACKEND[$DEC]} --model "${KEVS[$DEC]}" --port $KEV_PORT >> "$OUT/kev_server.log" 2>&1 &
    KEV_PIDS=$!; KEV_URL=http://127.0.0.1:$KEV_PORT
    if [ "$GPU_COUNT" -ge 2 ]; then
      CUDA_VISIBLE_DEVICES=1 setsid "$env/bin/python" "$PIPE/decision_serve.py" --backend ${DEC_BACKEND[$DEC]} --model "${KEVS[$DEC]}" --port $KEV_PORT2 >> "$OUT/kev_server2.log" 2>&1 &
      KEV_PIDS="$KEV_PIDS $!"; KEV_URL=$KEV_URL,http://127.0.0.1:$KEV_PORT2
    fi
  elif [ "$DEC" = kev27b ]; then          # ~55 GB: split over both GPUs
    # at most 24 GiB of weights on GPU 0: it also holds the head and the caches (36 GiB ran out of memory on long requests)
    (cd "$KEV_DIR" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True exec setsid .venv/bin/python "$PIPE/kev_serve_2gpu.py" \
      --run "${KEVS[$DEC]}" --port $KEV_PORT --gpu0 24GiB --gpu1 40GiB) >> "$OUT/kev_server.log" 2>&1 &
    KEV_PIDS=$!; KEV_URL=http://127.0.0.1:$KEV_PORT
  else                                    # fits one L40S: Kev's own server, one copy per GPU (each story always goes to the same copy)
    (cd "$KEV_DIR" && CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True exec setsid .venv/bin/python -m kev.serve --run "${KEVS[$DEC]}" --port $KEV_PORT) >> "$OUT/kev_server.log" 2>&1 &
    KEV_PIDS=$!; KEV_URL=http://127.0.0.1:$KEV_PORT
    if [ "$GPU_COUNT" -ge 2 ]; then
      (cd "$KEV_DIR" && CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True exec setsid .venv/bin/python -m kev.serve --run "${KEVS[$DEC]}" --port $KEV_PORT2) >> "$OUT/kev_server2.log" 2>&1 &
      KEV_PIDS="$KEV_PIDS $!"; KEV_URL=$KEV_URL,http://127.0.0.1:$KEV_PORT2
    fi
  fi
  local t=$(date +%s)
  for i in $(seq 1 240); do
    local up=1
    for u in ${KEV_URL//,/ }; do curl -sf "$u/v1/models" >/dev/null || up=0; done
    [ $up = 1 ] && { printf "load\t%s\t%s\n" "$DEC" $(( $(date +%s) - t )) >> "$OUT/model_loads.tsv"; return 0; }
    for p in $KEV_PIDS; do kill -0 $p 2>/dev/null || { echo "Kev server died:"; tail -n 40 "$OUT"/kev_server*.log; exit 1; }; done
    sleep 10
  done
  echo "Kev server did not start"; exit 1
}
stop_kev() {                              # each decision-model server runs in its own process group (setsid): kill the
  for p in $KEV_PIDS; do kill -- -$p 2>/dev/null; kill $p 2>/dev/null; done   # whole group, so no child keeps the GPU
  wait $KEV_PIDS 2>/dev/null; sleep 5; gpu_free; }

# GPU part of our aggregation on the story graphs in $OUT (method_Oct.tex, Section 2): Kev groups, the LLM
# names the groups, Kev decides what happened (named nodes, then missing groups) and connects the inferred
# groups on top of each story graph. Usage and the averaged matrix (Steps 5-6) are computed on the laptop
# (Killarney is GPU-only). The generator for naming is $1.
our_aggregation() {
  start_kev
  python run.py --mode merge-kev --kev-url "$KEV_URL" --graphs-glob "$OUT/*__gemma-kev.chain.json" --outdir "$OUT"
  stop_kev
  start_llm "$1"
  python run.py --mode name-groups --backend openai --base-url "http://127.0.0.1:$LLM_PORT/v1" --model llm --outdir "$OUT"
  stop_llm
  start_kev
  python run.py --mode node-happened --kev-url "$KEV_URL" --graphs-glob "$OUT/*__gemma-kev.chain.json" --outdir "$OUT"
  python run.py --mode implied --kev-url "$KEV_URL" --graphs-glob "$OUT/*__gemma-kev.chain.json" --outdir "$OUT"
  python run.py --mode connect --kev-url "$KEV_URL" --graphs-glob "$OUT/*__gemma-kev.chain.json" --outdir "$OUT"
  stop_kev
}

run_info() {                              # run_info <generator> <decision/method> <seconds>
  python - "$@" <<PY
import json, sys, time
g, d, s = sys.argv[1], sys.argv[2], float(sys.argv[3])
json.dump({"world": "$WORLD", "generator": g, "decision_model": d, "seconds": s, "seconds_gpu": s, "usd_total": 0,
           "note": "seconds = GPU stages on Killarney; the local Steps 5-6 time is added when they run",
           "hardware": "Killarney $GPU_COUNT x $GPU_NAME", "finished": time.strftime("%Y-%m-%d %H:%M:%S")},
          open("$OUT/run_info.json", "w"), indent=1)
PY
}
