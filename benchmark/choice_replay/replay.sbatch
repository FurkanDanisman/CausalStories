#!/bin/bash
#SBATCH --account=aip-rgrosse
#SBATCH --job-name=choice-replay
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=choice-replay-%j.out
# Replay of the choice-form grouping on the failing nodes (benchmark/choice_replay), for ONE generator GEN, which is
# also the decision model (as in the reported runs). Writes benchmark/choice_replay/results_<GEN>.json.
#   sbatch --export=ALL,GEN=qwen benchmark/choice_replay/replay.sbatch      (gpt-oss: add OR_REASONING=low)
set -uo pipefail
GEN=${GEN:?GEN}; OUT=benchmark/choice_replay/_logs_$GEN; mkdir -p "$OUT"
source bench_lib.sh
start_llm "$GEN" 65536
export KEV_MODEL=llm:llm
python benchmark/choice_replay/run_cases.py benchmark/choice_replay/cases_$GEN.json --kev-url http://127.0.0.1:$LLM_PORT --workers 32
stop_llm
