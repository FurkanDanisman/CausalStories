#!/bin/bash
#SBATCH --account=aip-rgrosse
#SBATCH --job-name=show-test
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=show-test-%j.out
# Gemma: the participant splits of grid_topk asked with three group lists (benchmark/show_test/run_show_test.py).
#   sbatch --exclude=kn133,kn036,kn101,kn125 benchmark/show_test/show_test.sbatch
set -uo pipefail
OUT=benchmark/show_test/_logs; mkdir -p "$OUT"
source bench_lib.sh
start_llm gemma 65536
export KEV_MODEL=llm:llm
python benchmark/show_test/run_show_test.py --kev-url http://127.0.0.1:$LLM_PORT
stop_llm
