#!/bin/bash
#SBATCH --account=aip-rgrosse
#SBATCH --job-name=group-ctx-test
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=group-ctx-test-%j.out
# Gemma: the grouping question with the story's other events, on IFR's duplicate cases (benchmark/group_ctx_test/run.py).
#   sbatch --exclude=kn133,kn036,kn101,kn125 benchmark/group_ctx_test/test.sbatch
set -uo pipefail
OUT=benchmark/group_ctx_test/_logs; mkdir -p "$OUT"
source bench_lib.sh
start_llm gemma 65536
export KEV_MODEL=llm:llm
python benchmark/group_ctx_test/run.py grid_asrs/asrs_nmac_ifr__gemma__llm --kev-url http://127.0.0.1:$LLM_PORT --max 200
stop_llm
