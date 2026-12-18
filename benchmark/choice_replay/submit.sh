#!/bin/bash
# One replay job per generator (benchmark/choice_replay/replay.sbatch). Run on the login node from the repo root.
set -euo pipefail
for G in gemma qwen llama70 gptoss; do
  EXTRA=""; [ $G = gptoss ] && EXTRA=",OR_REASONING=low"
  echo "$G: job $(sbatch --parsable --exclude=kn133,kn036,kn101 --export=ALL,GEN=$G$EXTRA benchmark/choice_replay/replay.sbatch)"
done
