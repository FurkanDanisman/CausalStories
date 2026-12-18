#!/bin/bash
# One-time setup on the Killarney LOGIN node (it has internet; compute nodes run with HF_HUB_OFFLINE=1): an environment
# per open decision model used by decision_serve.py, and the weights in $BASE/hf_cache.
#   clef-flash  Cloudflare/clef-flash (9B, Apache-2.0): torch 2.11 + transformers 5.10.2 + pillow (the versions on the
#               model card); joint_schema_model.py comes with the weights
#   elephant1   baselabs/elephant-1 (9B, MIT + Apache-2.0): torch 2.9.0 + torchvision (the card's 2.8.0 is not in the Alliance
#               wheelhouse), then the repo's
#               setup.sh (pinned OneJev runtime with serve.patch, decision-index, causal-conv1d)
# Kev-9B needs nothing new: bench_lib.sh already serves it from $BASE/kev.
# Usage (login node, in the repo):   bash decision_models_setup.sh            (both)
#                                    bash decision_models_setup.sh clef-flash (one)
set -euo pipefail
cd "$(dirname "$0")"
BASE=$HOME/projects/aip-rgrosse/furkanbd
export HF_HOME=$BASE/hf_cache
module load gcc 2>/dev/null || true
module load cuda 2>/dev/null || true                 # causal-conv1d compiles against CUDA
PY=$(.venv/bin/python -c "import sys; print(sys._base_executable)")   # the same Python as the pipeline's .venv
echo "python: $PY ($($PY --version))"

for DEC in ${@:-clef-flash elephant1}; do
  D=$BASE/decenv/$DEC; mkdir -p "$D"
  [ -x "$D/.venv/bin/python" ] || "$PY" -m venv "$D/.venv"
  P=$D/.venv/bin/python; "$P" -m pip install -q --upgrade pip
  case $DEC in
    clef-flash)
      "$P" -m pip install -q "torch==2.11.*" torchvision "transformers==5.10.2" pillow huggingface_hub hf_xet accelerate   # torchvision: its processor needs it
      "$P" -c "from huggingface_hub import snapshot_download as s; print('weights:', s('Cloudflare/clef-flash'))" ;;
    elephant1)
      # the model card pins torch 2.8.0 (its Docker image); the Alliance wheelhouse has no 2.8.0, so the nearest build
      "$P" -m pip install -q "torch==2.9.0" torchvision
      "$P" -m pip install -q huggingface_hub hf_xet
      "$P" -c "from huggingface_hub import snapshot_download as s; print('weights:', s('baselabs/elephant-1'))"
      (cd "$D" && rm -rf elephant-1 && "$D/.venv/bin/hf" download baselabs/elephant-1 --local-dir elephant-1 \
        && source "$D/.venv/bin/activate" && bash elephant-1/setup.sh "$D") ;;
    *) echo "unknown decision model $DEC"; exit 1 ;;
  esac
  # import check (no GPU on the login node: the model itself is loaded only in the job)
  if [ "$DEC" = clef-flash ]; then
    "$P" -c "import sys; from huggingface_hub import snapshot_download as s; p=s('Cloudflare/clef-flash'); sys.path.insert(0,p); import joint_schema_model as j; print('clef-flash ok; systemone():', hasattr(j,'systemone'))"
  else
    "$P" -c "from qev.engine import DecisionEngine; from qev.schema import SystemOneRequest; print('elephant-1 ok')"
  fi
done
echo "done: $(ls $BASE/decenv)"
