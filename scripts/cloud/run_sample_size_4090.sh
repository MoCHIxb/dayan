#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
[[ -x .venv-cloud8b/bin/python ]] || { echo 'Existing .venv-cloud8b required; no package changes' >&2; exit 2; }
exec .venv-cloud8b/bin/python -u scripts/run_research_sample_size.py "$@"
