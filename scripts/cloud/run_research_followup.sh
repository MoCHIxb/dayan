#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/src:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ $# -eq 0 ]]; then set -- plan; fi
if [[ "${1:-plan}" == run || "${1:-}" == worker ]]; then export CUDA_VISIBLE_DEVICES=0; else export CUDA_VISIBLE_DEVICES=""; fi
exec .venv-cloud8b/bin/python -u scripts/run_research_followup.py "$@"
