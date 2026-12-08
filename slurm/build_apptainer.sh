#!/usr/bin/env bash
# Optional: build an Apptainer image from the official vLLM container, for clusters where
# installing vLLM into a venv is not practical. Run where apptainer is available.
#
#   bash slurm/build_apptainer.sh /fh/fast/lastname_f/cellgemma/vllm-0.34.0.sif
#
# Then set CELLGEMMA_SIF in env.sh. The image contains vLLM; cellgemma_kit is picked up
# from this repository through PYTHONPATH (see cellgemma_exec in env.sh), so no rebuild is
# needed when the toolkit changes. Its only extra dependencies (numpy, safetensors,
# huggingface_hub, httpx) are already in the vLLM image.
set -euo pipefail
OUT="${1:-vllm-0.34.0.sif}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${TMPDIR:-/tmp}/apptainer-cache-$USER}"
apptainer pull "$OUT" docker://vllm/vllm-openai:v0.34.0
echo "Built $OUT. Set CELLGEMMA_SIF=$OUT in slurm/env.sh"
echo "If vLLM fails to start inside the container with permission errors, your site may need"
echo "'--fakeroot' added to the apptainer exec line in env.sh (ask your HPC team)."
