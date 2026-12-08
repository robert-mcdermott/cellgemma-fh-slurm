#!/usr/bin/env bash
# Start a vLLM OpenAI-compatible server for CellGemma with the recommended settings.
#
#   export VLLM_API_KEY=$(openssl rand -base64 32)        # clients send this as a bearer token
#   ./vllm/serve_cellgemma.sh                      # model from $CELLGEMMA_MODEL_DIR or the Hub
#
# Environment overrides:
#   CELLGEMMA_MODEL_DIR   local model copy (default: google/cellgemma-e4b from the Hub)
#   VLLM_HOST / VLLM_PORT bind address (default 127.0.0.1:8000; use 0.0.0.0 only on a trusted network)
#   VLLM_GPU_MEMORY_UTILIZATION (default 0.90)   VLLM_MAX_NUM_SEQS (default 64)
#   VLLM_EXTRA_ARGS       anything else to pass to `vllm serve`
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${CELLGEMMA_MODEL_DIR:-google/cellgemma-e4b}"
TEMPLATE="${CELLGEMMA_CHAT_TEMPLATE:-$HERE/cellgemma_chat_template.jinja}"

if [[ -z "${VLLM_API_KEY:-}" ]]; then
  echo "WARNING: VLLM_API_KEY is not set; the server will accept unauthenticated requests." >&2
fi
if [[ -d "$MODEL" ]]; then
  export HF_HUB_OFFLINE=1   # serve the local copy without contacting the Hub
fi
# vLLM's built-in sampler needs no compiler; FlashInfer's compiles CUDA code with nvcc on first use.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

# shellcheck disable=SC2086
exec vllm serve "$MODEL" \
  --served-model-name cellgemma-e4b \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION:-0.90}" \
  --max-num-seqs "${VLLM_MAX_NUM_SEQS:-64}" \
  --enable-prefix-caching \
  --chat-template "$TEMPLATE" \
  --generation-config auto \
  --override-generation-config '{"temperature": 0.7, "top_p": 0.95, "top_k": 64}' \
  --host "${VLLM_HOST:-127.0.0.1}" \
  --port "${VLLM_PORT:-8000}" \
  ${VLLM_EXTRA_ARGS:-}
