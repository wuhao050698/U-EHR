#!/usr/bin/env bash
# Serve a Qwen3 backbone:  bash scripts/serve_vllm.sh [model] [port]
# Extra vLLM flags can be given in VLLM_ARGS, e.g. VLLM_ARGS="--data-parallel-size 2".
set -euo pipefail
vllm serve "${1:-Qwen/Qwen3-32B}" --port "${2:-4002}" --dtype bfloat16 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
  --gpu-memory-utilization 0.96 --trust-remote-code ${VLLM_ARGS:-}
