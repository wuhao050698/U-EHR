#!/usr/bin/env bash
# Run U-EHR on one or more tasks, sequentially.
#   bash scripts/run.sh <model>
# Environment: DATA_ROOT SUBSET TASKS MCP_URL VLLM_URL RESULT_ROOT EMBEDDING_MODEL EMBEDDING_GPU MAX_SEQ_LEN
#              DRY_RUN=1 (print the commands only)
# Extra arguments after <model> are passed to uehr/run.py.
set -euo pipefail
MODEL="${1:?model}"; shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"

DATA_ROOT="${DATA_ROOT:-data/AgentEHR-Bench/MIMICIVAgentBench}"
SUBSET="${SUBSET:-sample}"
TASKS="${TASKS:-diagnoses_ccs_100 labevents_100 microbiologyevents_100 prescriptions_100 procedures_ccs_100 transfers_100}"
MCP_URL="${MCP_URL:-http://127.0.0.1:5000/mcp}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:4002}"
RESULT_ROOT="${RESULT_ROOT:-results}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-BAAI/bge-m3}"
# Client-side context limit of the original launch scripts.
case "$MODEL" in *Qwen3-32B) DEFAULT_LEN=64000 ;; *) DEFAULT_LEN=40960 ;; esac
MAX_SEQ_LEN="${MAX_SEQ_LEN:-$DEFAULT_LEN}"

for TASK in $TASKS; do
  OUT="$RESULT_ROOT/$SUBSET/$MODEL/uehr"
  CMD=(python -m uehr.run
    --data_path "$DATA_ROOT/$SUBSET/$TASK.json" --ehr_path "$DATA_ROOT"
    --output_path "$OUT" --exp_name run1 --task "$TASK" --task_name "$TASK"
    --model_name_or_path "$MODEL" --vllm_server_url "$VLLM_URL" --mcp_url "$MCP_URL"
    --temperature 0.7 --top_p 0.8 --presence_penalty 1.0 --enable_thinking False
    --max_exec_steps 100 --max_seq_len "$MAX_SEQ_LEN" --num_runs 1 --score_strategy avg --resume True
    --agent_type mcp_uehr --summary_mode add_drop --sum_per_step 10
    --retriever_path "$EMBEDDING_MODEL" --retriever_device "${EMBEDDING_GPU:-0}"
    --update_memory True --memory_cache_path "$OUT/$TASK/run1"  # built online, case by case
    --uehr_theta_high 0.7 --uehr_theta_low 0.3 --uehr_top_k_positive 3 --uehr_top_k_negative 2
    --uehr_lambda 0.3 --uehr_ucb_c 1.414
    "$@")
  printf '%q ' "${CMD[@]}"; echo
  [[ -n "${DRY_RUN:-}" ]] || "${CMD[@]}"
done
