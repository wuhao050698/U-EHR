#!/usr/bin/env bash
# Start one EHR tool server. It holds the currently loaded patient in memory,
# so every evaluation process running in parallel needs its own server and port.
#   bash scripts/serve_mcp.sh [port] [gpu]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${JAVA_HOME:?Set JAVA_HOME to a JDK 21 installation (required by pyserini)}"
export PATH="$JAVA_HOME/bin:$PATH"
CUDA_VISIBLE_DEVICES="${2:-0}" python "${AGENTEHR_HOME:-third_party/AgentEHR}/src/run_mcp_server.py" --mode http --host 127.0.0.1 --port "${1:-5000}" \
  --data_path "${DATA_ROOT:-data/AgentEHR-Bench/MIMICIVAgentBench}"
