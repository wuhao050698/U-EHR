#!/usr/bin/env bash
# Download AgentEHR at the commit U-EHR was tested with, and point its hard-coded model and corpus paths
# to public Hugging Face models and to data/MedRAG.
#   bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
COMMIT=c03bd0cd54ce495c56fc0a565896fe54a0ef3290
DIR="${AGENTEHR_HOME:-third_party/AgentEHR}"

if [[ ! -d "$DIR/.git" ]]; then
  git clone https://github.com/BlueZeros/AgentEHR.git "$DIR"
fi
git -C "$DIR" checkout --quiet "$COMMIT"

TOOLS="$DIR/src/agentlite/mcp_tools"
sed -i \
  -e 's#/sfs/data/ShareModels/Embeddings/MedCPT-Query-Encoder#ncbi/MedCPT-Query-Encoder#g' \
  -e 's#/sfs/data/ShareModels/Embeddings/BioLORD-2023#FremyCompany/BioLORD-2023#g' \
  -e 's#/sfs/data/Datasets/MedRAG#data/MedRAG#g' \
  "$TOOLS/knowledge_tools.py" "$TOOLS/candidate_tools.py"
echo "AgentEHR is ready in $DIR"
