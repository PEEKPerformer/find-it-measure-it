#!/bin/bash
# Copy small run outputs (predictions, meta, metrics logs; no adapters) from the cluster to outputs/parser_llm/runs/.
#   bash scripts/parser_llm/pull.sh base_sel [ft3000 ...]
# The remote path is resolved on the cluster and never echoed (it contains the NetID).
set -euo pipefail
cd "$(dirname "$0")/../.."
R=$(ssh hpc 'echo /scratch/YOUR_ACCOUNT/$USER/mic_hackathon/parser')
for RUN in "$@"; do
    mkdir -p "outputs/parser_llm/runs/$RUN"
    rsync -a --exclude 'adapter/' --exclude '*.safetensors' --exclude 'checkpoint-*' "hpc:$R/runs/$RUN/" "outputs/parser_llm/runs/$RUN/"
done
# mask the NetID in any copied text file (logs can contain paths)
NETID=$(ssh hpc 'echo $USER')
{ grep -rl "$NETID" outputs/parser_llm/runs 2>/dev/null || true; } | while read -r F; do sed -i '' "s/$NETID/<user>/g" "$F"; done
echo "pulled: $*"
