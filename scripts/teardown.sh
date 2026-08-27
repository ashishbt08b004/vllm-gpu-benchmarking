#!/usr/bin/env bash
# Run this ON YOUR MAC before terminating the instance.
# Rescues results, stops the server, and tells you exactly what to verify in the console.
set -uo pipefail

: "${LAMBDA:?source .env first}"
: "${LAMBDA_SSH_KEY:?source .env first}"
SSH=(ssh -i "$LAMBDA_SSH_KEY" -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new "$LAMBDA")
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> 1/4  Rescuing results from the instance (terminating deletes its disk)"
mkdir -p "$HERE/results"
rsync -avz -e "ssh -i $LAMBDA_SSH_KEY" "$LAMBDA:~/vllm-on-lambda/results/" "$HERE/results/" 2>/dev/null \
  && echo "    results synced" || echo "    (no results directory on the instance — nothing to rescue)"
rsync -avz -e "ssh -i $LAMBDA_SSH_KEY" "$LAMBDA:~/logs/vllm.log" "$HERE/results/vllm-last.log" 2>/dev/null \
  && echo "    server log saved to results/vllm-last.log" || true

echo "==> 2/4  Stopping vLLM"
"${SSH[@]}" 'tmux kill-session -t vllm 2>/dev/null; pkill -f "vllm serve" 2>/dev/null; sleep 2; echo "  tmux sessions now: $(tmux ls 2>&1 | head -3)"' || echo "    (instance unreachable — it may already be gone)"

echo "==> 3/4  Confirming the GPU is idle"
"${SSH[@]}" 'nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null || echo "  no nvidia-smi"' || true

cat <<'MSG'

==> 4/4  TERMINATE THE INSTANCE — this is the only step that stops billing.

    Stopping vLLM does NOT stop charges. Lambda bills for the instance as long
    as it exists, idle or not. There is no "pause" for on-demand instances.

    1. open  https://cloud.lambda.ai/instances
    2. select your instance -> Terminate -> confirm
    3. RELOAD the page and check the list is empty

    Step 3 is the one people skip. Do not close the tab until the instance is gone.

    Also check for anything else billable:
      - Filesystems (https://cloud.lambda.ai/filesystems) bill per GB-month even
        with no instance attached. Keep one only if you want the model cache;
        delete it otherwise.

MSG
echo "Local results:"; ls -la "$HERE/results" 2>/dev/null | tail -n +2 || echo "  (none)"
