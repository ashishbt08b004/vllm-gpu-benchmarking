#!/usr/bin/env bash
# Multi-node vLLM across several Lambda instances, via a Ray cluster.
# Only needed when the model does not fit on ONE instance (e.g. 405B on 2x 8xH100).
# For 70B on a single 8-GPU box you do NOT need this — use scripts/serve.sh.
#
# On the HEAD node (also serves the API):
#     bash scripts/serve_multinode.sh head
# On EACH worker node:
#     HEAD_IP=<head private ip> bash scripts/serve_multinode.sh worker
# Then back on the HEAD node, once all workers have joined:
#     NODES=2 MODEL=meta-llama/Llama-3.1-405B-Instruct bash scripts/serve_multinode.sh serve
set -euo pipefail

ROLE="${1:-}"
RAY_PORT="${RAY_PORT:-6379}"
GPUS_PER_NODE="$(nvidia-smi --list-gpus | wc -l | tr -d ' ')"
RAY=~/vllm-env/bin/ray

case "$ROLE" in
  head)
    # Use the PRIVATE interface — Lambda instances in a region share a private network,
    # and NCCL over the public NIC is slow or blocked.
    HEAD_IP="${HEAD_IP:-$(hostname -I | awk '{print $1}')}"
    echo "==> Ray head on $HEAD_IP:$RAY_PORT with $GPUS_PER_NODE GPUs"
    $RAY stop >/dev/null 2>&1 || true
    $RAY start --head --node-ip-address="$HEAD_IP" --port="$RAY_PORT" \
               --num-gpus="$GPUS_PER_NODE" --dashboard-host=0.0.0.0
    echo
    echo "Workers join with:   HEAD_IP=$HEAD_IP bash scripts/serve_multinode.sh worker"
    ;;

  worker)
    : "${HEAD_IP:?set HEAD_IP to the private IP of the head node}"
    echo "==> Joining Ray cluster at $HEAD_IP:$RAY_PORT with $GPUS_PER_NODE GPUs"
    $RAY stop >/dev/null 2>&1 || true
    $RAY start --address="$HEAD_IP:$RAY_PORT" --num-gpus="$GPUS_PER_NODE"
    $RAY status
    ;;

  serve)
    NODES="${NODES:-1}"
    MODEL="${MODEL:?set MODEL}"
    echo "==> Cluster state before serving:"
    $RAY status
    TOTAL_GPUS=$(( GPUS_PER_NODE * NODES ))
    echo "==> Expecting ${TOTAL_GPUS} GPUs across ${NODES} nodes"
    echo "    Confirm the GPU count above matches. If it doesn't, a worker hasn't joined."
    read -r -p "    Continue? [y/N] " ok; [ "$ok" = "y" ] || exit 1
    # TP within a node (fast NVLink), PP across nodes (slower network) — the standard split.
    TP="$GPUS_PER_NODE" PP="$NODES" DIST_BACKEND=ray WAIT_MIN="${WAIT_MIN:-60}" \
      MODEL="$MODEL" MAX_LEN="${MAX_LEN:-8192}" bash "$(dirname "$0")/serve.sh"
    ;;

  *)
    echo "usage: bash scripts/serve_multinode.sh {head|worker|serve}"; exit 1 ;;
esac
