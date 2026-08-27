#!/usr/bin/env bash
# Run this ON the Lambda instance.  Starts the vLLM OpenAI-compatible server in tmux.
#   bash scripts/serve.sh                       # defaults
#   MODEL=Qwen/Qwen3-8B MAX_LEN=16384 bash scripts/serve.sh
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-8192}"
GPU_UTIL="${GPU_UTIL:-0.90}"
MAX_SEQS="${MAX_SEQS:-256}"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found — this script runs ON the Lambda GPU instance, not on your Mac." >&2
  echo "  you are on: $(uname -s) $(hostname)" >&2
  echo "  connect first:  ssh -i \"\$LAMBDA_SSH_KEY\" \"\$LAMBDA\"  &&  cd ~/vllm-on-lambda" >&2
  echo "  already on the instance? then the GPU/driver is missing — check the instance type in the Lambda console." >&2
  exit 1
fi
TP="${TP:-$(nvidia-smi --list-gpus | wc -l)}"          # tensor-parallel = all GPUs on the box
PP="${PP:-1}"                                          # pipeline-parallel = number of NODES (multi-node only)
DIST_BACKEND="${DIST_BACKEND:-}"                       # "ray" for multi-node; empty = mp (single node)
WAIT_MIN="${WAIT_MIN:-30}"                             # 70B+ downloads need far longer than 8B
API_KEY="${VLLM_API_KEY:-dev-key-change-me}"
# FlashInfer's top-k/top-p sampler fails to initialise on some driver/GPU combos
# (crash in warmup at sampler.py -> flashinfer_sample). 0 = PyTorch/Triton path, always works.
# Set FLASHINFER_SAMPLER=1 to try the faster kernel.
export VLLM_USE_FLASHINFER_SAMPLER="${FLASHINFER_SAMPLER:-0}"
SESSION="vllm"

export HF_HUB_ENABLE_HF_TRANSFER=1                      # fast model download
[ -n "${HF_TOKEN:-}" ] && export HF_TOKEN

# ---- preflight: catch the expensive mistakes before a 140 GB download ----------
GPU_COUNT=$(nvidia-smi --list-gpus | wc -l | tr -d ' ')
VRAM_TOTAL_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk '{s+=$1} END {print int(s/1024)}')
DISK_FREE_GB=$(df -BG --output=avail "${HF_HOME:-$HOME/.cache}" 2>/dev/null | tail -1 | tr -dc '0-9')
echo "==> ${GPU_COUNT} GPU(s), ${VRAM_TOTAL_GB} GiB total VRAM, ${DISK_FREE_GB:-?} GiB free for weights"
echo "==> tensor-parallel=$TP  pipeline-parallel=$PP  max-model-len=$MAX_LEN"

case "$MODEL" in
  *405[Bb]*)                NEED_GB=810 ;;
  *70[Bb]*|*72[Bb]*)        NEED_GB=140 ;;
  *3[0-9][Bb]*)             NEED_GB=65  ;;
  *)                        NEED_GB=20  ;;
esac
if [ "$VRAM_TOTAL_GB" -lt "$NEED_GB" ]; then
  echo "WARNING: ~${NEED_GB} GiB of bf16 weights vs ${VRAM_TOTAL_GB} GiB VRAM — no room left for KV cache." >&2
  echo "  options: more GPUs, an FP8/AWQ quantized checkpoint, or a smaller model." >&2
  echo "  continuing in 10s (Ctrl-C to abort)"; sleep 10
fi
if [ -n "${DISK_FREE_GB:-}" ] && [ "$DISK_FREE_GB" -lt "$NEED_GB" ]; then
  echo "ERROR: only ${DISK_FREE_GB} GiB free but the checkpoint is ~${NEED_GB} GiB." >&2
  echo "  point HF_HOME at a Lambda filesystem or a larger volume." >&2
  exit 1
fi
if [ "$PP" -gt 1 ] && [ "$DIST_BACKEND" != "ray" ]; then
  echo "ERROR: PP>1 means multi-node — set DIST_BACKEND=ray and start the Ray cluster first." >&2
  echo "  see scripts/serve_multinode.sh" >&2
  exit 1
fi
case "$MODEL" in *[Ll]lama*|*[Gg]emma*|*[Mm]istral*)
  [ -z "${HF_TOKEN:-}" ] && echo "NOTE: $MODEL is likely gated — export HF_TOKEN if the download 401s" ;;
esac

mkdir -p ~/logs
tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session '$SESSION' already running. tmux attach -t $SESSION"; exit 1; }

read -r -d '' CMD <<CMDEOF || true
export PATH="\$HOME/.local/bin:\$PATH"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_TOKEN="${HF_TOKEN:-}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # point at a Lambda filesystem to persist weights
export VLLM_API_KEY="$API_KEY"
export VLLM_USE_FLASHINFER_SAMPLER="$VLLM_USE_FLASHINFER_SAMPLER"
~/vllm-env/bin/vllm serve "$MODEL" \
  --host 0.0.0.0 --port $PORT \
  --served-model-name "$MODEL" \
  --api-key "$API_KEY" \
  --max-model-len $MAX_LEN \
  --gpu-memory-utilization $GPU_UTIL \
  --max-num-seqs $MAX_SEQS \
  --tensor-parallel-size $TP \
  --pipeline-parallel-size $PP \
  ${DIST_BACKEND:+--distributed-executor-backend $DIST_BACKEND} \
  --enable-prefix-caching \
  2>&1 | tee ~/logs/vllm.log
CMDEOF

tmux new-session -d -s "$SESSION" "bash -lc '$CMD'"
echo "Started vLLM in tmux session '$SESSION'."
echo "  model=$MODEL  port=$PORT  max_len=$MAX_LEN  tp=$TP  max_num_seqs=$MAX_SEQS"
echo "  logs : tail -f ~/logs/vllm.log     attach: tmux attach -t $SESSION  (detach: Ctrl-b d)"
echo "  stop : tmux kill-session -t $SESSION"
echo
echo "Waiting for the server to become healthy (first run downloads weights)..."
for i in $(seq 1 $((WAIT_MIN * 12))); do
  if curl -fsS "http://localhost:$PORT/health" >/dev/null 2>&1; then
    echo; echo "READY after $((i * 5))s"
    curl -s -H "Authorization: Bearer $API_KEY" "http://localhost:$PORT/v1/models"; echo; exit 0
  fi
  # the server died — stop waiting and show why, instead of polling a dead process
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    echo; echo "ERROR: vLLM exited during startup. Root cause:"; echo
    awk '/EngineCore failed to start|Error|ERROR/{f=1} f' ~/logs/vllm.log | tail -30
    echo; echo "full log: ~/logs/vllm.log"; exit 1
  fi
  # progress every 30s so a long weight download does not look like a hang
  if [ $((i % 6)) -eq 0 ]; then
    printf "\r  %ds elapsed — %s" "$((i * 5))" "$(tail -1 ~/logs/vllm.log | cut -c1-90)"
  fi
  sleep 5
done
echo; echo "Not healthy after ${WAIT_MIN} min — check ~/logs/vllm.log"; exit 1
