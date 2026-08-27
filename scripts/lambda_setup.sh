#!/usr/bin/env bash
# Run this ON the Lambda instance (one time per instance).
# Installs uv + vLLM into ~/vllm-env and verifies the GPU is visible.
set -euo pipefail

echo "==> GPU check"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found — this script runs ON the Lambda GPU instance, not on your Mac." >&2
  echo "  you are on: $(uname -s) $(hostname)" >&2
  echo "  connect first:  ssh -i \"\$LAMBDA_SSH_KEY\" \"\$LAMBDA\"  &&  cd ~/vllm-on-lambda" >&2
  echo "  already on the instance? then the GPU/driver is missing — check the instance type in the Lambda console." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "==> Installing uv"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
grep -q '.local/bin' ~/.bashrc || echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
uv self update 2>/dev/null || true      # --torch-backend needs a recent uv
uv --version

echo "==> Creating ~/vllm-env (python 3.12)"
uv venv --python 3.12 --seed ~/vllm-env

echo "==> Installing vLLM (this pulls ~3-8 GB of CUDA wheels, takes 3-10 min)"
# --torch-backend=auto reads the installed CUDA driver and picks the matching torch wheel,
# instead of whatever CUDA build happens to be pinned as vllm's default.
uv pip install --python ~/vllm-env/bin/python --upgrade \
   vllm --torch-backend=auto 'huggingface_hub[hf_transfer]' \
   ${INSTALL_RAY:+ray}          # INSTALL_RAY=1 adds Ray, needed only for multi-node serving

echo "==> Verifying"
~/vllm-env/bin/python - <<'PY'
import torch, vllm
print("vllm     :", vllm.__version__)
print("torch    :", torch.__version__)
print("cuda ok  :", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  gpu[{i}] : {p.name}  {p.total_memory/1e9:.0f} GB")
PY

sudo apt-get install -y tmux >/dev/null 2>&1 || true
echo "==> Setup complete.  Next:  bash scripts/serve.sh"
