#!/usr/bin/env bash
# Run this ON YOUR MAC. One command from "fresh instance IP" to "server running".
#
#   bash scripts/bootstrap.sh 129.x.x.x
#   MODEL=Qwen/Qwen2.5-1.5B-Instruct bash scripts/bootstrap.sh 129.x.x.x
#
# Idempotent: safe to re-run against the same instance.
set -euo pipefail

IP="${1:-}"
[ -z "$IP" ] && { echo "usage: bash scripts/bootstrap.sh <instance-ip>"; exit 1; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
[ -f .env ] || { echo "no .env — cp .env.example .env and fill it in first"; exit 1; }

# --- update .env with the new IP, keep everything else ------------------------
python3 - "$IP" <<'PY'
import pathlib, re, sys
ip = sys.argv[1]
p = pathlib.Path(".env")
t = p.read_text()
t = re.sub(r'^export LAMBDA=.*$', f'export LAMBDA=ubuntu@{ip}', t, flags=re.M)
p.write_text(t)
print(f"    .env -> LAMBDA=ubuntu@{ip}")
PY
set -a; . ./.env; set +a
: "${LAMBDA_SSH_KEY:?LAMBDA_SSH_KEY not set in .env}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
MAX_LEN="${MAX_LEN:-8192}"

# --- a recycled IP means a stale host key; clear it and accept the new one ----
echo "==> 1/5  SSH"
ssh-keygen -R "$IP" >/dev/null 2>&1 || true
until ssh -i "$LAMBDA_SSH_KEY" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 \
      "ubuntu@$IP" 'echo "    connected: $(hostname)"' 2>/dev/null; do
  echo "    waiting for sshd (instance still booting)..."; sleep 10
done

echo "==> 2/5  Sync project"
rsync -az --info=stats0 -e "ssh -i $LAMBDA_SSH_KEY" \
  --exclude .venv --exclude .git --exclude results --exclude __pycache__ \
  ./ "ubuntu@$IP:~/vllm-on-lambda/"
echo "    synced"

echo "==> 3/5  Install vLLM (skipped if already present)"
ssh -i "$LAMBDA_SSH_KEY" "ubuntu@$IP" \
  'test -x ~/vllm-env/bin/vllm && echo "    already installed" || bash ~/vllm-on-lambda/scripts/lambda_setup.sh'

echo "==> 4/5  Start the server"
ssh -i "$LAMBDA_SSH_KEY" "ubuntu@$IP" \
  "cd ~/vllm-on-lambda && HF_TOKEN='${HF_TOKEN:-}' VLLM_API_KEY='${VLLM_API_KEY:-dev-key-change-me}' \
   HF_HOME='${REMOTE_HF_HOME:-$HOME/.cache/huggingface}' \
   MODEL='$MODEL' MAX_LEN='$MAX_LEN' bash scripts/serve.sh"

cat <<MSG

==> 5/5  Ready. In a NEW terminal on your Mac:

    cd $HERE && source .env && bash scripts/tunnel.sh

  then, in a third terminal:

    cd $HERE && source .env && source .venv/bin/activate
    bash scripts/smoke_test.sh
    python client/loadgen.py --concurrency 1 4 8 16 32 --requests 32

  when you are done:  bash scripts/teardown.sh   (then terminate in the console)
MSG
