#!/usr/bin/env bash
# Run this ON YOUR MAC.  Forwards localhost:8000 -> the Lambda instance's vLLM.
# Keeps the port private instead of opening 8000 to the internet.
set -euo pipefail
: "${LAMBDA:?source .env first}"
: "${LAMBDA_SSH_KEY:?source .env first}"
PORT="${PORT:-8000}"
echo "Tunnelling localhost:$PORT -> $LAMBDA:$PORT   (Ctrl-C to stop)"
exec ssh -i "$LAMBDA_SSH_KEY" -N \
  -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
  -L "$PORT:localhost:$PORT" "$LAMBDA"
