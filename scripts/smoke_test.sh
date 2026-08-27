#!/usr/bin/env bash
# Works from your Mac (through the tunnel) or on the instance itself.
set -euo pipefail
URL="${VLLM_URL:-http://localhost:8000}"
KEY="${VLLM_API_KEY:-dev-key-change-me}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
AUTH=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json")

echo "== 1. health =="            ; curl -fsS "$URL/health" -w '%{http_code}\n'
echo "== 2. models =="            ; curl -fsS "${AUTH[@]}" "$URL/v1/models" | python3 -m json.tool
echo "== 3. chat completion =="
curl -fsS "${AUTH[@]}" "$URL/v1/chat/completions" -d "{
  \"model\": \"$MODEL\",
  \"messages\": [{\"role\":\"user\",\"content\":\"In one sentence: what is continuous batching?\"}],
  \"max_tokens\": 80, \"temperature\": 0.2
}" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["choices"][0]["message"]["content"]); print("usage:", d["usage"])'

echo "== 4. streaming (watch tokens arrive) =="
curl -N -fsS "${AUTH[@]}" "$URL/v1/chat/completions" -d "{
  \"model\": \"$MODEL\",
  \"messages\": [{\"role\":\"user\",\"content\":\"Count from 1 to 15.\"}],
  \"max_tokens\": 60, \"stream\": true
}" | awk 'NR<=20'   # awk (not head) drains the stream — head closes the pipe and curl reports error 23

echo
echo "== 5. metrics sample =="
curl -fsS "$URL/metrics" | grep -E '^vllm:(num_requests_(running|waiting)|kv_cache_usage_perc|gpu_cache_usage_perc|generation_tokens_total|prompt_tokens_total)' || true
