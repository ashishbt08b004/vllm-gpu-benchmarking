# Hosting an open-weight LLM on Lambda GPUs

End-to-end: rent a GPU, serve an open-weight model with vLLM behind an OpenAI-compatible
API, send real requests, then drive simulated traffic and watch the serving metrics move.

```
   your Mac                    SSH tunnel :8000            Lambda GPU instance
┌──────────────────┐                                   ┌──────────────────────────┐
│ sample_requests  │──── POST /v1/chat/completions ────▶│  vLLM OpenAI server      │
│ loadgen.py       │                                    │   ├─ scheduler + queue   │
│ watch_metrics.py │◀─── GET  /metrics ─────────────────│   ├─ PagedAttention KV   │
│ Prometheus+Grafana│                                   │   └─ Qwen2.5-7B (bf16)   │
└──────────────────┘                                    └──────────────────────────┘
```

| | |
|---|---|
| **Time** | ~45 min (mostly weight download) |
| **Cost** | ~$1–3 of Lambda credit on a single A100/H100 |
| **You end with** | a working endpoint, a latency/throughput sweep, CSVs + a chart |

---

## 0. Files in this kit

See **[SCALING-TO-70B.md](SCALING-TO-70B.md)** for multi-GPU and multi-node serving.
See **[SHUTDOWN-AND-RELAUNCH.md](SHUTDOWN-AND-RELAUNCH.md)** for stopping without burning
credit, and for the one-command relaunch.

```
scripts/bootstrap.sh      run on your Mac    — fresh IP to running server, one command
scripts/teardown.sh       run on your Mac    — rescue results + stop everything before terminating
scripts/lambda_setup.sh   run on the instance — installs uv + vLLM, verifies the GPU
scripts/serve.sh          run on the instance — starts vLLM in tmux, waits for /health
scripts/tunnel.sh         run on your Mac    — forwards localhost:8000 to the instance
scripts/smoke_test.sh     5 curl checks: health, models, chat, streaming, metrics
client/sample_requests.py 4 worked examples incl. streaming TTFT and a concurrent burst
client/loadgen.py         the load simulator — concurrency/rate sweeps, TTFT/TPOT/throughput
client/watch_metrics.py   live terminal view of vLLM's server-side counters
client/plot_results.py    turns a sweep into a 4-panel PNG
monitoring/               Prometheus + Grafana (docker compose) with a vLLM dashboard
```

---

## 1. Pick the GPU and the model

Two things must fit in VRAM: **weights** and **KV cache**. Weights are fixed; KV cache is
what actually limits how many concurrent requests you can serve.

```
weights_GB    ≈ params × 2                    (bf16/fp16 — 7B ≈ 15 GB, 70B ≈ 140 GB)
kv_bytes/token = 2 × layers × kv_heads × head_dim × 2      (2 for K and V, 2 for bf16)
kv_tokens     ≈ (VRAM × gpu_memory_utilization − weights_GB) / kv_bytes_per_token
```

For `Qwen/Qwen2.5-7B-Instruct` (28 layers, 4 KV heads via GQA, head_dim 128):
`2 × 28 × 4 × 128 × 2 = 57 KB per token`.

| Lambda instance | VRAM | Fits (bf16) | Rough KV budget for Qwen2.5-7B |
|---|---|---|---|
| 1× A10 | 24 GB | 7–8B, tight | ~100k tokens → set `MAX_LEN=8192` |
| 1× A100 40GB | 40 GB | 7–13B comfortably | ~350k tokens ≈ 40+ concurrent 8k-context requests |
| 1× A100/H100 80GB | 80 GB | up to ~32B | ~1M tokens |
| 8× H100 | 640 GB | 70B–405B with `--tensor-parallel-size 8` | plenty |

**Start with 1× A100 40GB and a 7B model.** It's the cheapest configuration where the
metrics story is interesting — you can saturate it, but not instantly.

Model choice: `Qwen/Qwen2.5-7B-Instruct` is ungated and downloads without a token.
Llama and Gemma are gated — accept the license on huggingface.co and set `HF_TOKEN`.
For a 2-minute dry run on any GPU, use `Qwen/Qwen2.5-1.5B-Instruct`.

---

## 2. Launch the instance

In [cloud.lambda.ai](https://cloud.lambda.ai) → **Instances** → **Launch instance**:

1. Pick the instance type from the table above (region availability varies — take whatever
   region has capacity).
2. Attach your SSH key (or add one; the private key must live on your Mac).
3. **Filesystems**: attach one if you plan to relaunch instances often — it persists the
   HuggingFace cache so you don't re-download 15 GB every time. Optional for a single session.
4. Launch, wait for **Running**, copy the IP.

Lambda images ship the NVIDIA driver and CUDA already (Lambda Stack), so there's no driver
install step.

```bash
cd experiments/vllm-on-lambda
cp .env.example .env          # fill in LAMBDA, LAMBDA_SSH_KEY, MODEL, VLLM_API_KEY
source .env
# first connection: accept-new writes the host key instead of failing on an unknown host
ssh -i "$LAMBDA_SSH_KEY" -o StrictHostKeyChecking=accept-new "$LAMBDA" \
    'nvidia-smi --query-gpu=name,memory.total --format=csv'
```

---

## 3. Install vLLM on the instance

```bash
# from your Mac
rsync -avz -e "ssh -i $LAMBDA_SSH_KEY" --exclude .venv --exclude results ./ "$LAMBDA:~/vllm-on-lambda/"
ssh -i "$LAMBDA_SSH_KEY" "$LAMBDA"

# now on the instance
cd ~/vllm-on-lambda
bash scripts/lambda_setup.sh          # uv + vLLM into ~/vllm-env, ~5 min
```

The script prints `cuda ok : True` and the GPU name. If it doesn't, stop here — nothing
downstream will work.

---

## 4. Start the server

```bash
# on the instance
export HF_TOKEN=...                   # only for gated models
export VLLM_API_KEY=dev-key-change-me # must match your .env on the Mac
MODEL=Qwen/Qwen2.5-7B-Instruct MAX_LEN=8192 bash scripts/serve.sh
```

It launches vLLM inside `tmux` (so it survives your SSH session dropping) and blocks until
`/health` returns 200. First run downloads the weights — several minutes.

What the flags mean, because these are the knobs you'll tune later:

| Flag | Default here | Effect |
|---|---|---|
| `--max-model-len` | 8192 | max prompt+output tokens. Lower it if vLLM refuses to start for lack of KV space. |
| `--gpu-memory-utilization` | 0.90 | fraction of VRAM vLLM claims. Higher = bigger KV cache = more concurrency. 0.95 is usually safe on a dedicated box. |
| `--max-num-seqs` | 256 | ceiling on concurrent sequences in a batch. The main throughput-vs-latency dial. |
| `--tensor-parallel-size` | all GPUs | shards one model across GPUs. Only needed when weights don't fit on one. |
| `--enable-prefix-caching` | on | reuses KV for shared prompt prefixes — big win for repeated system prompts. |
| `--api-key` | from env | vLLM checks `Authorization: Bearer …`. Not optional if you ever open the port. |

Useful commands on the instance: `tail -f ~/logs/vllm.log`, `tmux attach -t vllm`
(detach with `Ctrl-b d`), `tmux kill-session -t vllm`, `watch -n1 nvidia-smi`.

### Reaching it from your Mac

Keep port 8000 closed and tunnel — the endpoint has no TLS and one shared key:

```bash
# on your Mac, in its own terminal, leave running
source .env && bash scripts/tunnel.sh
```

If you'd rather expose it (to share with classmates, or to point a hosted client at it),
open TCP 8000 in the Lambda console's firewall settings for **your IP only**, and treat
`VLLM_API_KEY` as a real secret. An open vLLM port is an open GPU for anyone who finds it.

---

## 5. Does it work?

```bash
# on your Mac, with the tunnel up
source .env
bash scripts/smoke_test.sh                      # curl: health, models, chat, stream, metrics

uv venv .venv && source .venv/bin/activate      # or python3 -m venv .venv
uv pip install -r client/requirements.txt
python client/sample_requests.py
```

`sample_requests.py` shows the four shapes you'll actually use:

1. **plain chat completion** — one request, one response, with token usage
2. **streaming** — prints TTFT and TPOT, the two numbers users perceive
3. **`/v1/completions`** — raw prompt, no chat template
4. **8 concurrent requests** — per-request latency rises slightly, aggregate throughput
   rises a lot. That's continuous batching: vLLM merges independent requests into one
   decode step instead of running them one after another.

Any OpenAI client works against this endpoint — point `base_url` at `http://localhost:8000/v1`
and pass any string as the key if you started vLLM without `--api-key`.

---

## 6. Simulate traffic and watch the metrics move

This is the part worth doing carefully. There are two load shapes and they answer different
questions.

### Closed loop — "how does the server behave at N in-flight requests?"

N requests are always in flight; a new one starts only when one finishes. This traces the
classic latency-vs-throughput curve.

```bash
python client/loadgen.py --concurrency 1 2 4 8 16 32 64 --requests 32 \
       --input-tokens 512 --output-tokens 128
```

### Open loop — "what happens at X requests/second?"

Poisson arrivals at a fixed rate, regardless of whether the server is keeping up. This is
what production traffic looks like, and it's the one that exposes a queue blowing up.

```bash
python client/loadgen.py --mode open --rate 1 2 5 10 20 --duration 60 \
       --input-tokens 512 --output-tokens 128
```

In a second terminal, watch the server's own view:

```bash
python client/watch_metrics.py
```

```
time     running  queued  gen tok/s  prompt tok/s  kv-cache
16:03:43      24       0     1832.6        4210.0  [#######.............]  37.5%
16:03:44      31      12     2015.4         980.1  [############........]  61.2%
```

Then chart the sweep:

```bash
python client/plot_results.py            # uses the newest results/*-summary.json
```

### What loadgen measures, and why each one matters

| Metric | Meaning | Why you care |
|---|---|---|
| **TTFT** | time to first token | Perceived responsiveness. Dominated by prefill + queue wait. Grows with prompt length and with queue depth. |
| **TPOT** | time per output token (after the first) | Streaming speed. `1/TPOT` = tokens/sec the user sees. Grows with batch size — memory-bandwidth-bound. |
| **E2E** | full request latency | ≈ `TTFT + TPOT × output_tokens`. What a non-streaming caller experiences. |
| **Output tok/s** | aggregate across all requests | Throughput = what you're paying the GPU for. |
| **peak_running / peak_waiting** | from vLLM's `/metrics` | `waiting > 0` means requests are queuing — the server is past capacity. |
| **peak_kv_cache_pct** | KV cache utilisation | At ~100% vLLM starts preempting/queuing. This is your real concurrency limit. |

The generator forces exact output lengths (`ignore_eos`) so runs are comparable; pass
`--natural-length` for realistic variable-length responses. Exact prompt/completion token
counts come from the server's own `usage` block, not from an estimate.

### Reading the curve

A healthy 7B on one A100 looks roughly like this. **Your numbers will differ** — the shape
is the point, not the values:

```
 label   ok  req_per_s  out_tok_per_s  ttft_p50_ms  tpot_p50_ms  e2e_p95_s  peak_running  peak_waiting  kv%
   c=1   32       1.4          178          42         5.4        0.8            1            0         3
   c=8   32       9.6         1230          61         6.4        1.1            8            0        18
  c=32   32      28.1         3600         138         9.1        1.9           32            0        62
  c=64   32      33.4         4280         402        14.8        3.4           58            9        94
 c=128   32      34.0         4350        1890        29.6        8.1           64           61        99
```

Three regimes, and every serving decision you make lives in one of them:

1. **Underloaded (c=1→8).** Throughput scales almost linearly, TTFT and TPOT barely move.
   The GPU is idle between tokens. You're paying for capacity you aren't using — this is
   why single-user benchmarks are misleading.
2. **Efficient batching (c=8→32).** Throughput keeps climbing, latency degrades gently.
   Continuous batching is amortising weight reads across more sequences. Somewhere in here
   is your operating point.
3. **Saturated (c≥64).** Throughput flattens — the GPU is doing all it can — but TTFT
   explodes because requests now sit in a queue. `peak_waiting > 0` and `kv%` near 100 are
   the tells. Adding load past this point only adds latency.

**The one-line takeaway:** find the largest concurrency where throughput is still rising
*and* p95 TTFT is inside your SLO. That's your per-GPU capacity; divide expected traffic by
it to size the fleet.

Experiments worth running once the baseline exists:

```bash
# long prompts: prefill-heavy, TTFT rises, throughput falls
python client/loadgen.py --concurrency 1 8 32 --input-tokens 4096 --output-tokens 128 --tag longprompt

# long outputs: decode-heavy, KV cache fills, concurrency limit drops
python client/loadgen.py --concurrency 1 8 32 --input-tokens 256 --output-tokens 1024 --tag longgen

# then restart the server with --max-num-seqs 16 and re-run: lower throughput ceiling,
# but far better tail latency under overload. That's the batching trade-off, made visible.
```

---

## 7. Grafana dashboard (optional but nice)

vLLM exposes Prometheus metrics at `/metrics`. With the tunnel up:

```bash
cd monitoring && docker compose up -d
open http://localhost:3000        # admin / admin → dashboard "vLLM Serving"
```

Six panels: in-flight vs queued requests, token throughput, TTFT percentiles, TPOT
percentiles, KV cache utilisation, e2e latency and finish reasons. Run a sweep and watch it
fill in live.

The metric names, if you want to build your own panels:

| Metric | Type | Notes |
|---|---|---|
| `vllm:num_requests_running` / `vllm:num_requests_waiting` | gauge | batch size and queue depth |
| `vllm:kv_cache_usage_perc` | gauge | 0–1. (older vLLM: `vllm:gpu_cache_usage_perc`) |
| `vllm:generation_tokens_total` / `vllm:prompt_tokens_total` | counter | wrap in `rate()` for tok/s |
| `vllm:time_to_first_token_seconds` | histogram | `histogram_quantile(0.95, sum(rate(…_bucket[5m])) by (le))` |
| `vllm:request_time_per_output_token_seconds` | histogram | per-request TPOT |
| `vllm:e2e_request_latency_seconds`, `vllm:request_queue_time_seconds` | histogram | queue time isolates overload |
| `vllm:request_success_total{finished_reason=…}` | counter | `stop` vs `length` vs `abort` |
| `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries` | counter | ratio = prefix-cache effectiveness |

### vLLM's own benchmark, for cross-checking

vLLM ships a load generator. Run it **on the instance** (no tunnel overhead) to sanity-check
your client-side numbers:

```bash
~/vllm-env/bin/vllm bench serve --backend vllm --model Qwen/Qwen2.5-7B-Instruct \
  --dataset-name random --random-input-len 512 --random-output-len 128 \
  --num-prompts 200 --request-rate 10 --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 90,95,99
```

`loadgen.py` exists alongside it because it's short enough to read, runs from your laptop,
sweeps levels in one command, and correlates client latency with server-side queue depth.

---

## 8. Cost control and teardown

A GPU instance bills while it exists, **including when it's idle and when it's stopped**.
Lambda has no "stopped but preserved" state for on-demand instances — terminating deletes
the local disk.

```bash
# on the instance, before terminating, if you want to keep results
exit
rsync -avz -e "ssh -i $LAMBDA_SSH_KEY" "$LAMBDA:~/vllm-on-lambda/results/" ./results/
```

Then **Terminate** in the Lambda console and confirm the instance is gone. Rough burn at
~$1.30/hr (A100 40GB): a careful run of this whole tutorial is about $1.50. Set a calendar
reminder — an instance left up overnight is ~$30.

To resume later without re-downloading weights, attach a Lambda **filesystem** and point the
cache at it: `export HF_HOME=/home/ubuntu/<filesystem-name>/hf` before `serve.sh`.

---

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ValueError: The model's max seq len is larger than the maximum number of tokens that can be stored in KV cache` | Not enough VRAM after weights. Lower `MAX_LEN`, or raise `GPU_UTIL` to 0.95, or use a smaller model. |
| `EngineCore failed to start`, traceback ends in `flashinfer_sample` | FlashInfer's sampler can't initialise on this driver/GPU. `serve.sh` now sets `VLLM_USE_FLASHINFER_SAMPLER=0` by default; re-enable with `FLASHINFER_SAMPLER=1`. |
| `Engine core initialization failed. See root cause above` | This is the wrapper, not the cause. Find the real one: `awk '/EngineCore failed to start/{f=1} f' ~/logs/vllm.log \| head -60`. |
| `CUDA out of memory` at startup | Another process holds VRAM (`nvidia-smi`, kill it), or `GPU_UTIL` too high. |
| Weight download crawls | `export HF_HUB_ENABLE_HF_TRANSFER=1` (setup installs it). Gated repo → set `HF_TOKEN` and accept the license. |
| `Host key verification failed` on first connect | Unknown host + a non-interactive flag. Connect once as `ssh -i "$LAMBDA_SSH_KEY" "$LAMBDA"` and answer `yes`, or pass `-o StrictHostKeyChecking=accept-new`. |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | Lambda reissued an IP you used before. Drop the stale entry: `ssh-keygen -R <ip>` — then reconnect and accept the new key. |
| `401 Unauthorized` from the client | `VLLM_API_KEY` on the Mac ≠ `--api-key` on the server. |
| Client hangs, no response | Tunnel died. Restart `scripts/tunnel.sh`; check `tail -f ~/logs/vllm.log`. |
| `httpx.ConnectError` from loadgen | Server still loading weights — wait for `/health` to return 200. |
| Throughput far below expectation | Measuring through the tunnel over a slow link, or `--input-tokens` so large you're prefill-bound. Cross-check with `vllm bench serve` on the instance. |
| Grafana panels empty | Prometheus can't reach `host.docker.internal:8000`. Check http://localhost:9090/targets; on Linux use `network_mode: host` + `localhost:8000`. |
| Requests get `finished_reason=abort` | Client timeout during overload. Raise `--timeout` or lower the load. |

---

## 10. Where to go next

- **Quantization** — serve the same model as AWQ/GPTQ/FP8 (`--quantization fp8`) and re-run
  the sweep. Roughly half the weight memory, so a much bigger KV cache and higher concurrency.
- **Bigger model, multi-GPU** — 70B on 4–8 GPUs with `--tensor-parallel-size`; watch how
  TPOT changes when every token needs a cross-GPU all-reduce.
- **Prefix caching** — send 200 requests sharing one long system prompt with and without
  `--enable-prefix-caching`, and compare `vllm:prefix_cache_hits` and TTFT.
- **Speculative decoding** — `--speculative-config` with a small draft model; it cuts TPOT at
  low concurrency and helps much less when the batch is already full.
- **Autoscaling shape** — the c-sweep gives you requests/sec per GPU. That number, plus your
  p95 TTFT SLO, is the whole input to a capacity plan.
