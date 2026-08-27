# Scaling this kit to 70B and beyond

Short answer:

| Target | Works as-is? | What changes |
|---|---|---|
| 70B on **one** 8×H100 node | **Yes** | Nothing structural. Set `HF_TOKEN`, raise `WAIT_MIN`, sweep higher concurrency. |
| 405B across **several** nodes | No | Needs a Ray cluster — `scripts/serve_multinode.sh`, added for this. |
| The client / benchmark tooling | **Yes, unchanged** | `loadgen.py` talks HTTP. It does not care how many GPUs are behind the endpoint. |

The client side is the part that genuinely needs zero changes, and that's not an accident —
vLLM presents one OpenAI-compatible endpoint no matter how the model is sharded. Everything
about parallelism is a server-side concern.

---

## 1. 70B on a single multi-GPU node

This is the common case and it already works. `serve.sh` sets `--tensor-parallel-size` to
the number of GPUs it detects, so on an 8×H100 instance you get TP=8 automatically.

```bash
# on the instance
export HF_TOKEN=hf_...            # Llama 70B is gated — accept the license first
MODEL=meta-llama/Llama-3.3-70B-Instruct MAX_LEN=8192 WAIT_MIN=90 bash scripts/serve.sh
```

Ungated alternative, same size class: `Qwen/Qwen2.5-72B-Instruct`.

### What I added to `serve.sh` for this

A preflight block, because the failure modes at this size are expensive rather than merely
annoying — a 140 GB download that dies on a full disk costs you 30 minutes of GPU time:

- **VRAM check** — estimates bf16 weight size from the model name and warns if the cluster
  can't hold weights + KV cache
- **Disk check** — hard-fails *before* downloading if there isn't room
- **Gated-model hint** — tells you to set `HF_TOKEN` when the name looks like Llama/Gemma/Mistral
- **`WAIT_MIN`** — the health-wait was 30 min; a 140 GB pull needs more. Use `WAIT_MIN=90`.
- **`PP` / `DIST_BACKEND`** — pipeline parallelism and the Ray backend, for §2

### Sizing

```
weights_GB ≈ params × 2         (bf16)      70B → ~140 GB,  405B → ~810 GB
```

| Model | bf16 weights | Minimum viable | Comfortable |
|---|---|---|---|
| 70B | ~140 GB | 4×H100 80GB (tight, small KV cache) | 8×H100 (640 GB) |
| 70B **FP8** | ~70 GB | 2×H100 | 4×H100 |
| 405B | ~810 GB | 2 nodes × 8×H100 | 2–4 nodes |

**Two constraints that bite:**

1. **TP must divide the attention head count.** Llama-70B has 64 query heads and 8 KV heads,
   so TP ∈ {1,2,4,8} works and TP=6 does not. vLLM fails at startup with a divisibility error.
2. **Weights are only half the problem.** 140 GB of weights on 4×H100 (320 GB) leaves ~150 GB
   for KV cache, which sounds fine — but at ~2.5 MB/token for a 70B, that's your concurrency
   ceiling. On your A100 the 7B had 18.93 GiB of KV cache; that number is what the sweep is
   really measuring.

### Quantization is usually the better trade

An FP8 or AWQ checkpoint halves weight memory, which more than doubles the KV cache and
therefore the concurrency you can serve — often a bigger throughput win than adding GPUs:

```bash
MODEL=neuralmagic/Meta-Llama-3.1-70B-Instruct-FP8 MAX_LEN=8192 bash scripts/serve.sh
```

Worth benchmarking both and comparing the curves. That comparison is a better experiment
than either run alone.

---

## 2. Multiple nodes (only when it won't fit on one)

Don't reach for this unless the model genuinely exceeds a single instance. Cross-node
communication is far slower than NVLink, and it shows up directly in TPOT.

`scripts/serve_multinode.sh` builds a Ray cluster:

```bash
# HEAD node (also serves the API)
INSTALL_RAY=1 bash scripts/lambda_setup.sh        # ray is not installed by default
bash scripts/serve_multinode.sh head              # prints the join command

# EACH worker node
INSTALL_RAY=1 bash scripts/lambda_setup.sh
HEAD_IP=<head private ip> bash scripts/serve_multinode.sh worker

# back on the HEAD node, once workers have joined
NODES=2 MODEL=meta-llama/Llama-3.1-405B-Instruct WAIT_MIN=180 \
  bash scripts/serve_multinode.sh serve
```

It shows `ray status` and makes you confirm the GPU count before committing — a worker that
silently failed to join otherwise surfaces as a confusing OOM much later.

**The parallelism split it uses**, which is the standard one:

- **TP = GPUs per node.** Tensor parallelism is chatty (an all-reduce per layer), so it must
  stay on NVLink inside a box.
- **PP = number of nodes.** Pipeline parallelism only passes activations between stages, so
  it tolerates the slower network between instances.

**Requirements the scripts can't do for you:**

- All instances in the **same region**, using **private** IPs (`hostname -I`). NCCL over the
  public interface is slow or blocked.
- Same vLLM version, same model path on every node.
- Ray's ports open between instances on the private network.
- Weights present on **every** node — each pulls its own shards. A shared Lambda filesystem
  mounted on all of them is the sane way to do this; otherwise you download 810 GB per node.

---

## 3. Benchmarking a big model

**The client tooling is unchanged.** Same tunnel, same `loadgen.py`:

```bash
source .env && bash scripts/tunnel.sh
python client/loadgen.py --concurrency 1 4 16 64 128 256 --requests 128 \
       --input-tokens 1024 --output-tokens 256 --tag llama70b
```

### What to change for a fair large-model benchmark

- **Sweep further.** An 8×H100 node running 70B saturates far past c=32. If `peak_waiting`
  stays 0 and throughput is still climbing, you never reached the interesting regime.
- **More requests per level.** `--requests 128` or more; at high concurrency 32 requests
  finish before the batch is even full, and you measure warm-up rather than steady state.
- **Realistic shapes.** `--input-tokens 1024 --output-tokens 256` is closer to chat traffic
  than the 512/128 default. Prefill-heavy and decode-heavy workloads produce different
  curves — run both, they answer different questions.
- **Raise the timeout.** `--timeout 1200`; a queued request behind a full batch on a 70B can
  legitimately take minutes.
- **Watch `--max-num-seqs`.** The default 256 may be higher than your KV cache can support,
  in which case vLLM preempts. Preemption shows as sawtooth TPOT — check
  `vllm:num_preemptions_total` in `/metrics` if the curve looks strange.

### Expect a different shape

A 70B on 8 GPUs has far more KV cache but each token costs much more compute. Typically:
TTFT higher at low load, throughput ceiling much higher in absolute tokens/sec, and the
saturation knee at a much higher concurrency. **Tokens/sec per GPU is the number to compare
across configurations** — not raw throughput, which trivially favors more hardware.

### Cross-check with vLLM's own benchmark

```bash
# on the instance
~/vllm-env/bin/vllm bench serve --backend vllm --model meta-llama/Llama-3.3-70B-Instruct \
  --dataset-name random --random-input-len 1024 --random-output-len 256 \
  --num-prompts 500 --request-rate 20 --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 90,95,99
```

Running on the instance removes the tunnel from the measurement. If your `loadgen.py`
numbers and these disagree substantially, the tunnel is your bottleneck — worth knowing
before you draw conclusions about the GPU.

---

## 4. Cost warning

An 8×H100 node is roughly 8–10× the hourly rate of your A100. Multi-node multiplies that
again. At those rates:

- Decide the sweep **before** launching, and script it as one command
- Use a **filesystem** for weights — re-downloading 140 GB on an 8×H100 is real money
- `bash scripts/teardown.sh` the moment the benchmark finishes
- A 405B multi-node experiment can burn a meaningful fraction of a credit grant in an
  afternoon. Do the 70B single-node run first and confirm your tooling works end to end.

---

## 5. Honest limits of what's been tested

Everything in the original single-GPU path has been run end to end on your A100. The
additions here have **not** been executed against real multi-GPU hardware — the scripts are
syntax-checked and follow vLLM's documented flags, but the first 8×H100 run will likely
surface something (NCCL env, a head-count divisibility error, a Ray port). Budget a little
time for that on the first launch, and expect the preflight output to tell you which.
