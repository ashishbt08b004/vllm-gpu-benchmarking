"""Simulated traffic generator for a vLLM (or any OpenAI-compatible) server.

Measures the four numbers that matter for LLM serving and shows how they move
as load increases:

  TTFT  time to first token          — what the user feels before text appears
  TPOT  time per output token        — how fast text then streams (1/TPOT = perceived speed)
  E2E   end-to-end request latency
  Throughput  output tokens/sec across all concurrent requests

While traffic runs it also samples the server's own /metrics endpoint, so you can
line up client-side latency with server-side queue depth and KV-cache pressure.

Closed loop (fixed concurrency sweep — the standard latency/throughput curve):
    python client/loadgen.py --concurrency 1 4 8 16 32 --requests 32

Open loop (Poisson arrivals at a fixed request rate — simulates real traffic):
    python client/loadgen.py --mode open --rate 2 5 10 --duration 60

Results land in results/ as CSV + JSON for plot_results.py.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

WORDS = (
    "inference latency throughput batch kernel tensor memory bandwidth cache token "
    "attention prefill decode scheduler queue quantization kv paging speculative router "
    "embedding transformer parameter gradient activation checkpoint replica autoscaler"
).split()


def make_prompt(target_tokens: int, seed: int) -> str:
    """~1.3 tokens per word for this vocabulary; exact prompt_tokens comes back in usage."""
    rng = random.Random(seed)
    n_words = max(8, int(target_tokens / 1.3))
    body = " ".join(rng.choice(WORDS) for _ in range(n_words))
    return f"Summarize the following technical notes in one paragraph.\n\n{body}"


@dataclass
class RequestResult:
    ok: bool
    ttft: float = 0.0
    e2e: float = 0.0
    tpot: float = 0.0
    itls: List[float] = field(default_factory=list, repr=False)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str = ""
    start: float = 0.0


async def one_request(
    client: httpx.AsyncClient, url: str, headers: Dict[str, str], payload: Dict[str, Any]
) -> RequestResult:
    t0 = time.perf_counter()
    ttft: Optional[float] = None
    last = t0
    itls: List[float] = []
    prompt_tokens = completion_tokens = 0
    chunk_count = 0
    try:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode()[:200]
                return RequestResult(ok=False, error=f"HTTP {resp.status_code}: {body}", start=t0)
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):  # final chunk, stream_options.include_usage
                    prompt_tokens = obj["usage"].get("prompt_tokens", 0)
                    completion_tokens = obj["usage"].get("completion_tokens", 0)
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content")
                if not delta:
                    continue
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                else:
                    itls.append(now - last)
                last = now
                chunk_count += 1
    except Exception as exc:  # noqa: BLE001 — a failed request is data, not a crash
        return RequestResult(ok=False, error=f"{type(exc).__name__}: {exc}", start=t0)

    e2e = time.perf_counter() - t0
    if ttft is None:
        return RequestResult(ok=False, error="no tokens returned", e2e=e2e, start=t0)
    completion_tokens = completion_tokens or chunk_count
    tpot = (e2e - ttft) / max(completion_tokens - 1, 1)
    return RequestResult(
        ok=True, ttft=ttft, e2e=e2e, tpot=tpot, itls=itls,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, start=t0,
    )


# --------------------------------------------------------------------------- metrics

GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting")
CACHE_GAUGES = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")  # name differs by version
COUNTERS = ("vllm:generation_tokens_total", "vllm:prompt_tokens_total")


def parse_prom(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, rest = line.partition("{" if "{" in line else " ")
        try:
            value = float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
        out[name] = out.get(name, 0.0) + value if name in COUNTERS else value
    return out


class MetricsSampler:
    """Polls /metrics in the background so we can report server-side pressure."""

    def __init__(self, base_url: str, interval: float = 0.5) -> None:
        self.url = base_url.rstrip("/") + "/metrics"
        self.interval = interval
        self.samples: List[Dict[str, float]] = []
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()

    async def _run(self) -> None:
        async with httpx.AsyncClient(timeout=5.0) as c:
            while not self._stop.is_set():
                try:
                    r = await c.get(self.url)
                    if r.status_code == 200:
                        self.samples.append(parse_prom(r.text))
                except Exception:  # noqa: BLE001 — /metrics may be unreachable; keep loading
                    pass
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=self.interval)
                except asyncio.TimeoutError:
                    pass

    def start(self) -> None:
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> Dict[str, float]:
        self._stop.set()
        if self._task:
            await self._task
        if not self.samples:
            return {}
        peak = lambda k: max((s.get(k, 0.0) for s in self.samples), default=0.0)  # noqa: E731
        cache_key = next((k for k in CACHE_GAUGES if any(k in s for s in self.samples)), CACHE_GAUGES[0])
        first, last = self.samples[0], self.samples[-1]
        return {
            "peak_running": peak("vllm:num_requests_running"),
            "peak_waiting": peak("vllm:num_requests_waiting"),
            "peak_kv_cache_pct": peak(cache_key) * 100,
            "server_gen_tokens": last.get("vllm:generation_tokens_total", 0.0)
            - first.get("vllm:generation_tokens_total", 0.0),
        }


# --------------------------------------------------------------------------- drivers

def build_payload(args: argparse.Namespace, seed: int) -> Dict[str, Any]:
    return {
        "model": args.model,
        "messages": [{"role": "user", "content": make_prompt(args.input_tokens, seed)}],
        "max_tokens": args.output_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        # fixed-length outputs make runs comparable; drop this for realistic length variance
        "ignore_eos": not args.natural_length,
    }


async def run_closed(args: argparse.Namespace, level: int) -> tuple[List[RequestResult], float]:
    """`level` requests in flight at all times, until args.requests have completed."""
    sem = asyncio.Semaphore(level)
    results: List[RequestResult] = []
    url = args.url.rstrip("/") + "/v1/chat/completions"
    headers = {"Authorization": f"Bearer {args.api_key}", "Content-Type": "application/json"}
    limits = httpx.Limits(max_connections=level + 8, max_keepalive_connections=level + 8)

    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        async def worker(i: int) -> None:
            async with sem:
                results.append(await one_request(client, url, headers, build_payload(args, i)))

        t0 = time.perf_counter()
        await asyncio.gather(*(worker(i) for i in range(args.requests)))
        wall = time.perf_counter() - t0
    return results, wall


async def run_open(args: argparse.Namespace, rate: float) -> tuple[List[RequestResult], float]:
    """Poisson arrivals at `rate` req/s for args.duration seconds — arrivals do NOT
    wait for earlier requests, so an overloaded server visibly builds a queue."""
    results: List[RequestResult] = []
    url = args.url.rstrip("/") + "/v1/chat/completions"
    headers = {"Authorization": f"Bearer {args.api_key}", "Content-Type": "application/json"}
    rng = random.Random(1234)
    tasks: List[asyncio.Task] = []

    async with httpx.AsyncClient(timeout=args.timeout, limits=httpx.Limits(max_connections=1024)) as client:
        t0 = time.perf_counter()
        i = 0
        while time.perf_counter() - t0 < args.duration:
            tasks.append(asyncio.create_task(one_request(client, url, headers, build_payload(args, i))))
            i += 1
            await asyncio.sleep(rng.expovariate(rate))
        results = list(await asyncio.gather(*tasks))
        wall = time.perf_counter() - t0
    return results, wall


# --------------------------------------------------------------------------- reporting

def pct(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(int(round(p / 100 * (len(s) - 1))), len(s) - 1)
    return s[k]


def summarize(label: str, results: List[RequestResult], wall: float, server: Dict[str, float]) -> Dict[str, Any]:
    ok = [r for r in results if r.ok]
    fail = [r for r in results if not r.ok]
    ttft = [r.ttft for r in ok]
    tpot = [r.tpot for r in ok]
    e2e = [r.e2e for r in ok]
    out_tok = sum(r.completion_tokens for r in ok)
    in_tok = sum(r.prompt_tokens for r in ok)
    row = {
        "label": label,
        "requests": len(results),
        "ok": len(ok),
        "failed": len(fail),
        "wall_s": round(wall, 2),
        "req_per_s": round(len(ok) / wall, 2) if wall else 0.0,
        "out_tok_per_s": round(out_tok / wall, 1) if wall else 0.0,
        "in_tok_per_s": round(in_tok / wall, 1) if wall else 0.0,
        "ttft_p50_ms": round(pct(ttft, 50) * 1000, 1),
        "ttft_p95_ms": round(pct(ttft, 95) * 1000, 1),
        "tpot_p50_ms": round(pct(tpot, 50) * 1000, 2),
        "tpot_p95_ms": round(pct(tpot, 95) * 1000, 2),
        "e2e_p50_s": round(pct(e2e, 50), 2),
        "e2e_p95_s": round(pct(e2e, 95), 2),
        "mean_out_tokens": round(statistics.mean([r.completion_tokens for r in ok]), 1) if ok else 0,
    }
    row.update({k: round(v, 2) for k, v in server.items()})
    if fail:
        row["first_error"] = fail[0].error[:120]
    return row


HEADERS = [
    ("label", 10), ("ok", 5), ("req_per_s", 10), ("out_tok_per_s", 14),
    ("ttft_p50_ms", 12), ("ttft_p95_ms", 12), ("tpot_p50_ms", 12),
    ("e2e_p95_s", 10), ("peak_running", 13), ("peak_waiting", 13), ("peak_kv_cache_pct", 14),
]


def print_table(rows: List[Dict[str, Any]]) -> None:
    print("\n" + " ".join(h.rjust(w) for h, w in HEADERS))
    print("-" * (sum(w for _, w in HEADERS) + len(HEADERS) - 1))
    for r in rows:
        print(" ".join(str(r.get(h, "-")).rjust(w) for h, w in HEADERS))
    print()


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=os.environ.get("VLLM_URL", "http://localhost:8000"))
    p.add_argument("--model", default=os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    p.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", "dev-key-change-me"))
    p.add_argument("--mode", choices=["closed", "open"], default="closed")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16, 32],
                   help="closed mode: in-flight request levels to sweep")
    p.add_argument("--requests", type=int, default=32, help="closed mode: requests per level")
    p.add_argument("--rate", type=float, nargs="+", default=[1, 2, 5, 10],
                   help="open mode: arrival rates (req/s) to sweep")
    p.add_argument("--duration", type=float, default=45, help="open mode: seconds per rate")
    p.add_argument("--input-tokens", type=int, default=512)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--natural-length", action="store_true",
                   help="let the model stop at EOS instead of forcing exactly --output-tokens")
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--tag", default="run", help="prefix for files written to results/")
    args = p.parse_args()

    print(f"server={args.url}  model={args.model}  mode={args.mode}  "
          f"in≈{args.input_tokens} out={args.output_tokens} tok")

    # warm up: first request pays CUDA-graph / cache costs that would skew level 1
    async with httpx.AsyncClient(timeout=args.timeout) as c:
        warm = await one_request(
            c, args.url.rstrip("/") + "/v1/chat/completions",
            {"Authorization": f"Bearer {args.api_key}"}, build_payload(args, 999_999),
        )
    if not warm.ok:
        raise SystemExit(f"warm-up request failed: {warm.error}")
    print(f"warm-up ok (ttft {warm.ttft * 1000:.0f} ms)\n")

    levels = args.concurrency if args.mode == "closed" else args.rate
    rows: List[Dict[str, Any]] = []
    per_request: List[Dict[str, Any]] = []

    for level in levels:
        label = f"c={level}" if args.mode == "closed" else f"{level}/s"
        print(f"--> {label} ...", flush=True)
        sampler = MetricsSampler(args.url)
        sampler.start()
        if args.mode == "closed":
            results, wall = await run_closed(args, int(level))
        else:
            results, wall = await run_open(args, float(level))
        server = await sampler.stop()
        row = summarize(label, results, wall, server)
        rows.append(row)
        for r in results:
            d = asdict(r)
            d.pop("itls", None)
            d["label"] = label
            per_request.append(d)
        print(f"    ok={row['ok']}/{row['requests']}  ttft_p50={row['ttft_p50_ms']}ms  "
              f"out_tok/s={row['out_tok_per_s']}  peak_waiting={row.get('peak_waiting', '-')}")
        await asyncio.sleep(3)  # let the server drain between levels

    print_table(rows)

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = RESULTS_DIR / f"{args.tag}-{args.mode}-{stamp}"
    with open(f"{base}-summary.json", "w") as f:
        # never record the API key — these files get committed and shared
        cfg = {k: v for k, v in vars(args).items() if k != "api_key"}
        json.dump({"config": cfg, "rows": rows}, f, indent=2)
    with open(f"{base}-summary.csv", "w") as f:
        cols = list(rows[0].keys())
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")
    with open(f"{base}-requests.csv", "w") as f:
        cols = list(per_request[0].keys())
        f.write(",".join(cols) + "\n")
        for r in per_request:
            f.write(",".join(str(r.get(c, "")).replace(",", ";") for c in cols) + "\n")
    print(f"wrote {base}-summary.json / -summary.csv / -requests.csv")
    print(f"plot: python client/plot_results.py {base}-summary.json")


if __name__ == "__main__":
    asyncio.run(main())
