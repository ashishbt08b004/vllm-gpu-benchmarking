"""Sample requests against a vLLM OpenAI-compatible server.

    python client/sample_requests.py
    VLLM_URL=http://localhost:8000 MODEL=Qwen/Qwen2.5-7B-Instruct python client/sample_requests.py
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

BASE_URL = os.environ.get("VLLM_URL", "http://localhost:8000").rstrip("/") + "/v1"
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct")
client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("VLLM_API_KEY", "dev-key-change-me"))


def one_shot() -> None:
    print("\n=== 1. plain chat completion ===")
    t0 = time.perf_counter()
    r = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Explain KV cache in two sentences."},
        ],
        max_tokens=120,
        temperature=0.2,
    )
    print(r.choices[0].message.content.strip())
    print(f"[e2e {time.perf_counter() - t0:.2f}s  prompt={r.usage.prompt_tokens} "
          f"completion={r.usage.completion_tokens}]")


def streaming() -> None:
    """Streaming is how you observe TTFT — the latency users actually feel."""
    print("\n=== 2. streaming, with TTFT / TPOT ===")
    t0 = time.perf_counter()
    ttft = None
    n = 0
    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Write a haiku about GPU memory bandwidth."}],
        max_tokens=100,
        stream=True,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if not delta:
            continue
        if ttft is None:
            ttft = time.perf_counter() - t0
        n += 1
        print(delta, end="", flush=True)
    e2e = time.perf_counter() - t0
    tpot = (e2e - ttft) / max(n - 1, 1)
    print(f"\n[ttft {ttft * 1000:.0f} ms  tpot {tpot * 1000:.1f} ms/tok  "
          f"e2e {e2e:.2f}s  {n / e2e:.1f} tok/s for this stream]")


def base_completion() -> None:
    print("\n=== 3. /v1/completions (raw, no chat template) ===")
    r = client.completions.create(
        model=MODEL, prompt="The three pillars of LLM inference performance are", max_tokens=60
    )
    print(r.choices[0].text.strip())


def concurrent_burst(n: int = 8) -> None:
    """Eight at once. Per-request latency rises a little; total throughput rises a lot.
    That is continuous batching doing its job."""
    print(f"\n=== 4. {n} concurrent requests (continuous batching) ===")

    def ask(i: int) -> tuple[int, float, int]:
        t0 = time.perf_counter()
        r = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": f"Give fact #{i} about the number {i * 7}."}],
            max_tokens=100,
        )
        return i, time.perf_counter() - t0, r.usage.completion_tokens

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as pool:
        results = list(pool.map(ask, range(n)))
    wall = time.perf_counter() - t0
    toks = sum(r[2] for r in results)
    for i, lat, tk in results:
        print(f"  req {i}: {lat:5.2f}s  {tk:3d} tok")
    print(f"[wall {wall:.2f}s  aggregate {toks / wall:.0f} output tok/s across {n} streams]")


if __name__ == "__main__":
    print(f"server : {BASE_URL}\nmodel  : {MODEL}")
    one_shot()
    streaming()
    base_completion()
    concurrent_burst()
