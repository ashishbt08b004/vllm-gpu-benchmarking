"""Live terminal view of vLLM's server-side metrics. Run it in a second terminal
while loadgen.py drives traffic, and watch the queue build.

    python client/watch_metrics.py
    python client/watch_metrics.py --url http://localhost:8000 --interval 1
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict

import httpx

GAUGE_LABELS = [
    ("vllm:num_requests_running", "running"),
    ("vllm:num_requests_waiting", "queued"),
]
CACHE_KEYS = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")


def scrape(url: str) -> Dict[str, float]:
    text = httpx.get(url, timeout=5.0).text
    out: Dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        try:
            out[name] = float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
    return out


def bar(frac: float, width: int = 20) -> str:
    filled = max(0, min(width, int(frac * width)))
    return "[" + "#" * filled + "." * (width - filled) + "]"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=os.environ.get("VLLM_URL", "http://localhost:8000"))
    p.add_argument("--interval", type=float, default=1.0)
    args = p.parse_args()
    metrics_url = args.url.rstrip("/") + "/metrics"

    prev_gen = prev_prompt = None
    prev_t = None
    print(f"watching {metrics_url}  (Ctrl-C to stop)\n")
    print(f"{'time':8} {'running':>7} {'queued':>7} {'gen tok/s':>10} {'prompt tok/s':>13}  kv-cache")
    try:
        while True:
            t = time.perf_counter()
            try:
                m = scrape(metrics_url)
            except Exception as exc:  # noqa: BLE001
                print(f"  scrape failed: {type(exc).__name__}: {exc}")
                time.sleep(args.interval)
                continue
            gen = m.get("vllm:generation_tokens_total", 0.0)
            prompt = m.get("vllm:prompt_tokens_total", 0.0)
            kv = next((m[k] for k in CACHE_KEYS if k in m), 0.0)
            if prev_t is not None:
                dt = t - prev_t
                gen_rate = (gen - prev_gen) / dt
                prompt_rate = (prompt - prev_prompt) / dt
                print(f"{time.strftime('%H:%M:%S'):8} "
                      f"{m.get('vllm:num_requests_running', 0):7.0f} "
                      f"{m.get('vllm:num_requests_waiting', 0):7.0f} "
                      f"{gen_rate:10.1f} {prompt_rate:13.1f}  {bar(kv)} {kv * 100:5.1f}%")
            prev_gen, prev_prompt, prev_t = gen, prompt, t
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
