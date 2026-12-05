#!/usr/bin/env python3
"""#7 serving worklog: the shared benchmark client (PROTOCOL section 4). The same code measures both stacks.

Behaviour:
- Talks to the OpenAI-compatible /v1/completions endpoint, which both vLLM and SGLang serve.
- Prompts are random token IDs from a fixed seed, drawn from the tokenizer's regular vocabulary (no special
  tokens). They're sent as token-ID arrays, so no re-tokenization can change their length; the server's
  usage.prompt_tokens is checked against it.
- Every request uses max_tokens = output length, ignore_eos, stream_options.include_usage, and explicit neutral
  greedy sampling (SAMPLING below), so neither stack applies the model's generation_config defaults.
- Writes one JSON line per request to requests.jsonl. Each line holds:
  - phase (warmup | measure), point, index;
  - send time;
  - arrival time and text length of every streamed chunk;
  - usage, HTTP status and any error.
- Closed loop (--concurrency 1,2,4): each point runs in turn with clamp(8c, 32, 256) requests.
- Open loop (--rate 0.5,1): --num-requests Poisson arrivals per rate, from a fixed arrival seed.
- Warm-up (PROTOCOL section 3): 20 requests at the workload's input length, output capped at 64 tokens, at
  concurrency min(8, largest c). They're logged with phase=warmup and excluded from the summary.
- Writes summary.json: per point, throughput, TTFT/TPOT/ITL p50/p99, goodput, and the exact-token and error checks.
  The write-up's numbers are recomputed from requests.jsonl by analysis scripts; this summary only checks a run.
- v1.1: pooled connections expire after 2 s idle (make_session below), well before the servers close them at 5 s,
  so no request can pick up a connection the server is closing.

Usage:
  client.py --base-url http://127.0.0.1:8000 --tokenizer ~/models/Qwen3-1.7B --workload W1 \
            --concurrency 1,2,4,8 --out-dir <run_dir> [--seed 0] [--warmup 20] [--rate 1,2 --num-requests 200]
"""
import argparse
import asyncio
import json
import os
import sys
import time

import aiohttp
import numpy as np
from tokenizers import Tokenizer

# PROTOCOL section 4. W4's input is a shared prefix plus a unique suffix.
WORKLOADS = {
    "W1": dict(prefix=0, unique=256, out=256),
    "W2": dict(prefix=0, unique=2048, out=128),
    "W3": dict(prefix=0, unique=128, out=512),
    "W4": dict(prefix=1024, unique=128, out=128),
}
# PROTOCOL section 5, per request: (TTFT ms, TPOT ms). W3 is single-user and reported against the chat SLO.
SLO = {"W1": (1000, 50), "W2": (2000, 50), "W3": (1000, 50), "W4": (1000, 50)}
WARMUP_OUT = 64
# Greedy and neutral, sent explicitly in every request. Both stacks otherwise fill missing fields from the model's
# generation_config.json: Qwen2.5-7B adds repetition_penalty 1.05, top_k 20 and top_p 0.8, and SGLang logs
# "Using default chat sampling params from model generation config". Penalties cost compute and change outputs.
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
            "repetition_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0}
CLIENT_VERSION = "v1.1"
POOL_KEEPALIVE_S = 2.0


def make_session(read_timeout):
    """PROTOCOL v1.1: pooled connections expire after POOL_KEEPALIVE_S idle.
    Both servers close idle keep-alive connections after 5 s (uvicorn timeout_keep_alive, from
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE / SGLANG_TIMEOUT_KEEP_ALIVE). v1 used aiohttp's default of 15 s, and aiohttp hands
    out the OLDEST idle connection first, so a request could pick up one idle for ~5.0 s, race the server's close
    and fail with ServerDisconnectedError before any bytes (E1+E2: r1 and r3 vLLM M1 W2; diag/keepalive-evidence.sh).
    Reuse within a busy point is unchanged; only connections idle for 2-5 s are now replaced by new ones.
    force_close (a new connection per request) also fixes it, but adds connection setup to every request's TTFT."""
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=read_timeout)
    return aiohttp.ClientSession(timeout=timeout,
                                 connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=POOL_KEEPALIVE_S))


def prompts(seed, wl, key, n, vocab):
    """Deterministic token-ID prompts for one point. key separates points/phases so no two points share prompts
    (otherwise prefix caching would hit across points). W4's prefix depends on the seed only."""
    w = WORKLOADS[wl]
    rng = np.random.default_rng([seed, int(wl[1]), key])
    prefix = np.random.default_rng([seed, 4, 999_999]).integers(0, vocab, w["prefix"]).tolist() if w["prefix"] else []
    return [prefix + rng.integers(0, vocab, w["unique"]).tolist() for _ in range(n)]


async def one_request(session, url, ids, out_len, rec):
    body = {"model": "m", "prompt": ids, "max_tokens": out_len, "ignore_eos": True, **SAMPLING,
            "stream": True, "stream_options": {"include_usage": True}}
    chunks, usage, status, err = [], None, None, None
    rec["send_wall"] = time.time()
    t0 = time.perf_counter()
    try:
        async with session.post(url, json=body) as resp:
            status = resp.status
            if status != 200:
                err = (await resp.text())[:500]
            else:
                async for raw in resp.content:
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    t = time.perf_counter() - t0
                    obj = json.loads(data)
                    ch = obj.get("choices") or []
                    if ch:
                        chunks.append([round(t, 6), len(ch[0].get("text") or "")])
                    if obj.get("usage"):
                        usage = obj["usage"]
    except Exception as e:  # recorded, never retried: a failed request makes the run INVALID (condition 5)
        err = repr(e)[:500]
    rec.update(e2e=round(time.perf_counter() - t0, 6), status=status, error=err, chunks=chunks,
               prompt_tokens=(usage or {}).get("prompt_tokens"), completion_tokens=(usage or {}).get("completion_tokens"))
    return rec


async def run_point(session, url, plist, out_len, meta, concurrency=None, rate=None, arrival_seed=0, sink=None):
    recs = [dict(meta, index=i, input_len=len(p), output_len=out_len) for i, p in enumerate(plist)]
    if rate is None:  # closed loop: `concurrency` workers pull from one shared iterator
        it = iter(range(len(plist)))

        async def worker():
            for i in it:
                sink(await one_request(session, url, plist[i], out_len, recs[i]))
        await asyncio.gather(*[worker() for _ in range(concurrency)])
    else:  # open loop: Poisson arrivals, first one at t=0
        gaps = np.random.default_rng([arrival_seed, int(rate * 1000)]).exponential(1.0 / rate, len(plist))
        at = np.concatenate([[0.0], np.cumsum(gaps[:-1])])
        start, tasks = time.perf_counter(), []
        for i in range(len(plist)):
            delay = start + at[i] - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(one_request(session, url, plist[i], out_len, recs[i])))
        for r in await asyncio.gather(*tasks):
            sink(r)
    return recs


def pct(x, q):
    return round(float(np.percentile(x, q)), 3) if len(x) else None


def summarize(recs, wl):
    ok = [r for r in recs if r["status"] == 200 and r["error"] is None and r["chunks"]]
    exact = [r for r in ok if r["prompt_tokens"] == r["input_len"] and r["completion_tokens"] == r["output_len"]]
    t_start = min(r["send_wall"] for r in recs)
    t_end = max(r["send_wall"] + r["e2e"] for r in recs)
    dur = t_end - t_start
    ttft = [r["chunks"][0][0] * 1e3 for r in ok]
    tpot = [(r["e2e"] - r["chunks"][0][0]) * 1e3 / (r["completion_tokens"] - 1)
            for r in ok if (r["completion_tokens"] or 0) > 1]
    itl = [(b[0] - a[0]) * 1e3 for r in ok for a, b in zip(r["chunks"], r["chunks"][1:])]
    slo_ttft, slo_tpot = SLO[wl]
    good = [r for r in ok if r["chunks"][0][0] * 1e3 <= slo_ttft and (r["completion_tokens"] or 0) > 1
            and (r["e2e"] - r["chunks"][0][0]) * 1e3 / (r["completion_tokens"] - 1) <= slo_tpot]
    return {
        "n": len(recs), "n_ok": len(ok), "n_exact_tokens": len(exact), "n_errors": len(recs) - len(ok),
        "duration_s": round(dur, 3),
        "output_tok_per_s": round(sum(r["completion_tokens"] or 0 for r in ok) / dur, 2),
        "req_per_s": round(len(ok) / dur, 3),
        "goodput_req_per_s": round(len(good) / dur, 3),
        "ttft_ms_p50": pct(ttft, 50), "ttft_ms_p99": pct(ttft, 99),
        "tpot_ms_p50": pct(tpot, 50), "tpot_ms_p99": pct(tpot, 99),
        "itl_ms_p50": pct(itl, 50), "itl_ms_p99": pct(itl, 99),
        "chunks_per_request_mean": round(float(np.mean([len(r["chunks"]) for r in ok])), 2) if ok else None,
    }


async def main(a):
    wl = WORKLOADS[a.workload]
    vocab = Tokenizer.from_file(os.path.join(os.path.expanduser(a.tokenizer), "tokenizer.json")).get_vocab_size(with_added_tokens=False)
    url = a.base_url.rstrip("/") + "/v1/completions"
    os.makedirs(a.out_dir, exist_ok=True)
    out = open(os.path.join(a.out_dir, "requests.jsonl"), "a", buffering=1)

    def sink(r):
        out.write(json.dumps(r, separators=(",", ":")) + "\n")

    conc = [int(c) for c in a.concurrency.split(",")] if a.concurrency else []
    rates = [float(r) for r in a.rate.split(",")] if a.rate else []
    if bool(conc) == bool(rates):
        sys.exit("give exactly one of --concurrency or --rate")
    if a.workload == "W3" and conc != [1]:
        sys.exit("W3 is concurrency 1 only (PROTOCOL section 4)")
    summary = {"workload": a.workload, "seed": a.seed, "vocab_sampled": vocab, "base_url": a.base_url,
               "client_version": CLIENT_VERSION, "client_start_wall": time.time(), "points": []}
    async with make_session(a.read_timeout) as s:
        if a.warmup:
            wc = min(8, max(conc) if conc else 8)
            w_out = min(wl["out"], WARMUP_OUT)
            print(f"warm-up: {a.warmup} requests, out {w_out}, c={wc}", flush=True)
            wrecs = await run_point(s, url, prompts(a.seed, a.workload, 1, a.warmup, vocab), w_out,
                                    {"phase": "warmup", "point": f"c={wc}"}, concurrency=wc, sink=sink)
            summary["warmup"] = {"n": len(wrecs), "n_errors": sum(r["error"] is not None or r["status"] != 200 for r in wrecs)}
        summary["warmup_end_wall"] = time.time()
        for p in ([("c", c) for c in conc] + [("rate", r) for r in rates]):
            kind, v = p
            n = a.num_requests or (min(256, max(32, 8 * v)) if kind == "c" else 200)
            key = 1000 + v if kind == "c" else 100_000 + int(v * 1000)
            plist = prompts(a.seed, a.workload, key, n, vocab)
            name = f"c={v}" if kind == "c" else f"rate={v}"
            print(f"point {name}: {n} requests", flush=True)
            recs = await run_point(s, url, plist, wl["out"], {"phase": "measure", "point": name},
                                   concurrency=v if kind == "c" else None, rate=v if kind == "rate" else None,
                                   arrival_seed=a.seed, sink=sink)
            sm = dict(point=name, **summarize(recs, a.workload))
            summary["points"].append(sm)
            print(json.dumps(sm), flush=True)
            await asyncio.sleep(a.gap)
    summary["client_end_wall"] = time.time()
    summary["all_exact"] = all(p["n_exact_tokens"] == p["n"] for p in summary["points"])
    summary["all_ok"] = all(p["n_errors"] == 0 for p in summary["points"]) and summary.get("warmup", {}).get("n_errors", 0) == 0
    json.dump(summary, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1)
    out.close()
    return 0 if summary["all_ok"] and summary["all_exact"] else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--tokenizer", required=True, help="model directory holding tokenizer.json")
    ap.add_argument("--workload", required=True, choices=sorted(WORKLOADS))
    ap.add_argument("--concurrency", default="", help="closed loop, e.g. 1,2,4,8")
    ap.add_argument("--rate", default="", help="open loop, requests/s, e.g. 0.5,1,2")
    ap.add_argument("--num-requests", type=int, default=0, help="override clamp(8c,32,256) / 200")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gap", type=float, default=2.0, help="seconds between points")
    ap.add_argument("--read-timeout", type=float, default=300.0, help="seconds with no bytes before a request fails")
    ap.add_argument("--out-dir", required=True)
    sys.exit(asyncio.run(main(ap.parse_args())))
