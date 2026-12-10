"""#7 serving worklog: shared definitions for analysis/*.py (PROTOCOL sections 3-8).

Everything here reads data/raw and never writes to it. Derived files go to data/derived only. With PLATFORM=mi300x
(#7 part 2) the same holds for data/raw-mi300x and data/derived-mi300x.
Per-point metrics come from bench/points.py (the same code that checked every run against the client's summary),
so the analysis and the harness can't disagree about a definition.
"""
import json
import os
import pathlib
import statistics
import sys

REPO = pathlib.Path.home() / "serving-worklog"
# PLATFORM picks the dataset: "laptop" (part 1, the default: data/raw -> data/derived) or "mi300x" (#7 part 2, PROTOCOL
# v1.4: data/raw-mi300x -> data/derived-mi300x, models M2 and M3, KV sizes per run). Unset, nothing in part 1
# changes; run.sh never sets it (run-mi300x.sh does).
PLATFORM = os.environ.get("PLATFORM", "laptop")
if PLATFORM not in ("laptop", "mi300x"):
    raise SystemExit(f"PLATFORM={PLATFORM!r}: use laptop (part 1) or mi300x (part 2)")
PART2 = PLATFORM == "mi300x"
RAW_NAME, DERIVED_NAME = ("data/raw-mi300x", "data/derived-mi300x") if PART2 else ("data/raw", "data/derived")
# RAW_DIR and DERIVED_DIR only for trying the scripts (on data/test, say) without touching the committed outputs;
# run.sh never sets them
RAW = pathlib.Path(os.environ.get("RAW_DIR", REPO / RAW_NAME))
DERIVED = pathlib.Path(os.environ.get("DERIVED_DIR", REPO / DERIVED_NAME))
# part 2: the VM's step-0 files (bandwidth.json, model-bytes.json, kv-probe.json), where pull-from-vm.sh copies them
STEP0 = pathlib.Path(os.environ.get("STEP0_DIR", REPO / "data/mi300x-step0"))
sys.path.insert(0, str(REPO / "bench"))
import points  # noqa: E402  bench/points.py

STACKS = ("vllm", "sglang")
MODELS = ("M2", "M3") if PART2 else ("M1", "M2")
WORKLOADS = {"W1": (256, 256), "W2": (2048, 128), "W3": (128, 512), "W4": (1152, 128)}  # (input, output) tokens
# Part 1's frozen sizes. Part 2 has none here: every run.json carries its own (pins, kv_logged), and limits() reads them.
N_KV = {} if PART2 else {"M1": 11520, "M2": 7936,  # frozen KV-cache tokens, PROTOCOL section 3
                         "M4": 4224}  # E7's Qwen3-8B-AWQ (v1.6): not a sweep model, so not in MODELS
# 2 x KV heads x 128 x 2 B x layers, PROTOCOL section 3
KV_BYTES_PER_TOKEN = {} if PART2 else {"M1": 114_688, "M2": 57_344, "M4": 147_456}
BW_BYTES_PER_S = None if PART2 else 358e9  # measured bandwidth ceiling, PROTOCOL section 1 (part 2: bandwidth())
HIGH_C = (128, 256) if PART2 else ()  # part 2: E2's high-c runs, one more run per cell with --num-requests 1024
CONCURRENCY = (1, 2, 4, 8, 16, 32, 64) + HIGH_C
DIFF_RATIO = 1.10  # PROTOCOL section 8: a difference counts only if it exceeds 10 % ...


def all_runs():
    """(dir, run.json) for every run folder that has a run.json, VALID or not, oldest first."""
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        rj = d / "run.json"
        if rj.exists():
            yield d, json.loads(rj.read_text())


def repeat_of(run_id):
    return int(run_id.rsplit("-r", 1)[1])


def pattern(run):
    """Load pattern of a run, from its run.json: 'rate' for the open-loop Poisson sweep (E3, client --rate), else 'c'
    for the closed-loop concurrency sweep (E1, E2). Points are named 'c=8' or 'rate=1.7' to match."""
    return "rate" if "--rate" in run.get("sweep_args", []) else "c"


def conc(point):
    kind, v = point.split("=")
    if kind != "c":
        raise ValueError(f"{point!r} is not a closed-loop point; split runs by pattern() first")
    return int(v)


def rate_of(point):
    """Nominal rate of an open-loop point, as the client names it ('rate=3.0' -> 3.0)."""
    kind, v = point.split("=")
    if kind != "rate":
        raise ValueError(f"{point!r} is not an open-loop point; split runs by pattern() first")
    return float(v)


def open_loop_extras(run_dir):
    """Per open-loop point, what bench/points.py doesn't give, from requests.jsonl:

    - realised_rate = (n - 1) / (last send - first send) over the point's measured requests: the rate the server was
      actually offered. With 200 requests from a fixed arrival seed it is -9 % to +18 % off the nominal rate, the
      same on both stacks (step0-log, 2026-12-05 13:45). sched_rate is the same formula on the seeded schedule;
    - late_ms_max: the client draws gaps from default_rng([seed, int(rate * 1000)]).exponential(1 / rate, n), first
      request at t = 0 (bench/client.py); the maximum of (recorded send offset - scheduled offset) says whether it
      kept to that schedule;
    - n_good: requests meeting both SLOs, with points.py's own SLO table and test (OK requests, per-request TTFT and
      TPOT), so n_good / duration reproduces points.py's goodput; e3.py checks that it does.
    Returns {point: {"realised_rate", "sched_rate", "late_ms_max", "n_good"}}.
    """
    import numpy as np
    d = pathlib.Path(run_dir)
    seed = json.loads((d / "summary.json").read_text())["seed"]
    s_ttft, s_tpot = points.SLO[json.loads((d / "run.json").read_text())["workload"]]
    recs = {}
    for line in open(d / "requests.jsonl"):
        r = json.loads(line)
        if r["phase"] == "measure":
            recs.setdefault(r["point"], []).append(r)
    out = {}
    for point, rs in recs.items():
        rs.sort(key=lambda r: r["index"])
        rate = rate_of(point)
        sent = np.array([r["send_wall"] for r in rs]) - rs[0]["send_wall"]
        gaps = np.random.default_rng([seed, int(rate * 1000)]).exponential(1.0 / rate, len(rs))
        at = np.concatenate([[0.0], np.cumsum(gaps[:-1])])
        ok = [r for r in rs if r["status"] == 200 and r["error"] is None and r["chunks"]]
        n_good = sum(1 for r in ok if r["chunks"][0][0] * 1e3 <= s_ttft and
                     (r["e2e"] - r["chunks"][0][0]) * 1e3 / (r["completion_tokens"] - 1) <= s_tpot)
        out[point] = {"realised_rate": round((len(rs) - 1) / float(sent.max()), 4),
                      "sched_rate": round((len(rs) - 1) / float(at[-1]), 4),
                      "late_ms_max": round(float(np.max(sent - at)) * 1e3, 2), "n_good": n_good}
    return out


SHARED_PREFIX = {"W4": 1024}  # W4's shared-prefix tokens, the same in every request of a run (PROTOCOL section 4)


def kv_limited(model, workload, c, n_kv=None, prefix_cached=False):
    """PROTOCOL section 4: a point is KV-limited when c x (input + output) > N.

    v1.3 (E4, E5): N is the run's own KV size (n_kv; kv-4224 runs hold 4,224 tokens), and with prefix caching on, W4's
    shared prefix is held once: 1,024 + c x (128 + 128) > N. With no extra arguments this is v1.2's rule unchanged."""
    i, o = WORKLOADS[workload]
    held = SHARED_PREFIX.get(workload, 0) if prefix_cached else 0
    return held + c * (i - held + o) > (n_kv or N_KV[model])


def limits(run, c, prefix_cached=False):
    """Part 2 (PROTOCOL v1.4; mi300x/hybrid-kv-rule.md): {"kv_limited", "slot_limited"} for one closed-loop point
    at concurrency c, from the run's own run.json: the pinned sizes (run["pins"], kv_tokens, kv_pool_bytes) and the
    capacity lines the server printed (kv_logged). Tokens held: c x (input + output), or with prefix caching on in W4,
    the shared prefix once plus c x the rest (v1.3).
    - KV-limited: the tokens exceed the token capacity the server logged (vLLM's "GPU KV cache size", SGLang's
      max_total_num_tokens; the pinned kv_tokens if it logged none). For M2 that is part 1's rule: both stacks hold N.
      vLLM on a hybrid model (M3) gets one pool in bytes, so there it is c x (tokens x KV bytes per token + one state
      slot) > the pinned --kv-cache-memory-bytes (its log line rounds to 0.01 GiB). An estimate: vLLM pages both kinds
      of state in blocks and, with prefix caching on, may keep extra state per request; kv_logged keeps its own lines.
    - Slot-limited: c is above the running cap the server logged (SGLang's max_running_requests; on M3 with the radix
      cache on that is S // 3). None where the server logs no cap: vLLM doesn't print max_num_seqs (its default in
      0.34.0's source is 1,024 on a GPU with >= 160 GiB, above every c here)."""
    i, o = WORKLOADS[run["workload"]]
    held = SHARED_PREFIX.get(run["workload"], 0) if prefix_cached else 0
    tokens = held + c * (i - held + o)
    logged = run.get("kv_logged") or {}
    s = run["stack"]
    if run.get("kv_hybrid") and s == "vllm":
        pm = run["pins"]["models"][run["model"]]
        kvl = tokens * pm["kv_bytes_per_token"] + c * pm["state_bytes_per_seq"] > run["kv_pool_bytes"]
    else:
        n = logged.get("kv_cache_tokens" if s == "vllm" else "max_total_num_tokens")
        kvl = tokens > (n if n is not None else run["kv_tokens"])
    cap = logged.get("max_running_requests") if s == "sglang" else None
    return {"kv_limited": kvl, "slot_limited": None if cap is None else c > cap}


def bandwidth():
    """(bytes per second, where it comes from) for E1's roofline. Part 1: 358 GB/s (PROTOCOL section 1). Part 2: the
    VM's own copy bandwidth, measured at step 0 by harness/bandwidth.py in the vLLM image, at its largest copy size
    (gb_per_s as recorded in bandwidth.json)."""
    if not PART2:
        return BW_BYTES_PER_S, "PROTOCOL section 1"
    b = json.loads((STEP0 / "bandwidth.json").read_text())
    r = max(b["results"], key=lambda x: x["bytes"])
    return r["gb_per_s"] * 1e9, (f"a {r['gib']:g} GiB device copy on {b['device_name']}, median of "
                                 f"{r['iters'] - 1} (step 0, harness/bandwidth.py)")


def spread(vals):
    """PROTOCOL section 8: median of the repeats plus the min-max range."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, None
    return statistics.median(vals), min(vals), max(vals)


MIN_REPEATS = 3  # section 8 compares cells of 3 repeats


def short(n_a, n_b=MIN_REPEATS):
    """Part 2 (PROTOCOL v1.4, 10.10): a cell, or a pair of cells, left by the uptime limit with some VALID repeats but
    fewer than 3 on a side. It is reported with the repeats it has and marked short, and section 8's rule isn't applied
    to it. Part 1's cells all have their 3 repeats, so its outputs don't change."""
    return PART2 and min(n_a, n_b) > 0 and min(n_a, n_b) < MIN_REPEATS


def n_txt(n):
    """' (n = 2)' after a short cell's value, '' otherwise."""
    return f" (n = {n})" if short(n) else ""


def compare(a_vals, b_vals, higher_is_better):
    """PROTOCOL section 8: a difference counts only if it exceeds 10 % and the min-max ranges don't overlap.

    "Exceeds 10 %" is read as: the larger median is more than 1.10 x the smaller one. Returns (winner, ratio):
    winner is "a", "b" or None (no clear difference); ratio = larger median / smaller median (None if either is 0).
    """
    am, alo, ahi = spread(a_vals)
    bm, blo, bhi = spread(b_vals)
    if am is None or bm is None:
        return None, None
    overlap = not (ahi < blo or bhi < alo)
    lo_m, hi_m = min(am, bm), max(am, bm)
    ratio = hi_m / lo_m if lo_m > 0 else None
    big = (ratio is None and hi_m > 0) or (ratio is not None and ratio > DIFF_RATIO)
    if not big or overlap:
        return None, ratio
    a_bigger = am > bm
    return ("a" if a_bigger == higher_is_better else "b"), ratio


def write_csv(path, rows, cols=None):
    import csv
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = cols or list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def ratio_txt(r):
    """Two decimals, or three when two would round to 1.10 and hide that the ratio is over the 10 % threshold."""
    if r is None:
        return "∞"
    return fmt(r, 3 if round(r, 2) <= 1.10 else 2)


def fmt(x, nd=1):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}" if isinstance(x, int) else str(x)
