"""#7 serving worklog: shared definitions for analysis/*.py (PROTOCOL sections 3-8).

Everything here reads data/raw and never writes to it. Derived files go to data/derived only.
Per-point metrics come from bench/points.py (the same code that checked every run against the client's summary),
so the analysis and the harness can't disagree about a definition.
"""
import json
import os
import pathlib
import statistics
import sys

REPO = pathlib.Path.home() / "serving-worklog"
RAW = REPO / "data/raw"
# DERIVED_DIR only for trying the scripts without touching the committed outputs; run.sh never sets it
DERIVED = pathlib.Path(os.environ.get("DERIVED_DIR", REPO / "data/derived"))
sys.path.insert(0, str(REPO / "bench"))
import points  # noqa: E402  bench/points.py

STACKS = ("vllm", "sglang")
MODELS = ("M1", "M2")
WORKLOADS = {"W1": (256, 256), "W2": (2048, 128), "W3": (128, 512), "W4": (1152, 128)}  # (input, output) tokens
N_KV = {"M1": 11520, "M2": 7936}  # frozen KV-cache tokens, PROTOCOL section 3
KV_BYTES_PER_TOKEN = {"M1": 114_688, "M2": 57_344}  # 2 x KV heads x 128 x 2 B x layers, PROTOCOL section 3
BW_BYTES_PER_S = 358e9  # measured bandwidth ceiling, PROTOCOL section 1
CONCURRENCY = (1, 2, 4, 8, 16, 32, 64)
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


def kv_limited(model, workload, c):
    """PROTOCOL section 4: a point is KV-limited when c x (input + output) > N."""
    i, o = WORKLOADS[workload]
    return c * (i + o) > N_KV[model]


def spread(vals):
    """PROTOCOL section 8: median of the repeats plus the min-max range."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, None
    return statistics.median(vals), min(vals), max(vals)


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
