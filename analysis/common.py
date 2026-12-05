"""#7 serving worklog: shared definitions for analysis/*.py (PROTOCOL sections 3-8).

Everything here reads data/raw and never writes to it. Derived files go to data/derived only.
Per-point metrics come from bench/points.py (the same code that checked every run against the client's summary),
so the analysis and the harness can't disagree about a definition.
"""
import json
import pathlib
import statistics
import sys

REPO = pathlib.Path.home() / "serving-worklog"
RAW = REPO / "data/raw"
DERIVED = REPO / "data/derived"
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


def conc(point):
    return int(point.split("=")[1])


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


def fmt(x, nd=1):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}" if isinstance(x, int) else str(x)
