#!/usr/bin/env python3
"""#7 serving worklog, E6: where time goes (PROTOCOL v1.5, section 13).

Written 2026-12-07 before any trace existed. Two things in it were placeholders that the plumbing test fixed, and
only those: MARKER (what ends a forward step on each stack) and the name patterns in CATEGORIES (both fixed
2026-12-10 from the 10 plumbing traces). Two checks were changed by the user's decision on 2026-12-10, after that
test: vLLM's zero-token iterations are left out of the step and NVTX checks, and the c = 1 check finds prefill steps
at PREFILL_BUSY_X. Everything else here is the design: cells, window, step and decode-only rules, categories,
measures, checks.

Reads data/raw/<run_id>/ for each E6 run (run.json with experiment E6 and knob node or graph; requests.jsonl through
bench/points.py; gpu.csv.gz and nvtx.csv.gz from bench/e6_extract.py), and data/derived/e4.csv (E4:default medians
and ranges, shown beside tracing's cost as context; optional). Writes data/derived/e6-steps.csv, e6-shares.csv,
e6-kernels.csv and e6.md.

Definitions (v1.5):
- Window: every GPU activity in the capture. The capture is 1,024 forward steps started by the runner once 25 % of
  the point's requests had completed.
- Step boundaries: b_i = the end of the i-th MARKER cluster (see MARKER). Step i is the interval (b_(i-1), b_i].
  Activity before the first boundary or after the last belongs to a partial step and is left out.
- Busy time of a step: the union of all GPU activity intervals (kernels, graph replays, copies, memsets, any
  stream) inside the step. Idle = duration - busy.
- Gap before a step: from b_(i-1) to the first GPU activity after it (0 if an activity spans b_(i-1)). With one
  marker per step this is the time the GPU waited on the host between steps.
- Decode-only step: busy time <= DECODE_BUSY_X x the median busy time of the window's steps. A step that also runs a
  256-token W1 prefill does hundreds of tokens of linear-layer work instead of 1-16, so it stands out; vLLM's NVTX
  step labels (execute_context_0(0)_...) check the rule.
- Kernel categories: by name, first matching pattern in CATEGORIES order. v1's four headline groups: attention, GEMM
  (gemm_quant + gemm_fp16), sampling, other (norm_act + other). A kernel's time counts in the step where it starts.
  Copies and memsets are not kernels: their share is of busy time.
- Tracing's cost (the user's decision 5, 2026-12-09: an in-run reference): the median decode-only step divided by the
  ITL p50 of the same run's point requests that completed before the capture was triggered (run.json's
  profile.trigger_wall, on the client's clock). Those requests are untraced, in the same session and the same server
  process. Each running request gets one token per decode step, and with one token per streamed chunk (>= 255.5
  chunks per request) ITL p50 is the median time between a request's tokens. ITL, not TPOT: at c = 16 TPOT also
  averages in the steps where other requests prefill (in E2's M2 W1 runs TPOT p50 was above ITL p50 at c = 16 and
  about equal at c = 1). A graph-level ratio above COST_FLAG marks that run's gaps as inflated by tracing.
  E4:default's ITL p50 (median of its repeats, with their range) is context, not the reference: its repeats differ by
  up to 13.5 %. The pre-capture ITL divided by E4's slowest repeat is reported too; well above 1 would mean nsys,
  attached but not yet capturing, slows the server.
- Fallback (v1.5's failure rule): a run with knob "torch" is the torch profiler's trace of a stack that nsys couldn't
  trace. Same window, steps, categories and measures. For a (stack, c) with no used node or graph run, its one trace
  gives both the kernel shares and the step timing, marked ‡ in e6.md; its cost ratio is flagged like a graph trace's.

Checks, per run (a failed check is reported, and that run's step measures aren't used):
- steps: the capture asked for WINDOW_STEPS forward steps, so the marker must cut WINDOW_STEPS - z full steps, within
  EDGE_SLACK (the first step is partial, and vLLM's limit may let one more step through). z is the number of vLLM's
  zero-token iterations in the window (NVTX label execute_context_0(0)_generation_0(0)): vLLM's iteration limit counts
  them, but they launch no GPU work (2026-12-10: 6 of 1,024 in both vLLM c = 1 plumbing traces, at request
  boundaries; none at c = 16). z = 0 on SGLang;
- c = 1: prefill steps are those with busy time > PREFILL_BUSY_X x the median, and consecutive ones are exactly
  W1_DECODE_STEPS + 1 steps apart (W1: 256 output tokens = 1 prefill step + 255 decode steps per request). The bar is
  higher than the decode-only rule's because SGLang's marker copy is issued by the CPU and can come late, which moves
  one boundary and makes one step look long (2026-12-10: 1.76 x the median in 1 of 4 c = 1 plumbing traces, while
  prefill steps were 9.4-10.0 x). Reported with it: how many steps fall between DECODE_BUSY_X and PREFILL_BUSY_X;
- vLLM: NVTX step labels vs steps, and labels with no prefill (context 0) vs decode-only steps, each within EDGE_SLACK,
  with zero-token labels left out of both label counts.
"""
import bisect
import csv
import gzip
import json
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))  # the draft's location; harmless once this file is in analysis/
from common import DERIVED, RAW, all_runs, fmt, points, spread, write_csv  # noqa: E402

STACKS = ("vllm", "sglang")
STACK_NAME = {"vllm": "vLLM", "sglang": "SGLang"}
LEVELS = ("node", "graph")
FALLBACK = "torch"  # the torch profiler, if a stack can't be traced with nsys (v1.5's failure rule): one trace gives
                    # both that stack's kernel shares and its step timing, marked as the fallback's in e6.md
CONC = (1, 16)
WINDOW_STEPS = 1024
DECODE_BUSY_X = 1.5
PREFILL_BUSY_X = 4.0  # the c = 1 check's prefill bar (the user's decision B, 2026-12-10); the measures keep 1.5
W1_DECODE_STEPS = 255
COST_FLAG = 1.10
EDGE_SLACK = 2  # window edges: a partial first step, vLLM's one extra step, NVTX labels a step or two ahead of the GPU
ONE_TOKEN_CHUNKS = 255.5  # E4:default's chunks per request must round to 256 for ITL to be a per-token time
VLLM_STEP = re.compile(r"^execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")

# Fixed by the plumbing test (2026-12-10; 10 -Test traces, node, graph and torch, c = 1 and 16, both stacks): the
# device-to-host copies of the sampled token ids (<= 4 KiB) on a stream that runs no kernels or graphs. vLLM makes two
# per step (8 and 4 bytes per running request, 1.1-29 us apart); SGLang makes one. Copies of different steps were at
# least 4.9 ms apart, so copies closer than cluster_ns belong to one step, and the last one's end is the boundary.
# The draft's "every DtoH copy <= 4 KiB" cut 2,035-3,107 steps, because SGLang also copies small tensors on its compute
# stream. The LM-head GEMM (once per step) was rejected: SGLang runs it inside its decode CUDA graph, so graph traces
# don't show it.
MARKER = {s: {"kind": "C", "name": "DtoH", "max_bytes": 4096, "stream": "runs no kernels or graphs",
              "cluster_ns": 1_000_000} for s in STACKS}

# Patterns completed from the plumbing test's kernel names (2026-12-10: vLLM's torch.compile rotary kernels, named
# triton_poi_fused_add_cat_index_select_mul_split_..._sub_..., added to norm/act/rotary; they had counted as "other").
# Order matters: first match wins. Sampling and norm/activation come first because FlashInfer's sampling, norm and
# rotary kernels live in namespaces that an attention pattern on "flash" would catch, and attention comes before GEMM
# because FlashAttention's names contain "cutlass". vLLM's fused Triton kernels (triton_..._rms_norm_marlin_gemm_...,
# ..._marlin_gemm_mul_silu_...) are norm and activation: the Marlin GEMMs themselves run as separate marlin::Marlin
# kernels.
CATEGORIES = [
    ("sampling", "Sampling (logits, argmax, top-k/p, sampler)",
     r"sampling|argmax|arg_max|topk|top_k|top_p|softmax|penalt|logit|gumbel|multinomial|radix|sort|cub::"),
    ("norm_act", "Norm, activation, rotary",
     r"rms_?norm|layer_?norm|norm::|silu|gelu|act_and_mul|activation::|rotary|_rope|rope_|pos_encoding|"
     r"triton_\w*cat_index_select_mul\w*_sub_"),
    ("attention", "Attention (incl. writing K/V to the cache)",
     r"flash_fwd|flash_attn|flash::|fmha|attention|attn|batchdecode|batchprefill|paged_attention|mergestate|"
     r"merge_state|reshape_and_cache|appendpaged|append_paged|kv_?cache|store_kv|set_kv|_fwd_kernel"),
    ("gemm_quant", "GEMM, quantized linear layers (AWQ)", r"marlin|awq|gptq|gemm_forward_4bit|dequant|w4a16"),
    ("gemm_fp16", "GEMM, FP16 (the LM head)", r"gemm|gemv|cutlass|xmma|splitkreduce|cublas|s16816|tensorop|matmul"),
    ("other", "Other kernels (embedding, elementwise, ...)", r""),
]
CAT_RE = [(k, re.compile(p, re.I)) for k, _, p in CATEGORIES]
CAT_LABEL = {k: lab for k, lab, _ in CATEGORIES}
HEADLINE = [("attention", ["attention"]), ("GEMM", ["gemm_quant", "gemm_fp16"]), ("sampling", ["sampling"]),
            ("other", ["norm_act", "other"])]


def category(name):
    for k, rx in CAT_RE:
        if k == "other" or rx.search(name):
            return k
    return "other"


def read_gz(path):
    with gzip.open(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def load(run_dir):
    acts = []
    for r in read_gz(run_dir / "gpu.csv.gz"):
        acts.append((r["kind"], int(r["start_ns"]), int(r["end_ns"]), r["stream"], r["name"],
                     int(r["bytes"]) if r["bytes"] else 0, int(r["graph"] or 0)))
    acts.sort(key=lambda a: (a[1], a[2]))
    p = run_dir / "nvtx.csv.gz"
    nvtx = [(int(r["start_ns"]), int(r["end_ns"]), r["text"]) for r in read_gz(p)] if p.exists() else []
    return acts, nvtx


def is_marker(a, stack):
    m = MARKER[stack]
    return a[0] == m["kind"] and a[4] == m["name"] and a[5] <= m["max_bytes"]


def marker_bounds(acts, stack):
    """Step boundaries: the end of the last marker copy of each cluster, on streams that run no kernels or graphs."""
    busy_streams = {a[3] for a in acts if a[0] in "KG"}
    c = [a for a in acts if is_marker(a, stack) and a[3] not in busy_streams]
    gap = MARKER[stack]["cluster_ns"]
    return [a[2] for i, a in enumerate(c) if i + 1 == len(c) or c[i + 1][1] - a[2] >= gap]


def merged(acts):
    out = []
    for _, s, e, *_ in acts:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def busy_between(mg, starts, a, b):
    """Busy time of the merged intervals mg (start-sorted, disjoint) inside (a, b]."""
    i = max(bisect.bisect_right(starts, a) - 1, 0)
    t = 0
    while i < len(mg) and mg[i][0] < b:
        t += max(0, min(mg[i][1], b) - max(mg[i][0], a))
        i += 1
    return t


def gap_after(mg, starts, a, b):
    """Idle time from a to the first GPU activity after it, capped at b; 0 if an activity spans a."""
    i = bisect.bisect_right(starts, a) - 1
    if i >= 0 and mg[i][1] > a:
        return 0
    nxt = mg[i + 1][0] if i + 1 < len(mg) else b
    return min(nxt, b) - a


def segment(acts, stack):
    """Steps of one trace: [{dur, busy, gap, decode, cat_ns: {category: ns}, kernels: {name: [calls, ns]}}]."""
    bounds = marker_bounds(acts, stack)
    if len(bounds) < 2:
        return [], bounds
    mg = merged(acts)
    starts = [m[0] for m in mg]
    steps = [{"start": bounds[i - 1], "end": bounds[i], "dur": bounds[i] - bounds[i - 1],
              "busy": busy_between(mg, starts, bounds[i - 1], bounds[i]),
              "gap": gap_after(mg, starts, bounds[i - 1], bounds[i]), "cat_ns": {}, "kernels": {}}
             for i in range(1, len(bounds))]
    for kind, s, e, _st, name, _b, _g in acts:
        if kind != "K":
            continue
        j = bisect.bisect_left(bounds, s)  # the step whose interval (b_(j-1), b_j] holds the kernel's start
        if j == 0 or j >= len(bounds):
            continue
        st = steps[j - 1]
        c = category(name)
        st["cat_ns"][c] = st["cat_ns"].get(c, 0) + (e - s)
        kn = st["kernels"].setdefault(name, [0, 0])
        kn[0] += 1
        kn[1] += e - s
    med = statistics.median(s["busy"] for s in steps)
    for s in steps:
        s["decode"] = s["busy"] <= DECODE_BUSY_X * med
        s["prefill"] = s["busy"] > PREFILL_BUSY_X * med  # the c = 1 check's bar only
    return steps, bounds


def copies_ns(acts, bounds):
    """Time in copies and memsets that start inside the full steps."""
    if len(bounds) < 2:
        return 0
    return sum(e - s for k, s, e, *_ in acts if k in "CS" and bounds[0] < s <= bounds[-1])


def prefill_spacing(steps):
    """Distances, in steps, between consecutive prefill steps (busy > PREFILL_BUSY_X x the median)."""
    idx = [i for i, s in enumerate(steps) if s["prefill"]]
    return [b - a for a, b in zip(idx, idx[1:])]


def nvtx_steps(nvtx, bounds):
    """vLLM's step labels whose start lies in the window of full steps, zero-token labels left out: (count, count with
    no prefill requests, number of zero-token labels left out)."""
    lab = [VLLM_STEP.match(t) for s, e, t in nvtx if bounds and bounds[0] <= s <= bounds[-1]]
    lab = [m for m in lab if m]
    real = [m for m in lab if int(m.group(2)) + int(m.group(4)) > 0]  # zero-token: execute_context_0(0)_generation_0(0)
    return len(real), sum(1 for m in real if m.group(1) == "0"), len(lab) - len(real)


def pct(vals, q):
    if not vals:
        return None
    v = sorted(vals)
    k = (len(v) - 1) * q / 100
    lo = int(k)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (k - lo)  # linear, as numpy's default


def e4_itl():
    """{(stack, c): (ITL p50, its repeats' min, max)} for E4:default from data/derived/e4.csv, if E4 has been analysed
    and its streams carried one token per chunk; None for a cell where they didn't (ITL would then be per chunk)."""
    p = DERIVED / "e4.csv"
    if not p.exists():
        return {}
    out = {}
    for r in csv.DictReader(open(p)):
        if r["knob"] == "default" and r["itl_ms_p50"]:
            one = float(r["chunks_per_request_mean"] or 0) >= ONE_TOKEN_CHUNKS
            v = float(r["itl_ms_p50"])
            lo, hi = (float(r[k]) if r.get(k) else v for k in ("itl_ms_p50_min", "itl_ms_p50_max"))
            out[(r["stack"], int(r["concurrency"]))] = (v, lo, hi) if one else None
    return out


def precap_itl(d, run):
    """(ITL p50 in ms, number of requests) over the point's requests that completed before the capture was triggered:
    untraced, same session, same server process. ITL p50 is None without a trigger time, without such a request, or
    if their streams carried more than one token per chunk. Gaps between consecutive chunks, as bench/points.py."""
    t = (run.get("profile") or {}).get("trigger_wall")
    if t is None:
        return None, 0
    recs = [json.loads(line) for line in open(d / "requests.jsonl")]
    rs = [r for r in recs if r["phase"] == "measure" and r["status"] == 200 and r["error"] is None and r["chunks"]
          and r["send_wall"] + r["e2e"] <= float(t)]
    if not rs or statistics.mean(len(r["chunks"]) for r in rs) < ONE_TOKEN_CHUNKS:
        return None, len(rs)
    return pct([(b[0] - a[0]) * 1e3 for r in rs for a, b in zip(r["chunks"], r["chunks"][1:])], 50), len(rs)


def e6_runs():
    for d, run in all_runs():
        if run.get("experiment") == "E6" and run.get("knob") in (*LEVELS, FALLBACK):
            args = run.get("sweep_args", [])
            c = int(args[args.index("--concurrency") + 1]) if "--concurrency" in args else None
            yield d, run, c


def analyse_run(d, run, c, ref):
    stack, level = run["stack"], run["knob"]
    acts, nvtx = load(d)
    steps, bounds = segment(acts, stack)
    pt = points.rows_for(d)
    e4 = ref.get((stack, c))
    pre, n_pre = precap_itl(d, run)
    row = {"run_id": d.name, "stack": stack, "concurrency": c, "level": level,
           "valid": run.get("validity", {}).get("valid"), "n_steps": len(steps),
           "n_decode": sum(s["decode"] for s in steps), "itl_p50_run_ms": pt[0]["itl_ms_p50"] if pt else None,
           "n_precap": n_pre, "itl_p50_precap_ms": pre,
           "itl_p50_e4_default_ms": e4[0] if e4 else None, "itl_p50_e4_default_min_ms": e4[1] if e4 else None,
           "itl_p50_e4_default_max_ms": e4[2] if e4 else None,
           "precap_over_e4_max": pre / e4[2] if pre and e4 else None}
    dec = [s for s in steps if s["decode"]]
    if steps:
        window = bounds[-1] - bounds[0]
        busy = sum(s["busy"] for s in steps)
        row.update(
            step_ms_p10=pct([s["dur"] / 1e6 for s in dec], 10), step_ms_p50=pct([s["dur"] / 1e6 for s in dec], 50),
            step_ms_p90=pct([s["dur"] / 1e6 for s in dec], 90), busy_ms_p50=pct([s["busy"] / 1e6 for s in dec], 50),
            gap_us_p50=pct([s["gap"] / 1e3 for s in dec], 50), gap_us_p90=pct([s["gap"] / 1e3 for s in dec], 90),
            idle_share=1 - busy / window, mean_step_ms=window / len(steps) / 1e6,
            copies_share_of_busy=copies_ns(acts, bounds) / busy if busy else None)
        row["cost_vs_precap"] = row["step_ms_p50"] / pre if pre and row["step_ms_p50"] else None
        row["cost_vs_e4"] = row["step_ms_p50"] / e4[0] if e4 and row["step_ms_p50"] else None  # context only
    # checks
    n_lab, n_lab_dec, zero = nvtx_steps(nvtx, bounds) if stack == "vllm" else (0, 0, 0)
    row["n_zero_token"] = zero if stack == "vllm" else None
    want = WINDOW_STEPS - zero
    row["check_steps"] = (f"{'pass' if abs(len(steps) - want) <= EDGE_SLACK else 'FAIL'}: {len(steps)} steps "
                          f"(capture asked for {WINDOW_STEPS:,}"
                          + (f"; {zero} zero-token iterations left out: {want:,} expected)" if zero else ")"))
    gaps = prefill_spacing(steps)
    row["n_mid_busy"] = sum(1 for s in steps if not s["decode"] and not s["prefill"]) if c == 1 else None
    mid = (f"; {row['n_mid_busy']} step(s) between {DECODE_BUSY_X:g} × and {PREFILL_BUSY_X:g} × the median busy time"
           if c == 1 else "")
    row["check_c1"] = ("n/a" if c != 1 else
                       f"pass: {len(gaps) + 1} prefill steps, {W1_DECODE_STEPS + 1} apart{mid}"
                       if gaps and all(n == W1_DECODE_STEPS + 1 for n in gaps) else
                       f"FAIL: prefill steps {sorted(set(gaps))[:6]} apart{mid}" if gaps else
                       f"FAIL: fewer than 2 prefill steps (busy > {PREFILL_BUSY_X:g} × the median){mid}")
    if stack == "vllm":
        ok = abs(n_lab - len(steps)) <= EDGE_SLACK and abs(n_lab_dec - len(dec)) <= EDGE_SLACK
        row["check_nvtx"] = (f"{'pass' if ok else 'FAIL'}: {n_lab} labels / {len(steps)} steps, "
                             f"{n_lab_dec} context-0 / {len(dec)} decode-only"
                             + (f" (zero-token labels left out: {zero})" if zero else ""))
    else:
        row["check_nvtx"] = "n/a"
    row["checks_ok"] = all(not str(row[k]).startswith("FAIL") for k in CHECKS) and len(steps) > 0
    row["cost_flag"] = bool(level in ("graph", FALLBACK) and row.get("cost_vs_precap")
                            and row["cost_vs_precap"] > COST_FLAG)
    shares, kernels = [], []
    if level in ("node", FALLBACK) and steps:
        for subset, tag in ((steps, "all"), (dec, "decode")):
            tot = sum(sum(s["cat_ns"].values()) for s in subset)
            for k, _, _ in CATEGORIES:
                ns = sum(s["cat_ns"].get(k, 0) for s in subset)
                shares.append({"run_id": d.name, "stack": stack, "concurrency": c, "steps": tag, "category": k,
                               "kernel_ms": ns / 1e6, "share": ns / tot if tot else None})
        agg = {}
        for s in steps:
            for name, (n, ns) in s["kernels"].items():
                a = agg.setdefault(name, [0, 0])
                a[0] += n
                a[1] += ns
        tot = sum(ns for _, ns in agg.values())
        for name, (n, ns) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
            kernels.append({"run_id": d.name, "stack": stack, "concurrency": c, "category": category(name),
                            "calls": n, "calls_per_step": n / len(steps), "total_ms": ns / 1e6,
                            "share": ns / tot if tot else None, "name": name[:200]})
    return row, shares, kernels


CHECKS = ("check_steps", "check_c1", "check_nvtx")
STEP_COLS = ["run_id", "stack", "concurrency", "level", "valid", "checks_ok", "n_steps", "n_decode", "n_zero_token",
             "n_mid_busy", "step_ms_p10", "step_ms_p50", "step_ms_p90", "busy_ms_p50", "gap_us_p50", "gap_us_p90",
             "idle_share", "mean_step_ms",
             "copies_share_of_busy", "itl_p50_run_ms", "n_precap", "itl_p50_precap_ms", "cost_vs_precap", "cost_flag",
             "itl_p50_e4_default_ms", "itl_p50_e4_default_min_ms", "itl_p50_e4_default_max_ms", "cost_vs_e4",
             "precap_over_e4_max", *CHECKS]


def used(rows):
    """{(stack, c, level): [rows of VALID runs that pass their checks]}."""
    out = {}
    for r in rows:
        if r["valid"] and r["checks_ok"]:
            out.setdefault((r["stack"], r["concurrency"], r["level"]), []).append(r)
    return out


def source(use, s, c, level):
    """The used runs that give (stack, c)'s `level` measures, and whether they are the torch fallback's: the level's
    own runs if there are any, else the fallback's."""
    if use.get((s, c, level)):
        return use[(s, c, level)], False
    return use.get((s, c, FALLBACK), []), bool(use.get((s, c, FALLBACK)))


def cell_val(rs, key, nd=2, scale=1.0):
    vals = [r[key] * scale for r in rs if r.get(key) is not None]
    m, lo, hi = spread(vals)
    if m is None:
        return "–"
    txt = fmt(float(m), nd)
    return txt + (f" ({fmt(float(lo), nd)}–{fmt(float(hi), nd)}, n = {len(vals)})" if len(vals) > 1 else "")


def md(rows, shares, kernels):
    cells = [(s, c) for c in CONC for s in STACKS]
    head = "| | " + " | ".join(f"{STACK_NAME[s]} c = {c}" for s, c in cells) + " |"
    rule = "|---|" + "---|" * len(cells)
    use = used(rows)
    out = ["# E6: where time goes (M2 × W1, default)", "",
           "PROTOCOL v1.5. One capture of 1,024 forward steps per run. Node-level traces give the kernel "
           "shares; graph-level traces give step timing. Numbers are medians over a run's steps unless noted; with one "
           "run per cell there are no ranges, so section 8's rule isn't applied and no difference is called clear.", ""]
    out += ["## Runs", "", "| Run | Level | c | VALID | Steps (decode-only) | Checks |", "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["level"], r["concurrency"], r["stack"], r["run_id"])):
        checks = "; ".join(str(r[k]) for k in CHECKS if r[k] != "n/a") or "–"
        out.append(f"| {r['run_id']} | {r['level']} | {r['concurrency']} | {'yes' if r['valid'] else 'no'} | "
                   f"{r['n_steps']:,} ({r['n_decode']:,}) | {checks} |")
    missing = [(s, c, lv) for lv in LEVELS for s, c in cells if not source(use, s, c, lv)[0]]
    if missing:
        out += ["", "No used run yet for: " + ", ".join(f"{STACK_NAME[s]} c = {c} {lv}" for s, c, lv in missing) + "."]
    fb = [(s, c) for s, c in cells if any(source(use, s, c, lv)[1] for lv in LEVELS)]
    if fb:
        out += ["", "‡ From the torch profiler, the fallback (PROTOCOL v1.5, section 13), for "
                + ", ".join(f"{STACK_NAME[s]} c = {c}" for s, c in fb) + ": its one trace gives both the kernel shares "
                "and the step timing, so those step times carry the torch profiler's overhead, not nsys's."]
    for tag, title in (("decode", "decode-only steps"), ("all", "all steps in the window")):
        out += ["", f"## Kernel time shares, {title} (node-level traces)", "", head, rule]
        sh = {}
        for x in shares:
            if x["steps"] == tag:
                sh.setdefault((x["run_id"], x["category"]), x["share"])

        def share_txt(keys, s, c):
            rs, fallback = source(use, s, c, "node")
            vals = [sum(sh.get((r["run_id"], k)) or 0 for k in keys) * 100 for r in rs]
            m, lo, hi = spread(vals)
            return "–" if m is None else (f"{m:.1f} %" + (f" ({lo:.1f}–{hi:.1f})" if len(vals) > 1 else "")
                                           + (" ‡" if fallback else ""))
        for name, keys in HEADLINE:
            out.append(f"| **{name}** | " + " | ".join(share_txt(keys, s, c) for s, c in cells) + " |")
            if len(keys) > 1:
                for k in keys:
                    out.append(f"| &nbsp;&nbsp;{CAT_LABEL[k]} | " + " | ".join(share_txt([k], s, c) for s, c in cells)
                               + " |")
    out += ["", "## Step timing, decode-only steps (graph-level traces)", "", head, rule]

    def step_txt(s, c, key, nd, sc):
        rs, fallback = source(use, s, c, "graph")
        v = cell_val(rs, key, nd, sc)
        return v + (" ‡" if fallback and v != "–" else "")
    for key, label, nd, sc in (("step_ms_p50", "Step, median (ms)", 2, 1), ("step_ms_p10", "Step, p10 (ms)", 2, 1),
                               ("step_ms_p90", "Step, p90 (ms)", 2, 1), ("busy_ms_p50", "GPU busy per step (ms)", 2, 1),
                               ("gap_us_p50", "Gap before step, median (µs)", 0, 1),
                               ("gap_us_p90", "Gap before step, p90 (µs)", 0, 1),
                               ("idle_share", "GPU idle, share of window (%)", 1, 100),
                               ("copies_share_of_busy", "Copies and memsets, share of busy (%)", 1, 100)):
        out.append(f"| {label} | " + " | ".join(step_txt(s, c, key, nd, sc) for s, c in cells) + " |")
    out += ["", "## Tracing's cost", "",
            "Median decode-only step in the trace ÷ the ITL p50 of the same run's requests that completed before the "
            "capture started: untraced, in the same session and server process, one token per chunk (PROTOCOL v1.5, "
            f"the user's decision 5). Above {COST_FLAG:.2f} on a graph-level trace, that run's gaps are reported as "
            "inflated by tracing (the same on a fallback trace, which gives that stack's step timing). E4:default's "
            "ITL p50 (median of its repeats, with their range) is context; a "
            "pre-capture ITL well above E4's slowest repeat would mean nsys slows the server even before it captures. "
            "The run's own ITL p50 is over its whole point, mostly inside the capture.", "",
            "| Run | Level | c | Decode step p50 (ms) | Pre-capture ITL p50 (ms, requests) | Ratio | "
            "E4 default ITL p50 (ms, range) | Pre-capture ÷ E4's slowest | Run's own ITL p50 (ms) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["level"], r["concurrency"], r["stack"])):
        if not (r["valid"] and r["checks_ok"]):
            why = "INVALID" if not r["valid"] else "a check failed"
            out.append(f"| {r['run_id']} | {r['level']} | {r['concurrency']} | – | – | not used ({why}) | "
                       "– | – | – |")
            continue
        ratio = r.get("cost_vs_precap")
        e4 = (f"{fmt(r['itl_p50_e4_default_ms'], 2)} ({fmt(r['itl_p50_e4_default_min_ms'], 2)}–"
              f"{fmt(r['itl_p50_e4_default_max_ms'], 2)})" if r["itl_p50_e4_default_ms"] else "–")
        out.append(f"| {r['run_id']} | {r['level']} | {r['concurrency']} | {fmt(r.get('step_ms_p50'), 2)} | "
                   f"{fmt(r['itl_p50_precap_ms'], 2) if r['itl_p50_precap_ms'] else '–'} ({r['n_precap']}) | "
                   f"{fmt(ratio, 3) if ratio else '–'}{' (inflated)' if r['cost_flag'] else ''} | {e4} | "
                   f"{fmt(r['precap_over_e4_max'], 3) if r['precap_over_e4_max'] else '–'} | "
                   f"{fmt(r['itl_p50_run_ms'], 2)} |")
    out += ["", "## Top kernels by time (node-level traces, all steps)", ""]
    for r in sorted((r for r in rows if r["level"] in ("node", FALLBACK)),
                    key=lambda r: (r["concurrency"], r["stack"])):
        ks = [k for k in kernels if k["run_id"] == r["run_id"]][:8]
        if not ks:
            continue
        fb = " (torch profiler)" if r["level"] == FALLBACK else ""
        out += [f"**{STACK_NAME[r['stack']]}, c = {r['concurrency']}**{fb} ({r['run_id']})", "",
                "| Share | Calls per step | Category | Kernel |", "|---|---|---|---|"]
        out += [f"| {k['share'] * 100:.1f} % | {k['calls_per_step']:.2f} | {k['category']} | `{k['name'][:90]}` |"
                for k in ks]
        out.append("")
    other = sorted({k["name"][:90] for k in kernels if k["category"] == "other"})
    out += ["## Kernels counted as \"other\"", "",
            "Names no category pattern matched (the plumbing test checks this list before the commit):", ""]
    out += [f"- `{n}`" for n in other] or ["- none"]
    return "\n".join(out) + "\n"


def main():
    ref = e4_itl()
    rows, shares, kernels = [], [], []
    for d, run, c in e6_runs():
        r, sh, kn = analyse_run(d, run, c, ref)
        rows.append(r)
        shares += sh
        kernels += kn
    if not rows:
        print("no E6 runs in", RAW)
        return 2
    write_csv(DERIVED / "e6-steps.csv", rows, STEP_COLS)
    if shares:
        write_csv(DERIVED / "e6-shares.csv", shares)
    if kernels:
        write_csv(DERIVED / "e6-kernels.csv", kernels)
    (DERIVED / "e6.md").write_text(md(rows, shares, kernels))
    use = used(rows)
    due = [(s, c, lv) for s in STACKS for c in CONC for lv in LEVELS if not source(use, s, c, lv)[0]]
    print(f"e6: {len(rows)} runs, {len(rows) - sum(1 for r in rows if r['valid'] and r['checks_ok'])} not used; "
          f"{len(due)} of 8 cells without a used run")
    return 1 if due else 0


if __name__ == "__main__":
    sys.exit(main())
