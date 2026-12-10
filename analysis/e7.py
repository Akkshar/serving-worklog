#!/usr/bin/env python3
"""#7 serving worklog, E7: does an 8B model fit? Qwen3-8B-AWQ (M4) under WSL2 (PROTOCOL v1.6, section 13).

Reads data/raw only (and the committed step-0 logs under logs/), never writes to it. Writes data/derived:
e7-attempts.csv (every E7 run folder, VALID or not, with its fit outcome), e7-configs.csv (per stack and configuration),
e7-points.csv (the timed points' used runs) and e7.md.

The rules (v1.6), in the order this file applies them:
- Fit probes are E7 runs whose knob is "fit-<config>" (the grid) or "fit-<config>-n<N'>" (the confirming probe).
  Timed runs have the plain "<config>" knob. Probes are never timing data.
- Fit rule, per attempt: fits = ready, exactly N KV tokens logged (at least 4,096 for `default`), the configuration's
  settings in server.log, and conditions 2, 5, 6 and 7. Doesn't fit = stopped before ready with a memory error in its
  log, or served and condition 7 failed, or condition 5 failed with an out-of-memory error. Inconclusive = the rest
  (conditions 2 or 6 failed, a crash with no memory error, a setting not in evidence, a KV size other than N).
- Per configuration: fits (every conclusive attempt fits), doesn't fit (none does), marginal (both), inconclusive.
- The choice: per stack, the first configuration that fits in PREFERENCE, once all 14 probes are done.
- KV left over: headroom = 7,800 MiB minus the fitting attempt's measured Dedicated Usage peak, in KV tokens; the
  confirming probe at N' = (N + those tokens) rounded down to a multiple of 64, when that is at least N + 64.
- Points: W3 at c = 1 and W1 at c = 4 at the chosen configuration, median and min-max of the used repeats (section 8),
  vLLM against SGLang by section 8's rule; M2's E1/E2 medians beside them as context (a ratio, no call).

bench/make_order_e7.py imports this file for the second order file (stage "points"), so the order and the report
can't disagree about the rules.
"""
import datetime as dt
import json
import math
import pathlib
import re
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # analysis/, where this file is installed
from common import (DERIVED, RAW, REPO, all_runs, bandwidth, compare, conc, fmt, points, ratio_txt,  # noqa: E402
                    repeat_of, spread, write_csv)
import validate  # noqa: E402  bench/validate.py (common puts bench/ on the path): condition 7's limit and its clock

MODEL = "M4"
MODEL_DIR = pathlib.Path.home() / "models/Qwen3-8B-AWQ"
N = 4224                      # KV tokens in every configuration but `default` (v1.6; E4's kv-4224)
FLOOR_DEFAULT = 4096          # `default` sizes its own KV: it must hold one full 4,096-token request
BPT = 147_456                 # KV bytes per token: 2 x 8 KV heads x 128 x 2 B x 36 layers
LIMIT_MIB = validate.DEDICATED_LIMIT_MIB  # 7,800: condition 7
STEP = 64                     # the confirming probe's size is a multiple of 64 tokens, like every N in the study
STACKS = ("vllm", "sglang")
STACK_NAME = {"vllm": "vLLM", "sglang": "SGLang"}
CONFIGS = ("default", "kv", "kv-chunk", "kv-trim", "kv-chunk-trim", "kv-nograph", "kv-chunk-nograph")
PREFERENCE = CONFIGS          # the choice rule's order (v1.6: fewer changes first, CUDA graphs off last)
ATTEMPTS_PER_RUN = 2          # run-order.ps1 re-runs an INVALID run once
POINTS = (("W3", 1), ("W1", 4))
MIN_REPEATS = 3
# SGLang's fraction for n KV tokens, F(n) (v1.6): smallest multiple of 0.01 with A x F >= W + n x BPT + R, in GiB
# (SGLang's "GB"): A = memory free before loading, W = the weights (step 0, this model), R = the rest of the pool step
SGL_A, SGL_W, SGL_R = 6.89, 5.73, 0.10
# SGLang sizes everything against the memory it finds free (A), so no fraction above 0.99 is asked of it: that caps
# its pool at SGL_CAP tokens (7,168), whatever the physical headroom (v1.6)
SGL_F_MAX = 0.99
FIT_CONDITIONS = ("2_gpu_exclusive", "5_no_errors", "6_standard_mode_free_vram", "7_no_spill")
GPU_HELD = ("2_gpu_exclusive", "6_standard_mode_free_vram")

KNOB = re.compile(r"^(fit-)?(" + "|".join(sorted(CONFIGS, key=len, reverse=True)) + r")(?:-n(\d+))?$")


def sgl_fraction(n):
    return math.ceil(round((SGL_W + n * BPT / 2**30 + SGL_R) / SGL_A * 100, 6)) / 100


SGL_CAP = max(n for n in range(N, 2 * N, STEP) if sgl_fraction(n) <= SGL_F_MAX)


def changes(config):
    """The grid's settings for a configuration, as (kv, chunk, graphs): kv True/False; chunk True/False; graphs
    'default', 'trim' or 'off'."""
    if config == "default":
        return False, False, "default"
    parts = config.split("-")[1:]
    return True, "chunk" in parts, "off" if "nograph" in parts else "trim" if "trim" in parts else "default"


def flags(stack, config, n=N):
    """The flags a configuration adds to the study's common settings (bench/servers.sh builds the same list)."""
    kv, chunk, graphs = changes(config)
    f = []
    if kv:
        f += ([f"--kv-cache-memory-bytes {n * BPT}", "--gpu-memory-utilization 0.85"] if stack == "vllm"
              else [f"--max-total-tokens {n}", f"--mem-fraction-static {sgl_fraction(n):.2f}"])
    if chunk:
        f.append("--max-num-batched-tokens 1024" if stack == "vllm" else "--chunked-prefill-size 1024")
    if graphs == "trim":
        f.append("--max-cudagraph-capture-size 8" if stack == "vllm" else "--disable-prefill-cuda-graph")
    elif graphs == "off":
        f += (["--compilation-config '{\"cudagraph_mode\": \"NONE\"}'"] if stack == "vllm"
              else ["--disable-prefill-cuda-graph", "--disable-decode-cuda-graph"])
    return f


# ---------------------------------------------------------------- evidence and memory errors (from server.log)

VLLM_ARGS = r"non-default args: \{.*"
SGL_ARGS = r"server_args=\{.*"
# Step 0's own lines (logs/serve-check/*Qwen3-8B-AWQ*), and CUDA's out-of-memory messages
MEM_ERRORS = (r"No available memory for the cache blocks",
              r"KV cache is needed, which is larger than the available KV cache memory",
              r"less than desired GPU memory utilization",
              r"leave no GPU memory for the KV cache",
              r"[Oo]ut of memory", r"OutOfMemoryError", r"Not enough memory")
READY_LINES = {"vllm": r"Application startup complete|Starting vLLM API server",
               "sglang": r"The server is fired up and ready to roll"}


def evidence(stack, config, n):
    """(args, present, absent): patterns that must be in server.log from the start (the parsed arguments), patterns
    that must be there once the server served, and lines that must not be there once it served."""
    kv, chunk, graphs = changes(config)
    if stack == "vllm":
        args = [VLLM_ARGS]
        if kv:
            args += [VLLM_ARGS + rf"'kv_cache_memory_bytes': {n * BPT}\b",
                     VLLM_ARGS + r"'gpu_memory_utilization': 0\.85\b"]
        if chunk:
            args.append(VLLM_ARGS + r"'max_num_batched_tokens': 1024\b")
        if graphs == "trim":
            args.append(VLLM_ARGS + r"'max_cudagraph_capture_size': 8\b")
        present, absent = [], []
        if graphs == "off":  # how vLLM prints the mode is checked by the plumbing test (v1.6); a guess until then
            present.append(r"cudagraph_mode['\"]?[:=] ?<?(CUDAGraphMode\.)?NONE\b")
            absent.append(r"Graph capturing finished")
        return args, present, absent
    args = [SGL_ARGS + (rf"'max_total_tokens': {n}\b" if kv else r"'max_total_tokens': None\b")]
    if kv:
        args.append(SGL_ARGS + rf"'mem_fraction_static': {re.escape(str(sgl_fraction(n)))}\b")
    if chunk:
        args.append(SGL_ARGS + r"'chunked_prefill_size': 1024\b")
    if graphs in ("trim", "off"):
        args.append(SGL_ARGS + r"'disable_prefill_cuda_graph': True\b")
    if graphs == "off":
        args.append(SGL_ARGS + r"'disable_decode_cuda_graph': True\b")
    present = [r"chunked_prefill_size=1024\b"] if chunk else []
    absent = ([r"Capture target prefill CUDA graph begin"] if graphs in ("trim", "off") else []) + \
             ([r"Capture target decode CUDA graph begin"] if graphs == "off" else [])
    return args, present, absent


def kv_logged(stack, log):
    if stack == "vllm":
        return [int(x.replace(",", "")) for x in re.findall(r"GPU KV cache size: ([\d,]+) tokens", log)]
    return [int(x) for x in re.findall(r"KV Cache is allocated\. dtype: \S+, #tokens: (\d+)", log)]


def mem_error(log):
    """The first line of log that matches a memory-error pattern, shortened, or None."""
    for line in log.splitlines():
        if any(re.search(p, line) for p in MEM_ERRORS):
            line = re.sub(r"^.*?\] (?=\w*Error: )", "", line.strip())  # drop the process / level / file prefix
            return re.sub(r"\s+", " ", line)[:200]
    return None


# ---------------------------------------------------------------- memory from the Windows counters

def window_peaks(csv_path, t0, t1, local_offset=None):
    """(adapter, dedicated max, shared first, shared max) on the NVIDIA adapter (the one with the largest Dedicated
    Usage) between t0 and t1 (epoch seconds). local_offset (seconds) is for step 0's CSV, whose timestamps carry no
    zone (IST)."""
    import csv
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    if not rows:
        return None

    def t(s):
        if local_offset is None:
            return validate.epoch(s)
        return dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp() - local_offset
    ded = [r for r in rows if r["counter"] == "dedicated usage"]
    nv = max(ded, key=lambda r: int(r["MiB"]))["adapter"]
    series = {}
    for r in rows:
        if r["adapter"] == nv and t0 <= t(r["timestamp"]) <= t1:
            series.setdefault(r["counter"], []).append(int(r["MiB"]))
    d, s = series.get("dedicated usage", []), series.get("shared usage", [])
    return {"adapter": nv, "dedicated_max": max(d) if d else None, "shared_first": s[0] if s else None,
            "shared_max": max(s) if s else None}


# ---------------------------------------------------------------- attempts

def parse_knob(knob):
    """(probe, config, n) for an E7 knob, or None."""
    m = KNOB.match(knob or "")
    if not m:
        return None
    return bool(m.group(1)), m.group(2), int(m.group(3)) if m.group(3) else None


def judge(stack, config, want, ready, conditions, log):
    """(outcome, reason, problems) by the fit rule. outcome: fits, no-fit or inconclusive."""
    args, present, absent = evidence(stack, config, want)
    args_missing = [p for p in args if not re.search(p, log)]
    err = mem_error(log)
    if not all(conditions.get(k) for k in GPU_HELD):
        bad = " and ".join(k for k in GPU_HELD if not conditions.get(k))
        return "inconclusive", f"{bad} failed: something else may have held the GPU", args_missing
    if args_missing:
        return "inconclusive", "settings not in server.log: " + "; ".join(args_missing), args_missing
    if not ready:
        if err:
            return "no-fit", f"didn't start: {err}", []
        return "inconclusive", "didn't start, with no memory error in server.log", []
    kvs = kv_logged(stack, log)
    if config == "default":
        if len(kvs) != 1:
            return "inconclusive", f"KV size logged {kvs or 'nowhere'}", []
        if kvs[0] < FLOOR_DEFAULT:
            return "no-fit", f"KV {kvs[0]} tokens, below one full 4,096-token request", []
    elif kvs != [want]:
        return "inconclusive", f"KV size logged {kvs or 'nowhere'}, not [{want}]", []
    if not conditions.get("7_no_spill"):
        return "no-fit", "spilled (condition 7)", []
    if not conditions.get("5_no_errors"):
        if err:
            return "no-fit", f"request errors with an out-of-memory error: {err}", []
        return "inconclusive", "request errors (condition 5), no memory error in server.log", []
    behaviour = [f"not in server.log: {p}" for p in present if not re.search(p, log)] + \
                [f"in server.log but shouldn't be: {p}" for p in absent if re.search(p, log)]
    if behaviour:
        return "inconclusive", "; ".join(behaviour), behaviour
    return "fits", "", []


def attempts():
    """Every E7 run folder with a run.json, oldest first, with its fit outcome (probes) or use (timed runs)."""
    out = []
    for d, run in all_runs():
        if run.get("experiment") != "E7":
            continue
        k = parse_knob(run.get("knob"))
        if k is None or run.get("model") != MODEL:
            out.append({"run_id": d.name, "dir": d, "stack": run.get("stack"), "knob": run.get("knob"),
                        "outcome": "inconclusive", "reason": "not an E7 knob or model this design knows",
                        "probe": False, "confirm": False, "config": None, "n": None, "workload": run.get("workload"),
                        "repeat": repeat_of(d.name), "valid": False, "used": False, "c": None})
            continue
        probe, config, n_suffix = k
        want = n_suffix or N
        log = (d / "server.log").read_text(errors="replace") if (d / "server.log").exists() else ""
        v = run.get("validity", {})
        cond = v.get("conditions", {})
        ready = run.get("client_exit") != 99  # bench/run.sh leaves CLIENT_RC at 99 only when the server never got ready
        outcome, reason, _ = judge(run["stack"], config, want, ready, cond, log)
        sp = v.get("spill", {})
        a = {"run_id": d.name, "dir": d, "stack": run["stack"], "knob": run["knob"], "probe": probe,
             "config": config, "n": want, "confirm": n_suffix is not None, "workload": run["workload"],
             "c": None, "repeat": repeat_of(d.name), "valid": bool(v.get("valid")),
             "failed": " ".join(c for c, ok in cond.items() if not ok), "ready": ready,
             "server_ready_s": run.get("server_ready_s"), "kv_logged": " ".join(map(str, kv_logged(run["stack"], log))),
             "outcome": outcome, "reason": reason, "driver": run.get("preflight", {}).get("driver_version"),
             "dedicated_max_measured_mib": sp.get("dedicated_max_measured_mib"),
             "startup_dedicated_max_mib": sp.get("startup_dedicated_max_mib"),
             "shared_at_warmup_end_mib": sp.get("shared_at_warmup_end_mib"),
             "shared_max_measured_mib": sp.get("shared_max_measured_mib")}
        sweep = run.get("sweep_args", [])
        if "--concurrency" in sweep and str(sweep[sweep.index("--concurrency") + 1]).isdigit():
            a["c"] = int(sweep[sweep.index("--concurrency") + 1])  # run.sh allows E7 one point only
        if not sp.get("checked") and (d / "win-gpu-mem.csv").exists():  # never served: the whole server lifetime
            try:
                w = window_peaks(d / "win-gpu-mem.csv", validate.epoch(run["server_started_utc"]),
                                 validate.epoch(run["server_stopped_utc"]))
                if w:
                    a["startup_dedicated_max_mib"], a["shared_max_measured_mib"] = w["dedicated_max"], None
                    a["shared_lifetime_max_mib"] = w["shared_max"]
            except (KeyError, ValueError):
                pass
        a["used"] = (not probe) and a["valid"] and outcome == "fits"
        out.append(a)
    return out


ATTEMPT_COLS = ["run_id", "stack", "knob", "probe", "config", "n", "workload", "c", "repeat", "valid", "failed",
                "ready", "server_ready_s", "kv_logged", "outcome", "reason", "used", "driver",
                "dedicated_max_measured_mib", "startup_dedicated_max_mib", "shared_at_warmup_end_mib",
                "shared_max_measured_mib"]


def done(atts):
    """run-order.ps1's rule: a line is done once it has a VALID run or two attempts."""
    return bool(atts) and (any(a["valid"] for a in atts) or len(atts) >= ATTEMPTS_PER_RUN)


def summarise(atts):
    concl = [a for a in atts if a["outcome"] in ("fits", "no-fit")]
    kinds = {a["outcome"] for a in concl}
    if not atts:
        return "not run"
    if not concl:
        return "inconclusive"
    return {frozenset({"fits"}): "fits", frozenset({"no-fit"}): "doesn't fit"}.get(frozenset(kinds), "marginal")


def grid(atts):
    """{stack: {config: {"attempts", "outcome", "done"}}} for the 14 grid probes (not the confirming ones)."""
    g = {}
    for s in STACKS:
        g[s] = {}
        for cfg in CONFIGS:
            mine = [a for a in atts if a["probe"] and not a["confirm"] and a["stack"] == s and a["config"] == cfg]
            g[s][cfg] = {"attempts": mine, "outcome": summarise(mine), "done": done(mine)}
    return g


def headroom(cell):
    """(P, headroom MiB, tokens, C, N') from a fitting configuration's attempts: P is the largest measured Dedicated
    Usage peak among its fitting attempts."""
    ps = [a["dedicated_max_measured_mib"] for a in cell["attempts"]
          if a["outcome"] == "fits" and a["dedicated_max_measured_mib"] is not None]
    if not ps:
        return None
    p = max(ps)
    mib = LIMIT_MIB - p
    tok = mib * 1_048_576 // BPT
    cap = N + tok
    return {"P": p, "headroom_mib": mib, "tokens": tok, "capacity": cap, "n_confirm": cap // STEP * STEP}


def choice(g, stack):
    """(config or None, status): the first configuration that fits in PREFERENCE, once every probe is done."""
    cells = g[stack]
    if not all(c["done"] for c in cells.values()):
        return None, "awaiting: " + ", ".join(cfg for cfg, c in cells.items() if not c["done"]) + " not done yet"
    for cfg in PREFERENCE:
        if cells[cfg]["outcome"] == "fits":
            before = [x for x in PREFERENCE[:PREFERENCE.index(cfg)]
                      if cells[x]["outcome"] in ("inconclusive", "marginal")]
            verb = "is" if len(before) == 1 else "are"
            return cfg, "chosen" + (f" ({', '.join(before)} before it {verb} not decided)" if before else "")
    return None, "nothing fits"


def confirm_plan(g, stack):
    """(config, N') of the stack's confirming probe, or (config, None) when there is no room for 64 more tokens.
    SGLang's N' is at most SGL_CAP."""
    cfg, _ = choice(g, stack)
    if cfg is None:
        return None, None
    h = headroom(g[stack][cfg])
    if h is None:
        return cfg, None
    n2 = min(h["n_confirm"], SGL_CAP) if stack == "sglang" else h["n_confirm"]
    return cfg, (n2 if n2 >= N + STEP else None)


# ---------------------------------------------------------------- step 0 (committed logs, driver 592.00)

STEP0_LOGS = REPO / "logs/serve-check"
STEP0_CSV = REPO / "logs/step0-win/shared-m2-trim-20261203T011453.csv"
IST = 5.5 * 3600


def step0():
    rows = []
    for f in sorted(STEP0_LOGS.glob("*-Qwen3-8B-AWQ-*.log"), key=lambda p: p.name.rsplit("-", 1)[1]):
        stack, label = re.match(r"(vllm|sglang)-Qwen3-8B-AWQ-(.+)-\d{8}T\d{6}\.log$", f.name).groups()
        log = f.read_text(errors="replace")
        args = re.search(r"(non-default args|server_args)=?:? ?(\{.*)", log)
        served = bool(re.search(READY_LINES[stack], log))
        err = mem_error(log)
        nums = []
        for pat, fmt_ in ((r"Model loading took ([\d.]+) GiB", "weights {} GiB"),
                          (r"Available KV cache memory: ([\d.]+) GiB", "KV memory available {} GiB"),
                          (r"Load weight end\..*?mem usage=([\d.]+) GB", "weights {} GB"),
                          (r"Load weight end\..*?avail mem=([\d.]+) GB", "{} GB left after weights"),
                          (r"#tokens: (\d+)", "KV {} tokens")):
            m = re.search(pat, log)
            if m:
                nums.append(fmt_.format(m.group(1)))
        spill = None
        if served and STEP0_CSV.exists():
            ts = re.findall(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", log, re.M)
            if ts:
                t0, t1 = (dt.datetime.fromisoformat(x).replace(tzinfo=dt.timezone.utc).timestamp()
                          for x in (ts[0], ts[-1]))
                spill = window_peaks(STEP0_CSV, t0, t1 + 30, local_offset=IST)
        if served:
            res = "served"
            if spill and spill["dedicated_max"] is not None:
                res += (f"; Dedicated Usage up to {spill['dedicated_max']:,} MiB, Shared Usage up to "
                        f"{spill['shared_max']} MiB"
                        + (" (a spill)" if spill["dedicated_max"] >= LIMIT_MIB else ""))
        else:
            res = f"didn't start: {err}" if err else "didn't start"
        rows.append({"file": f"logs/serve-check/{f.name}", "stack": stack, "label": label, "served": served,
                     "result": res, "logged": "; ".join(nums),
                     "args": args.group(2)[:400] if args else ""})
    return rows


# ---------------------------------------------------------------- the points

def point_rows(d):
    out = []
    for p in points.rows_for(d):
        p["concurrency"] = conc(p["point"])
        out.append(p)
    return out


def m4_points(atts, chosen):
    """{(stack, workload): [per-run rows]} for the used timed runs at each stack's chosen configuration."""
    by = {}
    for a in atts:
        if not a["used"] or chosen.get(a["stack"]) != a["config"] or a["n"] != N:
            continue
        wl, c = a["workload"], a["c"]
        if (wl, c) not in POINTS:
            continue
        rows = [p for p in point_rows(a["dir"]) if p["concurrency"] == c]
        if len(rows) == 1:
            r = rows[0]
            r.update(run_id=a["run_id"], stack=a["stack"], repeat=a["repeat"], config=a["config"])
            by.setdefault((a["stack"], wl), []).append(r)
    for v in by.values():
        v.sort(key=lambda r: r["repeat"])
    return by


def m2_context():
    """{(stack, workload): [per-run rows]} for M2's E1 (W3, c = 1) and E2 (W1, c = 4) runs: VALID, no knob."""
    by = {}
    for d, run in all_runs():
        if run.get("model") != "M2" or run.get("knob") or not run.get("validity", {}).get("valid"):
            continue
        if "--rate" in run.get("sweep_args", []):
            continue
        for wl, c in POINTS:
            if run["workload"] != wl:
                continue
            for p in point_rows(d):
                if p["concurrency"] == c:
                    p.update(run_id=d.name, stack=run["stack"], repeat=repeat_of(d.name))
                    by.setdefault((run["stack"], wl), []).append(p)
    return by


def roofline():
    """(bytes per second, M4's weight bytes read per decode step, M2's) for E1's v1.2 ceiling."""
    import weights
    bw, _ = bandwidth()
    m4 = weights.model_bytes(MODEL, MODEL_DIR)["read_per_step_bytes"]
    mb = DERIVED / "model-bytes.json"
    m2 = json.loads(mb.read_text())["M2"]["read_per_step_bytes"] if mb.exists() else None
    return bw, m4, m2


def metrics(rows, wl, read_bytes, kvb, bw):
    """Per-run values of the shown metrics; bw is the roofline's bandwidth in bytes per second."""
    out = []
    for r in rows:
        v = {"run_id": r["run_id"], "repeat": r["repeat"], "output_tok_per_s": r["output_tok_per_s"],
             "ttft_ms_p50": r["ttft_ms_p50"], "tpot_ms_p50": r["tpot_ms_p50"]}
        if wl == "W3":
            dec = 1000 / r["tpot_ms_p50"]
            v["decode_tok_s"] = dec
            if read_bytes:
                v["roofline_start"] = 100 * dec / (bw / (read_bytes + 128 * kvb))
                v["roofline_end"] = 100 * dec / (bw / (read_bytes + 640 * kvb))
        out.append(v)
    return out


SHOWN = {"W3": (("decode_tok_s", "Decode tok/s (1,000 / TPOT p50)", 1, True),
                ("roofline_start", "% of the roofline, start of decode", 1, True),
                ("roofline_end", "% of the roofline, end of decode", 1, True),
                ("ttft_ms_p50", "TTFT p50 ms", 0, False)),
         "W1": (("output_tok_per_s", "Output tok/s", 1, True), ("ttft_ms_p50", "TTFT p50 ms", 0, False),
                ("tpot_ms_p50", "TPOT p50 ms", 1, False))}


def cell_txt(vals, nd):
    m, lo, hi = spread(vals)
    if m is None:
        return "–"
    if len(vals) == 1:
        return f"{fmt(m, nd)} (n = 1)"
    return f"{fmt(m, nd)} ({fmt(lo, nd)}–{fmt(hi, nd)})" + ("" if len(vals) >= MIN_REPEATS else f", n = {len(vals)}")


# ---------------------------------------------------------------- report

def md(atts, g, s0, chosen, m4, m2, roof):
    L = ["# E7: does an 8B model fit? Qwen3-8B-AWQ (M4) under WSL2", "",
         "PROTOCOL v1.6, section 13. Every setting not named here is section 3's (context 4,096, seed 0) or the "
         f"stack's default. KV size N = {N:,} tokens ({N * BPT:,} B) in every configuration but `default`.", ""]
    L += ["## Step 0 (2026-12-02, driver 592.00): the first tries, included as data (section 2)", "",
          "| Stack | Try | Result | Logged | Log |", "|---|---|---|---|---|"]
    for r in s0:
        L.append(f"| {STACK_NAME[r['stack']]} | `{r['label']}` | {r['result']} | {r['logged'] or '–'} | "
                 f"`{r['file']}` |")
    drivers = sorted({str(a.get("driver")) for a in atts if a["probe"]})
    L += ["", "## The fit grid: one W1 c = 4 probe per configuration"
          + (f" (driver {', '.join(drivers)})" if drivers else ""), ""]
    for s in STACKS:
        L += [f"### {STACK_NAME[s]}", "",
              "| Config | Adds | Attempts | Outcome | KV logged | Dedicated peak, measured / startup MiB | "
              "Shared at warm-up end → max MiB | Headroom (estimate) |", "|---|---|---|---|---|---|---|---|"]
        for cfg in CONFIGS:
            c = g[s][cfg]
            atx = "; ".join(f"{a['run_id']}: {a['outcome']}" + (f" ({a['reason']})" if a["reason"] else "")
                            for a in c["attempts"]) or "–"
            last = c["attempts"][-1] if c["attempts"] else {}
            h = headroom(c) if c["outcome"] == "fits" else None
            htx = f"{h['headroom_mib']:,} MiB ≈ {h['tokens']:,} more tokens" if h else "–"
            L.append(f"| `{cfg}` | {' '.join(f'`{x}`' for x in flags(s, cfg)) or '–'} | {atx} | **{c['outcome']}** | "
                     f"{last.get('kv_logged') or '–'} | {fmt(last.get('dedicated_max_measured_mib'))} / "
                     f"{fmt(last.get('startup_dedicated_max_mib'))} | {fmt(last.get('shared_at_warmup_end_mib'))} → "
                     f"{fmt(last.get('shared_max_measured_mib'))} | {htx} |")
        L.append("")
    L += ["## The smallest change that fits, and the KV tokens left over", "",
          "Preference order (v1.6): " + ", ".join(f"`{c}`" for c in PREFERENCE) + ". Headroom = 7,800 MiB minus the "
          "fitting probe's measured Dedicated Usage peak, at 147,456 B per token.", "",
          "| Stack | Choice | Flags beyond section 3 | KV left over |", "|---|---|---|---|"]
    for s in STACKS:
        cfg, status = choice(g, s)
        if cfg is None:
            L.append(f"| {STACK_NAME[s]} | {status} | – | – |")
            continue
        h = headroom(g[s][cfg])
        _, n2 = confirm_plan(g, s)
        conf = [a for a in atts if a["probe"] and a["confirm"] and a["stack"] == s and a["config"] == cfg
                and a["n"] == n2]
        capped = s == "sglang" and h is not None and h["n_confirm"] > SGL_CAP
        cap_txt = (f" (the estimate is {h['capacity']:,}; SGLang's probe is capped at {SGL_CAP:,}, the most a "
                   f"fraction of {SGL_F_MAX} gives it)" if capped else f" (estimate {h['capacity']:,})" if h else "")
        if h is None:
            kvtx = "–"
        elif n2 is None:
            kvtx = f"{N:,} measured; under 64 tokens of room ({h['headroom_mib']} MiB), so no confirming probe"
        else:
            o = summarise(conf)
            kvtx = {"fits": f"**{n2:,} tokens fit (measured)**{cap_txt}",
                    "doesn't fit": f"the probe at {n2:,} didn't fit{cap_txt}; **{N:,} is measured**",
                    "not run": f"the probe at {n2:,} isn't done yet{cap_txt}"}.get(
                o, f"the probe at {n2:,} was {o}{cap_txt}; {N:,} is measured")
        L.append(f"| {STACK_NAME[s]} | `{cfg}` ({status}) | {' '.join(f'`{x}`' for x in flags(s, cfg))} | {kvtx} |")
    L += ["", "## The two points at the chosen configurations", "",
          "Median and min–max of the used repeats (section 8). vLLM against SGLang by section 8's rule; M2 (E1's W3 "
          "runs, E2's W1 c = 4 points) is another model, shown as context with a ratio only. W3 at c = 1 holds 640 "
          "tokens and W1 at c = 4 holds 2,048, so neither point is KV-limited at 4,224.", ""]
    bw, r4, r2 = roof
    for wl, c in POINTS:
        L += [f"### {wl} at c = {c}", "",
              "| Metric | vLLM M4 | SGLang M4 | vLLM vs SGLang | vLLM M2 | SGLang M2 | M4 / M2 (vLLM, SGLang) |",
              "|---|---|---|---|---|---|---|"]
        v4 = {s: metrics(m4.get((s, wl), []), wl, r4, BPT, bw) for s in STACKS}
        v2 = {s: metrics(m2.get((s, wl), []), wl, r2, 57_344, bw) for s in STACKS}
        for key, name, nd, hib in SHOWN[wl]:
            a = [x[key] for x in v4["vllm"] if key in x]
            b = [x[key] for x in v4["sglang"] if key in x]
            if len(a) >= MIN_REPEATS and len(b) >= MIN_REPEATS:
                w, r = compare(a, b, hib)
                cmp_ = ("no clear difference" if w is None else
                        f"{'vLLM' if w == 'a' else 'SGLang'} better {ratio_txt(r)}×")
            else:
                cmp_ = "not compared (fewer than 3 repeats)"
            ratios = []
            for s, vals in (("vllm", a), ("sglang", b)):
                m4m = spread(vals)[0]
                m2m = spread([x[key] for x in v2[s] if key in x])[0]
                ratios.append(fmt(m4m / m2m, 2) if m4m and m2m else "–")
            L.append(f"| {name} | {cell_txt(a, nd)} | {cell_txt(b, nd)} | {cmp_} | "
                     f"{cell_txt([x[key] for x in v2['vllm'] if key in x], nd)} | "
                     f"{cell_txt([x[key] for x in v2['sglang'] if key in x], nd)} | {', '.join(ratios)} |")
        L.append("")
    L += [f"Roofline: {bw / 1e9:,.0f} GB/s ÷ (weight bytes read per decode step + KV bytes at 128 and 640 tokens); "
          f"M4 reads {r4:,} B per step (weights.py on `~/models/Qwen3-8B-AWQ`)"
          + (f", M2 {r2:,} B" if r2 else "") + ".", ""]
    return "\n".join(L)


def main():
    atts = attempts()
    g = grid(atts)
    chosen = {s: choice(g, s)[0] for s in STACKS}
    s0 = step0()
    m4 = m4_points(atts, chosen)
    m2 = m2_context()
    bw, r4, r2 = roofline()
    write_csv(DERIVED / "e7-attempts.csv", atts, ATTEMPT_COLS)
    write_csv(DERIVED / "e7-configs.csv",
              [{"stack": s, "config": cfg, "flags": " ".join(flags(s, cfg)), "outcome": g[s][cfg]["outcome"],
                "done": g[s][cfg]["done"], "attempts": len(g[s][cfg]["attempts"]),
                "chosen": chosen[s] == cfg, **(headroom(g[s][cfg]) or {})} for s in STACKS for cfg in CONFIGS],
              ["stack", "config", "flags", "outcome", "done", "attempts", "chosen", "P", "headroom_mib", "tokens",
               "capacity", "n_confirm"])
    prow = []
    for (s, wl), rows in sorted(m4.items()):
        for v in metrics(rows, wl, r4, BPT, bw):
            prow.append({"stack": s, "workload": wl, "config": chosen[s], **v})
    write_csv(DERIVED / "e7-points.csv", prow or [{}], ["stack", "workload", "config", "run_id", "repeat",
                                                     "output_tok_per_s", "ttft_ms_p50", "tpot_ms_p50", "decode_tok_s",
                                                     "roofline_start", "roofline_end"])
    (DERIVED / "e7.md").write_text(md(atts, g, s0, chosen, m4, m2, (bw, r4, r2)) + "\n")
    print(f"e7: {len(atts)} E7 run folders; choice: " +
          ", ".join(f"{STACK_NAME[s]} {chosen[s] or choice(g, s)[1]}" for s in STACKS)
          + " -> e7-attempts.csv, e7-configs.csv, e7-points.csv, e7.md")


if __name__ == "__main__":
    main()
