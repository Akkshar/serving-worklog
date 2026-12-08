"""#7 serving worklog: what e4.py and e5.py share (PROTOCOL v1.3, section 13: E4 and E5's analysis rules).

- The cells and repeats come from the pre-registered order, runs/order-e4e5.txt, plus runs/order-e4e5-contingent.txt
  once it exists, so the analysis can't pick its cells after seeing data.
- Every attempt (run folder with a run.json naming the experiment) is listed, VALID or not. A run is *used* only if it
  is VALID and passes the knob-evidence rule: run.json names the experiment and knob, its kv_tokens is the knob's, the
  server logged exactly that KV size, and server.log shows the setting in effect. The patterns are
  diag/check-e4e5-test.py's, which the plumbing tests checked against real logs. A run that fails is reported, not used.
- Per cell and point: the median of the repeats and the min-max range (section 8). A comparison needs 3 used repeats on
  each side, so section 8's rule (> 10 % apart and ranges don't overlap) reads as it does in E2 and E3. With fewer, it
  is reported as not possible, with the counts. For the four one-repeat pairs that is v1.3's own rule; for any other
  cell it can only happen if a repeat ends INVALID twice.
- The failure rule: a cell with no used run, all of whose planned repeats are done (VALID, or INVALID twice:
  run-order.ps1 re-runs an INVALID run once) and whose attempts all failed the same validity conditions, is reported as
  "doesn't fit / doesn't work on this GPU", with the evidence. A one-repeat pair is decided by its r1 alone.
"""
import re

from common import (CONCURRENCY, N_KV, REPO, STACKS, all_runs, compare, conc, fmt, kv_limited, pattern, points,
                    ratio_txt, repeat_of, spread)

ORDER = REPO / "runs/order-e4e5.txt"
CONTINGENT = REPO / "runs/order-e4e5-contingent.txt"
MODEL = "M2"
ONE_REPEAT = {("vllm", "attn-flashinfer"), ("vllm", "fp8-kv"), ("sglang", "chunk-4096"), ("sglang", "graphs-64")}
MIN_REPEATS = 3
ATTEMPTS_PER_REPEAT = 2  # run-order.ps1 runs an INVALID run once more
METRICS = {  # PROTOCOL v1.3: throughput, TTFT p50/p99, TPOT p50/p99 and goodput; name: higher is better
    "output_tok_per_s": True, "ttft_ms_p50": False, "ttft_ms_p99": False, "tpot_ms_p50": False,
    "tpot_ms_p99": False, "goodput_req_per_s": True,
}
CONTEXT = ("itl_ms_p50", "itl_ms_p99", "chunks_per_request_mean", "throttle_share", "sm_mhz_mean", "temp_c_max")
SHOWN = (("output_tok_per_s", "Output tok/s", 1), ("ttft_ms_p50", "TTFT p50 ms", 0), ("tpot_ms_p50", "TPOT p50 ms", 1),
         ("goodput_req_per_s", "Goodput req/s", 2))
STACK_NAME = {"vllm": "vLLM", "sglang": "SGLang"}

# Knob evidence (PROTOCOL v1.3): copied from diag/check-e4e5-test.py, minus the kv-half value that was never run.
KV_TOKENS = {"kv-4224": 4224}  # every other knob runs at M2's N
VLLM_ARGS = r"non-default args: \{.*"
SGL_ARGS = r"server_args=\{.*"
EVIDENCE = {
    ("vllm", "default"): [],
    ("sglang", "default"): [],
    ("vllm", "kv-4224"): [VLLM_ARGS + r"'kv_cache_memory_bytes': 242221056\b"],
    ("sglang", "kv-4224"): [SGL_ARGS + r"'max_total_tokens': 4224\b"],
    ("vllm", "maxseqs-15"): [VLLM_ARGS + r"'max_num_seqs': 15\b"],
    ("sglang", "maxseqs-15"): [SGL_ARGS + r"'max_running_requests': 15\b", r"max_running_requests=15\b"],
    ("vllm", "chunk-1024"): [VLLM_ARGS + r"'max_num_batched_tokens': 1024\b"],
    ("sglang", "chunk-1024"): [SGL_ARGS + r"'chunked_prefill_size': 1024\b", r"chunked_prefill_size=1024\b"],
    ("vllm", "chunk-4096"): [VLLM_ARGS + r"'max_num_batched_tokens': 4096\b"],
    ("sglang", "chunk-4096"): [SGL_ARGS + r"'chunked_prefill_size': 4096\b", r"chunked_prefill_size=4096\b"],
    ("vllm", "graphs-8"): [VLLM_ARGS + r"'max_cudagraph_capture_size': 8\b"],
    ("sglang", "graphs-64"): [SGL_ARGS + r"'cuda_graph_max_bs_decode': 64\b",
                              r"Capture target decode CUDA graph end\. bs=\[[^\]]*\b64\]"],
    ("vllm", "attn-flashinfer"): [r"Using AttentionBackendEnum\.FLASHINFER backend"],
    ("vllm", "fp8-kv"): [VLLM_ARGS + r"'kv_cache_dtype': 'fp8_e4m3'", r"kv_cache_dtype=fp8_e4m3\b",
                         r"Using AttentionBackendEnum\.FLASHINFER backend",
                         r"FlashInfer resolved query dtypes: .*kv_cache_dtype=torch\.float8_e4m3fn",
                         VLLM_ARGS + r"'kv_cache_memory_bytes': 227540992\b"],
    ("sglang", "fp8-kv"): [SGL_ARGS + r"'kv_cache_dtype': 'fp8_e4m3'",
                           r"KV Cache is allocated\. dtype: torch\.float8_e4m3"],
    ("vllm", "prefix-off"): [r"enable_prefix_caching=False\b"],
    ("sglang", "prefix-off"): [SGL_ARGS + r"'disable_radix_cache': True\b"],
}
# The frozen default attention backend's line, required unless the knob changes the backend, so a stray flag can't
# pass as the default.
DEFAULT_ATTN = {"vllm": r"Using FLASH_ATTN attention backend",
                "sglang": r"Attention backend not specified\. Use flashinfer"}
CHANGES_ATTN = ("attn-flashinfer", "fp8-kv")


def kv_tokens(knob):
    return KV_TOKENS.get(knob, N_KV[MODEL])


def kv_limited_e(workload, knob, c):
    """KV-limited at the run's own KV size; with prefix caching on (E5's default), W4's shared prefix is held once."""
    return kv_limited(MODEL, workload, c, n_kv=kv_tokens(knob),
                      prefix_cached=workload == "W4" and knob != "prefix-off")


# ---------------------------------------------------------------- the plan and the attempts

def planned(experiment):
    """{(stack, knob): {"repeats", "workload", "model", "concurrency"}} from the pre-registered order(s), in the
    order's own cell order."""
    cells = {}
    for f in (ORDER, CONTINGENT):
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            rep, stack, model, wl, cl, ek = line.split()
            exp, knob = ek.split(":")
            if exp != experiment:
                continue
            c = cells.setdefault((stack, knob), {"repeats": [], "workload": wl, "model": model,
                                                 "concurrency": sorted(int(x) for x in cl.split(","))})
            c["repeats"].append(int(rep))
    for c in cells.values():
        c["repeats"].sort()
    return cells


def ordered(plan):
    """Cells, vLLM's first, each stack in the order file's cell order (default first)."""
    keys = list(plan)
    return sorted(keys, key=lambda sk: (sk[0] != "vllm", keys.index(sk)))


def _kv_logged(stack, log):
    if stack == "vllm":
        return [int(x.replace(",", "")) for x in re.findall(r"GPU KV cache size: ([\d,]+) tokens", log)]
    return [int(n) for n in re.findall(r"KV Cache is allocated\. dtype: \S+, #tokens: (\d+)", log)]


def evidence_problems(run_dir, run):
    """The knob-evidence rule. Returns (problems, KV tokens the server logged); no problems means it passes."""
    s, knob = run.get("stack"), run.get("knob")
    log = (run_dir / "server.log").read_text(errors="replace") if (run_dir / "server.log").exists() else ""
    want = kv_tokens(knob)
    kvs = _kv_logged(s, log)
    problems = []
    if not (run.get("experiment") and knob):
        problems.append("run.json lacks experiment/knob")
    if run.get("kv_tokens") != want:
        problems.append(f"run.json kv_tokens {run.get('kv_tokens')} != {want}")
    if kvs != [want]:
        problems.append(f"server logged KV tokens {kvs or 'none'}, not [{want}]")
    pats = EVIDENCE.get((s, knob))
    if pats is None:
        problems.append(f"({s}, {knob}) is not in the design")
    else:
        problems += [f"not in server.log: {p}" for p in pats if not re.search(p, log)]
    if knob not in CHANGES_ATTN and not re.search(DEFAULT_ATTN.get(s, r"(?!)"), log):
        problems.append(f"default attention backend line not in server.log: {DEFAULT_ATTN.get(s)}")
    return problems, kvs


def prefix_use(run_dir, stack):
    """Prefix-cache use, as context only (not a validity or evidence test): SGLang's #cached-token per prefill batch,
    vLLM's logged prefix cache hit rate."""
    p = run_dir / "server.log"
    log = p.read_text(errors="replace") if p.exists() else ""
    if stack == "sglang":
        cached = [int(x) for x in re.findall(r"Prefill batch,.*#cached-token: (\d+)", log)]
        return (f"{sum(c > 0 for c in cached)} of {len(cached)} prefill batches hit the cache" if cached
                else "no prefill lines")
    hits = [float(x) for x in re.findall(r"Prefix cache hit rate: ([\d.]+)%", log)]
    return f"logged hit rate up to {max(hits):.1f} %" if hits else "no hit-rate lines"


def attempts(experiment):
    """Every run folder of the experiment that has a run.json, VALID or not, oldest first, with why it is or isn't
    used."""
    out = []
    for d, run in all_runs():
        if run.get("experiment") != experiment:
            continue
        v = run.get("validity", {})
        problems, kvs = evidence_problems(d, run)
        pf, po, sp = run.get("preflight", {}), run.get("post", {}), v.get("spill", {})
        out.append({
            "run_id": d.name, "dir": d, "stack": run["stack"], "knob": run.get("knob"), "workload": run["workload"],
            "repeat": repeat_of(d.name), "valid": bool(v.get("valid")),
            "failed": " ".join(k for k, ok in v.get("conditions", {}).items() if not ok),
            "evidence": "ok" if not problems else "; ".join(problems), "used": bool(v.get("valid")) and not problems,
            "kv_logged": " ".join(map(str, kvs)), "client_exit": run.get("client_exit"), "pattern": pattern(run),
            "driver": pf.get("driver_version"),
            "swap_used_mib_start": pf.get("swap_used_mib"), "swap_used_mib_end": po.get("swap_used_mib"),
            "dedicated_max_measured_mib": sp.get("dedicated_max_measured_mib"),
            "startup_dedicated_max_mib": sp.get("startup_dedicated_max_mib"),
            "shared_at_warmup_end_mib": sp.get("shared_at_warmup_end_mib"),
            "shared_max_measured_mib": sp.get("shared_max_measured_mib"),
        })
    return out


ATTEMPT_COLS = ["run_id", "stack", "knob", "workload", "repeat", "valid", "failed", "evidence", "used", "kv_logged",
                "client_exit", "driver", "swap_used_mib_start", "swap_used_mib_end", "dedicated_max_measured_mib",
                "startup_dedicated_max_mib", "shared_at_warmup_end_mib", "shared_max_measured_mib"]


def cell_status(cell, plan, atts):
    """(status, detail) for one (stack, knob) cell by the rules above. status: complete; awaiting (planned runs, or a
    one-repeat pair's contingent runs, not done yet); failed (the failure rule); incomplete (done, but fewer than 3
    used repeats, or no used run for mixed reasons)."""
    mine = [a for a in atts if (a["stack"], a["knob"]) == cell]
    reps = plan[cell]["repeats"]
    one_only = cell in ONE_REPEAT and reps == [1]
    used = sorted({a["repeat"] for a in mine if a["used"]})
    done = all(any(a["valid"] for a in mine if a["repeat"] == r) or
               sum(a["repeat"] == r for a in mine) >= ATTEMPTS_PER_REPEAT for r in reps)
    if len(used) >= MIN_REPEATS:
        return "complete", f"{len(used)} used repeats"
    if not done:
        return "awaiting", (f"planned repeats {', '.join(map(str, reps))}; used so far: "
                            f"{', '.join(map(str, used)) or 'none'}")
    if one_only and any(a["valid"] for a in mine):
        return "awaiting", ("r1 VALID, so its contingent r2 and r3 are due: bench/make_order_e4e5.py --contingent > "
                            "runs/order-e4e5-contingent.txt, then run-order.ps1 on it")
    if not used:
        fails = {a["failed"] for a in mine if not a["valid"]}
        if mine and all(not a["valid"] for a in mine) and len(fails) == 1:
            ev = "; ".join(f"{a['run_id']}: Dedicated Usage peak {a['dedicated_max_measured_mib']} MiB measured, "
                           f"{a['startup_dedicated_max_mib']} MiB at startup; Shared Usage at warm-up end "
                           f"{a['shared_at_warmup_end_mib']} MiB" for a in mine)
            return "failed", (f"doesn't fit / doesn't work on this GPU: every attempt failed {fails.pop() or '?'} "
                              f"({ev})")
        if not mine:
            return "incomplete", "no attempts"
        return "incomplete", "no used run: " + "; ".join(
            f"{a['run_id']}: {'VALID' if a['valid'] else 'INVALID (' + a['failed'] + ')'}, evidence: {a['evidence']}"
            for a in mine)
    return "incomplete", f"used repeats {', '.join(map(str, used))}: fewer than {MIN_REPEATS}, so no comparison"


# ---------------------------------------------------------------- per-point values and comparisons

def cell_points(atts):
    """{(stack, knob, c): [point rows of the used closed-loop runs, by repeat]}."""
    by = {}
    for a in atts:
        if not a["used"] or a["pattern"] != "c":
            continue
        for p in points.rows_for(a["dir"]):
            p.update(repeat=a["repeat"], concurrency=conc(p["point"]), knob=a["knob"])
            by.setdefault((a["stack"], a["knob"], p["concurrency"]), []).append(p)
    for v in by.values():
        v.sort(key=lambda p: p["repeat"])
    return by


def cell_rows(plan, pts, marks):
    """One row per (stack, knob, c): n, run ids, the point's marks, and median, min, max per metric."""
    rows = []
    for s, k in ordered(plan):
        for c in plan[(s, k)]["concurrency"]:
            ps = pts.get((s, k, c), [])
            row = {"stack": s, "knob": k, "concurrency": c, "n_runs": len(ps),
                   "run_ids": " ".join(p["run_id"] for p in ps), **marks(k, c)}
            for m in list(METRICS) + list(CONTEXT):
                row[m], row[m + "_min"], row[m + "_max"] = spread([p[m] for p in ps])
            rows.append(row)
    return rows


def compare_cells(pts, a, b, c, metric, kind, label):
    """Section 8 between cell a and cell b (each (stack, knob)) at concurrency c, if both have 3 used repeats."""
    av = [p[metric] for p in pts.get((*a, c), []) if p[metric] is not None]
    bv = [p[metric] for p in pts.get((*b, c), []) if p[metric] is not None]
    row = {"kind": kind, "label": label, "a_stack": a[0], "a_knob": a[1], "b_stack": b[0], "b_knob": b[1],
           "concurrency": c, "metric": metric, "a": spread(av)[0], "b": spread(bv)[0], "n_a": len(av), "n_b": len(bv),
           "ratio": None, "better": None}
    if len(av) < MIN_REPEATS or len(bv) < MIN_REPEATS:
        row["status"] = f"not possible: {len(av)} and {len(bv)} used repeats, need {MIN_REPEATS} each"
        return row
    win, ratio = compare(av, bv, METRICS[metric])
    row.update(status="compared", ratio=ratio, better={None: "none", "a": "a", "b": "b"}[win])
    return row


def pair_comps(pts, a, b, cs, kind, label):
    return [compare_cells(pts, a, b, c, m, kind, label) for c in cs for m in METRICS]


def baseline_comps(plan, pts, base="default"):
    """Each knob against the same stack's in-session default."""
    out = []
    for s, k in ordered(plan):
        if k != base and (s, base) in plan:
            out += pair_comps(pts, (s, k), (s, base), plan[(s, k)]["concurrency"], "vs default",
                              f"{STACK_NAME[s]} {k} vs {STACK_NAME[s]} {base}")
    return out


def cross_comps(plan, pts):
    """vLLM vs SGLang at every knob run on both stacks, the default included, so each knob's gap reads against the
    default's."""
    out = []
    for s, k in ordered(plan):
        if s == "vllm" and ("sglang", k) in plan:
            out += pair_comps(pts, ("vllm", k), ("sglang", k), plan[(s, k)]["concurrency"], "vLLM vs SGLang",
                              f"vLLM {k} vs SGLang {k}")
    return out


def delta_txt(row, a_name, b_name):
    """One comparison as table text: '≈' (no clear difference), '–' (not possible), or '<who> <ratio>×'."""
    if row is None or row["status"] != "compared":
        return "–"
    if row["better"] == "none":
        return "≈"
    return f"{a_name if row['better'] == 'a' else b_name} {ratio_txt(row['ratio'])}×"


def index(comps):
    return {(r["kind"], (r["a_stack"], r["a_knob"]), (r["b_stack"], r["b_knob"]), r["concurrency"], r["metric"]): r
            for r in comps}


# ---------------------------------------------------------------- markdown

def val_txt(cell, m, nd):
    """A cell's median, with its repeat count when it is under 3."""
    if cell is None or cell[m] is None:
        return "–"
    return fmt(cell[m], nd) + (f" (n = {cell['n_runs']})" if cell["n_runs"] < MIN_REPEATS else "")


def md_runs(plan, atts, statuses):
    L = ["| Stack | Knob | Planned repeats | Attempts (VALID / INVALID) | Used | Status |", "|---|---|---|---|---|---|"]
    for s, k in ordered(plan):
        mine = [a for a in atts if (a["stack"], a["knob"]) == (s, k)]
        nv = sum(a["valid"] for a in mine)
        one = " (one formal repeat)" if (s, k) in ONE_REPEAT and plan[(s, k)]["repeats"] == [1] else ""
        L.append(f"| {STACK_NAME[s]} | `{k}` | {', '.join(map(str, plan[(s, k)]['repeats']))}{one} | {len(mine)} "
                 f"({nv} / {len(mine) - nv}) | {sum(a['used'] for a in mine)} | {statuses[(s, k)][0]} |")
    L.append("")
    notes = [f"- {STACK_NAME[s]} `{k}` ({statuses[(s, k)][0]}): {statuses[(s, k)][1]}" for s, k in ordered(plan)
             if statuses[(s, k)][0] != "complete"]
    other = sorted({(a["stack"], a["knob"]) for a in atts} - set(plan))
    notes += [f"- {STACK_NAME.get(s, s)} `{k}`: run, but not in the pre-registered order; not used." for s, k in other]
    bad_ev = [a for a in atts if a["valid"] and not a["used"]]
    notes += [f"- `{a['run_id']}` is VALID but fails the knob-evidence rule, so it is not used: {a['evidence']}"
              for a in bad_ev]
    return L + (notes + [""] if notes else [])


def md_environment(atts):
    drivers = sorted({a["driver"] for a in atts if a["driver"]})
    swaps = [x for a in atts for x in (a["swap_used_mib_start"], a["swap_used_mib_end"]) if x is not None]
    return [f"Driver on every attempt: {', '.join(drivers) or 'not recorded'}. Swap in use at the start or end of a "
            f"run, at most: {max(swaps) if swaps else 'not recorded'} MiB (WSL at 6 GB, PROTOCOL v1.3).", ""]


def md_vs_default(plan, cells, idx, cs=CONCURRENCY):
    """Per stack and shown metric: knobs × c; the default row holds values, knob rows value plus Δ vs default."""
    L = []
    for s in STACKS:
        ks = [k for s2, k in ordered(plan) if s2 == s]
        if not ks:
            continue
        L += [f"### {STACK_NAME[s]}", ""]
        for m, label, nd in SHOWN:
            L += [f"**{label}**", "", "| Knob | " + " | ".join(f"c = {c}" for c in cs) + " |",
                  "|---|" + "---|" * len(cs)]
            for k in ks:
                line = f"| `{k}` |"
                for c in cs:
                    cell = cells.get((s, k, c))
                    v = val_txt(cell, m, nd)
                    d = "–" if k == "default" else delta_txt(idx.get(("vs default", (s, k), (s, "default"), c, m)),
                                                               "better", "worse")
                    line += f" {v} |" if d == "–" else f" {v} {d} |"
                L.append(line)
            L.append("")
    return L


def md_pair(cells, idx, a, b, kind, a_name, b_name, cs=CONCURRENCY):
    """One fixed comparison: c rows; per shown metric, A's and B's medians and the Δ."""
    head = "| c |"
    for _, label, _ in SHOWN:
        head += f" {label}: {a_name} | {b_name} | Δ |"
    L = [head, "|---|" + "---|" * (3 * len(SHOWN))]
    for c in cs:
        line = f"| {c} |"
        for m, _, nd in SHOWN:
            line += (f" {val_txt(cells.get((*a, c)), m, nd)} | {val_txt(cells.get((*b, c)), m, nd)} | "
                     f"{delta_txt(idx.get((kind, a, b, c, m)), a_name, b_name)} |")
        L.append(line)
    return L + [""]


def md_cross(plan, idx, cs=CONCURRENCY):
    """Per shown metric: knob rows (on both stacks), c columns, the vLLM-vs-SGLang verdict at that knob."""
    ks = [k for s, k in ordered(plan) if s == "vllm" and ("sglang", k) in plan]
    L = []
    for m, label, _ in SHOWN:
        L += [f"**{label}**", "", "| Knob | " + " | ".join(f"c = {c}" for c in cs) + " |", "|---|" + "---|" * len(cs)]
        for k in ks:
            L.append(f"| `{k}` | " + " | ".join(
                delta_txt(idx.get(("vLLM vs SGLang", ("vllm", k), ("sglang", k), c, m)), "vLLM", "SGLang")
                for c in cs) + " |")
        L.append("")
    return L


def md_marks(plan, workload):
    """Which points are KV-limited at each knob (section 4, at the run's own KV size) and which queue by design."""
    groups = {}
    for s, k in ordered(plan):
        cs = plan[(s, k)]["concurrency"]
        first = next((c for c in cs if kv_limited_e(workload, k, c)), None)
        groups.setdefault(first, []).append(k)
    parts = [f"from c = {c}: " + ", ".join(f"`{k}`" for k in dict.fromkeys(ks)) if c else
             "never: " + ", ".join(f"`{k}`" for k in dict.fromkeys(ks)) for c, ks in sorted(groups.items(),
                                                                                        key=lambda x: x[0] or 999)]
    out = "KV-limited points (c × tokens held > the run's KV size, section 4): " + "; ".join(parts) + "."
    if any(k == "maxseqs-15" for _, k in plan):
        out += " With `maxseqs-15`, points above c = 15 also queue at the server by design."
    return [out, ""]
