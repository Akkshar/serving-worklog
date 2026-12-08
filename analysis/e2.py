#!/usr/bin/env python3
"""#7 serving worklog, E2: throughput vs latency over the closed-loop concurrency sweep (PROTOCOL sections 4-8).

Input: VALID closed-loop W1 and W2 runs in data/raw (c = 1, 2, 4, ..., 64; clamp(8c, 32, 256) requests per point), via
bench/points.py. Per (model, workload, stack, c): median of the 3 repeats with the min-max range, for every metric.
Each (model, workload, c, metric) is then compared across stacks with the section 8 rule (> 10 % apart and ranges
don't overlap). KV-limited points (c x (input + output) > N, section 4) are flagged, not dropped.
Goodput uses the fixed per-request SLOs: W1 TTFT <= 1000 ms and TPOT <= 50 ms; W2 TTFT <= 2000 ms and TPOT <= 50 ms.
Writes data/derived/e2.csv (one row per model, workload, stack, c), data/derived/e2-compare.csv (one row per model,
workload, c, metric) and data/derived/e2.md.

Part 2 (PLATFORM=mi300x, PROTOCOL v1.5 DRAFT; data/raw-mi300x -> data/derived-mi300x): models M2 and M3, and c = 128
and 256 from each cell's high-c run (--num-requests 1024). A cell's main run (c = 1..64) and its high-c run share no
c, so every (model, workload, stack, c) still has one point per repeat; e2.py stops if any has two. The flags are per
stack, from each run's own run.json (common.limits): kv_limited, and slot_limited (c above the running cap the server
logged); "mixed" if the repeats disagree. If the high-c file was cut (PLAN.md's budget rule), those cells have no data
and say so. On the VM this runs before E3's order is written (mi300x/harness/make_order_e3_mi300x.py reads e2.csv).
"""
import sys

from common import (CONCURRENCY, DERIVED, HIGH_C, MODELS, PART2, RAW_NAME, STACKS, all_runs, compare, conc, fmt,
                    kv_limited, limits, n_txt, pattern, points, ratio_txt, repeat_of, short, spread, write_csv)

METRICS = {  # name: higher is better
    "output_tok_per_s": True, "goodput_req_per_s": True, "ttft_ms_p50": False, "ttft_ms_p99": False,
    "tpot_ms_p50": False, "tpot_ms_p99": False, "itl_ms_p50": False, "itl_ms_p99": False,
}
CONTEXT = ("chunks_per_request_mean", "throttle_share", "sm_mhz_mean", "temp_c_max")
SHOWN = (("output_tok_per_s", "Output tok/s", 1), ("ttft_ms_p50", "TTFT p50 ms", 0), ("tpot_ms_p50", "TPOT p50 ms", 1),
         ("goodput_req_per_s", "Goodput req/s", 2))
WLS = ("W1", "W2")
FLAGS = ("kv_limited", "slot_limited")  # part 2's per-stack flags


def agree(vals):
    """One flag for a cell from its repeats' flags: the common value, None with no runs, "mixed" if they differ."""
    if not vals:
        return None
    return vals[0] if all(v == vals[0] for v in vals) else "mixed"


def main():
    pts = []
    for d, run in all_runs():  # closed-loop runs only: E3's open-loop W1/W2 runs are e3.py's
        if (run["workload"] in WLS and pattern(run) == "c" and run.get("validity", {}).get("valid")
                and not run.get("knob")):  # E4/E5 knob runs, E4's in-session defaults too, are not E2 data (v1.3)
            for p in points.rows_for(d):
                p.update(repeat=repeat_of(d.name), concurrency=conc(p["point"]))
                if PART2:
                    p.update(limits(run, p["concurrency"]))
                pts.append(p)

    def sel(m, w, s, c):
        got = sorted((p for p in pts if (p["model"], p["workload"], p["stack"], p["concurrency"]) == (m, w, s, c)),
                     key=lambda p: p["repeat"])
        if len({p["repeat"] for p in got}) != len(got):
            sys.exit(f"e2: {m} {w} {s} c={c} has two VALID points for one repeat "
                     f"({' '.join(p['run_id'] for p in got)}); a point would be counted twice")
        return got

    cells, comps = [], []
    for m in MODELS:
        for w in WLS:
            for c in CONCURRENCY:
                by = {s: sel(m, w, s, c) for s in STACKS}
                here = {}
                for s in STACKS:
                    row = {"model": m, "workload": w, "stack": s, "concurrency": c}
                    if PART2:
                        row.update({f: agree([p[f] for p in by[s]]) for f in FLAGS})
                    else:
                        row["kv_limited"] = kv_limited(m, w, c)
                    row.update(n_runs=len(by[s]), run_ids=" ".join(p["run_id"] for p in by[s]))
                    for k in list(METRICS) + list(CONTEXT):
                        row[k], row[k + "_min"], row[k + "_max"] = spread([p[k] for p in by[s]])
                    cells.append(row)
                    here[s] = row
                for k, hib in METRICS.items():
                    a, b = [p[k] for p in by["vllm"]], [p[k] for p in by["sglang"]]
                    win, ratio = compare(a, b, hib)
                    row = {"model": m, "workload": w, "concurrency": c, "metric": k}
                    if PART2:
                        row.update({f"{f}_{s}": here[s][f] for f in FLAGS for s in STACKS})
                    else:
                        row["kv_limited"] = kv_limited(m, w, c)
                    row.update(vllm=spread(a)[0], sglang=spread(b)[0], ratio=ratio,
                               better="no data" if not (by["vllm"] and by["sglang"]) else
                               "short" if short(len(by["vllm"]), len(by["sglang"])) else
                               {None: "none", "a": "vllm", "b": "sglang"}[win])
                    comps.append(row)
    write_csv(DERIVED / "e2.csv", cells)
    write_csv(DERIVED / "e2-compare.csv", comps)

    def cell(m, w, s, c):
        return next(r for r in cells if (r["model"], r["workload"], r["stack"], r["concurrency"]) == (m, w, s, c))

    def comp(m, w, c, k):
        return next(r for r in comps if (r["model"], r["workload"], r["concurrency"], r["metric"]) == (m, w, c, k))

    def lim_txt(m, w, c):
        """Part 2: 'vLLM flags / SGLang flags', e.g. 'KV / slots'; empty when neither stack is limited."""
        out = []
        for s in STACKS:
            r = cell(m, w, s, c)
            out.append(", ".join(t + (" (mixed)" if r[f] == "mixed" else "")
                                 for f, t in (("kv_limited", "KV"), ("slot_limited", "slots"))
                                 if r[f] is True or r[f] == "mixed"))
        return "" if not any(out) else " / ".join(x or "–" for x in out)

    if PART2:
        title = "# E2 on MI300X: throughput vs latency, closed-loop concurrency sweep"
        kv_note = ("Limits, per stack (vLLM / SGLang), from each run's own run.json: KV = KV-limited (the tokens held "
                   "exceed the capacity the server logged; for M3 on vLLM, c × (tokens × KV bytes + one state slot) "
                   "exceeds the pool in bytes, an estimate), slots = slot-limited (c is above the running cap SGLang "
                   "logged, S // 3 on M3 with the radix cache on), mixed = the repeats disagree "
                   "(mi300x/hybrid-kv-rule.md). ")
    else:
        title = "# E2: throughput vs latency, closed-loop concurrency sweep"
        kv_note = "KV = KV-limited point (c × (input + output) > N, so the server must queue or preempt). "
    L = [title, "",
         f"Generated by `analysis/e2.py` from the VALID W1 and W2 runs in `{RAW_NAME}` (v1 client). W1 = chat "
         "(256 in, 256 out), W2 = RAG (2048 in, 128 out). Each value is the median of 3 runs with the min–max range "
         "in brackets. The Δ column names the better stack and the ratio of medians when the PROTOCOL section 8 rule "
         "holds (more than 10 % apart and ranges don't overlap); ≈ means no clear difference. "
         + kv_note +
         "Goodput SLOs per request: W1 TTFT ≤ 1000 ms, W2 TTFT ≤ 2000 ms, both TPOT ≤ 50 ms.", ""]
    if PART2:
        L += [f"c = 1–64 come from each cell's main run, at the client's own request counts (clamp(8c, 32, 256)); "
              f"c = {', '.join(map(str, HIGH_C))} from its high-c run, 1,024 requests per point. – = no data (a run "
              "not done, or the high-c file cut). short = a cell the uptime limit left with fewer than 3 VALID runs: its "
              "value is the median of those it has, with n, and section 8's rule isn't applied (PROTOCOL v1.5, 10.10).",
              ""]
    tally, n_compared = {}, set()
    for m in MODELS:
        for w in WLS:
            L += [f"## {m} × {w}", ""]
            head = "| c | Limits (vLLM / SGLang) |" if PART2 else "| c | KV |"
            for _, label, _ in SHOWN:
                head += f" {label} vLLM | SGLang | Δ |"
            L += [head, "|" + "---|" * (2 + 3 * len(SHOWN))]
            for c in CONCURRENCY:
                line = f"| {c} | {lim_txt(m, w, c) if PART2 else ('KV' if kv_limited(m, w, c) else '')} |"
                for k, _, nd in SHOWN:
                    for s in STACKS:
                        r = cell(m, w, s, c)
                        line += " – |" if r["n_runs"] == 0 else \
                            f" {fmt(r[k], nd)} [{fmt(r[k + '_min'], nd)}–{fmt(r[k + '_max'], nd)}]{n_txt(r['n_runs'])} |"
                    cp = comp(m, w, c, k)
                    if cp["better"] == "no data":
                        line += " – |"
                        continue
                    n_compared.add((m, w, c))
                    tally.setdefault(k, {"vllm": 0, "sglang": 0, "none": 0, "short": 0})[cp["better"]] += 1
                    if cp["better"] == "short":
                        line += " short |"
                        continue
                    line += " ≈ |" if cp["better"] == "none" else \
                        f" {'vLLM' if cp['better'] == 'vllm' else 'SGLang'} {ratio_txt(cp['ratio'])}× |"
                L.append(line)
            L.append("")
    L += [f"## Tally over all {len(n_compared)} (model, workload, c) points", "",
          "| Metric | vLLM better | SGLang better | No clear difference |" + (" Short, not compared |" if PART2 else ""),
          "|---|---|---|---|" + ("---|" if PART2 else "")]
    for k, _, _ in SHOWN:
        t = tally.get(k, {"vllm": 0, "sglang": 0, "none": 0, "short": 0})
        L.append(f"| {k} | {t['vllm']} | {t['sglang']} | {t['none']} |" + (f" {t['short']} |" if PART2 else ""))
    L += ["", f"p99s, ITL, chunks per request and thermal context (throttled share, mean {'GFX' if PART2 else 'SM'} "
          "clock, peak temperature) "
          "are in `e2.csv`; every comparison, including the metrics not shown here, is in `e2-compare.csv`.", ""]
    (DERIVED / "e2.md").write_text("\n".join(L))
    n_runs = len({p["run_id"] for p in pts})
    print(f"e2: {n_runs} VALID W1/W2 runs, {len(pts)} points -> e2.csv, e2-compare.csv, e2.md")
    if not PART2:
        return 0 if n_runs == 24 and all(r["n_runs"] == 3 for r in cells) else 1
    main_ok = all(r["n_runs"] == 3 for r in cells if r["concurrency"] not in HIGH_C)
    hc = [r["n_runs"] for r in cells if r["concurrency"] in HIGH_C]
    if not any(hc):
        print(f"e2: no high-c runs (c = {', '.join(map(str, HIGH_C))}): not run yet, or the file was cut")
    return 0 if main_ok and (all(n == 3 for n in hc) or not any(hc)) and n_runs == 24 * (2 if any(hc) else 1) else 1


if __name__ == "__main__":
    sys.exit(main())
