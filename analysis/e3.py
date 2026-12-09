#!/usr/bin/env python3
"""#7 serving worklog, E3: goodput at the SLO over the open-loop Poisson sweep (PROTOCOL sections 4-8).

Input: VALID open-loop runs (pattern rate, common.pattern()) in data/raw. Per (model, workload): 6 nominal rates from
the pre-registered runs/order-e3.txt, 200 requests each, Poisson arrivals from arrival seed 0, so both stacks and all
repeats get the same arrival times. Per-point metrics come from bench/points.py; the realised offered rate, schedule
lateness and SLO count from common.open_loop_extras().

Rates are keyed and labelled by the nominal rate, and reported against the realised rate, (n - 1) / (last send -
first send), which for this seed is -9 % to +18 % off nominal and the same on both stacks up to schedule lateness.
Per (model, workload, stack, rate): median of the 3 repeats with the min-max range, for every metric. Each (model,
workload, rate, metric) is compared across stacks with the section 8 rule (> 10 % apart and ranges don't overlap).
Max goodput (section 6, E3's output): each run's highest goodput over its 6 rates; median of 3 per stack, compared
with the same rule.
Goodput SLOs per request (points.py): W1 TTFT <= 1000 ms and TPOT <= 50 ms; W2 TTFT <= 2000 ms and TPOT <= 50 ms.
slo_share = the fraction of a point's requests that meet both.
Writes data/derived/e3.csv (per model, workload, stack, rate), e3-compare.csv (per model, workload, rate, metric),
e3-max.csv (per model, workload, stack) and e3.md. Exits 1 until all 24 runs of the order are in.

Part 2 (PLATFORM=mi300x, PROTOCOL v1.4): the order is runs/order-mi300x-e3.txt, written on the VM from E2 by
mi300x/harness/make_order_e3_mi300x.py (part 1's rule) and pulled back by pull-from-vm.sh; the runs are in
data/raw-mi300x. Only the models in that order are analysed: if the budget cut M3's E3 lines, M2 alone.
Requests per rate (v1.4): the order's N per (model, workload), "/n<N>" on its lines: 200, or 120 s x the top rate where
that is more. Every run must have its cell's N (a run with another count isn't part of the order: the script stops).
"""
import os
import pathlib
import sys

from common import (DERIVED, MODELS, PART2, RAW_NAME, REPO, STACKS, all_runs, compare, fmt, open_loop_extras, pattern,
                    n_txt, points, rate_of, ratio_txt, repeat_of, short, spread, write_csv)

# E3_ORDER only for trying the script on made-up data (the MI300X CPU test); run.sh and run-mi300x.sh never set it
ORDER = pathlib.Path(os.environ.get("E3_ORDER", REPO / ("runs/order-mi300x-e3.txt" if PART2 else "runs/order-e3.txt")))
METRICS = {  # name: higher is better
    "goodput_req_per_s": True, "slo_share": True, "ttft_ms_p50": False, "ttft_ms_p99": False, "tpot_ms_p50": False,
    "tpot_ms_p99": False, "output_tok_per_s": True, "itl_ms_p50": False, "itl_ms_p99": False,
}
CONTEXT = ("realised_rate", "late_ms_max", "chunks_per_request_mean", "throttle_share", "sm_mhz_mean", "temp_c_max")
SHOWN = (("goodput_req_per_s", "Goodput req/s", 2), ("ttft_ms_p50", "TTFT p50 ms", 0),
         ("ttft_ms_p99", "TTFT p99 ms", 0), ("tpot_ms_p50", "TPOT p50 ms", 1), ("tpot_ms_p99", "TPOT p99 ms", 1))
WLS = ("W1", "W2")
LATE_WARN_MS = 100  # the bound diag/check-e3-test.py used for the open-loop -Test runs
BETTER = {None: "none", "a": "vllm", "b": "sglang"}


def order_rates():
    """{(model, workload): nominal rates in ascending order}, the number of runs and {(model, workload): requests per
    rate}, from the pre-registered order. A list may end in "/n<N>" (part 2's E3, v1.4); without it, the client's 200."""
    rates, n, nreq = {}, 0, {}
    for line in ORDER.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            _, _, m, w, spec = line.split()
            lst, _, nr = spec.split(":")[1].partition("/n")
            rates[(m, w)] = sorted(float(x) for x in lst.split(","))
            nreq[(m, w)] = int(nr) if nr else 200
            n += 1
    return rates, n, nreq


def requests_of(run):
    """Requests per rate a run was given: its --num-requests, else the client's default for open loop, 200."""
    a = run.get("sweep_args", [])
    return int(a[a.index("--num-requests") + 1]) if "--num-requests" in a else 200


def rate_txt(r):
    return f"{r:g}"


def pct_txt(x):
    return f"{'−' if x < 0 else '+'}{abs(x) * 100:.0f} %"


def better(a_vals, b_vals, win):
    """e3-compare.csv's 'better': vllm, sglang, none (no clear difference), 'no data' while a side has no runs, or (part
    2) 'short' when a side has fewer than 3 (common.short)."""
    if spread(a_vals)[0] is None or spread(b_vals)[0] is None:
        return "no data"
    if short(len(a_vals), len(b_vals)):
        return "short"
    return BETTER[win]


def delta(b, ratio):
    if b == "no data":
        return "–"
    if b == "short":
        return "short"
    return "≈" if b == "none" else f"{'vLLM' if b == 'vllm' else 'SGLang'} {ratio_txt(ratio)}×"


def val(row, k, nd):
    """'median [min–max]', or – while the cell has no runs; with its n when it is short (part 2)."""
    if row[k] is None:
        return "–"
    return f"{fmt(row[k], nd)} [{fmt(row[k + '_min'], nd)}–{fmt(row[k + '_max'], nd)}]{n_txt(row['n_runs'])}"


def main():
    rates, n_expected, nreq = order_rates()
    models = [m for m in MODELS if any(k[0] == m for k in rates)]  # part 2: M2 alone if M3's E3 lines were cut
    pts = []
    for d, run in all_runs():
        if (run["workload"] in WLS and pattern(run) == "rate" and run.get("validity", {}).get("valid")
                and not run.get("knob")):  # E4/E5 knob runs are not E3 data (PROTOCOL v1.3)
            want = nreq.get((run["model"], run["workload"]))
            if want is not None and requests_of(run) != want:
                sys.exit(f"{d.name}: {requests_of(run)} requests per rate, but {ORDER.name} gives this cell {want}; "
                         "it isn't a run of this order")
            ex = open_loop_extras(d)
            for p in points.rows_for(d):
                e = ex[p["point"]]
                # points.py rounds duration_s and goodput to 3 decimals; allow exactly that rounding, no more. (The
                # fixed 6e-4 used before stopped a correct 4 s test run; at part 2's E3 rates it could stop real data.
                # A count off by one moves n_good / duration by 1 / duration: outside this bound for any point shorter
                # than about 30 min, as the fixed 6e-4 was.)
                dur = p["duration_s"]
                tol = 5e-4 + e["n_good"] * 5e-4 / (dur * (dur - 5e-4)) + 1e-9
                if abs(e["n_good"] / dur - p["goodput_req_per_s"]) > tol:
                    sys.exit(f"{d.name} {p['point']}: SLO count {e['n_good']} doesn't reproduce points.py's goodput")
                p.update(repeat=repeat_of(d.name), rate_nominal=rate_of(p["point"]), slo_share=round(e["n_good"] / p["n"], 4),
                         **e)
                pts.append(p)
    late = [p for p in pts if p["late_ms_max"] > LATE_WARN_MS]
    for p in late:
        print(f"  warning: {p['run_id']} {p['point']}: sent up to {p['late_ms_max']:.0f} ms behind the seeded schedule")

    def sel(m, w, s, r):
        return sorted((p for p in pts if (p["model"], p["workload"], p["stack"], p["rate_nominal"]) == (m, w, s, r)),
                      key=lambda p: p["repeat"])

    cells, comps, realised = [], [], {}
    for m in models:
        for w in WLS:
            for r in rates[(m, w)]:
                by = {s: sel(m, w, s, r) for s in STACKS}
                realised[(m, w, r)] = spread([p["realised_rate"] for s in STACKS for p in by[s]])
                for s in STACKS:
                    row = {"model": m, "workload": w, "stack": s, "rate_nominal": r, "n_runs": len(by[s]),
                           "run_ids": " ".join(p["run_id"] for p in by[s])}
                    for k in list(METRICS) + list(CONTEXT):
                        row[k], row[k + "_min"], row[k + "_max"] = spread([p[k] for p in by[s]])
                    cells.append(row)
                for k, hib in METRICS.items():
                    a, b = [p[k] for p in by["vllm"]], [p[k] for p in by["sglang"]]
                    win, ratio = compare(a, b, hib)
                    comps.append({"model": m, "workload": w, "rate_nominal": r,
                                  "realised_rate": realised[(m, w, r)][0], "metric": k, "vllm": spread(a)[0],
                                  "sglang": spread(b)[0], "ratio": ratio, "better": better(a, b, win)})

    # max goodput: per run, the highest goodput over its rates (the lowest rate that reaches it, if tied)
    runmax = {}
    for p in sorted(pts, key=lambda p: p["rate_nominal"]):
        if p["run_id"] not in runmax or p["goodput_req_per_s"] > runmax[p["run_id"]]["goodput_req_per_s"]:
            runmax[p["run_id"]] = p
    maxes, maxcmp = [], {}
    for m in models:
        for w in WLS:
            by = {s: sorted((p for p in runmax.values() if (p["model"], p["workload"], p["stack"]) == (m, w, s)),
                            key=lambda p: p["repeat"]) for s in STACKS}
            for s in STACKS:
                med, lo, hi = spread([p["goodput_req_per_s"] for p in by[s]])
                maxes.append({"model": m, "workload": w, "stack": s, "n_runs": len(by[s]), "max_goodput": med,
                              "max_goodput_min": lo, "max_goodput_max": hi,
                              "peak_rate_nominal": " / ".join(rate_txt(p["rate_nominal"]) for p in by[s]),
                              "peak_realised_rate": " / ".join(f"{p['realised_rate']:.3f}" for p in by[s]),
                              "run_ids": " ".join(p["run_id"] for p in by[s])})
            a, b = [p["goodput_req_per_s"] for p in by["vllm"]], [p["goodput_req_per_s"] for p in by["sglang"]]
            win, ratio = compare(a, b, True)
            maxcmp[(m, w)] = (better(a, b, win), ratio)
    for r in maxes:
        b, ratio = maxcmp[(r["model"], r["workload"])]
        r.update(ratio=ratio, better=b)
    write_csv(DERIVED / "e3.csv", cells)
    write_csv(DERIVED / "e3-compare.csv", comps)
    write_csv(DERIVED / "e3-max.csv", maxes)

    def cell(m, w, s, r):
        return next(x for x in cells if (x["model"], x["workload"], x["stack"], x["rate_nominal"]) == (m, w, s, r))

    def comp(m, w, r, k):
        return next(x for x in comps if (x["model"], x["workload"], x["rate_nominal"], x["metric"]) == (m, w, r, k))

    n_runs = len({p["run_id"] for p in pts})
    off = [p["realised_rate"] / p["rate_nominal"] - 1 for p in pts]
    only200 = set(nreq.values()) <= {200}
    req_txt = ("200 requests" if only200 else
               "N requests (200, or 120 s × the top rate where that is more, PROTOCOL v1.4: "
               + ", ".join(f"{m} {w} {n:,}" for (m, w), n in sorted(nreq.items()) if m in models) + ")")
    L = ["# E3 on MI300X: goodput at the SLO, open-loop Poisson sweep" if PART2 else
         "# E3: goodput at the SLO, open-loop Poisson sweep", ""]
    if n_runs < n_expected:
        L += [f"**Partial: {n_runs} of the {n_expected} runs in `runs/{ORDER.name}` are VALID so far.** A – marks a "
              f"cell with no runs yet.", ""]
    if models != list(MODELS):
        L += [f"Models: {', '.join(models)} only; `runs/{ORDER.name}` has no lines for "
              f"{', '.join(m for m in MODELS if m not in models)} (the budget cut, harness/budget_check.py before-e3).", ""]
    L += [f"Generated by `analysis/e3.py` from the VALID open-loop W1 and W2 runs in `{RAW_NAME}` (v1.1 client). "
          f"W1 = chat (256 in, 256 out), W2 = RAG (2048 in, 128 out). Each rate gets {req_txt} with Poisson arrivals "
          "from arrival seed 0, so both stacks and all three repeats get the same arrival times. "
          "Rates are labelled by the nominal rate from the pre-registered order; next to it is the realised rate, "
          "(n − 1) ÷ (last send − first send), the rate the server was actually offered"
          + (f" (here {pct_txt(min(off))} to {pct_txt(max(off))} off nominal: {'200' if only200 else 'the'} gaps from one seed don't average "
             f"exactly 1 ÷ rate)" if off else "") + ". "
          "Goodput counts the requests per second that meet both per-request SLOs (W1 TTFT ≤ 1000 ms, W2 TTFT ≤ "
          "2000 ms, both TPOT ≤ 50 ms), from first send to last finish. Each value is the median of 3 runs with the "
          "min–max range in brackets. The Δ column names the better stack and the ratio of medians when the PROTOCOL "
          "section 8 rule holds (more than 10 % apart and ranges don't overlap); ≈ means no clear difference."
          + (" short = a cell the uptime limit left with fewer than 3 VALID runs: its value is the median of those it "
             "has, with n, and section 8's rule isn't applied (PROTOCOL v1.4, 10.10)." if PART2 else ""), ""]
    L += ["## Max goodput per stack", "",
          "Each run's highest goodput over its 6 rates; median of 3 [min–max], and the nominal rate where each run "
          "peaked (r1 / r2 / r3).", "",
          "| Model × workload | vLLM req/s | vLLM peak at | SGLang req/s | SGLang peak at | Δ |", "|---|---|---|---|---|---|"]
    for m in models:
        for w in WLS:
            v, s = (next(x for x in maxes if (x["model"], x["workload"], x["stack"]) == (m, w, st)) for st in STACKS)
            L.append(f"| {m} × {w} | {val(v, 'max_goodput', 2)} | {v['peak_rate_nominal'] or '–'} | "
                     f"{val(s, 'max_goodput', 2)} | {s['peak_rate_nominal'] or '–'} | {delta(*maxcmp[(m, w)])} |")
    L.append("")
    tally = {}
    for m in models:
        for w in WLS:
            L += [f"## {m} × {w}", ""]
            head = "| Rate: nominal → realised |"
            for _, label, _ in SHOWN:
                head += f" {label} vLLM | SGLang | Δ |"
            L += [head, "|" + "---|" * (1 + 3 * len(SHOWN))]
            for r in rates[(m, w)]:
                line = f"| {rate_txt(r)} → {fmt(realised[(m, w, r)][0], 3)} |"
                for k, _, nd in SHOWN:
                    for s in STACKS:
                        line += f" {val(cell(m, w, s, r), k, nd)} |"
                    cp = comp(m, w, r, k)
                    tally.setdefault(k, {"vllm": 0, "sglang": 0, "none": 0, "no data": 0, "short": 0})[cp["better"]] += 1
                    line += f" {delta(cp['better'], cp['ratio'])} |"
                L.append(line)
            L.append("")
    n_pts = sum(len(v) for v in rates.values())
    n_both = n_pts - tally["goodput_req_per_s"]["no data"]
    L += [f"## Tally over all {n_pts} (model, workload, rate) points" if n_both == n_pts else
          f"## Tally over the {n_both} of {n_pts} (model, workload, rate) points with runs on both stacks so far", "",
          "| Metric | vLLM better | SGLang better | No clear difference |" + (" Short, not compared |" if PART2 else ""),
          "|---|---|---|---|" + ("---|" if PART2 else "")]
    for k, _, _ in SHOWN:
        t = tally[k]
        L.append(f"| {k} | {t['vllm']} | {t['sglang']} | {t['none']} |" + (f" {t['short']} |" if PART2 else ""))
    L += ["", "The share of requests meeting both SLOs (`slo_share`), output tok/s, ITL, chunks per request, the "
          "realised rate per stack, schedule lateness and thermal context are in `e3.csv`; every comparison, including "
          "the metrics not shown here, is in `e3-compare.csv`; max goodput with run ids in `e3-max.csv`.", ""]
    if late:
        L += [f"{len(late)} point(s) were sent more than {LATE_WARN_MS} ms behind the seeded schedule; see "
              f"`late_ms_max` in `e3.csv`.", ""]
    elif pts:
        L += [f"The client kept to the seeded arrival times: the latest send was "
              f"{max(p['late_ms_max'] for p in pts):.1f} ms behind schedule over all {len(pts)} points.", ""]
    (DERIVED / "e3.md").write_text("\n".join(L))
    print(f"e3: {n_runs} of {n_expected} VALID open-loop runs, {len(pts)} points -> e3.csv, e3-compare.csv, e3-max.csv, "
          f"e3.md")
    return 0 if n_runs == n_expected and all(x["n_runs"] == 3 for x in cells) else 1


if __name__ == "__main__":
    sys.exit(main())
