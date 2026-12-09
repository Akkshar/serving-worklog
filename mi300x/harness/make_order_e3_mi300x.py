#!/usr/bin/env python3
"""#7 part 2 (MI300X), PROTOCOL v1.4: write E3's run order on the VM, from E2's results there, by part 1's rule
(bench/make_order_e3.py, PROTOCOL v1.2 sections 4, 6, 7). It runs between the high-c file and E3, in the same chain
(chain-mi300x.sh, after budget_check.py before-e3), so the rates are fixed by a pre-registered rule before any E3 data
exists, as in part 1; only the order file itself can't be committed before it runs. pull-from-vm.sh brings it back into
runs/.

Steps:
1. Runs analysis/e2.py (PLATFORM=mi300x) with this same Python (the client venv: bench/points.py needs numpy) on the
   VM's data, and checks that it wrote e2.csv just now.
2. Per (model, workload), from e2.csv, part 1's rule:
   - G* = the highest E2 goodput (median of 3) over every c and both stacks;
   - X* = the highest E2 request throughput (output tok/s / output length) over every c and both stacks;
   - 6 rates spaced geometrically from 0.5 G* to 1.1 X*, each rounded to 2 significant figures; both stacks alike.
   Part 2's change: "every c" includes the high-c runs (c = 128, 256), which are there to give E3 a higher ceiling.
   They count only if every high-c cell of every model here has its 3 runs; if none has any (the file was cut,
   budget_check.py after-e2), c = 1..64 alone. Anything in between stops this script: a partial high-c file would move
   some ceilings and not others. --without-high-c then uses c = 1..64 for every model, and the header says so.
   Every c = 1..64 cell must have its 3 runs.
3. Requests per rate (v1.4; the user's decision, 2026-12-08): N = max(200, ceil(120 s x the top rate)) per (model,
   workload), the same for every rate, both stacks and all repeats (the client takes one count per run). Part 1's 200
   stays wherever 200 requests already last 120 s at the top rate. Why: goodput counts first send to last finish, and
   the last requests drain for about one request lifetime after the final arrival. At part 1's best-goodput points
   that tail was 0.4-6.8 % of the point; 200 requests at tens of req/s would be seconds of arrivals, the tail a large
   share, and the goodput capped by the point's length. 120 s keeps the tail under about 11 % even for the longest
   request that meets W1's SLOs (1 s + 255 x 50 ms = 13.75 s).
4. Order (PROTOCOL section 7): 3 repeats, repeat-major; stacks r1 vllm -> sglang, r2 sglang -> vllm, r3 vllm -> sglang;
   rates ascending in r1 and r3, descending in r2. Lines "<repeat> <stack> <model> <workload> rate:<list>[/n<N>]":
   "/n<N>" (run_order.py passes --num-requests N) only where N is above the client's default of 200; seed 0.
   --models M2 writes M2's lines only (the third budget cut, budget_check.py before-e3).
The header records the anchors, N, e2.csv's sha256 and an estimate of each run's measured time (per rate, N / min(rate,
that stack's own E2 capacity) s plus the client's 2 s gap), as part 1's does.
Writes <out file> (refuses to replace an existing file that differs: once E3 has started, its order stays as it is).
Usage: make_order_e3_mi300x.py <out file> [--models M2,M3] [--without-high-c]
Env: DATA_ROOT (~/serving-worklog/data, as run_order.py; E2 reads raw-mi300x/ and writes derived-mi300x/ there),
     RAW_DIR, DERIVED_DIR (override those two), ANALYSIS (~/serving-worklog/analysis, where e2.py and common.py are)
"""
import argparse
import csv
import hashlib
import math
import os
import pathlib
import subprocess
import sys
import time

MODELS, WLS, STACKS = ("M2", "M3"), ("W1", "W2"), ("vllm", "sglang")
OUT = {"W1": 256, "W2": 128}
MAIN_C, HIGH_C = (1, 2, 4, 8, 16, 32, 64), (128, 256)
N_RATES, N_REQ, GAP_S, LO, HI = 6, 200, 2.0, 0.5, 1.1
MIN_POINT_S = 120  # v1.4: the top rate's point lasts at least this long (the user's decision, 2026-12-08)
SRC = "mi300x/harness/make_order_e3_mi300x.py"


def sig2(x):
    return round(x, 1 - int(math.floor(math.log10(x))))


def fmt(q):
    return f"{q:g}"


def n_requests(top):
    """Requests per rate for a cell whose top rate is `top`: max(200, ceil(120 s x top)). The rounding guard keeps
    float error from adding one (120 x 2.2 = 264.00000000000006)."""
    return max(N_REQ, math.ceil(round(MIN_POINT_S * top, 6)))


def run_e2(analysis, raw, derived):
    """analysis/e2.py on the VM's data; exit 0 (complete) or 1 (cells missing) are both fine here, this script checks
    the cells it needs itself. Returns the path of the e2.csv it wrote."""
    t0 = time.time()
    env = dict(os.environ, PLATFORM="mi300x", RAW_DIR=str(raw), DERIVED_DIR=str(derived))
    rc = subprocess.run([sys.executable, str(analysis / "e2.py")], env=env).returncode
    e2 = derived / "e2.csv"
    if rc not in (0, 1) or not e2.exists() or e2.stat().st_mtime < t0 - 1:
        sys.exit(f"STOP: analysis/e2.py exited {rc} and didn't write {e2} just now")
    return e2


def plan_for(rows, models, use_high):
    plan = {}
    for m in models:
        for w in WLS:
            rs = [r for r in rows if (r["model"], r["workload"]) == (m, w)]
            main = [r for r in rs if int(r["concurrency"]) in MAIN_C]
            short = [f"{r['stack']} c={r['concurrency']} ({r['n_runs']} runs)" for r in main if r["n_runs"] != "3"]
            if len(main) != len(MAIN_C) * len(STACKS) or short:
                sys.exit(f"STOP: E2 {m} {w} is not complete: {', '.join(short) or f'{len(main)} rows'}")
            use = main + ([r for r in rs if int(r["concurrency"]) in HIGH_C] if use_high else [])
            g = max(use, key=lambda r: float(r["goodput_req_per_s"]))
            x = max(use, key=lambda r: float(r["output_tok_per_s"]))
            gstar, xstar = float(g["goodput_req_per_s"]), float(x["output_tok_per_s"]) / OUT[w]
            lo, hi = LO * gstar, HI * xstar
            rates = [sig2(lo * (hi / lo) ** (i / (N_RATES - 1))) for i in range(N_RATES)]
            if len(set(rates)) != N_RATES or rates != sorted(rates):
                sys.exit(f"STOP: {m} {w}: the rule gives rates {rates} (G* {gstar}, X* {xstar}); not 6 rising rates")
            cap = {s: max(float(r["output_tok_per_s"]) for r in use if r["stack"] == s) / OUT[w] for s in STACKS}
            n = n_requests(rates[-1])
            est = {s: sum(n / min(q, cap[s]) + GAP_S for q in rates) for s in STACKS}
            plan[(m, w)] = dict(rates=rates, n=n, gstar=gstar, g_at=f"{g['stack']} c={g['concurrency']}", xstar=xstar,
                                x_at=f"{x['stack']} c={x['concurrency']}", est=est)
    return plan


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--without-high-c", action="store_true")
    a = ap.parse_args(argv)
    models = [m for m in MODELS if m in a.models.split(",")]
    if not models or set(a.models.split(",")) - set(MODELS):
        sys.exit(f"--models: a comma list from {', '.join(MODELS)}")
    home = pathlib.Path.home()
    data = pathlib.Path(os.environ.get("DATA_ROOT", home / "serving-worklog/data"))
    raw = pathlib.Path(os.environ.get("RAW_DIR", data / "raw-mi300x"))
    derived = pathlib.Path(os.environ.get("DERIVED_DIR", data / "derived-mi300x"))
    analysis = pathlib.Path(os.environ.get("ANALYSIS", home / "serving-worklog/analysis"))

    e2 = run_e2(analysis, raw, derived)
    rows = list(csv.DictReader(open(e2)))
    hc = [r["n_runs"] for r in rows if r["model"] in models and r["workload"] in WLS and int(r["concurrency"]) in HIGH_C]
    if a.without_high_c:
        use_high, how = False, ("c = 1..64 only: --without-high-c (the high-c file ran in part; "
                                f"its cells have {', '.join(sorted(set(hc)))} runs)")
    elif hc and all(n == "3" for n in hc):
        use_high, how = True, f"c = 1..64 and the high-c runs (c = {', '.join(map(str, HIGH_C))})"
    elif all(n == "0" for n in hc):
        use_high, how = False, "c = 1..64 only: no high-c runs (the file was cut)"
    else:
        sys.exit(f"STOP: the high-c cells have {', '.join(sorted(set(hc)))} runs, not all 3 or all 0. Finish the "
                 "high-c file, or pass --without-high-c to use c = 1..64 for every model (recorded in the header).")
    plan = plan_for(rows, models, use_high)

    sha = hashlib.sha256(e2.read_bytes()).hexdigest()
    n_e2 = len({rid for r in rows if r["model"] in models for rid in r["run_ids"].split()})
    L = [f"# #7 part 2 run order, E3 on one MI300X (generated on the VM by {SRC}; rule = bench/make_order_e3.py's,",
         "#   PROTOCOL v1.2 sections 4, 6, 7, pre-registered in v1.4; the rates come from E2 on this VM).",
         f"# E2: {e2.name} sha256 {sha}, from {n_e2} VALID runs; ceilings from {how}.",
         "# Rates: 6 per (model, workload), geometric from 0.5 x G* to 1.1 x X*, 2 significant figures; both stacks alike.",
         "# G* = best E2 goodput, X* = best E2 request throughput, over the c above and both stacks.",
         f"# Requests per rate N = max({N_REQ}, {MIN_POINT_S} s x the top rate), per (model, workload), the same for "
         "every rate, stack and repeat (v1.4)."]
    if models != list(MODELS):
        L.append(f"# Models: {', '.join(models)} only (--models: budget_check.py before-e3 cut M3's E3 lines).")
    for (m, w), p in plan.items():
        L.append(f"#   {m} {w}: G* {p['gstar']:.3f} req/s ({p['g_at']}), X* {p['xstar']:.3f} req/s ({p['x_at']}) -> "
                 f"rates {', '.join(fmt(q) for q in p['rates'])}; N {p['n']}; est. measured time "
                 + ", ".join(f"{s} {p['est'][s] / 60:.1f} min" for s in STACKS))
    total = 3 * sum(p["est"][s] for p in plan.values() for s in STACKS)
    L += [f"# Estimated measured time, all {3 * len(plan) * len(STACKS)} runs: {total / 3600:.2f} h, plus each run's "
          "server start and stop and the cooldown gate (the pilot's run.json times give those).",
          "# repeat stack model workload rate:<list>[/n<requests per rate, where above 200>]"]
    for r in (1, 2, 3):
        stacks = list(STACKS) if r != 2 else list(reversed(STACKS))
        for (m, w), p in plan.items():
            q = p["rates"] if r != 2 else list(reversed(p["rates"]))
            suffix = f"/n{p['n']}" if p["n"] != N_REQ else ""
            L += [f"{r} {s} {m} {w} rate:{','.join(fmt(x) for x in q)}{suffix}" for s in stacks]
    text = "\n".join(L) + "\n"

    out = pathlib.Path(a.out)
    if out.exists() and out.read_text() != text:
        sys.exit(f"STOP: {out} exists and differs from what E2 gives now; E3's order stays as first written. "
                 "Compare the two, and move the old one aside yourself only if E3 hasn't started.")
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(out)
    print(f"{out}: {sum(not x.startswith('#') for x in L)} runs; {how}")
    for (m, w), p in plan.items():
        print(f"  {m} {w}: rates {', '.join(fmt(q) for q in p['rates'])}; {p['n']} requests per rate")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
