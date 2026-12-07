#!/usr/bin/env python3
"""#7 serving worklog: write the pre-registered E4 + E5 run order (PROTOCOL v1.3 sections 6 and 7).

E4 (knobs) and E5 (prefix caching) change ONE server setting at a time from the frozen default; the settings are the
named knobs in bench/servers.sh (server_cmd's 4th argument), fixed in PROTOCOL v1.3 before any E4/E5 data existed.
- E4: M2 x W1, closed loop c = 1..64 (the E2 sweep). M2 because it is the memory-tight model (N = 7,936 tokens,
  KV-limited from c = 16 in W1), so memory and scheduling knobs can matter; W1 because it is E2's most-measured shape.
  Cells: default and the shared knobs (kv-4224, maxseqs-15, chunk-1024, chunk-4096, fp8-kv) on both stacks, plus
  the one-sided ones (graphs-8 and attn-flashinfer vLLM only, graphs-64 SGLang only). The in-session default is re-run
  inside E4 so
  each knob is compared with a default measured in the same sessions, not with E2's from three days earlier.
- E5: M2 x W4 (1,024 shared prefix + 128 unique input tokens, 128 output), default (prefix caching on, both stacks'
  default) and prefix-off, both stacks, same sweep.
Order (PROTOCOL section 7): 3 repeats, repeat-major; within a repeat E4's cells, then E5's. Each cell runs both stacks
back to back (vllm -> sglang in r1 and r3, sglang -> vllm in r2) so a knob's two runs are close in time. r2 also
reverses the cell order and the sweep direction (c = 64 -> 1).
One formal repeat (the user's decision, 2026-12-07, after the plumbing tests; PROTOCOL v1.3): four (knob, stack) pairs
spilled (condition 7) in their -Test run: vllm attn-flashinfer, vllm fp8-kv, sglang chunk-4096, sglang graphs-64. They
run in r1 only. If a pair's r1 run is VALID after all, its r2 and r3 runs follow the main order: `--contingent` prints
them, for the pairs that have a VALID r1 run in data/raw (none: header only).
Lines: "<repeat> <stack> <model> <workload> <concurrency-list> <experiment>:<knob>" (run-order.ps1 passes the last
field to run.ps1 as -Experiment/-Knob; the client runs clamp(8c, 32, 256) requests per point).
The header estimates time from committed data only (data/raw, VALID closed-loop runs without a knob):
- server-on time per run = median of (server_stopped_utc - server_started_utc) per stack for M2 W1, used for every E4
  cell (a knob may be faster or slower: an estimate, not a prediction);
- W4 has never been run: its server-on time is bracketed by the M2 W1 and M2 W2 medians of the same stack;
- per-run overhead = median of (win.json windows_end - windows_start) - server-on time (preflight, cooldown gate);
- between-run gap = median of the time from one run's windows_end to the next run's windows_start, gaps under 1 h
  (validation, the rest step).
Usage (in WSL): python3 bench/make_order_e4e5.py > runs/order-e4e5.txt
               python3 bench/make_order_e4e5.py --contingent > runs/order-e4e5-contingent.txt  (after the main order)
"""
import datetime as dt
import json
import pathlib
import statistics
import sys

RAW = pathlib.Path.home() / "serving-worklog/data/raw"
STACKS = ("vllm", "sglang")
MODEL, SWEEP = "M2", (1, 2, 4, 8, 16, 32, 64)
BOTH, V, S = STACKS, ("vllm",), ("sglang",)
E4 = [("default", BOTH), ("kv-4224", BOTH), ("maxseqs-15", BOTH), ("chunk-1024", BOTH), ("chunk-4096", BOTH),
      ("graphs-8", V), ("graphs-64", S), ("attn-flashinfer", V), ("fp8-kv", BOTH)]
E5 = [("default", BOTH), ("prefix-off", BOTH)]
CELLS = [("E4", "W1", k, st) for k, st in E4] + [("E5", "W4", k, st) for k, st in E5]
ONE_REPEAT = [("attn-flashinfer", "vllm"), ("fp8-kv", "vllm"), ("chunk-4096", "sglang"), ("graphs-64", "sglang")]
CONTINGENT = "--contingent" in sys.argv[1:]


def t(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


runs = []
for rj in sorted(RAW.glob("*/run.json")):
    r = json.loads(rj.read_text())
    wj = rj.parent / "win.json"
    if not (r.get("validity", {}).get("valid") and wj.exists()):
        continue
    w = json.loads(wj.read_text(encoding="utf-8-sig"))
    on = (t(r["server_stopped_utc"]) - t(r["server_started_utc"])).total_seconds()
    runs.append(dict(stack=r["stack"], model=r["model"], wl=r["workload"], knob=r.get("knob"),
                     closed="--rate" not in r.get("sweep_args", []), on=on,
                     w0=t(w["windows_start"]), w1=t(w["windows_end"])))
assert runs, "no VALID runs with win.json in data/raw"


def on_median(stack, wl):
    xs = [r["on"] for r in runs if (r["stack"], r["model"], r["wl"], r["closed"], r["knob"]) == (stack, MODEL, wl, True, None)]
    assert len(xs) >= 3, (stack, wl, len(xs))
    return statistics.median(xs), len(xs)


on = {(s, w): on_median(s, w) for s in STACKS for w in ("W1", "W2")}
over = statistics.median((r["w1"] - r["w0"]).total_seconds() - r["on"] for r in runs)
by_start = sorted(runs, key=lambda r: r["w0"])
gaps = [(b["w0"] - a["w1"]).total_seconds() for a, b in zip(by_start, by_start[1:])]
gap = statistics.median(g for g in gaps if 0 < g < 3600)

lines, contingent = [], []
for rep in (1, 2, 3):
    rev = rep == 2
    sweep = ",".join(str(c) for c in (reversed(SWEEP) if rev else SWEEP))
    for exp in ("E4", "E5"):
        cells = [c for c in CELLS if c[0] == exp]
        for _, wl, knob, stacks in (reversed(cells) if rev else cells):
            for s in (reversed(stacks) if rev else stacks):
                line = (rep, s, wl, f"{rep} {s} {MODEL} {wl} {sweep} {exp}:{knob}")
                (contingent if rep > 1 and (knob, s) in ONE_REPEAT else lines).append(line)

m = lambda x: f"{x / 60:.1f} min"
h = lambda x: f"{x / 3600:.1f} h"
one = ", ".join(f"{s} {k}" for k, s in ONE_REPEAT)
if CONTINGENT:
    # Pairs whose r1 run is VALID in data/raw (run-order.ps1 re-runs an INVALID run once; either attempt counts).
    ok = set()
    for rj in sorted(RAW.glob("*-r1/run.json")):
        r = json.loads(rj.read_text())
        if r.get("experiment") == "E4" and r.get("validity", {}).get("valid") and (r.get("knob"), r["stack"]) in ONE_REPEAT:
            ok.add((r["knob"], r["stack"]))
    print("# #7 contingent E4 runs (bench/make_order_e4e5.py --contingent; PROTOCOL v1.3, one formal repeat)")
    print(f"# One-repeat pairs: {one}. A pair whose r1 run is VALID gets its r2 and r3 runs here, after the main order.")
    print("# VALID in r1: " + (", ".join(f"{s} {k}" for k, s in ONE_REPEAT if (k, s) in ok) or "none, so no runs"))
    print("# repeat stack model workload concurrency-list experiment:knob")
    for _, s, _, l in contingent:
        if (l.split(":")[-1], s) in ok:
            print(l)
    sys.exit(0)

n4 = sum(1 for l in lines if l[2] == "W1"); n5 = len(lines) - n4
lo = hi = 0.0
for _, s, wl, _ in lines:
    if wl == "W1":
        lo += on[(s, "W1")][0]; hi += on[(s, "W1")][0]
    else:
        a, b = on[(s, "W1")][0], on[(s, "W2")][0]
        lo += min(a, b); hi += max(a, b)
extra = len(lines) * (over + gap)
w1 = lambda ls: sum(on[(s, "W1")][0] + over + gap for _, s, _, _ in ls)
retry = w1([l for l in lines if l[0] == 1 and (l[3].split(":")[-1], l[1]) in ONE_REPEAT])
print("# #7 pre-registered run order, E4 + E5 (generated by bench/make_order_e4e5.py from PROTOCOL v1.3 sections 6, 7)")
print(f"# E4: {MODEL} W1, knobs " + ", ".join(f"{k}{'' if st == BOTH else ' (' + st[0] + ' only)'}" for k, st in E4)
      + f"; {n4} runs. E5: {MODEL} W4, " + ", ".join(k for k, _ in E5) + f", both stacks; {n5} runs.")
print("# Knob flags: bench/servers.sh server_cmd. Sweep c = 1..64, clamp(8c, 32, 256) requests per point; 3 repeats,")
print("# repeat-major; r2 reverses stacks, cell order and sweep direction.")
print(f"# One formal repeat (r1 only; they spilled in their plumbing test): {one}. A pair whose r1 run is VALID")
print(f"#   gets r2 and r3 after this order: bench/make_order_e4e5.py --contingent > runs/order-e4e5-contingent.txt.")
print("# Time estimate from data/raw (VALID closed-loop runs without a knob; medians): server-on per run "
      + ", ".join(f"{s} M2 W1 {m(on[(s, 'W1')][0])} (n={on[(s, 'W1')][1]})" for s in STACKS) + "; "
      + ", ".join(f"{s} M2 W2 {m(on[(s, 'W2')][0])} (n={on[(s, 'W2')][1]})" for s in STACKS) + ";")
print(f"#   overhead per run (preflight + gate) {m(over)}, gap between runs (validation + rest step) {m(gap)}.")
print(f"#   W4 has never run: its server-on time is bracketed by M2 W1 and M2 W2 per stack (an estimate).")
print(f"# Estimated wall time, all {len(lines)} runs: {(lo + extra) / 3600:.1f}-{(hi + extra) / 3600:.1f} h "
      f"(server-on {lo / 3600:.1f}-{hi / 3600:.1f} h).")
print(f"#   If the 4 one-repeat runs are INVALID again, run-order.ps1 re-runs each once: +{h(retry)}. Contingent runs, "
      f"if any r1 is VALID: up to {len(contingent)}, +{h(w1(contingent))}.")
print("# repeat stack model workload concurrency-list experiment:knob")
for *_, l in lines:
    print(l)
