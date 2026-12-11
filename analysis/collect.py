#!/usr/bin/env python3
"""#7 serving worklog: one row per (run, point) for every run in data/raw, plus one row per run folder.

Writes:
- data/derived/points.csv: bench/points.py's per-point metrics for every run with a run.json (VALID or not), plus
  repeat and the load pattern: closed loop (pattern c: concurrency and the KV-limited flag) or open loop (pattern
  rate: the nominal rate; the realised rate is e3.py's). Only rows with valid=True feed results.
- data/derived/runs.csv: every run folder, with its pattern, verdict and the failed validity conditions; folders
  without a run.json are runs the cooldown gate stopped before anything was measured (pattern unknown: no run.json).
  The write-up lists the INVALID ones.
Both carry experiment and knob (PROTOCOL v1.3): empty for E1-E3 runs, "E4"/"E5" and the knob for E4/E5 runs. A knob
run's KV-limited flag uses its own KV size and, in W4 with prefix caching on, holds the shared prefix once.
Part 2 (PLATFORM=mi300x, data/raw-mi300x -> data/derived-mi300x): every closed-loop point's flags come from its own
run.json (common.limits: the logged capacity, M3's pool in bytes on vLLM), and points.csv gains slot_limited (c above
the running cap the server logged). E2's high-c runs (--num-requests 1024) are ordinary closed-loop runs here.
Fails if any VALID point disagrees with the client's own summary.json.
A run whose server never became ready (no requests.jsonl; E7's fit probes, from 2026-12-11) has no points rows;
runs.csv lists it with its failed conditions.
"""
import json
import re
import sys

from common import (DERIVED, PART2, RAW, all_runs, conc, kv_limited, limits, pattern, points, rate_of, repeat_of,
                    write_csv)


def main():
    pts, bad = [], []
    for d, run in all_runs():
        pat = pattern(run)
        knob = run.get("knob")
        if not (d / "requests.jsonl").exists():
            continue  # the server never became ready (E7's fit probes, 2026-12-11), so no points; runs.csv lists it
        for r in points.rows_for(d):
            if pat == "c" and PART2:
                c = conc(r["point"])
                r.update(concurrency=c, rate_nominal=None,
                         **limits(run, c, prefix_cached=run["workload"] == "W4" and knob != "prefix-off"))
            elif pat == "c":
                c = conc(r["point"])
                kvl = (kv_limited(run["model"], run["workload"], c, n_kv=run.get("kv_tokens"),
                                  prefix_cached=run["workload"] == "W4" and knob != "prefix-off") if knob
                       else kv_limited(run["model"], run["workload"], c))
                r.update(concurrency=c, rate_nominal=None, kv_limited=kvl)
            else:
                r.update(concurrency=None, rate_nominal=rate_of(r["point"]), kv_limited=None,
                         **({"slot_limited": None} if PART2 else {}))
            r.update(repeat=repeat_of(d.name), pattern=pat, client_exit=run.get("client_exit"),
                     experiment=run.get("experiment") or "", knob=knob or "")
            pts.append(r)
            if r["valid"] and not r["matches_client_summary"]:
                bad.append((d.name, r["point"]))
    first = ["run_id", "valid", "stack", "model", "workload", "experiment", "knob", "repeat", "pattern", "point",
             "concurrency", "rate_nominal", "kv_limited"] + (["slot_limited"] if PART2 else [])
    write_csv(DERIVED / "points.csv", pts, first + [k for k in pts[0] if k not in first])

    runs = []
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        rj = d / "run.json"
        stack, model, wl = d.name.split("-")[1:4]
        m = re.search(r"-(E\d)-(.+)-r\d+$", d.name)  # <time>-<stack>-<model>-<workload>[-<experiment>-<knob>]-r<n>
        row = {"run_id": d.name, "stack": stack, "model": model, "workload": wl,
               "experiment": m.group(1) if m else "", "knob": m.group(2) if m else "", "repeat": repeat_of(d.name)}
        if not rj.exists():
            row.update(pattern="", verdict="STOPPED", failed="no run.json: stopped at the cooldown gate, nothing measured")
        else:
            run = json.loads(rj.read_text())
            v = run.get("validity", {})
            failed = [k for k, ok in v.get("conditions", {}).items() if not ok]
            row.update(pattern=pattern(run), verdict="VALID" if v.get("valid") else "INVALID", failed=" ".join(failed))
        runs.append(row)
    write_csv(DERIVED / "runs.csv", runs, ["run_id", "stack", "model", "workload", "experiment", "knob", "repeat",
                                           "pattern", "verdict", "failed"])

    n = {k: sum(1 for r in runs if r["verdict"] == k) for k in ("VALID", "INVALID", "STOPPED")}
    nv = sum(1 for r in pts if r["valid"])
    print(f"collect: {len(runs)} run folders {n}; {len(pts)} points, {nv} from VALID runs; "
          f"client-summary mismatches on VALID points: {len(bad)}")
    if bad:
        print("MISMATCH:", bad)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
