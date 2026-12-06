#!/usr/bin/env python3
"""#7 serving worklog: one row per (run, point) for every run in data/raw, plus one row per run folder.

Writes:
- data/derived/points.csv: bench/points.py's per-point metrics for every run with a run.json (VALID or not), plus
  repeat and the load pattern: closed loop (pattern c: concurrency and the KV-limited flag) or open loop (pattern
  rate: the nominal rate; the realised rate is e3.py's). Only rows with valid=True feed results.
- data/derived/runs.csv: every run folder, with its pattern, verdict and the failed validity conditions; folders
  without a run.json are runs the cooldown gate stopped before anything was measured (pattern unknown: no run.json).
  The write-up lists the INVALID ones.
Fails if any VALID point disagrees with the client's own summary.json.
"""
import json
import sys

from common import DERIVED, RAW, all_runs, conc, kv_limited, pattern, points, rate_of, repeat_of, write_csv


def main():
    pts, bad = [], []
    for d, run in all_runs():
        pat = pattern(run)
        for r in points.rows_for(d):
            if pat == "c":
                c = conc(r["point"])
                r.update(concurrency=c, rate_nominal=None, kv_limited=kv_limited(run["model"], run["workload"], c))
            else:
                r.update(concurrency=None, rate_nominal=rate_of(r["point"]), kv_limited=None)
            r.update(repeat=repeat_of(d.name), pattern=pat, client_exit=run.get("client_exit"))
            pts.append(r)
            if r["valid"] and not r["matches_client_summary"]:
                bad.append((d.name, r["point"]))
    first = ["run_id", "valid", "stack", "model", "workload", "repeat", "pattern", "point", "concurrency",
             "rate_nominal", "kv_limited"]
    write_csv(DERIVED / "points.csv", pts, first + [k for k in pts[0] if k not in first])

    runs = []
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        rj = d / "run.json"
        stack, model, wl = d.name.split("-")[1:4]
        row = {"run_id": d.name, "stack": stack, "model": model, "workload": wl, "repeat": repeat_of(d.name)}
        if not rj.exists():
            row.update(pattern="", verdict="STOPPED", failed="no run.json: stopped at the cooldown gate, nothing measured")
        else:
            run = json.loads(rj.read_text())
            v = run.get("validity", {})
            failed = [k for k, ok in v.get("conditions", {}).items() if not ok]
            row.update(pattern=pattern(run), verdict="VALID" if v.get("valid") else "INVALID", failed=" ".join(failed))
        runs.append(row)
    write_csv(DERIVED / "runs.csv", runs, ["run_id", "stack", "model", "workload", "repeat", "pattern", "verdict",
                                           "failed"])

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
