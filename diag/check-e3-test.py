#!/usr/bin/env python3
"""Check the open-loop -Test runs made by diag/test-e3-openloop.ps1 (data/test, run ids after --since).

Per run: verdict and the 7 validity conditions, client_version, and per point the request count, errors, exact token
counts, TTFT / TPOT p50 and goodput, and whether bench/points.py matches the client's summary.
Open-loop specific:
- arrival schedule: the client draws gaps from default_rng([seed, int(rate * 1000)]).exponential(1 / rate, n), the
  first request at t=0. Recompute it and compare with the recorded send times (send_wall, relative to request 0):
  the lateness says whether the client kept to the schedule, including at 4.4 req/s with many requests in flight;
- gaps over 2 s (the v1.1 pool expiry) and over 5 s (the servers' keep-alive), so the keep-alive case was exercised;
- the same seed must give both stacks the same schedule: compare the recorded offsets of the two runs.
Run with the vLLM venv's python (numpy, as the client uses). Usage: check-e3-test.py --since 20261205T190000Z
"""
import argparse
import json
import pathlib
import sys

import numpy as np

R = pathlib.Path.home() / "serving-worklog"
sys.path.insert(0, str(R / "bench"))
import points  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--since", required=True, help="UTC run-id timestamp, e.g. 20261205T190000Z")
ap.add_argument("--dir", default=str(R / "data/test"), help="parent of the run folders (default data/test)")
a = ap.parse_args()
runs = [d for d in sorted(pathlib.Path(a.dir).glob("*-M1-W1-r1")) if d.name[:16] >= a.since and (d / "run.json").exists()]
runs = [d for d in runs if "--rate" in json.loads((d / "run.json").read_text()).get("sweep_args", [])]
if not runs:
    sys.exit(f"no open-loop M1 W1 test runs since {a.since}")

offsets, ok_all = {}, True
for d in runs:
    run = json.loads((d / "run.json").read_text())
    summ = json.loads((d / "summary.json").read_text())
    v = run.get("validity", {})
    bad = [k for k, x in v.get("conditions", {}).items() if not x]
    print(f"{d.name}: {'VALID' if v.get('valid') else 'INVALID'}{' (failed: ' + ', '.join(bad) + ')' if bad else ''}; "
          f"client {summ.get('client_version')}; client exit {run.get('client_exit')}")
    ok_all &= bool(v.get("valid"))
    recs = [json.loads(l) for l in open(d / "requests.jsonl")]
    for p in points.rows_for(d):
        rs = sorted((r for r in recs if r["phase"] == "measure" and r["point"] == p["point"]), key=lambda r: r["index"])
        rate = float(p["point"].split("=")[1])
        gaps = np.random.default_rng([summ["seed"], int(rate * 1000)]).exponential(1.0 / rate, len(rs))
        at = np.concatenate([[0.0], np.cumsum(gaps[:-1])])
        sent = np.array([r["send_wall"] for r in rs]) - rs[0]["send_wall"]
        late_ms = (sent - at) * 1e3
        real_gaps = np.diff(sent)
        offsets.setdefault(p["point"], {})[run["stack"]] = sent
        errs = sum(r["status"] != 200 or r["error"] is not None for r in rs)
        print(f"  {p['point']}: n {p['n']}, errors {errs}, exact {p['exact']}, TTFT p50 {p['ttft_ms_p50']:.0f} ms "
              f"(p99 {p['ttft_ms_p99']:.0f}), TPOT p50 {p['tpot_ms_p50']:.1f} ms, goodput {p['goodput_req_per_s']:.3f} "
              f"req/s, points.py = summary: {p['matches_client_summary']}")
        print(f"    schedule: lateness median {np.median(late_ms):.1f} ms, max {late_ms.max():.1f} ms; "
              f"realised rate {(len(rs) - 1) / sent[-1]:.3f} req/s; gaps > 2 s: {int((real_gaps > 2).sum())}, "
              f"> 5 s: {int((real_gaps > 5).sum())}")
        ok_all &= errs == 0 and p["exact"] and p["matches_client_summary"] and late_ms.max() < 100
for point, by in offsets.items():
    if len(by) == 2:
        diff = np.abs(by["vllm"] - by["sglang"]) * 1e3
        print(f"same schedule on both stacks, {point}: max offset difference {diff.max():.1f} ms")
        ok_all &= diff.max() < 100
print("ALL CHECKS PASS" if ok_all and len(runs) == 2 else f"CHECKS FAILED or incomplete ({len(runs)} run(s) found)")
