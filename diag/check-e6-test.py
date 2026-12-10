#!/usr/bin/env python3
"""Check the E6 plumbing -Test runs made by diag/test-e6.ps1 (data/test, E6 runs with run ids after --since).

The plumbing test (PROTOCOL v1.5, section 13) can fix plumbing only: the marker, the kernel name patterns, the
trigger's request count, the stop timeout, and the extractor's table and column names. Per run this prints what those
need, and the checks the design names:
- validity: the verdict, failed conditions, and validate.py's Dedicated Usage peaks against condition 7's 7,800 MiB
  (tracing's own GPU memory lands in that margin);
- the capture: /start_profile's reply, the point requests done when it fired, whether the stack's "capture ended" line
  appeared, and the margin from it to the point's last request (the capture must end first); nsys's stop wait
  against its limit; the report's size; the export's and extractor's exit; trace.json's counts and CUDA trace mode
  (hardware or software, if the export says);
- the marker: every device-to-host copy size of <= 4 KiB with its count, against the step count the capture asked for
  (1,024) and, on vLLM, against its NVTX step labels; the analysis's MARKER is then cut through e6.py's checks
  (steps within 2 of 1,024; at c = 1, 255 decode-only steps between prefill steps; vLLM's labels);
- the kernels: per category, calls per step and share of kernel time, and every kernel name with its category, most
  time first (node level; a torch trace is read the same way, for the fallback's kernels-inside-graphs question);
  names that fell to "other" are marked, since the patterns must cover what the traces hold;
- tracing's cost check: the pre-capture ITL p50 (untraced requests of the same run) against E4:default's slowest
  repeat. Well above it would mean nsys, attached but not capturing, slows the server: reported before the commit.
  This is a plumbing check; -Test numbers are not results and are not quoted as findings.
Run with the vLLM venv's python (bench/points.py needs numpy).
Usage: check-e6-test.py --since 20261210T000000Z [--dir ~/serving-worklog/data/test]
       [--analysis /mnt/c/.../GPU/analysis] [--kernels 40]
"""
import argparse
import collections
import json
import os
import pathlib
import sys

R = pathlib.Path.home() / "serving-worklog"
ap = argparse.ArgumentParser()
ap.add_argument("--since", required=True, help="run ids at or after this UTC stamp, e.g. 20261210T000000Z")
ap.add_argument("--dir", default=str(R / "data/test"))
ap.add_argument("--analysis", default="/mnt/c/Users/akksh/OneDrive/Desktop/GPU/analysis",
                help="where e6.py and common.py are")
ap.add_argument("--kernels", type=int, default=40, help="kernel names to list per run (all 'other' ones are listed)")
a = ap.parse_args()

os.environ["RAW_DIR"] = a.dir  # e6.py's all_runs() then reads the -Test runs; DERIVED stays data/derived (e4.csv)
sys.path.insert(0, str(R / "bench"))
sys.path.insert(0, a.analysis)
import e6  # noqa: E402

DEDICATED_LIMIT = 7800
runs = sorted(d for d in pathlib.Path(a.dir).glob("*-E6-*") if d.name >= a.since and (d / "run.json").exists())
print(f"{len(runs)} E6 -Test run(s) in {a.dir} since {a.since}")
ref = e6.e4_itl()
node_kps = {}
for d in runs:
    run = json.loads((d / "run.json").read_text())
    s, level = run["stack"], run.get("knob")
    args = run.get("sweep_args", [])
    c = int(args[args.index("--concurrency") + 1])
    v, pf = run.get("validity", {}), run.get("profile") or {}
    sp = v.get("spill", {})
    bad = [k for k, x in v.get("conditions", {}).items() if not x]
    print(f"\n== {d.name}: {s} c={c} {level}; {'VALID' if v.get('valid') else 'INVALID'}"
          f"{' (' + ', '.join(bad) + ')' if bad else ''}; client exit {run.get('client_exit')}")
    peak = sp.get("dedicated_max_measured_mib")
    print(f"  memory: Dedicated Usage peak startup {sp.get('startup_dedicated_max_mib')} / measured {peak} MiB"
          f"{f' ({DEDICATED_LIMIT - peak} MiB under 7,800)' if peak else ''}")
    if not pf:
        print("  PROBLEM: run.json has no profile record")
        continue
    t, end, last = pf.get("trigger_wall"), pf.get("capture_end_wall"), pf.get("last_completion_wall")
    print(f"  trigger: after {pf.get('trigger_count')} of {pf.get('point_requests')} point requests (asked "
          f"{pf.get('trigger_after')}); /start_profile {pf.get('start_body')} -> {pf.get('start_status')}; "
          f"error {pf.get('error')}")
    if t and end:
        print(f"  capture end seen {end - t:.1f} s after the trigger: {pf.get('capture_end_line')!r}")
        print(f"  margin: the point's last request completed {last - end:.1f} s after the capture ended"
              f"{'' if last and last > end else '  <-- PROBLEM: the capture outlasted the point'}" if last else
              "  margin: unknown (no completion time)")
    else:
        print("  PROBLEM: no capture-end line seen in server.log (pattern, or the capture never ended)")
    rep = pf.get("report") or {}
    print(f"  {pf.get('tool_version') or pf.get('tool')}; stop wait {pf.get('nsys_stop_wait_s')} s of "
          f"{pf.get('nsys_stop_limit_s')} s; report {rep.get('bytes')} B; export exit {pf.get('export_exit')}, "
          f"extract exit {pf.get('extract_exit')}")
    tj = d / "trace.json"
    if tj.exists():
        tr = json.loads(tj.read_text())
        print(f"  trace.json: {json.dumps({k: tr[k] for k in tr if k not in ('source',)})[:600]}")
    if not (d / "gpu.csv.gz").exists():
        print("  PROBLEM: no gpu.csv.gz (see extract.log)")
        continue
    acts, nvtx = e6.load(d)
    dtoh = collections.Counter(x[5] for x in acts if x[0] == "C" and x[4] == "DtoH" and x[5] <= 4096)
    print(f"  marker candidates (DtoH copies <= 4 KiB, bytes: count; the capture asked for {e6.WINDOW_STEPS}): "
          + ", ".join(f"{b}: {n}" for b, n in sorted(dtoh.items())))
    if s == "vllm":
        lab = [x for x in nvtx if e6.VLLM_STEP.match(x[2])]
        print(f"  vLLM NVTX step labels: {len(lab)}, of them context-0 (no prefill): "
              f"{sum(1 for x in lab if e6.VLLM_STEP.match(x[2]).group(1) == '0')}")
    row, _, _ = e6.analyse_run(d, dict(run, knob="graph" if level == "graph" else "node"), c, ref)
    print(f"  steps with MARKER {e6.MARKER[s]}: {row['n_steps']} ({row['n_decode']} decode-only); "
          f"{row['check_steps']}; c1: {row['check_c1']}; nvtx: {row['check_nvtx']}")
    pre, e4max = row.get("itl_p50_precap_ms"), row.get("itl_p50_e4_default_max_ms")
    print(f"  cost check: {row.get('n_precap')} pre-capture requests; pre-capture ITL p50 / E4:default's slowest "
          f"repeat = {row['precap_over_e4_max']:.3f}" if pre and e4max else
          f"  cost check: no comparison ({row.get('n_precap')} pre-capture requests; E4 reference "
          f"{'found' if e4max else 'missing'})")
    steps, _ = e6.segment(acts, s)
    if not steps:
        continue
    agg = {}
    for st in steps:
        for name, (n, ns) in st["kernels"].items():
            x = agg.setdefault(name, [0, 0])
            x[0] += n
            x[1] += ns
    tot = sum(ns for _, ns in agg.values()) or 1
    kps = sum(n for n, _ in agg.values()) / len(steps)
    if level == "node":
        node_kps[(s, c)] = kps
    cats = collections.defaultdict(lambda: [0, 0])
    for name, (n, ns) in agg.items():
        cats[e6.category(name)][0] += n
        cats[e6.category(name)][1] += ns
    print(f"  kernels per step {kps:.1f}"
          + (f" (node trace of the same cell: {node_kps[(s, c)]:.1f})" if level == "torch" and (s, c) in node_kps
             else "") + "; by category (calls/step, share of kernel time): "
          + "; ".join(f"{k} {cats[k][0] / len(steps):.1f}, {cats[k][1] / tot:.1%}" for k, _, _ in e6.CATEGORIES
                      if k in cats))
    ranked = sorted(agg.items(), key=lambda kv: -kv[1][1])
    for i, (name, (n, ns)) in enumerate(ranked):
        cat = e6.category(name)
        if i < a.kernels or cat == "other":
            print(f"    {ns / tot:6.2%} {n / len(steps):6.1f}/step {cat:10s}{' <-- other' if cat == 'other' else ''}"
                  f" {name[:160]}")
