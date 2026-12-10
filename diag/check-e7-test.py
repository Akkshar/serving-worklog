#!/usr/bin/env python3
"""E7 plumbing check (PROTOCOL v1.6): what the fit rule sees in each E7 -Test run in data/test.

Per run: the server command, whether it got ready and how fast, the KV size logged, each evidence pattern (arguments,
lines that must appear once it served, lines that must not), the memory-error line, sections 7's conditions, the
Windows memory peaks, and the outcome analysis/e7.py's fit rule gives. For the no-graph configurations it also prints
the log lines that mention cudagraph_mode or graph capture, so the vLLM pattern (a guess until this test) can be fixed
from a real log. -Test numbers are tests, not findings (PROTOCOL v1.6: the plumbing test may change only how a
setting is passed or recognised).

Usage (WSL): ~/serving-worklog/.venv-vllm/bin/python diag/check-e7-test.py [--since 20261210T010000Z]
             [--analysis DIR ...]   (default: the workspace's analysis/, where analysis/e7.py is installed)
"""
import argparse
import os
import pathlib
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--since", default="", help="only run ids at or after this UTC time stamp (20261210T010000Z)")
ap.add_argument("--analysis", action="append", default=[])
a = ap.parse_args()
os.environ["RAW_DIR"] = str(pathlib.Path.home() / "serving-worklog/data/test")  # before common is imported
for d in reversed(a.analysis or ["/mnt/c/Users/akksh/OneDrive/Desktop/GPU/analysis"]):
    sys.path.insert(0, d)
import e7  # noqa: E402
from common import RAW, all_runs  # noqa: E402

n = 0
for d, run in all_runs():
    if run.get("experiment") != "E7" or d.name < a.since:
        continue
    n += 1
    k = e7.parse_knob(run.get("knob"))
    print(f"\n== {d.name}")
    if k is None:
        print(f"   knob {run.get('knob')!r} is not E7's")
        continue
    probe, cfg, nn = k
    want = nn or e7.N
    log = (d / "server.log").read_text(errors="replace") if (d / "server.log").exists() else ""
    v = run.get("validity", {})
    cond = v.get("conditions", {})
    ready = run.get("client_exit") != 99
    print(f"   {'probe' if probe else 'timed'} {run['stack']} {cfg} N={want}  ready={ready} after "
          f"{run.get('server_ready_s')} s  client_exit={run.get('client_exit')}  kv_tokens(run.json)="
          f"{run.get('kv_tokens')}  driver={run.get('preflight', {}).get('driver_version')}")
    print(f"   command: {' '.join(run.get('server_cmd', []))[:600]}")
    print(f"   expected flags: {' '.join(e7.flags(run['stack'], cfg, want))}")
    print(f"   KV logged: {e7.kv_logged(run['stack'], log) or 'none'}   memory error: {e7.mem_error(log) or 'none'}")
    args, present, absent = e7.evidence(run["stack"], cfg, want)
    for p in args:
        print(f"   args    {'HIT ' if re.search(p, log) else 'MISS'} {p}")
    for p in present:
        print(f"   present {'HIT ' if re.search(p, log) else 'MISS'} {p}")
    for p in absent:
        print(f"   absent  {'FOUND (bad)' if re.search(p, log) else 'ok'} {p}")
    if e7.changes(cfg)[2] != "default":
        lines = [ln.strip()[:240] for ln in log.splitlines()
                 if re.search(r"cudagraph_mode|CUDA graph|Graph capturing|Capturing CUDA graphs", ln)]
        print(f"   graph lines ({len(lines)}):")
        for ln in lines[:8]:
            print(f"      {ln}")
    print(f"   conditions: {' '.join(f'{c}={ok}' for c, ok in cond.items())}  VALID={v.get('valid')}")
    sp = v.get("spill", {})
    print(f"   memory: measured peak {sp.get('dedicated_max_measured_mib')} MiB, startup peak "
          f"{sp.get('startup_dedicated_max_mib')} MiB, shared at warm-up end {sp.get('shared_at_warmup_end_mib')} -> "
          f"max {sp.get('shared_max_measured_mib')} MiB")
    outcome, reason, _ = e7.judge(run["stack"], cfg, want, ready, cond, log)
    print(f"   FIT RULE: {outcome}" + (f" ({reason})" if reason else ""))
print(f"\n{n} E7 run(s) in {RAW}" + (f" since {a.since}" if a.since else ""))
