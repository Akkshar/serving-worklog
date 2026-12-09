#!/usr/bin/env python3
"""#7 part 2 (MI300X), PROTOCOL v1.4: the budget checks (PROTOCOL 10.11; the user's decision, 2026-12-08). The
cuts are decided here, by a fixed rule, when the data each needs exists, so the unattended chain (chain-mi300x.sh)
follows them with no human choice. The cut order is pre-registered: the high-c file, then the E5 file, then M3's E3
lines. E1 and E2 are never cut, and no cell or repeat is cut partway.

The budget line is the credit's hours - 6 h (32 h at 38 h). Each check compares the hours used (the VM's uptime, plus
any hours used before a reboot) plus a projection of the rest with that line.

Stages:
  pilot      Before the chain, from the pilot's W1 runs over c = 1..64 (data/test-mi300x; the cross-check's one-point
             runs there don't count). It projects E1 + E2 as 9 runs per stack
             and model (W3, W1 and W2 x 3 repeats) at the pilot's W1 run time. W3 runs are shorter than that and W2
             runs probably longer, so this is a rough check. It cuts nothing: exit 3 means E1 + E2 alone don't fit,
             and the chain doesn't start until the user decides.
  after-e2   After E1 + E2, from their VALID runs (data/raw-mi300x), the remaining work is projected:
             - each high-c run: its stack and model's fixed cost + (1,024 / its E2 request throughput at c = 64 + 2 s)
               for c = 128 and for c = 256;
             - E3: make_order_e3_mi300x.py's estimate from these E2 results (c = 1..64), plus the fixed costs;
             - each E5 run: M3's fixed cost + the measured time of its W2 run on that stack (W4's 1,152 input tokens
               are fewer than W2's 2,048, with the same output).
             If the total doesn't fit, the high-c file is cut (high_c = cut).
  before-e3  After the high-c file (run or cut), before E3's order is written: E3's own estimate (the plan
             make_order_e3_mi300x.py will write, from the same E2 results and the same rule for the high-c runs) plus
             the fixed costs, and E5 as above. If E3 + E5 doesn't fit, the E5 file is cut (e5 = cut). If E3 alone
             still doesn't fit, M3's E3 lines are cut too (m3_e3 = cut; make_order_e3_mi300x.py --models M2).
  get <key>  Prints a recorded decision: high_c (after-e2), e5 or m3_e3 (before-e3): "run" or "cut".

Definitions, per run (run.json and requests.jsonl):
  wall     = server stop - server start + the cooldown gate's wait;
  measured = the sum over the run's measured points of (last finish - first send) + the client's 2 s gap;
  fixed    = wall - measured: gate, start to ready, warm-up and stop. Per stack and model, the median over its runs.
A decision, once written to budget.json, is never recomputed: running a stage again prints it, so a resumed chain
follows the first decision.

Usage: budget_check.py <pilot|after-e2|before-e3> --credit-h C [--hours-before-boot X]
       budget_check.py get <high_c|e5|m3_e3>
Env: DATA_ROOT (~/serving-worklog/data: raw-mi300x/, test-mi300x/, derived-mi300x/), RAW_DIR, TEST_DIR, DERIVED_DIR,
     ANALYSIS (~/serving-worklog/analysis, for e2.py), LOG_DIR (~/mi300x/logs; budget.json goes there, so
     pull-from-vm.sh brings it back), UPTIME_H (tests only: instead of /proc/uptime)
Run it with the client venv's Python, as make_order_e3_mi300x.py (e2.py needs numpy).
Exit: 0 decided (pilot: fits); 2 data missing or a stage out of order; 3 pilot: E1 + E2 alone past the line.
"""
import argparse
import csv
import datetime as dt
import json
import os
import pathlib
import statistics
import sys

H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import make_order_e3_mi300x as mo  # noqa: E402

GAP_S = mo.GAP_S
HIGH_N = 1024
LINE_MARGIN_H, KEYS = 6.0, {"high_c": "after-e2", "e5": "before-e3", "m3_e3": "before-e3"}


def paths():
    home = pathlib.Path.home()
    data = pathlib.Path(os.environ.get("DATA_ROOT", home / "serving-worklog/data"))
    return {"raw": pathlib.Path(os.environ.get("RAW_DIR", data / "raw-mi300x")),
            "test": pathlib.Path(os.environ.get("TEST_DIR", data / "test-mi300x")),
            "derived": pathlib.Path(os.environ.get("DERIVED_DIR", data / "derived-mi300x")),
            "analysis": pathlib.Path(os.environ.get("ANALYSIS", home / "serving-worklog/analysis")),
            "log": pathlib.Path(os.environ.get("LOG_DIR", home / "mi300x/logs"))}


def uptime_h():
    if os.environ.get("UPTIME_H"):
        return float(os.environ["UPTIME_H"])
    return float(open("/proc/uptime").read().split()[0]) / 3600


def ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def run_times(d):
    """(run.json, wall s, measured s, {point: (requests, duration s)}) for one run folder."""
    run = json.loads((d / "run.json").read_text())
    pts = {}
    for line in open(d / "requests.jsonl"):
        r = json.loads(line)
        if r.get("phase") != "measure":
            continue
        p = pts.setdefault(r["point"], [0, float("inf"), 0.0])
        p[0] += 1
        p[1] = min(p[1], r["send_wall"])
        p[2] = max(p[2], r["send_wall"] + (r["e2e"] or 0))
    points = {k: (n, end - start) for k, (n, start, end) in pts.items()}
    wall = ts(run["server_stopped_utc"]) - ts(run["server_started_utc"]) + run["preflight"].get("gate_wait_s", 0)
    measured = sum(dur + GAP_S for _, dur in points.values())
    return run, wall, measured, points


def concs(run):
    """The run's closed-loop concurrencies, [] for an open-loop run."""
    a = run["sweep_args"]
    return [int(c) for c in a[a.index("--concurrency") + 1].split(",")] if "--concurrency" in a else []


def is_main(run):
    """E1/E2's main runs: closed loop, no knob, no c above 64."""
    c = concs(run)
    return bool(c) and not run.get("knob") and max(c) <= 64


def load(dirpath, valid_only=True):
    out = []
    for rj in sorted(pathlib.Path(dirpath).glob("*/run.json")):
        try:
            run, wall, measured, points = run_times(rj.parent)
        except (OSError, ValueError, KeyError) as e:
            print(f"  skipped {rj.parent.name}: {e}")
            continue
        if valid_only and not run.get("validity", {}).get("valid"):
            continue
        if not valid_only and run.get("client_exit") != 0:
            continue
        out.append(dict(run=run, wall=wall, measured=measured, fixed=wall - measured, points=points))
    return out


def med(xs):
    return statistics.median(xs) if xs else None


def costs(runs):
    """From E1 + E2's VALID main runs: fixed cost per (stack, model), request throughput at c = 64 per (stack, model,
    workload), and the measured time of M3's W2 runs per stack."""
    main = [r for r in runs if is_main(r["run"])]
    fixed, x64, w2 = {}, {}, {}
    for r in main:
        k = (r["run"]["stack"], r["run"]["model"])
        fixed.setdefault(k, []).append(r["fixed"])
        if "c=64" in r["points"]:
            n, dur = r["points"]["c=64"]
            x64.setdefault(k + (r["run"]["workload"],), []).append(n / dur)
        if r["run"]["model"] == "M3" and r["run"]["workload"] == "W2":
            w2.setdefault(r["run"]["stack"], []).append(r["measured"])
    return ({k: med(v) for k, v in fixed.items()}, {k: med(v) for k, v in x64.items()},
            {k: med(v) for k, v in w2.items()})


def need(table, key, what):
    if table.get(key) is None:
        sys.exit(f"STOP: no {what} for {key} in E1 + E2's VALID runs")
    return table[key]


def e3_hours(plan, fixed):
    """{model: hours} for E3: 3 repeats x per stack (fixed cost + the plan's measured estimate)."""
    out = {}
    for (m, w), p in plan.items():
        for s in mo.STACKS:
            out[m] = out.get(m, 0) + 3 * (need(fixed, (s, m), "fixed cost") + p["est"][s]) / 3600
    return out


def e5_hours(fixed, w2):
    return sum(3 * 2 * (need(fixed, (s, "M3"), "fixed cost") + need(w2, s, "M3 W2 run")) for s in mo.STACKS) / 3600


def highc_hours(fixed, x64, models):
    tot = 0.0
    for m in models:
        for w in mo.WLS:
            for s in mo.STACKS:
                per = sum(HIGH_N / need(x64, (s, m, w), "c = 64 point") + GAP_S for _ in mo.HIGH_C)
                tot += 3 * (need(fixed, (s, m), "fixed cost") + per)
    return tot / 3600


def e2_rows(p):
    e2 = mo.run_e2(p["analysis"], p["raw"], p["derived"])
    return list(csv.DictReader(open(e2)))


def stage_pilot(p, used, line):
    runs = [r for r in load(p["test"], valid_only=False)
            if r["run"]["workload"] == "W1" and is_main(r["run"]) and sorted(concs(r["run"])) == list(mo.MAIN_C)]
    if not runs:
        sys.exit("STOP: no pilot W1 runs in " + str(p["test"]))
    last = {}
    for r in sorted(runs, key=lambda r: r["run"]["run_id"]):
        last[(r["run"]["stack"], r["run"]["model"])] = r
    proj = sum(9 * r["wall"] for r in last.values()) / 3600
    rec = {"per_stack_model": {f"{s} {m}": {"wall_s": round(r["wall"], 1), "fixed_s": round(r["fixed"], 1),
                                            "measured_s": round(r["measured"], 1), "run_id": r["run"]["run_id"]}
                               for (s, m), r in sorted(last.items())},
           "e1e2_projected_h": round(proj, 2), "fits": used + proj <= line}
    return rec, (0 if rec["fits"] else 3)


def stage_after_e2(p, used, line):
    runs = load(p["raw"])
    fixed, x64, w2 = costs(runs)
    models = sorted({r["run"]["model"] for r in runs if is_main(r["run"])})
    plan = mo.plan_for(e2_rows(p), models, False)
    e3 = e3_hours(plan, fixed)
    parts = {"high_c_h": highc_hours(fixed, x64, models), "e3_h": sum(e3.values()),
             "e5_h": e5_hours(fixed, w2) if "M3" in models else 0.0}
    total = sum(parts.values())
    rec = {**{k: round(v, 2) for k, v in parts.items()}, "remaining_projected_h": round(total, 2),
           "fixed_s": {f"{s} {m}": round(v, 1) for (s, m), v in sorted(fixed.items())},
           "decisions": {"high_c": "run" if used + total <= line else "cut"}}
    return rec, 0


def stage_before_e3(p, used, line):
    runs = load(p["raw"])
    fixed, _, w2 = costs(runs)
    rows = e2_rows(p)
    models = sorted({r["run"]["model"] for r in runs if is_main(r["run"])})
    hc = [r["n_runs"] for r in rows if r["model"] in models and int(r["concurrency"]) in mo.HIGH_C]
    if hc and all(n == "3" for n in hc):
        use_high = True
    elif all(n == "0" for n in hc):
        use_high = False
    else:
        sys.exit("STOP: the high-c cells have " + ", ".join(sorted(set(hc))) + " runs, not all 3 or all 0 "
                 "(make_order_e3_mi300x.py would stop too)")
    e3 = e3_hours(mo.plan_for(rows, models, use_high), fixed)
    e5 = e5_hours(fixed, w2) if "M3" in models else 0.0
    left = line - used
    e3_all = sum(e3.values())
    dec = {"e5": "run" if e3_all + e5 <= left else "cut"}
    dec["m3_e3"] = "run" if dec["e5"] == "run" or e3_all <= left else "cut"
    rec = {"e3_h": {m: round(v, 2) for m, v in e3.items()}, "e5_h": round(e5, 2), "high_c_in_ceiling": use_high,
           "decisions": dec}
    return rec, 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pilot", "after-e2", "before-e3", "get"])
    ap.add_argument("key", nargs="?")
    ap.add_argument("--credit-h", type=float)
    ap.add_argument("--hours-before-boot", type=float, default=0.0)
    a = ap.parse_args(argv)
    p = paths()
    bj = p["log"] / "budget.json"
    book = json.loads(bj.read_text()) if bj.exists() else {"stages": {}}

    if a.stage == "get":
        st = KEYS.get(a.key)
        if st is None:
            sys.exit(f"get: one of {', '.join(KEYS)}")
        if st not in book["stages"]:
            print(f"budget_check.py: no decision on {a.key} yet ({st} hasn't run)", file=sys.stderr)
            return 2
        print(book["stages"][st]["decisions"][a.key])
        return 0
    if a.credit_h is None:
        sys.exit("--credit-h: the credit's hours at the portal's rate")
    if a.stage in book["stages"]:
        rec = book["stages"][a.stage]
        print(f"budget_check.py {a.stage}: already decided at {rec['at_utc']}: {json.dumps(rec.get('decisions', rec))}")
        return rec["exit"]
    if a.stage == "before-e3" and "after-e2" not in book["stages"]:
        print("budget_check.py: before-e3 needs after-e2's decision first", file=sys.stderr)
        return 2
    used, line = uptime_h() + a.hours_before_boot, a.credit_h - LINE_MARGIN_H
    fn = {"pilot": stage_pilot, "after-e2": stage_after_e2, "before-e3": stage_before_e3}[a.stage]
    rec, rc = fn(p, used, line)
    rec.update(at_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), credit_h=a.credit_h,
               line_h=line, used_h=round(used, 2), exit=rc)
    book["stages"][a.stage] = rec
    p["log"].mkdir(parents=True, exist_ok=True)
    tmp = bj.with_name(bj.name + ".tmp")
    tmp.write_text(json.dumps(book, indent=1))
    tmp.replace(bj)
    print(f"budget_check.py {a.stage}: {json.dumps(rec)}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
