#!/usr/bin/env python3
"""#7 serving worklog: write the pre-registered E6 run order (PROTOCOL v1.5, section 13).

E6 traces M2 x W1 at the default settings, closed loop at c = 1 and c = 16, on both stacks, each cell at two Nsight
Systems levels: node (kernel time shares) and graph (step timing). One trace per cell (the user's decision,
2026-12-09): 8 runs. Order: the node traces first, then the graph traces; within a level c = 1 then c = 16, and the
stack order alternates (vllm -> sglang at c = 1, sglang -> vllm at c = 16) so neither stack always runs second.
Lines: "<repeat> <stack> M2 W1 <concurrency> E6:<level>". run-order.ps1 passes the last field to run.ps1 as
-Experiment E6 -Knob <level>; run.sh turns that into the server's default settings plus tracing. The client runs
its usual single point, clamp(8c, 32, 256) requests: 32 at c = 1, 128 at c = 16.
The header's time estimate comes from the plumbing test's E6 -Test runs in data/test (server-on time and
whole-run time per stack and c, nsys levels only), since no E6 run exists in data/raw before the order is written.
Usage (in WSL): python3 bench/make_order_e6.py > runs/order-e6.txt
"""
import datetime as dt
import json
import pathlib
import statistics

REPO = pathlib.Path.home() / "serving-worklog"
CELLS = [("node", 1, ("vllm", "sglang")), ("node", 16, ("sglang", "vllm")),
         ("graph", 1, ("vllm", "sglang")), ("graph", 16, ("sglang", "vllm"))]


def utc(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def test_times():
    """{(stack, c): [whole-run seconds]} from E6 nsys -Test runs whose client finished."""
    out = {}
    for rj in sorted((REPO / "data/test").glob("*-E6-*/run.json")):
        r = json.loads(rj.read_text())
        w = rj.parent / "win.json"
        if r.get("experiment") != "E6" or r.get("knob") not in ("node", "graph") or r.get("client_exit") != 0:
            continue
        args = r.get("sweep_args", [])
        c = int(args[args.index("--concurrency") + 1])
        if w.exists():
            wj = json.loads(w.read_text(encoding="utf-8-sig"))
            secs = (dt.datetime.fromisoformat(wj["windows_end"]) - dt.datetime.fromisoformat(wj["windows_start"]))
        else:
            secs = utc(r["server_stopped_utc"]) - utc(r["server_started_utc"])
        out.setdefault((r["stack"], c), []).append(secs.total_seconds())
    return out


def main():
    lines = [f"1 {s} M2 W1 {c} E6:{lvl}" for lvl, c, order in CELLS for s in order]
    t = test_times()
    print("# E6 run order (PROTOCOL v1.5, section 13): M2 x W1, default settings, c = 1 and 16, both stacks, traced at")
    print("# Nsight Systems' node level (kernel shares) and graph level (step timing); one trace per cell, 8 runs.")
    print("# Format: <repeat> <stack> <model> <workload> <concurrency> E6:<level>; run-order.ps1 skips lines with a")
    print("# VALID run in data/raw.")
    if t:
        per = {k: statistics.median(v) for k, v in t.items()}
        est = sum(per.get((s, c), max(per.values())) for _, c, order in CELLS for s in order)
        print("# Time: whole-run time (win.json) per stack and c from the plumbing test's -Test runs, medians:")
        print("#   " + "; ".join(f"{s} c={c}: {v / 60:.1f} min ({len(t[(s, c)])} run(s))"
                                for (s, c), v in sorted(per.items())))
        print(f"#   8 runs ~ {est / 3600:.1f} h, plus the rest step before each run (run-order.ps1; the median gap"
              " is not known for E6).")
    else:
        print("# Time: not estimated yet (no E6 -Test run with a finished client in data/test).")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
