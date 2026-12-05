#!/usr/bin/env python3
"""#7 serving worklog: list the (repeat, stack, model, workload, pattern) cells that already have a VALID run in
data/raw. Used by run-order.ps1 to resume an order file. One line per cell: "<repeat> <stack> <model> <workload>
<pattern>", where pattern is "rate" for an open-loop run (client --rate, E3) and "c" for a closed-loop one, so an E3
cell isn't taken as done because E2 has a VALID run of the same (repeat, stack, model, workload)."""
import json
import pathlib

for rj in sorted(pathlib.Path.home().joinpath("serving-worklog/data/raw").glob("*/run.json")):
    r = json.loads(rj.read_text())
    if r.get("validity", {}).get("valid"):
        pattern = "rate" if "--rate" in r.get("sweep_args", []) else "c"
        print(rj.parent.name.rsplit("-r", 1)[-1], r["stack"], r["model"], r["workload"], pattern)
