#!/usr/bin/env python3
"""#7 serving worklog: list the (repeat, stack, model, workload) cells that already have a VALID run in data/raw.
Used by run-order.ps1 to resume an order file. One line per cell: "<repeat> <stack> <model> <workload>"."""
import json
import pathlib

for rj in sorted(pathlib.Path.home().joinpath("serving-worklog/data/raw").glob("*/run.json")):
    r = json.loads(rj.read_text())
    if r.get("validity", {}).get("valid"):
        print(rj.parent.name.rsplit("-r", 1)[-1], r["stack"], r["model"], r["workload"])
