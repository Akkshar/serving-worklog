#!/usr/bin/env bash
# Read-only check: run bench/points.py over every VALID run in data/raw (recomputes per-point metrics from
# requests.jsonl and compares them with the client's summary.json). Writes nothing under data/.
# Usage: bash points-check.sh > <tsv>   (stdout: points.py table; stderr: run list and the python used)
set -u
R=~/serving-worklog
PY=python3
python3 -c 'import numpy' 2>/dev/null || PY=$R/.venv-vllm/bin/python
mapfile -t DIRS < <(python3 - <<'PY'
import json, pathlib
for rj in sorted(pathlib.Path.home().joinpath("serving-worklog/data/raw").glob("*/run.json")):
    if json.loads(rj.read_text()).get("validity", {}).get("valid"):
        print(rj.parent)
PY
)
echo "python: $PY; VALID runs: ${#DIRS[@]}" >&2
P=$R/bench/points.py
[ -f "$P" ] || P=/mnt/c/Users/akksh/OneDrive/Desktop/GPU/bench/points.py
echo "points.py: $P" >&2
"$PY" "$P" "${DIRS[@]}"
echo "points.py exit: $?" >&2
