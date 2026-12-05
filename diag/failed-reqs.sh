#!/usr/bin/env bash
# Print the failed / inexact requests of a run, plus the server log lines around the failure time.
d=~/serving-worklog/data/raw/$1
python3 - "$d/requests.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
print("requests:", len(rows))
for i, r in enumerate(rows):
    bad = r.get("status") != 200 or r.get("error") or (r.get("completion_tokens") is not None and r.get("max_tokens") and r["completion_tokens"] != r["max_tokens"])
    if bad or r.get("error"):
        keep = {k: (v if k != "chunks" else f"{len(v)} chunks") for k, v in r.items() if k not in ("prompt",)}
        print(i, json.dumps(keep)[:900])
PY
echo "--- files"; ls "$d"
for f in "$d"/server*.log "$d"/*.log; do [ -f "$f" ] && { echo "== $f"; grep -n -i -E 'error|exception|traceback|abort|warn' "$f" | tail -n 25; }; done
