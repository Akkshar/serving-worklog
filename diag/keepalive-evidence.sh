#!/usr/bin/env bash
# Read-only: evidence for the client keep-alive race (v1.1 fix). Prints the installed aiohttp/uvicorn versions, each
# stack's uvicorn keep-alive setting, and, for the two INVALID vLLM M1 W2 runs, how long before the failed request
# each earlier request finished (a pooled connection idle for ~5 s is the suspect). Writes nothing.
set -u
R=~/serving-worklog
for v in vllm sglang; do
  echo "== .venv-$v"
  "$R/.venv-$v/bin/python" -I -c 'import importlib.metadata as m
for p in ("aiohttp", "uvicorn", "fastapi"):
    try: print(f"  {p} {m.version(p)}")
    except Exception as e: print(f"  {p} missing")'
  SP=$("$R/.venv-$v/bin/python" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  grep -rn -E 'timeout_keep_alive|TIMEOUT_KEEP_ALIVE' "$SP/$v" --include=*.py 2>/dev/null | grep -v -E '/tests?/' | head -n 8 | sed 's|^|  |'
done
echo "== aiohttp connector defaults (.venv-vllm)"
"$R/.venv-vllm/bin/python" -I -c 'import inspect, aiohttp
s = inspect.signature(aiohttp.TCPConnector.__init__)
print("  keepalive_timeout default:", s.parameters["keepalive_timeout"].default, "| force_close default:", s.parameters["force_close"].default)'

python3 - <<'PY'
import json, glob, os
base = os.path.expanduser("~/serving-worklog/data/raw")
for d in sorted(glob.glob(base + "/*-vllm-M1-W2-*")):
    rows = [json.loads(l) for l in open(d + "/requests.jsonl")]
    bad = [r for r in rows if r.get("error")]
    if not bad:
        continue
    print("==", os.path.basename(d), "| requests", len(rows))
    for b in bad:
        t = b["send_wall"]
        print(f"  failed: phase={b['phase']} point={b['point']} index={b['index']} e2e={b['e2e']*1e3:.2f} ms error={b['error'][:60]}")
        ends = sorted((r["send_wall"] + r["e2e"], r["phase"], r["point"], r["index"]) for r in rows
                      if r is not b and r["send_wall"] + r["e2e"] <= t)
        print("  requests that finished before it, idle = failed send - their finish (last 12):")
        for e, ph, pt, ix in ends[-12:]:
            print(f"    idle {t - e:7.3f} s   {ph} {pt} #{ix}")
        near = [t - e for e, *_ in ends if 4.0 <= t - e <= 6.0]
        print(f"  finishes 4-6 s before it: {len(near)} -> {[round(x, 3) for x in near]}")
PY
