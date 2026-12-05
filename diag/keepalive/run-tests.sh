#!/usr/bin/env bash
# v1.1 keep-alive tests, CPU only (no GPU, no model load). Starts fake_server.py on 127.0.0.1:18000 with the vLLM
# venv's uvicorn, runs repro.py (v1 vs v1.1), then client.py v1.1 end to end in open loop at rates whose gaps
# straddle 5 s. Output goes to stdout and /tmp/keepalive-e2e; nothing is written under ~/serving-worklog.
# Usage: [REPEAT=n] [SKIP_E2E=1] bash run-tests.sh [repro.py args...]
set -u
R=~/serving-worklog
PY=$R/.venv-vllm/bin/python
D=/mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/keepalive
C11=/mnt/c/Users/akksh/OneDrive/Desktop/GPU/bench/client.py
PORT=18000

if (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then echo "port $PORT is busy; stopping"; exit 2; fi
"$PY" -I "$D/fake_server.py" --port $PORT --keepalive 5 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
for _ in $(seq 50); do (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && break; sleep 0.2; done
echo "fake server pid $SRV on :$PORT (uvicorn $("$PY" -I -c 'import uvicorn; print(uvicorn.__version__)'), keep-alive 5 s)"
echo "client v1 sha256:   $(sha256sum $R/bench/client.py | cut -c1-16)  ($R/bench/client.py)"
echo "client v1.1 sha256: $(sha256sum $C11 | cut -c1-16)  ($C11)"

for _ in $(seq "${REPEAT:-1}"); do "$PY" -I "$D/repro.py" --port $PORT "$@"; done
[ "${SKIP_E2E:-0}" = 1 ] && exit 0

echo "== end to end: client.py v1.1, W1, open loop at 0.2 and 0.25 req/s (mean gaps 5 s and 4 s), 15 requests each"
rm -rf /tmp/keepalive-e2e
"$PY" -I "$C11" --base-url http://127.0.0.1:$PORT --tokenizer ~/models/Qwen3-1.7B --workload W1 \
  --rate 0.2,0.25 --num-requests 15 --out-dir /tmp/keepalive-e2e > /tmp/keepalive-e2e.log 2>&1
echo "client exit: $?"
python3 - <<'PY'
import json
s = json.load(open("/tmp/keepalive-e2e/summary.json"))
print("client_version:", s.get("client_version"), "| all_ok:", s["all_ok"], "| all_exact:", s["all_exact"],
      "| warmup errors:", s["warmup"]["n_errors"])
for p in s["points"]:
    print(f"  {p['point']}: n={p['n']} errors={p['n_errors']} exact={p['n_exact_tokens']}")
rows = [json.loads(l) for l in open("/tmp/keepalive-e2e/requests.jsonl")]
for pt in ("rate=0.2", "rate=0.25"):
    t = sorted(r["send_wall"] for r in rows if r["point"] == pt)
    gaps = [b - a for a, b in zip(t, t[1:])]
    print(f"  {pt}: send gaps {min(gaps):.2f}-{max(gaps):.2f} s, {sum(4 <= g <= 6 for g in gaps)} of {len(gaps)} within 4-6 s")
PY
