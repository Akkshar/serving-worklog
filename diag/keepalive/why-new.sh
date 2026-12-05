#!/usr/bin/env bash
# Start fake_server.py on :18000 and run why-new.py (300 sequential requests per client, twice). CPU only.
set -u
PY=~/serving-worklog/.venv-vllm/bin/python
D=/mnt/c/Users/akksh/OneDrive/Desktop/GPU/diag/keepalive
if (exec 3<>/dev/tcp/127.0.0.1/18000) 2>/dev/null; then echo "port 18000 is busy; stopping"; exit 2; fi
"$PY" -I "$D/fake_server.py" --port 18000 --keepalive 5 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
for _ in $(seq 50); do (exec 3<>/dev/tcp/127.0.0.1/18000) 2>/dev/null && break; sleep 0.2; done
for _ in 1 2; do
  "$PY" -I "$D/why-new.py" 18000 300
  "$PY" -I "$D/repro.py" --port 18000 --tests reuse --n 300
done
