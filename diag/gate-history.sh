#!/usr/bin/env bash
echo "--- WSL processes touching the GPU (nvidia-smi, python, vllm, sglang)"
ps -eo pid,etime,cmd | grep -E 'nvidia-smi|python|vllm|sglang' | grep -v grep | cut -c1-160
echo "--- earlier runs: start time, gate mean, gate wait, preflight pstate"
cd ~/serving-worklog/data || exit 0
for r in test/*/run.json raw/*/run.json; do
  [ -f "$r" ] || continue
  python3 - "$r" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
p = r.get("preflight", {})
print(sys.argv[1].split("/")[1][:34], "gate_mean", p.get("gate_mean_c"), "wait_s", p.get("gate_wait_s"), "pstate", p.get("pstate"))
PY
done
echo "--- WSL nvidia-smi now"
nvidia-smi --query-gpu=temperature.gpu,pstate,clocks.sm,clocks.mem,clocks_event_reasons.active --format=csv
