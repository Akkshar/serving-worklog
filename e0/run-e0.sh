#!/usr/bin/env bash
# #7 serving worklog, E0 (PROTOCOL section 6): sanity on M1 and M2, both stacks. Per (model, stack):
#   preflight (GPU clean, the same check and floor as bench/run.sh) -> start the server with the frozen command from
#   bench/servers.sh, unchanged -> e0/chat_client.py sends the 20 prompts of e0/prompts.json one at a time to
#   /v1/chat/completions -> stop the server -> run.json.
# Nothing is timed, so there is no cooldown gate and no telemetry. bench/ is read, never written. Raw output goes to
# data/e0/<run_id>/ (never edited afterwards); the --test run goes to data/test/ (git-ignored) instead.
# Order: M1 vLLM, M1 SGLang, M2 SGLang, M2 vLLM. Stops at the first configuration that fails.
# --test: M1 only, both stacks, the first 2 prompts: checks the plumbing (chat endpoint, logprobs, usage) before the
# prompts and analysis/e0.py are committed.
# Usage (from PowerShell):
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/e0/run-e0.sh [--test]
set -uo pipefail
R="$HOME/serving-worklog"; W=/mnt/c/Users/akksh/OneDrive/Desktop/GPU; E="$R/e0"
NVSMI=/usr/lib/wsl/lib/nvidia-smi
FREE_FLOOR=7914     # PROTOCOL section 7 condition 6, as in bench/run.sh
log() { echo "== $(date -u +%H:%M:%S) $*"; }

TEST=0; [ "${1:-}" = --test ] && TEST=1
if [ $TEST = 1 ]; then
  CONFIGS=("M1 vllm" "M1 sglang"); LIMIT=2; ROOT="$R/data/test"
else
  CONFIGS=("M1 vllm" "M1 sglang" "M2 sglang" "M2 vllm"); LIMIT=0; ROOT="$R/data/e0"
fi

# the frozen server configuration must be the committed one
cmp -s "$W/bench/servers.sh" "$R/bench/servers.sh" || { log "bench/servers.sh differs between workspace and repo; stopping"; exit 2; }
git -C "$R" diff --quiet HEAD -- bench/servers.sh || { log "bench/servers.sh differs from HEAD; stopping"; exit 2; }
mkdir -p "$E" "$ROOT"
cp -p "$W/e0/prompts.json" "$W/e0/chat_client.py" "$W/e0/run-e0.sh" "$E/"
source "$R/bench/servers.sh"

launch() { local V="$R/.venv-$1"; export CUDA_HOME="$R/toolchain/cuda-$1"; shift
           export PATH="$V/bin:$CUDA_HOME/bin:$PATH" MAX_JOBS=4; exec setsid "$@"; }

one() {
  local M="$1" S="$2" PORT DIR MODEL SPID ts ready READY_S CLIENT_RC=99 STARTED ENDED FREE DISP PST APPS FREE_AFTER
  case "$S" in vllm) PORT=8000 ;; sglang) PORT=30000 ;; *) return 2 ;; esac
  server_cmd "$S" "$M" "$PORT" || return 2
  MODEL="$HOME/models/${MODEL_DIR[$M]}"
  DIR="$ROOT/$(date -u +%Y%m%dT%H%M%SZ)-$S-$M-E0"; mkdir -p "$DIR"
  log "$M $S -> $DIR"

  APPS=$("$NVSMI" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')
  read -r FREE DISP PST < <("$NVSMI" --query-gpu=memory.free,display_active,pstate --format=csv,noheader,nounits | tr -d ',')
  log "preflight: free ${FREE} MiB, display_active ${DISP}, pstate ${PST}, compute apps [${APPS}]"
  if [ -n "$APPS" ] || [ "$DISP" != Disabled ] || [ "$FREE" -lt $FREE_FLOOR ]; then
    log "ABORT: GPU not clean (needs no compute apps, display Disabled, free >= $FREE_FLOOR)"; return 3
  fi

  STARTED=$(date -u +%FT%T.%3NZ); ts=$(date +%s.%N)
  log "server: ${CMD[*]}"
  launch "$S" "${CMD[@]}" > "$DIR/server.log" 2>&1 &
  SPID=$!
  ready=0
  while [ "$(awk -v a="$ts" -v b="$(date +%s.%N)" 'BEGIN{print int(b-a)}')" -lt 1800 ]; do
    curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && { ready=1; break; }
    kill -0 $SPID 2>/dev/null || break
    sleep 1
  done
  READY_S=$(awk -v a="$ts" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
  if [ $ready = 1 ]; then
    log "server ready after ${READY_S} s"
    "$R/.venv-vllm/bin/python" -I "$E/chat_client.py" --base-url "http://127.0.0.1:$PORT" --prompts "$E/prompts.json" \
        --out-dir "$DIR" --limit $LIMIT 2>&1 | tee "$DIR/client.log"
    CLIENT_RC=${PIPESTATUS[0]}
    log "client exit $CLIENT_RC"
  else
    log "server NOT ready after ${READY_S} s"; tail -5 "$DIR/server.log"
  fi
  kill -TERM -- "-$SPID" 2>/dev/null
  for _ in $(seq 30); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$SPID" 2>/dev/null; wait $SPID 2>/dev/null; sleep 3
  ENDED=$(date -u +%FT%T.%3NZ)
  read -r FREE_AFTER < <("$NVSMI" --query-gpu=memory.free --format=csv,noheader,nounits)
  log "server stopped; free ${FREE_AFTER} MiB"

  STACK_VER=$("$R/.venv-$S/bin/python" -I -c "import importlib.metadata as m; print(m.version('$S'))")
  CMD_JSON=$(printf '%s\0' "${CMD[@]}" | python3 -c 'import sys,json; print(json.dumps(sys.stdin.read().split("\0")[:-1]))')
  DIR="$DIR" S="$S" M="$M" MODEL="$MODEL" STACK_VER="$STACK_VER" CMD_JSON="$CMD_JSON" STARTED="$STARTED" ENDED="$ENDED" \
  READY_S="$READY_S" CLIENT_RC="$CLIENT_RC" LIMIT="$LIMIT" TEST="$TEST" FREE="$FREE" DISP="$DISP" PST="$PST" APPS="$APPS" \
  FREE_AFTER="$FREE_AFTER" KV_N="${KV_TOKENS[$M]}" python3 - <<'EOF'
import hashlib, json, os, pathlib
e = os.environ; d = pathlib.Path(e["DIR"]); r = pathlib.Path.home() / "serving-worklog"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
n = sum(1 for _ in open(d / "responses.jsonl")) if (d / "responses.jsonl").exists() else 0
run = {
    "run_id": d.name, "experiment": "E0", "test": e["TEST"] == "1", "stack": e["S"], "stack_version": e["STACK_VER"],
    "model": e["M"], "model_path": e["MODEL"],
    "model_revision": (pathlib.Path(e["MODEL"]) / "REVISION").read_text().split()[-1], "kv_tokens": int(e["KV_N"]),
    "server_cmd": json.loads(e["CMD_JSON"]), "server_started_utc": e["STARTED"], "server_stopped_utc": e["ENDED"],
    "server_ready_s": float(e["READY_S"]), "client_exit": int(e["CLIENT_RC"]), "prompt_limit": int(e["LIMIT"]),
    "responses": n,
    "preflight": {"free_mib": int(e["FREE"]), "display_active": e["DISP"], "pstate": e["PST"], "compute_apps": e["APPS"]},
    "post": {"free_mib": int(e["FREE_AFTER"])},
    "e0_sha256": {p.name: sha(p) for p in sorted((r / "e0").glob("*")) if p.is_file()},
    "servers_sh_sha256": sha(r / "bench/servers.sh"), "bench_client_py_sha256": sha(r / "bench/client.py"),
}
(d / "run.json").write_text(json.dumps(run, indent=1))
EOF
  log "wrote $DIR/run.json"
  [ "$CLIENT_RC" = 0 ]
}

for c in "${CONFIGS[@]}"; do
  read -r M S <<< "$c"
  one "$M" "$S" || { log "STOP: $M $S did not complete"; exit 1; }
done
log "E0 done: ${#CONFIGS[@]} configurations"
