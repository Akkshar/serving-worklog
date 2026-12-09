#!/usr/bin/env bash
# #7 part 2 (MI300X), PROTOCOL v1.4: E0, sanity (PROTOCOL section 6), on the VM. The Docker port of
# e0/run-e0.sh: the same prompts, the same client (e0/chat_client.py, unchanged), the same order and skip rule.
# Per (model, stack):
#   1. the expected prompt lengths: e0_template.py in a CPU-only container of the vLLM image (no GPU devices, no
#      network), on the model folder the servers load -> template.json. Part 1 computed these on the laptop in
#      analysis/e0.py with the vLLM venv's transformers; M3 isn't on the laptop;
#   2. preflight, run-linux.sh's: the pinned ROCm, driver and NUMA balancing, no GPU processes, no containers, free
#      VRAM >= the floor.
#      A failed check is repeated every SETTLE_S, up to SETTLE_TRIES times, as run-e0.sh (VRAM can lag a server's stop);
#   3. the server in Docker with the frozen command of servers-mi300x.sh (default knob), image pinned by digest;
#   4. chat_client.py sends the 20 prompts of prompts.json one at a time to /v1/chat/completions;
#   5. stop and remove the server -> run.json.
# Nothing is timed, so no cooldown gate and no telemetry (as part 1).
# Writes ~/serving-worklog/data/e0-mi300x/<UTC>-<stack>-<model>-E0/ (never edited afterwards); --test writes to
# data/test-mi300x/ instead. pull-from-vm.sh brings both back.
# Order: M2 vLLM, M2 SGLang, M3 SGLang, M3 vLLM (part 1's pattern). Stops at the first configuration that fails; run
# again, it skips the configurations that already have a complete run (analysis/e0.py's rule).
# Writes run_order.py's state file while it works ("running", then "ended"), so watchdog.sh doesn't take an order that
# ended earlier as a reason to act during E0. Refuses to start while an order is running.
# --test: the first model only (M2), both stacks, the first 2 prompts: the plumbing, before the real E0.
# --models M2: only these models (a budget cut; e0.py then reports the missing model).
# Usage: run-e0-mi300x.sh [--test] [--models M2,M3]
# Env: PINS (pins.json beside this script); MODELS (~/models); DATA_ROOT (~/serving-worklog/data);
#   E0_SRC (~/serving-worklog/e0: chat_client.py and prompts.json, the repo's, put there by sync-to-vm.sh; the client
#   imports bench/client.py's sampling from ~/serving-worklog/bench); CLIENT_PY (~/mi300x/client-venv/bin/python);
#   STATE_DIR (~/mi300x/state); AMDSMI (amd-smi); DOCKER (docker); SETTLE_TRIES (7); SETTLE_S (30);
#   NUMA_FILE (/proc/sys/kernel/numa_balancing)
# Exit: 0 every configuration complete; 1 a configuration failed (server or client); 2 bad arguments, pins or files;
#   3 preflight refused (or an order is running).
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PINS="${PINS:-$H/pins.json}" AMDSMI="${AMDSMI:-amd-smi}"
MODELS="${MODELS:-$HOME/models}"; DOCKER="${DOCKER:-docker}"; DATA_ROOT="${DATA_ROOT:-$HOME/serving-worklog/data}"
NUMA_FILE="${NUMA_FILE:-/proc/sys/kernel/numa_balancing}"
E0_SRC="${E0_SRC:-$HOME/serving-worklog/e0}"; CLIENT_PY="${CLIENT_PY:-$HOME/mi300x/client-venv/bin/python}"
STATE="${STATE_DIR:-$HOME/mi300x/state}/order.json"
SETTLE_TRIES="${SETTLE_TRIES:-7}"; SETTLE_S="${SETTLE_S:-30}"
BENCH_CLIENT="$HOME/serving-worklog/bench/client.py"   # chat_client.py imports SAMPLING from here (its own rule)
TEL=(python3 -I "$H/amd_telemetry.py")
pin() { python3 -I "$H/pins.py" get "$1"; }
log() { echo "== $(date -u +%H:%M:%S) $*"; }
# shellcheck source=servers-mi300x.sh
source "$H/servers-mi300x.sh"

TEST=0; LIST=M2,M3
while [ $# -gt 0 ]; do
  case "$1" in
    --test) TEST=1; shift ;;
    --models) LIST="${2:-}"; shift 2 || { echo "--models needs a list, e.g. M2,M3"; exit 2; } ;;
    *) sed -n '2,30p' "$0"; exit 2 ;;
  esac
done
IFS=, read -r -a MS <<< "$LIST"
[ ${#MS[@]} -gt 0 ] || { echo "--models needs a list, e.g. M2,M3"; exit 2; }
for m in "${MS[@]}"; do case "$m" in M2|M3) ;; *) echo "unknown model '$m' (M2, M3)"; exit 2 ;; esac; done
if [ $TEST = 1 ]; then MS=("${MS[0]}"); LIMIT=2; ROOT="$DATA_ROOT/test-mi300x"
else LIMIT=0; ROOT="$DATA_ROOT/e0-mi300x"; fi
CONFIGS=(); i=0
for m in "${MS[@]}"; do
  if [ $((i % 2)) = 0 ]; then CONFIGS+=("$m vllm" "$m sglang"); else CONFIGS+=("$m sglang" "$m vllm"); fi
  i=$((i + 1))
done

python3 -I "$H/pins.py" check "${MS[@]}" || { log "ABORT: pins incomplete for ${MS[*]} (fill them at pre-registration)"; exit 2; }
for f in "$E0_SRC/chat_client.py" "$E0_SRC/prompts.json" "$BENCH_CLIENT" "$H/e0_template.py"; do
  [ -f "$f" ] || { log "ABORT: $f is missing (sync-to-vm.sh copies it)"; exit 2; }
done
TPL_IMAGE=$(pin images.vllm)
[[ "$TPL_IMAGE" == *@sha256:* ]] || { log "ABORT: the vLLM image is not pinned by digest ($TPL_IMAGE)"; exit 2; }
FREE_FLOOR=$(( $(pin free_vram_step0_mib) - $(pin free_margin_mib) ))

# ---- run_order.py's state file: refuse while an order runs; say "running" now and "ended" on the way out ------------
python3 -I - "$STATE" <<'EOF' || exit 3
import json, os, sys
try:
    s = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit(0)
if s.get("status") == "running":
    try:
        os.kill(int(s["pid"]), 0)
    except (OSError, KeyError, TypeError, ValueError):
        sys.exit(0)  # a stale "running" left by a killed session
    print(f"== ABORT: {s.get('order')} is running (pid {s['pid']}; {sys.argv[1]})")
    sys.exit(1)
EOF
set_state() {  # <running|ended> [exit code]
  mkdir -p "$(dirname "$STATE")"
  python3 -I - "$STATE" "$1" "$$" "${2:-}" "$LIST" "$TEST" <<'EOF'
import datetime as dt, json, sys
p, status, pid, rc, models, test = sys.argv[1:]
s = {"status": status, "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "pid": int(pid),
     "order": f"E0 (run-e0-mi300x.sh, models {models}{', --test' if test == '1' else ''})"}
if status == "ended":
    s.update(exit=int(rc), why="E0 done" if rc == "0" else f"E0 stopped (exit {rc})")
open(p, "w").write(json.dumps(s))
EOF
}
set_state running
trap 'set_state ended $?' EXIT

# done_already <model> <stack>: ROOT already holds a complete run of it (analysis/e0.py's rule), so a resumed E0
# doesn't run it again
done_already() {
  python3 -I - "$ROOT" "$1" "$2" <<'EOF'
import json, pathlib, sys
root, m, s = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
for rj in root.glob(f"*-{s}-{m}-E0/run.json"):
    r = json.loads(rj.read_text())
    if (r.get("experiment") == "E0" and not r.get("test") and r.get("client_exit") == 0 and r.get("responses") == 20
            and r.get("prompt_limit") == 0):
        sys.exit(0)
sys.exit(1)
EOF
}

one() {
  local M="$1" S="$2" PORT DIR CNAME TPL ts ready READY_S CLIENT_RC=99 STARTED ENDED SNAP ROCM DRV NUMA FREE TOTAL NPROC
  local CONTAINERS TRY=1 STACK_VER=unknown CEXIT
  case "$S" in vllm) PORT=8000 ;; sglang) PORT=30000 ;; *) return 2 ;; esac
  server_cmd "$S" "$M" "$PORT" default || return 2
  if [ $TEST = 0 ] && done_already "$M" "$S"; then log "$M $S: a complete run is already in $ROOT; skipping"; return 0; fi
  for img in "$IMAGE_REF" "$TPL_IMAGE"; do
    $DOCKER image inspect "$img" > /dev/null 2>&1 \
      || { log "ABORT: image $img is not on the VM (bootstrap.sh pulls it; no pulls during E0)"; return 3; }
  done

  # 1. expected prompt lengths: a CPU-only container (no --device, no network), gone before the preflight looks
  TPL=$(mktemp)
  $DOCKER run --rm --network none -e HF_HUB_OFFLINE=1 -v "$MODELS:/models:ro" -v "$H:/harness:ro" -v "$E0_SRC:/e0:ro" \
      --entrypoint python3 "$TPL_IMAGE" -I /harness/e0_template.py "/models/$MODEL_DIRNAME" /e0/prompts.json \
      > "$TPL" 2> "$TPL.err" \
    || { log "ABORT: e0_template.py failed in the vLLM image:"; tail -5 "$TPL.err"; rm -f "$TPL" "$TPL.err"; return 2; }
  log "$M: template lengths from $(python3 -I -c 'import json, sys; d = json.load(open(sys.argv[1]))
print("transformers " + d["transformers"] + ", " + d["template_source"] + ", " + str(len(d["tokens"])) + " prompts")' \
    "$TPL" 2>/dev/null || echo '?')"

  # 2. preflight, repeated while the GPU settles
  while :; do
    SNAP=$("${TEL[@]}" snapshot) || { log "ABORT: amd-smi snapshot failed"; rm -f "$TPL" "$TPL.err"; return 3; }
    read -r ROCM DRV FREE TOTAL NPROC < <(python3 -I -c '
import json, sys
s = json.load(sys.stdin)
f = lambda v: "None" if v is None else (str(int(v)) if isinstance(v, float) else str(v))
print(f(s["rocm_version"]), f(s["driver_version"]), f(s["free_mib"]), f(s["total_mib"]),
      "unknown" if s["processes"] is None else len(s["processes"]))' <<< "$SNAP")
    CONTAINERS=$($DOCKER ps -q | tr '\n' ' ' | sed 's/ *$//')
    NUMA=$(cat "$NUMA_FILE" 2>/dev/null || echo n/a)
    log "preflight ($TRY): ROCm ${ROCM}, driver ${DRV}, VRAM free ${FREE}/${TOTAL} MiB, GPU processes ${NPROC}, containers [${CONTAINERS}], numa_balancing ${NUMA}"
    if [ "$ROCM" != "$(pin rocm_version)" ] || [ "$DRV" != "$(pin amdgpu_driver_version)" ]; then
      log "ABORT: ROCm ${ROCM} / driver ${DRV} are not the pinned $(pin rocm_version) / $(pin amdgpu_driver_version)"
      rm -f "$TPL" "$TPL.err"; return 3
    fi
    if [ "$NUMA" != n/a ] && [ "$NUMA" != "$(pin numa_balancing)" ]; then
      log "ABORT: kernel.numa_balancing is ${NUMA}, not the pinned $(pin numa_balancing) (bootstrap.sh step 3 sets it)"
      rm -f "$TPL" "$TPL.err"; return 3
    fi
    [ "$NPROC" = 0 ] && [ -z "$CONTAINERS" ] && [[ "$FREE" =~ ^[0-9]+$ ]] && [ "$FREE" -ge "$FREE_FLOOR" ] && break
    if [ "$TRY" -ge "$SETTLE_TRIES" ]; then
      log "ABORT: GPU not clean after $TRY checks (needs no GPU processes, no containers, free >= ${FREE_FLOOR} MiB)"
      rm -f "$TPL" "$TPL.err"; return 3
    fi
    TRY=$((TRY + 1)); sleep "$SETTLE_S"
  done
  DIR="$ROOT/$(date -u +%Y%m%dT%H%M%SZ)-$S-$M-E0"; mkdir -p "$DIR"   # only once the preflight passed
  echo "$SNAP" > "$DIR/preflight-amd.json"; mv "$TPL" "$DIR/template.json"
  if [ -s "$TPL.err" ]; then mv "$TPL.err" "$DIR/template.err"; log "$M: e0_template.py warned (template.err)"; else rm -f "$TPL.err"; fi
  log "$M $S -> $DIR"

  # 3. server
  CNAME="e0-$S-$$"
  STARTED=$(date -u +%FT%T.%3NZ); ts=$(date +%s.%N)
  log "server: $IMAGE_REF ${CMD[*]}"
  $DOCKER run -d --name "$CNAME" "${CONTAINER_FLAGS[@]}" -v "$MODELS:/models:ro" "$IMAGE_REF" "${CMD[@]}" \
    > "$DIR/container.id" 2> "$DIR/docker-run.err"
  $DOCKER logs -f "$CNAME" > "$DIR/server.log" 2>&1 &
  local LOGPID=$! READY_TIMEOUT
  READY_TIMEOUT=$(pin ready_timeout_s)
  ready=0
  while [ "$(awk -v a="$ts" -v b="$(date +%s.%N)" 'BEGIN{print int(b-a)}')" -lt "$READY_TIMEOUT" ]; do
    curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && { ready=1; break; }
    [ "$($DOCKER inspect -f '{{.State.Running}}' "$CNAME" 2>/dev/null)" = true ] || break
    sleep 1
  done
  READY_S=$(awk -v a="$ts" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')

  # 4. the prompts
  if [ $ready = 1 ]; then
    log "server ready after ${READY_S} s"
    "$CLIENT_PY" -I "$E0_SRC/chat_client.py" --base-url "http://127.0.0.1:$PORT" --prompts "$E0_SRC/prompts.json" \
        --out-dir "$DIR" --limit "$LIMIT" 2>&1 | tee "$DIR/client.log"
    CLIENT_RC=${PIPESTATUS[0]}
    log "client exit $CLIENT_RC"
    STACK_VER=$($DOCKER exec "$CNAME" python3 -c "import importlib.metadata as m; print(m.version('$S'))" 2>/dev/null || echo unknown)
  else
    log "server NOT ready after ${READY_S} s"; tail -5 "$DIR/server.log"; cat "$DIR/docker-run.err"
  fi

  # 5. stop, then run.json
  $DOCKER stop -t 30 "$CNAME" > /dev/null 2>&1
  CEXIT=$($DOCKER inspect -f '{{.State.ExitCode}}' "$CNAME" 2>/dev/null || echo unknown)
  $DOCKER rm -f "$CNAME" > /dev/null 2>&1
  kill $LOGPID 2>/dev/null; wait $LOGPID 2>/dev/null; sleep 3
  ENDED=$(date -u +%FT%T.%3NZ)
  "${TEL[@]}" snapshot > "$DIR/post-amd.json" 2>/dev/null || echo '{}' > "$DIR/post-amd.json"
  local CONTAINERS_AFTER CMD_JSON
  CONTAINERS_AFTER=$($DOCKER ps -q | tr '\n' ' ' | sed 's/ *$//')
  log "server stopped (container exit ${CEXIT}); containers [${CONTAINERS_AFTER}]"
  CMD_JSON=$(printf '%s\0' "${CMD[@]}" | python3 -c 'import sys,json; print(json.dumps(sys.stdin.read().split("\0")[:-1]))')
  DIR="$DIR" S="$S" M="$M" STACK_VER="$STACK_VER" CMD_JSON="$CMD_JSON" STARTED="$STARTED" ENDED="$ENDED" \
  READY_S="$READY_S" CLIENT_RC="$CLIENT_RC" LIMIT="$LIMIT" TEST="$TEST" FREE="$FREE" FREE_FLOOR="$FREE_FLOOR" \
  ROCM="$ROCM" DRV="$DRV" NUMA="$NUMA" CONTAINERS="$CONTAINERS" CONTAINERS_AFTER="$CONTAINERS_AFTER" TRY="$TRY" CEXIT="$CEXIT" \
  MODELS="$MODELS" MODEL_DIRNAME="$MODEL_DIRNAME" IMAGE_REF="$IMAGE_REF" TPL_IMAGE="$TPL_IMAGE" H="$H" \
  IMAGE_ID="$($DOCKER image inspect -f '{{.Id}}' "$IMAGE_REF" 2>/dev/null)" \
  TPL_IMAGE_ID="$($DOCKER image inspect -f '{{.Id}}' "$TPL_IMAGE" 2>/dev/null)" \
  E0_SRC="$E0_SRC" BENCH_CLIENT="$BENCH_CLIENT" KV_N="$SERVER_KV_TOKENS" KV_POOL="$SERVER_KV_POOL_BYTES" \
  KV_SLOTS="$SERVER_STATE_SLOTS" KV_HYBRID="$SERVER_HYBRID" python3 -I - <<'EOF'
import hashlib, json, os, pathlib, sys
e = os.environ; d = pathlib.Path(e["DIR"]); h = pathlib.Path(e["H"])
sys.path.insert(0, str(h))
import kv_rule
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
num = lambda k: int(e[k]) if e.get(k) else None
n = sum(1 for _ in open(d / "responses.jsonl")) if (d / "responses.jsonl").exists() else 0
server_log = d / "server.log"
model = pathlib.Path(e["MODELS"]) / e["MODEL_DIRNAME"]
rev = model / "REVISION"
pins_path = pathlib.Path(e["PINS"])
pre = json.loads((d / "preflight-amd.json").read_text())
post = json.loads((d / "post-amd.json").read_text())
files = sorted(p for p in h.glob("*") if p.is_file() and p.suffix in (".sh", ".py", ".json"))
run = {
    "run_id": d.name, "platform": "mi300x", "experiment": "E0", "test": e["TEST"] == "1", "stack": e["S"],
    "stack_version": e["STACK_VER"], "model": e["M"], "model_dir": e["MODEL_DIRNAME"], "model_path": str(model),
    "model_revision": rev.read_text().split()[-1] if rev.exists() else None,
    "kv_tokens": num("KV_N"), "kv_hybrid": e["KV_HYBRID"] == "true", "kv_pool_bytes": num("KV_POOL"),
    "state_slots": num("KV_SLOTS"),
    "kv_logged": kv_rule.parse(e["S"], server_log.read_text(errors="replace")) if server_log.exists() else None,
    "image": {"ref": e["IMAGE_REF"], "id": e["IMAGE_ID"]},
    "template": {"file": "template.json", "image": {"ref": e["TPL_IMAGE"], "id": e["TPL_IMAGE_ID"]},
                 "script": "e0_template.py", "stderr": "template.err" if (d / "template.err").exists() else None},
    "server_cmd": json.loads(e["CMD_JSON"]), "server_started_utc": e["STARTED"], "server_stopped_utc": e["ENDED"],
    "server_ready_s": float(e["READY_S"]), "container_exit": e["CEXIT"], "client_exit": int(e["CLIENT_RC"]),
    "prompt_limit": int(e["LIMIT"]), "responses": n,
    "preflight": {"free_mib": int(e["FREE"]), "free_floor_mib": int(e["FREE_FLOOR"]), "total_mib": pre.get("total_mib"),
                  "gpu_processes": pre.get("processes"), "containers": e["CONTAINERS"].split(),
                  "rocm_version": e["ROCM"], "driver_version": e["DRV"], "numa_balancing": e["NUMA"],
                  "temps_c": pre.get("temps_c"), "checks": int(e["TRY"])},
    "post": {"free_mib": post.get("free_mib"), "gpu_processes": post.get("processes"),
             "containers": e["CONTAINERS_AFTER"].split()},
    "pins": json.loads(pins_path.read_text()), "pins_sha256": sha(pins_path),
    "e0_sha256": {p.name: sha(p) for p in (pathlib.Path(e["E0_SRC"]) / "chat_client.py",
                                           pathlib.Path(e["E0_SRC"]) / "prompts.json")},
    "bench_client_py_sha256": sha(pathlib.Path(e["BENCH_CLIENT"])),
    "harness_sha256": {f.name: sha(f) for f in files},
    "vm_uptime_h": round(float(open("/proc/uptime").read().split()[0]) / 3600, 3),
}
(d / "run.json").write_text(json.dumps(run, indent=1))
EOF
  log "wrote $DIR/run.json"
  [ "$CLIENT_RC" = 0 ]
}

log "E0 on MI300X$([ $TEST = 1 ] && echo ' (--test)'): ${CONFIGS[*]// /:} -> $ROOT"
for c in "${CONFIGS[@]}"; do
  read -r M S <<< "$c"
  one "$M" "$S"; rc=$?
  [ $rc = 0 ] || { log "STOP: $M $S did not complete (exit $rc)"; exit $rc; }
done
log "E0 done: ${#CONFIGS[@]} configurations"
