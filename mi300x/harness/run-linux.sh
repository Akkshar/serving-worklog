#!/usr/bin/env bash
# #7 part 2 (MI300X), PROTOCOL v1.4: ONE run on a native-Linux ROCm VM (PROTOCOL section 7) = preflight ->
# cooldown gate -> server in Docker, image pinned by digest -> warm-up + one sweep with the laptop's bench/client.py,
# unchanged -> stop server -> run.json. validate_linux.py then decides VALID/INVALID; run_order.py calls both.
# A port of bench/run.sh:
#   - nvidia-smi becomes amd-smi, through amd_telemetry.py;
#   - the local venvs become Docker images;
#   - there's no Windows side (no run.ps1, win.json or win-gpu-mem.csv).
# Writes into <run_dir>:
#   run.json, server.log, client.log, requests.jsonl, summary.json, preflight-amd.json, post-amd.json,
#   telemetry-amd.jsonl (amd-smi at 1 Hz, as printed), telemetry.csv (the same samples in points.py's layout).
#   run.json's kv_logged holds the KV capacity lines the server printed (kv_rule.py parse), beside the pinned sizes.
# Usage: run-linux.sh <run_dir> <vllm|sglang> <M2|M3> <W1|W2|W3|W4> <client sweep args, e.g. --concurrency 1,2,4>
# Env:
#   PINS (default: pins.json beside this script); MODELS (~/models); BENCH (~/serving-worklog/bench, for client.py);
#   CLIENT_PY (~/mi300x/client-venv/bin/python); AMDSMI (amd-smi); DOCKER (docker);
#   GATE_TIMEOUT (s, default 1800); SERVER_EXTRA (extra server flags; test runs only);
#   NUMA_FILE (/proc/sys/kernel/numa_balancing; the CPU test points it at a fake one);
#   EXPERIMENT and KNOB (E5: both or neither; KNOB picks the flags in servers-mi300x.sh and is recorded in run.json);
#   NOTE (free text for run.json, as run.ps1's -Note);
#   CROSSCHECK=1 (a W1 single point: the native-client cross-check, as run.ps1's -Crosscheck; crosscheck-mi300x.sh sets
#   it, and adds native.json, native.log, after/ to the run folder)
# Exit: 0 client OK; 1 client failed; 2 bad arguments or pins; 3 preflight refused; 4 cooldown gate timed out.
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PINS="${PINS:-$H/pins.json}" AMDSMI="${AMDSMI:-amd-smi}"
MODELS="${MODELS:-$HOME/models}"; BENCH="${BENCH:-$HOME/serving-worklog/bench}"
CLIENT_PY="${CLIENT_PY:-$HOME/mi300x/client-venv/bin/python}"; DOCKER="${DOCKER:-docker}"
NUMA_FILE="${NUMA_FILE:-/proc/sys/kernel/numa_balancing}"
[ $# -ge 5 ] || { sed -n '2,23p' "$0"; exit 2; }
DIR="$1"; S="$2"; M="$3"; WL="$4"; shift 4; SWEEP=("$@")
TEL=(python3 -I "$H/amd_telemetry.py")   # standard library only: the VM's system python3
pin() { python3 -I "$H/pins.py" get "$1"; }
log() { echo "== $(date -u +%H:%M:%S) $*"; }
# shellcheck source=servers-mi300x.sh
source "$H/servers-mi300x.sh"
python3 -I "$H/pins.py" check "$M" || { log "ABORT: pins incomplete for $M (fill them at pre-registration)"; exit 2; }
case "$S" in vllm) PORT=8000 ;; sglang) PORT=30000 ;; *) echo "bad stack"; exit 2 ;; esac
{ [ -z "${KNOB:-}" ] && [ -z "${EXPERIMENT:-}" ]; } || { [ -n "${KNOB:-}" ] && [ -n "${EXPERIMENT:-}" ]; } \
  || { echo "give both EXPERIMENT and KNOB, or neither"; exit 2; }
server_cmd "$S" "$M" "$PORT" "${KNOB:-default}" || exit 2
SENSOR=$(pin gate_sensor); export GATE_SENSOR="$SENSOR"
GATE_T=$(python3 -c "print($(pin idle_c) + $(pin gate_margin_c))")
FREE_FLOOR=$(( $(pin free_vram_step0_mib) - $(pin free_margin_mib) ))
mkdir -p "$DIR"

# ---- preflight (conditions 2 and 6, and the pinned software) -----------------------------------------------------
SNAP=$("${TEL[@]}" snapshot) || { log "ABORT: amd-smi snapshot failed"; exit 3; }
echo "$SNAP" > "$DIR/preflight-amd.json"
read -r ROCM DRV FREE TOTAL NPROC < <(python3 -I -c '
import json, sys
s = json.load(sys.stdin)
f = lambda v: "None" if v is None else (str(int(v)) if isinstance(v, float) else str(v))
print(f(s["rocm_version"]), f(s["driver_version"]), f(s["free_mib"]), f(s["total_mib"]),
      "unknown" if s["processes"] is None else len(s["processes"]))' <<< "$SNAP")
CONTAINERS=$($DOCKER ps -q | tr '\n' ' ' | sed 's/ *$//')
NUMA=$(cat "$NUMA_FILE" 2>/dev/null || echo n/a)
meminfo() { awk -v k="$1" '$1 == k":" {print int($2 / 1024)}' /proc/meminfo; }
MEM_TOTAL=$(meminfo MemTotal); SWAP_TOTAL=$(meminfo SwapTotal); SWAP_USED=$(( SWAP_TOTAL - $(meminfo SwapFree) ))
log "preflight: ROCm ${ROCM}, driver ${DRV}, VRAM free ${FREE}/${TOTAL} MiB, GPU processes ${NPROC}, containers [${CONTAINERS}]; host RAM ${MEM_TOTAL} MiB, swap ${SWAP_USED}/${SWAP_TOTAL} MiB used; numa_balancing ${NUMA}"
if [ "$ROCM" != "$(pin rocm_version)" ] || [ "$DRV" != "$(pin amdgpu_driver_version)" ]; then
  log "ABORT: ROCm ${ROCM} / driver ${DRV} are not the pinned $(pin rocm_version) / $(pin amdgpu_driver_version)"; exit 3
fi
if [ "$NUMA" != n/a ] && [ "$NUMA" != "$(pin numa_balancing)" ]; then
  log "ABORT: kernel.numa_balancing is ${NUMA}, not the pinned $(pin numa_balancing) (bootstrap.sh step 3 sets it)"; exit 3
fi
if [ "$NPROC" != 0 ] || [ -n "$CONTAINERS" ] || ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt "$FREE_FLOOR" ]; then
  log "ABORT: GPU not clean (needs no GPU processes, no containers, free >= ${FREE_FLOOR} MiB)"; exit 3
fi
if ! $DOCKER image inspect "$IMAGE_REF" > /dev/null 2>&1; then
  log "ABORT: image ${IMAGE_REF} is not on the VM (bootstrap.sh pulls it; no pulls during a run)"; exit 3
fi
IMAGE_ID=$($DOCKER image inspect -f '{{.Id}}' "$IMAGE_REF")

# ---- telemetry from here on, then the cooldown gate (condition 3) on the same samples ------------------------------
"${TEL[@]}" log "$DIR" --sensor "$SENSOR" > "$DIR/telemetry.log" 2>&1 &
TELPID=$!
GATE_OUT=$("${TEL[@]}" gate "$DIR/telemetry-amd.jsonl" --sensor "$SENSOR" --threshold "$GATE_T" \
           --timeout "${GATE_TIMEOUT:-1800}" --since "$(date +%s.%N)")
GRC=$?
read -r GATE_MEAN GATE_WAIT <<< "$GATE_OUT"
if [ $GRC -ne 0 ]; then
  kill $TELPID 2>/dev/null; wait $TELPID 2>/dev/null
  log "ABORT: cooldown gate not met (mean ${GATE_MEAN} C > ${GATE_T} C after ${GATE_WAIT} s)"; exit 4
fi
log "cooldown gate met: mean of last 10 samples = ${GATE_MEAN} C (${SENSOR} <= ${GATE_T}) after ${GATE_WAIT} s"

# ---- server ------------------------------------------------------------------------------------------------------
CNAME="bench-$S-$$"
STARTED=$(date -u +%FT%T.%3NZ); ts=$(date +%s.%N)
log "server: $IMAGE_REF ${CMD[*]}"
$DOCKER run -d --name "$CNAME" "${CONTAINER_FLAGS[@]}" -v "$MODELS:/models:ro" "$IMAGE_REF" "${CMD[@]}" \
  > "$DIR/container.id" 2> "$DIR/docker-run.err"
$DOCKER logs -f "$CNAME" > "$DIR/server.log" 2>&1 &
LOGPID=$!
READY_TIMEOUT=$(pin ready_timeout_s)
ready=0
while [ "$(awk -v a="$ts" -v b="$(date +%s.%N)" 'BEGIN{print int(b-a)}')" -lt "$READY_TIMEOUT" ]; do
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && { ready=1; break; }
  [ "$($DOCKER inspect -f '{{.State.Running}}' "$CNAME" 2>/dev/null)" = true ] || break
  sleep 1
done
READY_S=$(awk -v a="$ts" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
CLIENT_RC=99; STACK_VER=unknown
if [ $ready = 1 ]; then
  log "server ready after ${READY_S} s"
  "$CLIENT_PY" -I "$BENCH/client.py" --base-url "http://127.0.0.1:$PORT" --tokenizer "$MODELS/$MODEL_DIRNAME" \
      --workload "$WL" --out-dir "$DIR" "${SWEEP[@]}" 2>&1 | tee "$DIR/client.log"
  CLIENT_RC=${PIPESTATUS[0]}
  log "client exit $CLIENT_RC"
  # Native-client cross-check (PROTOCOL v1.4, 10.11: part 1's section 4, ported), with CROSSCHECK=1 and a W1
  # single-point sweep (--concurrency C). On this one server: ours (above, after warm-up) -> the stack's native client,
  # run inside this server's container (the pinned image's own vllm or sglang) -> ours again into after/, so drift is
  # bracketed. Part 1's flags exactly: fixed 256/256 lengths, ignore EOS, 8C requests, neutral greedy sampling.
  # crosscheck-mi300x.sh then runs part 1's bench/crosscheck.py (within 5 %) on this folder.
  if [ "${CROSSCHECK:-0}" = 1 ]; then
    C=$(printf '%s\n' "${SWEEP[@]}" | awk 'p{print; exit} /^--concurrency$/{p=1}'); NP=$(( 8 * C ))
    NEUTRAL='{"top_p":1.0,"top_k":-1,"min_p":0.0,"repetition_penalty":1.0,"frequency_penalty":0.0,"presence_penalty":0.0}'
    XC="/tmp/crosscheck-$$"   # inside the container
    log "native client: $S, W1, c=$C, $NP requests, inside $CNAME"
    $DOCKER exec "$CNAME" mkdir -p "$XC"
    if [ "$S" = vllm ]; then
      $DOCKER exec "$CNAME" vllm bench serve --backend openai --base-url "http://127.0.0.1:$PORT" \
        --endpoint /v1/completions --model "/models/$MODEL_DIRNAME" --served-model-name m \
        --tokenizer "/models/$MODEL_DIRNAME" --dataset-name random --random-input-len 256 --random-output-len 256 \
        --random-range-ratio 0 --ignore-eos --num-prompts $NP --max-concurrency "$C" --request-rate inf --seed 0 \
        --temperature 0 --top-p 1 --top-k -1 --min-p 0 --repetition-penalty 1.0 \
        --save-result --result-dir "$XC" --result-filename native.json --disable-tqdm > "$DIR/native.log" 2>&1
    else
      $DOCKER exec "$CNAME" python3 -m sglang.benchmark.serving --backend sglang-oai \
        --base-url "http://127.0.0.1:$PORT" --model "/models/$MODEL_DIRNAME" --served-model-name m \
        --tokenizer "/models/$MODEL_DIRNAME" --dataset-name random-ids --random-input-len 256 --random-output-len 256 \
        --random-range-ratio 1 --num-prompts $NP --max-concurrency "$C" --request-rate inf --seed 0 \
        --extra-request-body "$NEUTRAL" --output-file "$XC/native.json" --disable-tqdm > "$DIR/native.log" 2>&1
    fi
    log "native client exit $?"
    $DOCKER exec "$CNAME" cat "$XC/native.json" > "$DIR/native.json" 2>> "$DIR/native.log" || rm -f "$DIR/native.json"
    $DOCKER exec "$CNAME" rm -rf "$XC"
    "$CLIENT_PY" -I "$BENCH/client.py" --base-url "http://127.0.0.1:$PORT" --tokenizer "$MODELS/$MODEL_DIRNAME" \
        --workload W1 --out-dir "$DIR/after" --concurrency "$C" --num-requests $NP --warmup 0 > "$DIR/after.log" 2>&1
    log "client (after) exit $?"
  fi
  STACK_VER=$($DOCKER exec "$CNAME" python3 -c "import importlib.metadata as m; print(m.version('$S'))" 2>/dev/null || echo unknown)
else
  log "server NOT ready after ${READY_S} s"; tail -5 "$DIR/server.log"; cat "$DIR/docker-run.err"
fi
$DOCKER stop -t 30 "$CNAME" > /dev/null 2>&1
CEXIT=$($DOCKER inspect -f '{{.State.ExitCode}}' "$CNAME" 2>/dev/null || echo unknown)
$DOCKER rm -f "$CNAME" > /dev/null 2>&1
kill $LOGPID 2>/dev/null; wait $LOGPID 2>/dev/null; sleep 3
ENDED=$(date -u +%FT%T.%3NZ)
kill $TELPID 2>/dev/null; wait $TELPID 2>/dev/null
"${TEL[@]}" snapshot > "$DIR/post-amd.json" 2>/dev/null || echo '{}' > "$DIR/post-amd.json"
CONTAINERS_AFTER=$($DOCKER ps -q | tr '\n' ' ' | sed 's/ *$//')
SWAP_USED_AFTER=$(( SWAP_TOTAL - $(meminfo SwapFree) ))
log "server stopped (container exit ${CEXIT}); swap ${SWAP_USED_AFTER} MiB used; containers [${CONTAINERS_AFTER}]"

# ---- run.json ----------------------------------------------------------------------------------------------------
CMD_JSON=$(printf '%s\0' "${CMD[@]}" | python3 -c 'import sys,json; print(json.dumps(sys.stdin.read().split("\0")[:-1]))')
SWEEP_JSON=$(printf '%s\0' "${SWEEP[@]}" | python3 -c 'import sys,json; print(json.dumps(sys.stdin.read().split("\0")[:-1]))')
export DIR S M WL STARTED ENDED READY_S CLIENT_RC GATE_MEAN GATE_WAIT GATE_T SENSOR FREE FREE_FLOOR STACK_VER MODELS
export MODEL_DIRNAME IMAGE_REF IMAGE_ID CEXIT ROCM DRV NUMA MEM_TOTAL SWAP_TOTAL SWAP_USED SWAP_USED_AFTER CONTAINERS
export CONTAINERS_AFTER CMD_JSON SWEEP_JSON H BENCH KV_N="$SERVER_KV_TOKENS" KV_POOL="$SERVER_KV_POOL_BYTES"
export KV_SLOTS="$SERVER_STATE_SLOTS" KV_HYBRID="$SERVER_HYBRID"
python3 -I - <<'EOF'
import hashlib, json, os, pathlib, sys
e = os.environ; d = pathlib.Path(e["DIR"]); h = pathlib.Path(e["H"])
sys.path.insert(0, str(h))
import kv_rule
num = lambda k: int(e[k]) if e.get(k) else None
server_log = d / "server.log"
kv_logged = kv_rule.parse(e["S"], server_log.read_text(errors="replace")) if server_log.exists() else None
pins_path = pathlib.Path(os.environ["PINS"])
rev = pathlib.Path(e["MODELS"]) / e["MODEL_DIRNAME"] / "REVISION"
files = sorted(p for p in h.glob("*") if p.is_file() and p.suffix in (".sh", ".py", ".json"))
files += [pathlib.Path(e["BENCH"]) / n for n in ("client.py", "points.py", "crosscheck.py")]
pre = json.loads((d / "preflight-amd.json").read_text())
post = json.loads((d / "post-amd.json").read_text())
run = {
    "run_id": d.name, "platform": "mi300x", "note": e.get("NOTE", ""), "stack": e["S"], "stack_version": e["STACK_VER"], "model": e["M"],
    "model_dir": e["MODEL_DIRNAME"], "model_revision": rev.read_text().split()[-1] if rev.exists() else None,
    "workload": e["WL"], "sweep_args": json.loads(e["SWEEP_JSON"]), "kv_tokens": num("KV_N"),
    "kv_hybrid": e["KV_HYBRID"] == "true", "kv_pool_bytes": num("KV_POOL"), "state_slots": num("KV_SLOTS"),
    "kv_logged": kv_logged,
    "image": {"ref": e["IMAGE_REF"], "id": e["IMAGE_ID"]},
    "server_cmd": json.loads(e["CMD_JSON"]), "server_extra": e.get("SERVER_EXTRA", ""),
    "experiment": e.get("EXPERIMENT") or None, "knob": e.get("KNOB") or None, "crosscheck": e.get("CROSSCHECK") == "1",
    "server_started_utc": e["STARTED"], "server_stopped_utc": e["ENDED"], "server_ready_s": float(e["READY_S"]),
    "container_exit": e["CEXIT"], "client_exit": int(e["CLIENT_RC"]),
    "preflight": {"free_mib": int(e["FREE"]), "free_floor_mib": int(e["FREE_FLOOR"]), "total_mib": pre.get("total_mib"),
                  "gpu_processes": pre.get("processes"), "containers": e["CONTAINERS"].split(),
                  "gate_mean_c": float(e["GATE_MEAN"]), "gate_wait_s": int(e["GATE_WAIT"]),
                  "gate_threshold_c": float(e["GATE_T"]), "gate_sensor": e["SENSOR"],
                  "rocm_version": e["ROCM"], "driver_version": e["DRV"], "numa_balancing": e["NUMA"],
                  "temps_c": pre.get("temps_c"),
                  "host_mem_total_mib": int(e["MEM_TOTAL"]), "swap_total_mib": int(e["SWAP_TOTAL"]),
                  "swap_used_mib": int(e["SWAP_USED"])},
    "post": {"free_mib": post.get("free_mib"), "gpu_processes": post.get("processes"),
             "containers": e["CONTAINERS_AFTER"].split(), "swap_used_mib": int(e["SWAP_USED_AFTER"])},
    "pins": json.loads(pins_path.read_text()), "pins_sha256": hashlib.sha256(pins_path.read_bytes()).hexdigest(),
    "harness_sha256": {str(f.name): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.exists()},
    "vm_uptime_h": round(float(open("/proc/uptime").read().split()[0]) / 3600, 3),
}
(d / "run.json").write_text(json.dumps(run, indent=1))
EOF
log "wrote $DIR/run.json"
[ "$CLIENT_RC" = 0 ]
