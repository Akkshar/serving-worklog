#!/usr/bin/env bash
# #7 serving worklog: ONE run (PROTOCOL section 7) = preflight -> cooldown gate -> start server -> warm-up + one
# sweep (client.py) -> stop server. Called by run.ps1 on Windows, which owns the campaign/AC checks and the Windows
# GPU-memory logger, then runs validate.py. Writes into <run_dir>:
#   run.json (config, preflight, timings), server.log, requests.jsonl, summary.json, telemetry.csv (nvidia-smi 1 Hz)
# Usage: bench/run.sh <run_dir> <vllm|sglang> <M1|M2|M4> <W1|W2|W3|W4> <client sweep args, e.g. --concurrency 1,2,4>
# Env: EXPERIMENT and KNOB (E4/E5, PROTOCOL v1.3: both or neither; KNOB picks the server flags in servers.sh and is
# recorded in run.json), SERVER_EXTRA (free-form extra server flags, manual and test runs only), GATE_TIMEOUT (s,
# default 1800).
# E6 (PROTOCOL v1.5, section 13): EXPERIMENT=E6 with KNOB node, graph or torch traces the run. The server runs the
# `default` settings and KNOB is the tracing level (E6_PROFILE). node and graph run the server under Nsight Systems
# (--cuda-graph-trace=<level>); torch uses each server's torch profiler (the fallback). bench/e6_trigger.py starts the
# capture once 25 % of the point's requests have completed, and each stack stops it after 1,024 forward steps. After
# the server stops, the report is exported and bench/e6_extract.py writes gpu.csv.gz, nvtx.csv.gz and trace.json into
# the run folder; the report itself stays outside git, in ~/serving-worklog-traces/<run_id>/. run.json gains
# "profile". Without EXPERIMENT=E6, E6_PROFILE is empty and nothing below changes.
# E7 (PROTOCOL v1.6, section 13): EXPERIMENT=E7 runs model M4 (Qwen3-8B-AWQ), and M4 runs only in E7. KNOB is E7's
# [fit-]<config>[-n<N>] (servers.sh, e7_cmd); a run is one closed-loop point, with no SERVER_EXTRA.
set -uo pipefail
R="$HOME/serving-worklog"; B="$R/bench"
DIR="$1"; S="$2"; M="$3"; WL="$4"; shift 4; SWEEP=("$@")
source "$B/servers.sh"
mkdir -p "$DIR"
NVSMI=/usr/lib/wsl/lib/nvidia-smi
T_START=50          # PROTOCOL section 7: idle 45.0 C + 5, mean of the last 10 one-second samples
FREE_FLOOR=7914     # PROTOCOL section 7 condition 6
DRIVER=621.47       # PROTOCOL v1.3: the driver from E4 on (E0-E3 ran on 592.00); any other driver refuses to start
case "$S" in vllm) PORT=8000 ;; sglang) PORT=30000 ;; *) echo "bad stack"; exit 2 ;; esac
{ [ -z "${KNOB:-}" ] && [ -z "${EXPERIMENT:-}" ]; } || { [ -n "${KNOB:-}" ] && [ -n "${EXPERIMENT:-}" ]; } \
  || { echo "give both EXPERIMENT and KNOB, or neither"; exit 2; }
E6_PROFILE=""; TRACE_DIR=""; SERVER_KNOB="${KNOB:-default}"
NSYS="$HOME/nsys-2026.6.1.251/opt/nvidia/nsight-systems-cli/2026.6.1/bin/nsys"  # v1.5: extracted from NVIDIA's .deb
E6_STEPS=1024       # v1.5: forward steps per capture
NSYS_STOP_S=600     # v1.5: how long to wait for nsys to write the report once the point is over
if [ "${EXPERIMENT:-}" = E6 ]; then
  case " $E6_LEVELS " in *" $KNOB "*) ;; *) echo "an E6 knob is the tracing level: one of $E6_LEVELS"; exit 2 ;; esac
  [ -z "${SERVER_EXTRA:-}" ] || { echo "E6 runs take no SERVER_EXTRA"; exit 2; }
  [ "$(printf '%s\n' "${SWEEP[@]}" | grep -c '^--concurrency$')" = 1 ] && [ "$(printf '%s\n' "${SWEEP[@]}" | grep -c '^--rate$')" = 0 ] \
    || { echo "an E6 run is one closed-loop point"; exit 2; }
  E6_C=$(printf '%s\n' "${SWEEP[@]}" | awk 'p{print; exit} /^--concurrency$/{p=1}')
  [[ "$E6_C" =~ ^[0-9]+$ ]] || { echo "an E6 run is one concurrency, not '$E6_C'"; exit 2; }
  E6_N=$(printf '%s\n' "${SWEEP[@]}" | awk 'p{print; exit} /^--num-requests$/{p=1}')
  [ -n "$E6_N" ] && [ "$E6_N" != 0 ] || E6_N=$(( 8 * E6_C < 32 ? 32 : (8 * E6_C > 256 ? 256 : 8 * E6_C) ))  # client.py's clamp
  E6_AFTER=$(( E6_N / 4 ))  # v1.5: the capture starts once 25 % of the point's requests have completed
  E6_PROFILE=$KNOB; SERVER_KNOB=default
  TRACE_DIR="$HOME/serving-worklog-traces/$(basename "$DIR")"
  [ ! -e "$TRACE_DIR" ] || { echo "$TRACE_DIR exists already"; exit 2; }
  if [ "$E6_PROFILE" != torch ]; then
    NSYS_VERSION=$("$NSYS" --version 2>&1) || { echo "nsys doesn't run: $NSYS_VERSION"; exit 2; }
  fi
  mkdir -p "$TRACE_DIR"
  if [ "$S" = sglang ]; then  # SGLang refuses /start_profile without an admin key: a random one per run, not recorded
    SGLANG_ADMIN_API_KEY=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n'); export SGLANG_ADMIN_API_KEY
  fi
fi
if [ "${EXPERIMENT:-}" = E7 ] || [ "$M" = M4 ]; then
  { [ "${EXPERIMENT:-}" = E7 ] && [ "$M" = M4 ]; } || { echo "model M4 is E7's alone, and E7 runs use M4 (v1.6)"; exit 2; }
  [ -z "${SERVER_EXTRA:-}" ] || { echo "E7 runs take no SERVER_EXTRA"; exit 2; }
  [ "$(printf '%s\n' "${SWEEP[@]}" | grep -c '^--concurrency$')" = 1 ] && [ "$(printf '%s\n' "${SWEEP[@]}" | grep -c '^--rate$')" = 0 ] \
    && [[ "$(printf '%s\n' "${SWEEP[@]}" | awk 'p{print; exit} /^--concurrency$/{p=1}')" =~ ^[0-9]+$ ]] \
    || { echo "an E7 run is one closed-loop point (one --concurrency value)"; exit 2; }
fi
export E6_PROFILE TRACE_DIR
server_cmd "$S" "$M" "$PORT" "$SERVER_KNOB" || exit 2
LAUNCH=("${CMD[@]}")
if [ "$E6_PROFILE" = node ] || [ "$E6_PROFILE" = graph ]; then
  # env --default-signal=INT: bash starts a background command with SIGINT ignored (no job control here), and an
  # ignored signal stays ignored across exec; nsys has to see the SIGINT that ends its session (below)
  LAUNCH=(env --default-signal=INT "$NSYS" profile --trace=cuda,nvtx "--cuda-graph-trace=$E6_PROFILE" --sample=none
          --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --trace-fork-before-exec=true
          --output "$TRACE_DIR/trace" "${CMD[@]}")
fi
MODEL="$HOME/models/${MODEL_DIR[$M]}"
log() { echo "== $(date -u +%H:%M:%S) $*"; }

# ---- preflight (condition 2 and 6) -------------------------------------------------------------------------------
APPS=$("$NVSMI" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')
read -r FREE DISP PST < <("$NVSMI" --query-gpu=memory.free,display_active,pstate --format=csv,noheader,nounits | tr -d ',')
DRV=$("$NVSMI" --query-gpu=driver_version --format=csv,noheader | tr -d ' ')
# host memory (v1.3): WSL's RAM and swap, as .wslconfig sets them; swap in use at start and end of the run
meminfo() { awk -v k="$1" '$1 == k":" {print int($2 / 1024)}' /proc/meminfo; }
MEM_TOTAL=$(meminfo MemTotal); SWAP_TOTAL=$(meminfo SwapTotal); SWAP_USED=$(( SWAP_TOTAL - $(meminfo SwapFree) ))
log "preflight: driver ${DRV}, free ${FREE} MiB, display_active ${DISP}, pstate ${PST}, compute apps [${APPS}]; host RAM ${MEM_TOTAL} MiB, swap ${SWAP_USED}/${SWAP_TOTAL} MiB used"
[ -z "$E6_PROFILE" ] || log "E6: level ${E6_PROFILE}, capture after ${E6_AFTER} of ${E6_N} requests for ${E6_STEPS} steps; ${NSYS_VERSION:-torch profiler}; traces in ${TRACE_DIR}"
if [ "$DRV" != "$DRIVER" ]; then log "ABORT: driver ${DRV} is not the frozen ${DRIVER} (PROTOCOL v1.3)"; exit 3; fi
if [ -n "$APPS" ] || [ "$DISP" != Disabled ] || [ "$FREE" -lt $FREE_FLOOR ]; then
  log "ABORT: GPU not clean (needs no compute apps, display Disabled, free >= $FREE_FLOOR)"; exit 3
fi

# ---- cooldown gate (condition 3) ---------------------------------------------------------------------------------
t0=$(date +%s); temps=()
while :; do
  temps+=("$("$NVSMI" --query-gpu=temperature.gpu --format=csv,noheader,nounits)")
  [ ${#temps[@]} -gt 10 ] && temps=("${temps[@]: -10}")
  if [ ${#temps[@]} -eq 10 ]; then
    GATE_MEAN=$(printf '%s\n' "${temps[@]}" | awk '{s+=$1} END {printf "%.1f", s/NR}')
    awk -v m="$GATE_MEAN" -v t=$T_START 'BEGIN{exit !(m <= t)}' && break
  fi
  if [ $(( $(date +%s) - t0 )) -gt "${GATE_TIMEOUT:-1800}" ]; then log "ABORT: cooldown gate not met (mean ${GATE_MEAN:-?} C)"; exit 4; fi
  sleep 1
done
GATE_WAIT=$(( $(date +%s) - t0 ))
log "cooldown gate met: mean of last 10 s = ${GATE_MEAN} C (<= $T_START) after ${GATE_WAIT} s"

# ---- telemetry, server -------------------------------------------------------------------------------------------
"$NVSMI" --query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu,clocks_event_reasons.active,pstate \
  --format=csv -lms 1000 > "$DIR/telemetry.csv" 2>&1 &
TEL=$!
launch() { local V="$R/.venv-$1"; export CUDA_HOME="$R/toolchain/cuda-$1"; shift
           export PATH="$V/bin:$CUDA_HOME/bin:$PATH" MAX_JOBS=4; exec setsid "$@"; }
STARTED=$(date -u +%FT%T.%3NZ); ts=$(date +%s.%N)
log "server: ${LAUNCH[*]}"
launch "$S" "${LAUNCH[@]}" > "$DIR/server.log" 2>&1 &
SPID=$!
ready=0
while [ "$(awk -v a="$ts" -v b="$(date +%s.%N)" 'BEGIN{print int(b-a)}')" -lt 1800 ]; do
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && { ready=1; break; }
  kill -0 $SPID 2>/dev/null || break
  sleep 1
done
READY_S=$(awk -v a="$ts" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
CLIENT_RC=99
if [ $ready = 1 ]; then
  log "server ready after ${READY_S} s"
  TRIG=""
  if [ -n "$E6_PROFILE" ]; then  # E6: starts the capture once E6_AFTER point requests are in requests.jsonl
    "$R/.venv-vllm/bin/python" -I "$B/e6_trigger.py" --stack "$S" --port "$PORT" --run-dir "$DIR" --level "$E6_PROFILE" \
        --after "$E6_AFTER" --requests "$E6_N" --steps "$E6_STEPS" --torch-dir "$TRACE_DIR/torch" > "$DIR/trigger.log" 2>&1 &
    TRIG=$!
  fi
  "$R/.venv-vllm/bin/python" -I "$B/client.py" --base-url "http://127.0.0.1:$PORT" --tokenizer "$MODEL" \
      --workload "$WL" --out-dir "$DIR" "${SWEEP[@]}" 2>&1 | tee "$DIR/client.log"
  CLIENT_RC=${PIPESTATUS[0]}
  log "client exit $CLIENT_RC"
  if [ -n "$TRIG" ]; then  # the trigger exits by itself a few seconds after the point's last request
    for _ in $(seq 30); do kill -0 "$TRIG" 2>/dev/null || break; sleep 1; done
    kill "$TRIG" 2>/dev/null; wait "$TRIG" 2>/dev/null
    log "trigger: $(tail -1 "$DIR/trigger.log")"
  fi
  # Native-client cross-check (PROTOCOL section 4), with CROSSCHECK=1 and a W1 single-point sweep (--concurrency C).
  # Order on one server: ours (above, after warm-up) -> native -> ours again, so drift is bracketed. Same shape (256/256,
  # fixed lengths, ignore EOS), same request count (8C), same neutral greedy sampling. bench/crosscheck.py compares.
  if [ "${CROSSCHECK:-0}" = 1 ]; then
    C=$(printf '%s\n' "${SWEEP[@]}" | awk 'p{print; exit} /^--concurrency$/{p=1}'); NP=$(( 8 * C ))
    NEUTRAL='{"top_p":1.0,"top_k":-1,"min_p":0.0,"repetition_penalty":1.0,"frequency_penalty":0.0,"presence_penalty":0.0}'
    log "native client: $S, W1, c=$C, $NP requests"
    if [ "$S" = vllm ]; then
      "$R/.venv-vllm/bin/vllm" bench serve --backend openai --base-url "http://127.0.0.1:$PORT" --endpoint /v1/completions \
        --model "$MODEL" --served-model-name m --tokenizer "$MODEL" --dataset-name random --random-input-len 256 \
        --random-output-len 256 --random-range-ratio 0 --ignore-eos --num-prompts $NP --max-concurrency "$C" \
        --request-rate inf --seed 0 --temperature 0 --top-p 1 --top-k -1 --min-p 0 --repetition-penalty 1.0 \
        --save-result --result-dir "$DIR" --result-filename native.json --disable-tqdm > "$DIR/native.log" 2>&1
    else
      "$R/.venv-sglang/bin/python" -m sglang.benchmark.serving --backend sglang-oai --base-url "http://127.0.0.1:$PORT" \
        --model "$MODEL" --served-model-name m --tokenizer "$MODEL" --dataset-name random-ids --random-input-len 256 \
        --random-output-len 256 --random-range-ratio 1 --num-prompts $NP --max-concurrency "$C" --request-rate inf \
        --seed 0 --extra-request-body "$NEUTRAL" --output-file "$DIR/native.json" --disable-tqdm > "$DIR/native.log" 2>&1
    fi
    log "native client exit $?"
    "$R/.venv-vllm/bin/python" -I "$B/client.py" --base-url "http://127.0.0.1:$PORT" --tokenizer "$MODEL" \
        --workload W1 --out-dir "$DIR/after" --concurrency "$C" --num-requests $NP --warmup 0 > "$DIR/after.log" 2>&1
    log "client (after) exit $?"
  fi
else
  log "server NOT ready after ${READY_S} s"; tail -5 "$DIR/server.log"
fi
NSYS_WAIT_S=""
if [ "$E6_PROFILE" = node ] || [ "$E6_PROFILE" = graph ]; then
  # E6: SIGINT to nsys alone. It ends the server (its default --kill=sigterm) and writes the report; wait for that
  t_stop=$(date +%s); kill -INT $SPID 2>/dev/null
  for _ in $(seq $NSYS_STOP_S); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  NSYS_WAIT_S=$(( $(date +%s) - t_stop ))
  log "nsys exited after ${NSYS_WAIT_S} s (limit ${NSYS_STOP_S} s)"
fi
kill -TERM -- "-$SPID" 2>/dev/null
for _ in $(seq 30); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
kill -KILL -- "-$SPID" 2>/dev/null; wait $SPID 2>/dev/null; sleep 3
ENDED=$(date -u +%FT%T.%3NZ)
kill $TEL 2>/dev/null; wait $TEL 2>/dev/null
read -r FREE_AFTER < <("$NVSMI" --query-gpu=memory.free --format=csv,noheader,nounits)
SWAP_USED_AFTER=$(( SWAP_TOTAL - $(meminfo SwapFree) ))
log "server stopped; free ${FREE_AFTER} MiB; swap ${SWAP_USED_AFTER} MiB used"

# ---- E6: export the trace and extract the compact tables (the server has stopped) --------------------------------
EXPORT_RC=""; EXTRACT_RC=""; TRACE_FILE=""
if [ -n "$E6_PROFILE" ]; then
  if [ "$E6_PROFILE" = torch ]; then  # the largest trace file the profiler wrote (vLLM: the worker's; SGLang: TP-0's)
    TRACE_FILE=$(find "$TRACE_DIR/torch" -type f \( -name '*.json' -o -name '*.json.gz' \) -printf '%s %p\n' 2>/dev/null \
                 | sort -n | tail -1 | cut -d' ' -f2-)
    if [ -n "$TRACE_FILE" ]; then
      "$R/.venv-vllm/bin/python" -I "$B/e6_extract.py" torch "$TRACE_FILE" "$DIR" > "$DIR/extract.log" 2>&1; EXTRACT_RC=$?
    fi
  elif [ -f "$TRACE_DIR/trace.nsys-rep" ]; then
    TRACE_FILE="$TRACE_DIR/trace.nsys-rep"
    "$NSYS" export --type sqlite --output "$TRACE_DIR/trace.sqlite" "$TRACE_FILE" > "$DIR/extract.log" 2>&1; EXPORT_RC=$?
    if [ "$EXPORT_RC" = 0 ]; then
      "$R/.venv-vllm/bin/python" -I "$B/e6_extract.py" nsys "$TRACE_DIR/trace.sqlite" "$DIR" >> "$DIR/extract.log" 2>&1
      EXTRACT_RC=$?
    fi
  fi
  log "E6: trace ${TRACE_FILE:-MISSING}; export exit ${EXPORT_RC:--}, extract exit ${EXTRACT_RC:--}"
fi

# ---- run.json ----------------------------------------------------------------------------------------------------
STACK_VER=$("$R/.venv-$S/bin/python" -I -c "import importlib.metadata as m; print(m.version('$S'))")
export DIR S M WL STARTED ENDED READY_S CLIENT_RC GATE_MEAN GATE_WAIT FREE DISP PST APPS FREE_AFTER STACK_VER MODEL
export DRV MEM_TOTAL SWAP_TOTAL SWAP_USED SWAP_USED_AFTER
export KV_N="$SERVER_KV_TOKENS" CMD_JSON SWEEP_JSON   # = KV_TOKENS[$M] unless a knob changes it (kv-4224, E7)
export E6_AFTER E6_N E6_STEPS NSYS_VERSION NSYS_WAIT_S NSYS_STOP_S EXPORT_RC EXTRACT_RC TRACE_FILE LAUNCH_JSON
LAUNCH_JSON=$(printf '%s\0' "${LAUNCH[@]}" | python3 -c 'import sys,json; print(json.dumps(sys.stdin.read().split("\0")[:-1]))')
CMD_JSON=$(printf '%s\0' "${CMD[@]}" | python3 -c 'import sys,json; print(json.dumps(sys.stdin.read().split("\0")[:-1]))')
SWEEP_JSON=$(printf '%s\0' "${SWEEP[@]}" | python3 -c 'import sys,json; print(json.dumps(sys.stdin.read().split("\0")[:-1]))')
python3 - <<'EOF'
import hashlib, json, os, pathlib
e = os.environ; d = pathlib.Path(e["DIR"]); b = pathlib.Path.home() / "serving-worklog/bench"
rj = d / "run.json"
run = json.loads(rj.read_text()) if rj.exists() else {}   # run.ps1 may have written its part first
run.update({
    "run_id": d.name, "stack": e["S"], "stack_version": e["STACK_VER"], "model": e["M"],
    "model_revision": (pathlib.Path(e["MODEL"]) / "REVISION").read_text().split()[-1],
    "workload": e["WL"], "sweep_args": json.loads(e["SWEEP_JSON"]), "kv_tokens": int(e["KV_N"]),
    "server_cmd": json.loads(e["CMD_JSON"]), "server_extra": e.get("SERVER_EXTRA", ""),
    "experiment": e.get("EXPERIMENT") or None, "knob": e.get("KNOB") or None,
    "server_started_utc": e["STARTED"], "server_stopped_utc": e["ENDED"], "server_ready_s": float(e["READY_S"]),
    "client_exit": int(e["CLIENT_RC"]),
    "preflight": {"free_mib": int(e["FREE"]), "display_active": e["DISP"], "pstate": e["PST"],
                  "compute_apps": e["APPS"], "gate_mean_c": float(e["GATE_MEAN"]), "gate_wait_s": int(e["GATE_WAIT"]),
                  "driver_version": e["DRV"], "host_mem_total_mib": int(e["MEM_TOTAL"]),
                  "swap_total_mib": int(e["SWAP_TOTAL"]), "swap_used_mib": int(e["SWAP_USED"])},
    "post": {"free_mib": int(e["FREE_AFTER"]), "swap_used_mib": int(e["SWAP_USED_AFTER"])},
    "harness_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(b.glob("*")) if f.is_file()},
})
if e.get("E6_PROFILE"):  # E6 (v1.5): the tracing record; trigger.json is bench/e6_trigger.py's
    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()
    tj = d / "trigger.json"
    trig = json.loads(tj.read_text()) if tj.exists() else {}
    tf = pathlib.Path(e["TRACE_FILE"]) if e.get("TRACE_FILE") else None
    num = lambda k: int(e[k]) if e.get(k) else None
    run["profile"] = {
        "level": e["E6_PROFILE"], "tool": "torch profiler" if e["E6_PROFILE"] == "torch" else "nsys",
        "tool_version": e.get("NSYS_VERSION") or None, "launch_cmd": json.loads(e["LAUNCH_JSON"]),
        "steps": int(e["E6_STEPS"]), "point_requests": int(e["E6_N"]), "trigger_after": int(e["E6_AFTER"]),
        **{k: trig.get(k) for k in ("trigger_wall", "trigger_count", "start_body", "start_status",
                                    "start_returned_wall", "capture_end_wall", "capture_end_line",
                                    "last_completion_wall", "error")},
        "nsys_stop_wait_s": num("NSYS_WAIT_S"), "nsys_stop_limit_s": int(e["NSYS_STOP_S"]),
        "export_exit": num("EXPORT_RC"), "extract_exit": num("EXTRACT_RC"), "trace_dir": e["TRACE_DIR"],
        "report": {"path": str(tf), "bytes": tf.stat().st_size, "sha256": sha(tf)} if tf and tf.is_file() else None,
    }
rj.write_text(json.dumps(run, indent=1))
EOF
log "wrote $DIR/run.json"
[ "$CLIENT_RC" = 0 ]
