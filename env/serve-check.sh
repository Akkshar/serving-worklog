#!/usr/bin/env bash
# Step 0: start ONE stack on ONE model, wait for ready, send one streamed completion + one chat request,
# extract KV-cache size / quantized kernel / memory lines from the server log, stop, confirm VRAM is released.
# NOT a measurement. Toolchain env as in PROTOCOL section 1 (CUDA_HOME shim, venv bin on PATH, MAX_JOBS=4).
# Usage (from Windows):
#   wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/akksh/OneDrive/Desktop/GPU/serve-check.sh <vllm|sglang> <model-dir-name> <label> [extra server args...]
set -uo pipefail
R="$HOME/serving-worklog"; S="$1"; MNAME="$2"; MODEL="$HOME/models/$2"; LABEL="$3"; shift 3
mkdir -p "$R/env" "$R/logs/serve-check"; cp "$0" "$R/env/serve-check.sh"
TS=$(date +%Y%m%dT%H%M%S); LOG="$R/logs/serve-check/$S-$MNAME-$LABEL-$TS.log"; OUT="$R/logs/serve-check/$S-$MNAME-$LABEL-$TS"
NVSMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)
gpu() { "$NVSMI" --query-gpu=memory.used,memory.free,temperature.gpu,display_active,pstate --format=csv,noheader; }
launch() {  # backgrounded subshell execs setsid, so $! is the server's PID and process group
  local V="$R/.venv-$1"; export CUDA_HOME="$R/toolchain/cuda-$1"; shift
  export PATH="$V/bin:$CUDA_HOME/bin:$PATH" MAX_JOBS=4
  exec setsid "$@"
}
case "$S" in
  vllm)   PORT=8000;  CMD=("$R/.venv-vllm/bin/vllm" serve "$MODEL" --served-model-name m --port $PORT --max-model-len 4096 --seed 0 "$@") ;;
  sglang) PORT=30000; CMD=("$R/.venv-sglang/bin/python" -m sglang.launch_server --model-path "$MODEL" --served-model-name m --port $PORT --context-length 4096 --random-seed 0 "$@") ;;
  *) echo "stack must be vllm or sglang"; exit 2 ;;
esac
echo "== $(date -Is) $S on $MNAME [$LABEL]  REVISION: $(cat "$MODEL/REVISION" 2>/dev/null)"
echo "== cmd: ${CMD[*]}"
echo "== GPU before: $(gpu)  | compute apps: [$("$NVSMI" --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')]"
t0=$(date +%s)
launch "$S" "${CMD[@]}" > "$LOG" 2>&1 &
pid=$!
ready=0; t=0
while [ $t -lt 1800 ]; do
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && { ready=1; break; }
  kill -0 $pid 2>/dev/null || break
  sleep 2; t=$(( $(date +%s) - t0 ))
done
if [ $ready = 1 ]; then
  echo "== READY after $(( $(date +%s) - t0 )) s.  GPU while idle-serving: $(gpu)"
  curl -sN "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' -d '{
    "model":"m","prompt":"The three laws of thermodynamics are","max_tokens":32,"temperature":0,
    "stream":true,"stream_options":{"include_usage":true},"ignore_eos":true}' > "$OUT-stream.txt"
  echo "-- stream: data lines=$(grep -c '^data:' "$OUT-stream.txt"), [DONE]=$(grep -c '\[DONE\]' "$OUT-stream.txt"), $(grep -o '"usage":{[^}]*}' "$OUT-stream.txt" | tail -1)"
  curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model":"m","messages":[{"role":"user","content":"Reply with exactly: hello world"}],"max_tokens":64,"temperature":0,
    "chat_template_kwargs":{"enable_thinking":false}}' > "$OUT-chat.json"
  echo "-- chat (thinking off): $(grep -o '"content":"[^"]*"' "$OUT-chat.json" | head -1)"
  echo "-- GPU after requests: $(gpu)"
else
  echo "== NOT READY (exited or timed out after $(( $(date +%s) - t0 )) s). Last errors:"
  grep -E 'Error|error:|OutOfMemory|CUDA out of memory' "$LOG" | grep -v server_args | tail -5 | cut -c1-400
fi
echo "-- log lines:"
if [ "$S" = vllm ]; then
  grep -E 'GPU KV cache size|Maximum concurrency|attention backend|[Qq]uantiz|[Mm]arlin|awq|AWQ|Model loading took|torch.compile took|init engine|Free memory on device|Extended KV cache|Available KV cache memory' "$LOG" | sed 's/^(EngineCore[^)]*) //' | cut -c1-420 | tail -16
else
  grep -oE "'(mem_fraction_static|quantization|attention_backend|max_running_requests|chunked_prefill_size|cuda_graph_max_bs_decode)': [^,]*" "$LOG" | head -8
  grep -E 'KV Cache is allocated|max_total_num_tokens|Engine startup timings|[Mm]arlin|awq|AWQ|Load weight end|Capture .* end|Attention backend' "$LOG" | grep -v server_args | cut -c1-420 | tail -12
fi
kill -TERM -- "-$pid" 2>/dev/null; sleep 5; kill -KILL -- "-$pid" 2>/dev/null; wait $pid 2>/dev/null; sleep 3
echo "== GPU after stop: $(gpu)"
echo "== log: $LOG"
